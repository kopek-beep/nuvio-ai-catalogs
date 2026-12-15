#!/usr/bin/env python3
"""
Nuvio ARC + SIMKL Hybrid Recommender Engine (v10.1).

Key capabilities:
- SIMKL Two-Phase Sync (/sync/activities) + /sync/playback exclusions + optional Custom Lists steering.
- Zero watched leaks: excludes all rated (1-10), watched/watching/hold/dropped, partial/rated plantowatch,
  parallel TMDB /find (IMDb+TVDB) resolution, and Polish ł/Ł-aware normalized (title, year) fallback.
- Safe SIMKL memo object parser (dict["text"] or str) + legacy memory.json cache sanitization.
- Hardened Kids (9yo boys) safety gate: Animations ALLOWED everywhere (blocking adult animation & Anime),
  11-country certifications, B/O whitelist, TV-Y/War/13+ blocks, conditional 12+ rule (Home Alone safe),
  trusted-studio check for unrated items, and word-boundary regex for blocked title phrases.
- 4-Tier Polish Audio ranking: Polish original / Dubbing (Tier 3) > Dubbing or Lector (Tier 2) >
  Lector/Subtitles (Tier 1) > Unlocalized (Tier 0, excluded on Kids Top/Pop).
- Hybrid local scoring: Recency-weighted Rocchio TF-IDF + Implicit Franchise Fatigue + Runtime Match +
  Bayesian IMDb ratings fused via Reciprocal Rank Fusion (RRF), plus Genre-Calibrated MMR diversity.
- Narrow-window batched Gemini reranking (Top 40 -> Top 15) + true Post-Gemini zero-duplicate claiming.
- New Seasons Radar for completed favorite series (dashboard banner + top adult catalog row).
- Interactive static genre filters for Nuvio Discover (catalog/{type}/{id}/genre={G}.json).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import gzip
import html
import io
import json
import logging
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Literal

import requests
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("nuvio-ai-v10.1")

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "config.json"
MEMORY_PATH = ROOT_DIR / "state" / "memory.json"
DOCS_DIR = ROOT_DIR / "docs"

SIMKL_API = "https://api.simkl.com"
TMDB_API = "https://api.themoviedb.org/3"
IMDB_RATINGS_URL = "https://datasets.imdbws.com/title.ratings.tsv.gz"
TMDB_IMG_POSTER = "https://image.tmdb.org/t/p/w500"
TMDB_IMG_BACKDROP = "https://image.tmdb.org/t/p/w1280"
USER_AGENT = "nuvio-ai-catalogs/10.1"

CACHE_SCHEMA_VERSION = 10
TMDB_ANIME_KEYWORD_ID = "210024"
TMDB_CHRISTMAS_KEYWORD_ID = "207317"

TMDB_GENRE_MAP: dict[int, str] = {
    28: "Akcja", 12: "Przygodowy", 16: "Animacja", 35: "Komedia", 80: "Kryminał",
    99: "Dokumentalny", 18: "Dramat", 10751: "Familijny", 14: "Fantasy", 36: "Historyczny",
    27: "Horror", 10402: "Muzyczny", 9648: "Tajemnica", 10749: "Romans",
    878: "Sci-Fi", 10770: "Film TV", 53: "Thriller", 10752: "Wojenny",
    37: "Western", 10759: "Akcja i Przygoda", 10762: "Dla dzieci", 10763: "Wiadomości",
    10764: "Reality", 10765: "Sci-Fi i Fantasy", 10766: "Opera mydlana", 10767: "Talk-show",
    10768: "Wojna i Polityka",
}

DEDUP_PRIORITY_ORDER: dict[str, int] = {
    "new_seasons_series": 1,
    "ptw_movies": 5, "pl_new_movies": 10, "doc_2y_movies": 20, "new_movies": 30,
    "pl_top5_movies": 40, "pl_pop_movies": 50, "pop_pl_movies": 60, "top5_movies": 70,
    "ptw_series": 5, "pl_new_series": 10, "new_series": 20,
    "pl_top5_series": 30, "pl_pop_series": 40, "pop_pl_series": 50, "top5_series": 60,
    "kids_new_movies": 10, "kids_edu_sport_movies": 20, "kids_pop_movies": 30, "kids_top_movies": 40,
    "kids_new_series": 10, "kids_edu_sport_series": 20, "kids_pop_series": 30, "kids_top_series": 40,
}


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------

class TasteProfileResponse(BaseModel):
    summary: str = Field(description="160-250 word evolving profile of adult viewer's taste and dealbreakers.")
    preferred_traits: list[str] = Field(description="6 to 10 concrete positive taste signals.")
    avoid_traits: list[str] = Field(description="4 to 8 concrete negative signals / dealbreakers.")


class HeroPick(BaseModel):
    tmdb_id: int = Field(description="Exact TMDB ID from that catalog's candidate list.")
    reason: str = Field(description="Crisp 1-sentence personalized pitch (max 135 chars).")


class SingleCatalogPlan(BaseModel):
    catalog_key: str = Field(description="Exact catalog_key string from input.")
    hero_picks: list[HeroPick] = Field(description="Top 15 best-fitting titles ranked #1 to #15.")
    ranked_ids: list[int] = Field(description="Remaining good-fitting tmdb_id integers from the Top 40 window, best to worst.")
    reject_ids: list[int] = Field(description="Any tmdb_id integers violating rules or clashing with taste.")


class BatchCatalogCuration(BaseModel):
    catalogs: list[SingleCatalogPlan] = Field(description="One curation plan per catalog_key in the batch.")


TasteProfileResponse.model_rebuild()
HeroPick.model_rebuild()
SingleCatalogPlan.model_rebuild()
BatchCatalogCuration.model_rebuild()


# ---------------------------------------------------------------------------
# Helpers, Normalization & Global Safety Gates
# ---------------------------------------------------------------------------

def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def iso_now() -> str:
    return utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")


def months_ago_str(months: int) -> str:
    return (utc_now() - dt.timedelta(days=int(months * 30.5))).strftime("%Y-%m-%d")


def years_ago_str(years: int) -> str:
    return (utc_now() - dt.timedelta(days=int(years * 365.25))).strftime("%Y-%m-%d")


def days_ago_str(days: int) -> str:
    return (utc_now() - dt.timedelta(days=int(days))).strftime("%Y-%m-%d")


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def normalize_imdb(raw: Any) -> str | None:
    if not raw:
        return None
    val = str(raw).strip()
    return val if (val.startswith("tt") and len(val) >= 7) else None


def safe_int(val: Any) -> int | None:
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def parse_simkl_memo(raw: Any) -> str:
    """Safely parse SIMKL memo field (dict {'text': ...} or str or empty {})."""
    if isinstance(raw, dict):
        return str(raw.get("text") or "").strip()
    if isinstance(raw, str):
        return raw.strip()
    return ""


def _ascii_fold_pl(text: str) -> str:
    """Fold Polish diacritics (explicitly mapping ł/Ł before NFKD) to lowercase ASCII."""
    s = (text or "").replace("ł", "l").replace("Ł", "L")
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").lower()


def normalize_title_key(title: str, year: Any = None) -> str:
    """Normalized (title, year) key resilient to Polish diacritics and punctuation."""
    slug = re.sub(r"[^a-z0-9]+", "", _ascii_fold_pl(title))
    if not slug:
        return ""
    y = str(year or "")[:4]
    return f"{slug}:{y}" if y.isdigit() else slug


def compile_title_blocklist(patterns: list[str]) -> list[re.Pattern[str]]:
    """Compile word-boundary regex patterns to prevent substring false positives (e.g. 'bing' in 'Climbing')."""
    compiled: list[re.Pattern[str]] = []
    for p in patterns or []:
        norm = re.sub(r"[^a-z0-9\s]+", " ", _ascii_fold_pl(p)).strip()
        norm = re.sub(r"\s+", r"\\s+", norm)
        if norm:
            compiled.append(re.compile(rf"\b{norm}\b"))
    return compiled


def matches_blocked_title(title: str, original_title: str, compiled_patterns: list[re.Pattern[str]]) -> bool:
    if not compiled_patterns:
        return False
    haystack = re.sub(r"[^a-z0-9\s]+", " ", _ascii_fold_pl(f"{title} {original_title}")).strip()
    return any(pat.search(haystack) for pat in compiled_patterns)


def get_season_context(now: dt.datetime | None = None) -> dict[str, Any]:
    m = (now or utc_now()).month
    if m in {11, 12}:
        return {
            "season": "winter_christmas",
            "tmdb_keywords": [TMDB_CHRISTMAS_KEYWORD_ID],
            "prompt_hint": (
                "Current season: Nov/Dec (Christmas & Winter in Poland) — highlight beloved Christmas/winter "
                "family classics (Home Alone / Kevin sam w domu, Home Alone 2, Klaus, Polar Express, Paddington) when present."
            ),
        }
    if m == 10:
        return {
            "season": "autumn_friendly",
            "tmdb_keywords": [],
            "prompt_hint": "Current season: October — welcome warm, friendly-magic non-scary family picks (Coco, Hotel Transylvania, Paddington).",
        }
    if m in {6, 7, 8}:
        return {
            "season": "summer_adventure",
            "tmdb_keywords": [],
            "prompt_hint": "Current season: Summer holidays — favor outdoor adventures, nature, sports, football, travel, and upbeat stories.",
        }
    return {"season": "standard", "tmdb_keywords": [], "prompt_hint": ""}


def is_anime(item: dict[str, Any]) -> bool:
    gids = {int(g) for g in (item.get("genre_ids") or [])}
    if 16 not in gids:
        return False
    lang = (item.get("original_language") or "").lower()
    countries = {str(c).upper() for c in (item.get("origin_country") or [])}
    keywords = {str(k).lower() for k in (item.get("keywords") or [])}
    return lang == "ja" or "JP" in countries or "anime" in keywords


def is_blocked_region(item: dict[str, Any], blocked_countries: set[str], blocked_languages: set[str]) -> bool:
    lang = (item.get("original_language") or "").lower()
    if lang and lang in blocked_languages:
        return True
    origins = {str(c).upper() for c in (item.get("origin_country") or [])}
    if origins.intersection(blocked_countries):
        return True
    if not origins:
        prod = {str(c).upper() for c in (item.get("production_countries") or [])}
        if prod and prod.issubset(blocked_countries):
            return True
    return False


def is_digital_available(details: dict[str, Any], q_cfg: dict[str, Any], is_polish: bool) -> bool:
    if details["type"] != "movie" or not q_cfg.get("require_digital_release_movies", True):
        return True
    if details.get("has_digital_release") or details.get("in_pl_vod"):
        return True
    rdate = details.get("release_date") or ""
    if len(rdate) >= 10:
        try:
            age_days = (utc_now().date() - dt.date.fromisoformat(rdate[:10])).days
            fallback_days = int(q_cfg.get("digital_fallback_days_pl", 45) if is_polish else q_cfg.get("digital_fallback_days_intl", 60))
            return age_days >= fallback_days
        except ValueError:
            return True
    return True


def is_polish_new_streamable(details: dict[str, Any], q_cfg: dict[str, Any]) -> bool:
    if not q_cfg.get("polish_new_require_vod_or_mature", True):
        return True
    if details.get("in_pl_vod") or details.get("has_digital_release"):
        return True
    rdate = details.get("release_date") or ""
    if len(rdate) < 10:
        return False
    try:
        age_days = (utc_now().date() - dt.date.fromisoformat(rdate[:10])).days
        min_days = int(q_cfg.get("polish_new_mature_days", 21))
        min_votes = int(
            q_cfg.get("polish_new_mature_min_votes_movie", 4)
            if details["type"] == "movie"
            else q_cfg.get("polish_new_mature_min_votes_series", 2)
        )
        return age_days >= min_days and int(details.get("vote_count") or 0) >= min_votes
    except ValueError:
        return False


def passes_format_and_runtime(
    details: dict[str, Any], q_cfg: dict[str, Any], is_kids: bool, is_doc: bool = False, is_edu_sport: bool = False
) -> bool:
    kws = {str(k).lower() for k in (details.get("keywords") or [])}
    blocked_kws = {str(k).lower() for k in (q_cfg.get("blocked_format_keywords") or [])}
    if kws.intersection(blocked_kws):
        return False
    if details["type"] == "movie":
        runtime = safe_int(details.get("runtime"))
        if is_edu_sport:
            min_rt = int(q_cfg.get("min_movie_runtime_edu_sport", 40))
        elif is_kids:
            min_rt = int(q_cfg.get("min_movie_runtime_kids", 50))
        elif is_doc:
            min_rt = int(q_cfg.get("min_movie_runtime_doc", 55))
        else:
            min_rt = int(q_cfg.get("min_movie_runtime_adult", 75))
        if runtime is not None and runtime > 0 and runtime < min_rt:
            return False
    return True


def is_safe_for_kids(
    details: dict[str, Any],
    kids_cfg: dict[str, Any],
    trusted_studio_ids: set[int],
    compiled_title_blocks: list[re.Pattern[str]],
    block_anime: bool = True,
    is_edu_sport: bool = False,
) -> bool:
    """
    Hardened multi-country age-9 safety gate.
    Animations ARE allowed across all kids lists, while standalone Animation (16) without Family/Kids/Doc is blocked.
    """
    if details.get("adult"):
        return False
    if block_anime and is_anime(details):
        return False

    gids = {int(g) for g in (details.get("genre_ids") or [])}
    blocked_gids = {int(g) for g in (kids_cfg.get("blocked_genre_ids") or [27, 53, 80, 10749, 10752, 10763, 10764, 10766, 10767, 10768])}
    if gids.intersection(blocked_gids):
        return False

    if is_edu_sport:
        req_key = "edu_sport_allowed_genre_ids_movie" if details["type"] == "movie" else "edu_sport_allowed_genre_ids_series"
        req_gids = {int(g) for g in (kids_cfg.get(req_key) or ([99, 10751] if details["type"] == "movie" else [99, 10762, 10751]))}
    else:
        req_key = "required_any_genre_ids_movie" if details["type"] == "movie" else "required_any_genre_ids_series"
        req_gids = {int(g) for g in (kids_cfg.get(req_key) or ([10751] if details["type"] == "movie" else [10762, 10751]))}
    if req_gids and not gids.intersection(req_gids):
        return False

    kws = {str(k).lower() for k in (details.get("keywords") or [])}
    blocked_kws = {str(k).lower() for k in (kids_cfg.get("blocked_keywords") or [])}
    if kws.intersection(blocked_kws):
        return False

    if matches_blocked_title(details.get("title") or "", details.get("original_title") or "", compiled_title_blocks):
        return False

    blocked_global = {c.upper() for c in (kids_cfg.get("blocked_certs_global") or [])}
    cond_12 = {c.upper() for c in (kids_cfg.get("conditional_12_certs") or ["12", "12+", "12A", "FSK 12", "12PG"])}
    safe_whitelist = {c.upper() for c in (kids_cfg.get("safe_certs_whitelist") or [])}

    certs_by_country: dict[str, list[str]] = details.get("certs_by_country") or {}
    all_certs = {c.upper() for c in (details.get("certifications") or [])}
    for c_list in certs_by_country.values():
        all_certs.update(c.upper() for c in c_list)

    if all_certs.intersection(blocked_global):
        return False

    us_certs = {c.upper() for c in (certs_by_country.get("US") or [])}
    if all_certs.intersection(cond_12):
        if not (us_certs.intersection({"G", "PG"}) and (10751 in gids or (is_edu_sport and 99 in gids))):
            return False

    if kids_cfg.get("require_cert_or_trusted_studio", True):
        is_pl = (details.get("original_language") or "").lower() == "pl"
        has_safe_cert = bool(all_certs.intersection(safe_whitelist))
        item_studios = {int(s) for s in (details.get("studio_ids") or [])}
        from_trusted_studio = bool(item_studios.intersection(trusted_studio_ids))
        if not is_pl and not has_safe_cert and not from_trusted_studio:
            return False

    return True


def classify_polish_audio_tier(details: dict[str, Any]) -> tuple[int, str]:
    """
    4-Tier Polish Audio System (Dubbing preferred, Lector welcomed, both > Subtitles-only):
      Tier 3: Polish original OR animated/kids on Polish VOD with Polish localization (dubbing likely)
      Tier 2: Live-action family/docs/series on Polish VOD with Polish localization (dubbing or lector)
      Tier 1: Polish localization without confirmed Polish VOD (lector or subtitles)
      Tier 0: No Polish VOD and no Polish localization
    """
    lang = (details.get("original_language") or "").lower()
    if lang == "pl":
        return 3, "🎙️ Polski oryginał"

    gids = {int(g) for g in (details.get("genre_ids") or [])}
    in_vod = bool(details.get("in_pl_vod"))
    has_pl_loc = bool(details.get("has_pl_localization") or details.get("has_pl_translation"))
    is_anim_or_kids = bool(gids.intersection({16, 10762}))

    if in_vod and has_pl_loc and is_anim_or_kids:
        return 3, "🎙️ PL dubbing prawdopodobny"
    if in_vod and has_pl_loc:
        return 2, "🔊 PL dubbing lub lektor"
    if has_pl_loc and is_anim_or_kids:
        return 2, "🔊 PL dubbing lub lektor"
    if in_vod or has_pl_loc:
        return 1, "📝 PL lektor lub napisy"
    return 0, ""


def format_series_status_tag(details: dict[str, Any]) -> str:
    if details["type"] != "series":
        return ""
    status = (details.get("status") or "").lower()
    stype = (details.get("series_type") or "").lower()
    seasons = safe_int(details.get("number_of_seasons")) or 0
    episodes = safe_int(details.get("number_of_episodes")) or 0
    if stype == "miniseries" or (status == "ended" and seasons == 1 and 2 <= episodes <= 10):
        return f"[Miniserial{' · ' + str(episodes) + ' odc.' if episodes else ''}]"
    if status == "ended":
        return f"[Zakończony{' · ' + str(seasons) + ' sez.' if seasons else ''}]"
    if status == "returning series":
        return f"[W trakcie{' · ' + str(seasons) + ' sez.' if seasons else ''}]"
    if status == "canceled":
        return f"[Anulowany{' · ' + str(seasons) + ' sez.' if seasons else ''}]"
    return ""


def apply_clean_weekly_rotation(
    items: list[dict[str, Any]],
    hero_tids: set[int],
    pool_size: int = 35,
    now: dt.datetime | None = None,
) -> list[dict[str, Any]]:
    """Anchor #1-#2, then rotate pitched hero picks and un-pitched top picks separately so cards never mix."""
    if len(items) < 10:
        return items
    head_n = min(pool_size, len(items))
    head, tail = list(items[:head_n]), items[head_n:]
    anchors = head[:2]
    rest = head[2:]
    pitched = [x for x in rest if x["tmdb_id"] in hero_tids]
    unpitched = [x for x in rest if x["tmdb_id"] not in hero_tids]
    iso_cal = (now or utc_now()).isocalendar()
    rng = random.Random(iso_cal[0] * 100 + iso_cal[1])
    if len(pitched) > 1:
        rng.shuffle(pitched)
    if len(unpitched) > 1:
        rng.shuffle(unpitched)
    return anchors + pitched + unpitched + tail


# ---------------------------------------------------------------------------
# Official IMDb Ratings Store (title.ratings.tsv.gz)
# ---------------------------------------------------------------------------

class ImdbRatingsStore:
    def __init__(self, enabled: bool = True):
        self.ratings: dict[str, tuple[float, int]] = {}
        if enabled:
            self._load()

    def _load(self) -> None:
        t0 = time.monotonic()
        try:
            log.info("Downloading official IMDb ratings dataset...")
            resp = requests.get(IMDB_RATINGS_URL, headers={"User-Agent": USER_AGENT}, timeout=35)
            resp.raise_for_status()
            with gzip.GzipFile(fileobj=io.BytesIO(resp.content)) as gz:
                next(gz, None)
                for raw_line in gz:
                    parts = raw_line.decode("utf-8", errors="ignore").rstrip("\n").split("\t")
                    if len(parts) >= 3:
                        votes = int(parts[2])
                        if votes >= 20:
                            self.ratings[parts[0]] = (float(parts[1]), votes)
            log.info("Loaded %d IMDb ratings in %.1fs.", len(self.ratings), time.monotonic() - t0)
        except Exception as exc:
            log.warning("IMDb dataset unavailable (%s); continuing with TMDB ratings.", exc)

    def get(self, imdb_id: str | None) -> tuple[float, int] | None:
        return self.ratings.get(imdb_id) if imdb_id else None

    def bayesian_score(self, imdb_id: str | None, fallback_tmdb: float = 6.5, prior_mean: float = 6.6, min_votes_weight: int = 1200) -> float:
        entry = self.get(imdb_id)
        if not entry:
            return fallback_tmdb
        r, v = entry
        return round((v / (v + min_votes_weight)) * r + (min_votes_weight / (v + min_votes_weight)) * prior_mean, 3)


# ---------------------------------------------------------------------------
# SIMKL AUTH V2 Client (Two-Phase /sync/activities + /sync/playback + Custom Lists)
# ---------------------------------------------------------------------------

class SimklClient:
    def __init__(self, client_id: str, refresh_token: str | None, access_token: str | None = None):
        self.client_id = client_id
        self.refresh_token = refresh_token
        self.access_token = access_token
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})

    def authenticate(self) -> None:
        if self.refresh_token:
            log.info("Refreshing SIMKL AUTH V2 access token...")
            resp = self.session.post(
                f"{SIMKL_API}/oauth2/token",
                headers={"Content-Type": "application/x-www-form-urlencoded", "User-Agent": USER_AGENT},
                data={"grant_type": "refresh_token", "client_id": self.client_id, "refresh_token": self.refresh_token},
                timeout=25,
            )
            if not resp.ok:
                raise RuntimeError(f"SIMKL token refresh failed ({resp.status_code}): {resp.text}")
            data = resp.json()
            self.access_token = data["access_token"]
            new_refresh = data.get("refresh_token")
            if new_refresh and new_refresh != self.refresh_token:
                self._maybe_update_github_secret("SIMKL_REFRESH_TOKEN", new_refresh)
            log.info("SIMKL access token refreshed successfully.")
        elif self.access_token:
            log.warning("Using static SIMKL_ACCESS_TOKEN.")
        else:
            raise RuntimeError("Missing SIMKL_REFRESH_TOKEN environment variable.")

        self.session.headers.update({"Authorization": f"Bearer {self.access_token}", "simkl-api-key": self.client_id})

    @staticmethod
    def _maybe_update_github_secret(secret_name: str, secret_value: str) -> None:
        gh_pat, repo = os.getenv("GH_SECRETS_PAT"), os.getenv("GITHUB_REPOSITORY")
        if not gh_pat or not repo:
            return
        env = os.environ.copy()
        env["GH_TOKEN"] = gh_pat
        subprocess.run(["gh", "secret", "set", secret_name, "--repo", repo, "--body", secret_value], env=env, capture_output=True, text=True)

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        q = {"client_id": self.client_id, "app-name": "nuvio-ai-catalogs", "app-version": "10.1"}
        if params:
            q.update(params)
        resp = self.session.get(f"{SIMKL_API}{path}", params=q, timeout=30)
        if resp.status_code in {204, 404}:
            return {}
        resp.raise_for_status()
        return resp.json()

    def get_activities(self) -> dict[str, Any]:
        try:
            data = self._get("/sync/activities")
            return data if isinstance(data, dict) else {}
        except Exception as exc:
            log.warning("SIMKL /sync/activities failed (%s); falling back to direct sync.", exc)
            return {}

    def _fetch_playback_exclusions(self) -> list[dict[str, Any]]:
        """Fetch paused/in-progress movies and episodes from /sync/playback."""
        out: list[dict[str, Any]] = []
        for path, mtype, item_key in (
            ("/sync/playback/movies", "movie", "movie"),
            ("/sync/playback/episodes", "series", "show"),
        ):
            try:
                data = self._get(path)
                entries = data if isinstance(data, list) else (data.get(item_key + "s") or data.get("movies") or data.get("episodes") or [])
                for entry in entries or []:
                    if not isinstance(entry, dict):
                        continue
                    media = entry.get(item_key) or entry
                    ids = media.get("ids") or {}
                    out.append({
                        "type": mtype,
                        "title": media.get("title") or "",
                        "year": safe_int(media.get("year")),
                        "imdb_id": normalize_imdb(ids.get("imdb")),
                        "tmdb_id": safe_int(ids.get("tmdb")),
                        "tvdb_id": safe_int(ids.get("tvdb")),
                    })
            except Exception as exc:
                log.debug("SIMKL playback %s skipped: %s", path, exc)
        return out

    def _fetch_custom_lists(self, list_cfg: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
        """Optional SIMKL Custom Lists steering (kids loved titles + never-recommend exclusions)."""
        kids_name = (list_cfg.get("kids_loved_list_name") or "").strip().lower()
        never_name = (list_cfg.get("never_recommend_list_name") or "").strip().lower()
        if not kids_name and not never_name:
            return [], []

        kids_titles: list[str] = []
        never_items: list[dict[str, Any]] = []
        try:
            lists_data = self._get("/users/lists")
            raw_lists = lists_data if isinstance(lists_data, list) else (lists_data.get("lists") or [])
            for lst in raw_lists:
                if not isinstance(lst, dict):
                    continue
                lname = (lst.get("name") or "").strip().lower()
                lid = lst.get("id") or (lst.get("ids") or {}).get("simkl") or (lst.get("ids") or {}).get("slug")
                if not lid or lname not in {kids_name, never_name}:
                    continue
                items_resp = self._get(f"/users/lists/{lid}/items")
                rows = items_resp if isinstance(items_resp, list) else (
                    (items_resp.get("movies") or []) + (items_resp.get("shows") or []) + (items_resp.get("items") or [])
                )
                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    mtype = "movie" if (row.get("movie") or row.get("type") == "movie") else "series"
                    media = row.get("movie") or row.get("show") or row
                    ids = media.get("ids") or {}
                    title = media.get("title") or ""
                    if lname == kids_name and title:
                        kids_titles.append(title)
                    elif lname == never_name:
                        never_items.append({
                            "type": mtype, "title": title, "year": safe_int(media.get("year")),
                            "imdb_id": normalize_imdb(ids.get("imdb")),
                            "tmdb_id": safe_int(ids.get("tmdb")),
                            "tvdb_id": safe_int(ids.get("tvdb")),
                        })
        except Exception as exc:
            log.warning("SIMKL custom lists skipped (%s).", exc)
        return sorted(set(kids_titles)), never_items

    def fetch_library(self, block_anime: bool, simkl_cfg: dict[str, Any], memory: dict[str, Any]) -> dict[str, Any]:
        activities = self.get_activities() if simkl_cfg.get("use_activities_cache", True) else {}
        prev_act = memory.get("simkl_activities") if isinstance(memory.get("simkl_activities"), dict) else {}
        prev_snap = memory.get("simkl_snapshot") if isinstance(memory.get("simkl_snapshot"), dict) else {}
        req_snap_keys = {
            "fetched_at", "items", "plantowatch_items", "completed_fav_series",
            "exclusion_imdb", "exclusion_tmdb", "exclusion_title_keys",
            "unresolved_exclusions", "plantowatch_imdb", "plantowatch_tmdb",
            "kids_memo_loved", "kids_memo_disliked",
        }
        snap_fresh = False
        if activities and prev_act and req_snap_keys.issubset(prev_snap.keys()) and activities.get("all") and activities.get("all") == prev_act.get("all"):
            ts = prev_snap.get("fetched_at")
            if ts:
                try:
                    age_h = (utc_now() - dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))).total_seconds() / 3600.0
                    snap_fresh = age_h <= float(simkl_cfg.get("activities_cache_max_hours", 24))
                except ValueError:
                    snap_fresh = False

        if snap_fresh:
            log.info("SIMKL /sync/activities unchanged (%s) — reusing cached library snapshot.", activities.get("all"))
            lib = {
                "items": prev_snap["items"],
                "plantowatch_items": prev_snap["plantowatch_items"],
                "completed_fav_series": prev_snap["completed_fav_series"],
                "exclusion_imdb": set(prev_snap["exclusion_imdb"]),
                "exclusion_tmdb": {"movie": set(prev_snap["exclusion_tmdb"]["movie"]), "series": set(prev_snap["exclusion_tmdb"]["series"])},
                "exclusion_title_keys": {"movie": set(prev_snap["exclusion_title_keys"]["movie"]), "series": set(prev_snap["exclusion_title_keys"]["series"])},
                "unresolved_exclusions": list(prev_snap["unresolved_exclusions"]),
                "plantowatch_imdb": set(prev_snap["plantowatch_imdb"]),
                "plantowatch_tmdb": {"movie": set(prev_snap["plantowatch_tmdb"]["movie"]), "series": set(prev_snap["plantowatch_tmdb"]["series"])},
                "kids_memo_loved": list(prev_snap["kids_memo_loved"]),
                "kids_memo_disliked": list(prev_snap["kids_memo_disliked"]),
            }
        else:
            lib = self._fetch_full_library(block_anime)
            if activities:
                memory["simkl_activities"] = activities
                memory["simkl_snapshot"] = {
                    "fetched_at": iso_now(),
                    "items": lib["items"],
                    "plantowatch_items": lib["plantowatch_items"],
                    "completed_fav_series": lib["completed_fav_series"],
                    "exclusion_imdb": sorted(lib["exclusion_imdb"]),
                    "exclusion_tmdb": {"movie": sorted(lib["exclusion_tmdb"]["movie"]), "series": sorted(lib["exclusion_tmdb"]["series"])},
                    "exclusion_title_keys": {"movie": sorted(lib["exclusion_title_keys"]["movie"]), "series": sorted(lib["exclusion_title_keys"]["series"])},
                    "unresolved_exclusions": lib["unresolved_exclusions"],
                    "plantowatch_imdb": sorted(lib["plantowatch_imdb"]),
                    "plantowatch_tmdb": {"movie": sorted(lib["plantowatch_tmdb"]["movie"]), "series": sorted(lib["plantowatch_tmdb"]["series"])},
                    "kids_memo_loved": lib["kids_memo_loved"],
                    "kids_memo_disliked": lib["kids_memo_disliked"],
                }

        extra_excls: list[dict[str, Any]] = []
        if simkl_cfg.get("fetch_playback_exclusions", True):
            extra_excls.extend(self._fetch_playback_exclusions())
        custom_kids_loved, custom_never = self._fetch_custom_lists(simkl_cfg.get("custom_lists") or {})
        extra_excls.extend(custom_never)
        if custom_kids_loved:
            lib["kids_memo_loved"] = sorted(set(lib["kids_memo_loved"] + custom_kids_loved))

        for ex in extra_excls:
            mtype = ex["type"]
            if ex.get("imdb_id"):
                lib["exclusion_imdb"].add(ex["imdb_id"])
            if ex.get("tmdb_id"):
                lib["exclusion_tmdb"][mtype].add(ex["tmdb_id"])
            tkey = normalize_title_key(ex.get("title") or "", ex.get("year"))
            if tkey:
                lib["exclusion_title_keys"][mtype].add(tkey)
            if (not ex.get("imdb_id") or not ex.get("tmdb_id")) and (ex.get("imdb_id") or ex.get("tvdb_id")):
                lib["unresolved_exclusions"].append(ex)

        return lib

    def _fetch_full_library(self, block_anime: bool) -> dict[str, Any]:
        all_items: dict[str, list[dict[str, Any]]] = {"movie": [], "series": []}
        plantowatch_items: dict[str, list[dict[str, Any]]] = {"movie": [], "series": []}
        completed_fav_series: list[dict[str, Any]] = []
        exclusion_imdb: set[str] = set()
        exclusion_tmdb: dict[str, set[int]] = {"movie": set(), "series": set()}
        exclusion_title_keys: dict[str, set[str]] = {"movie": set(), "series": set()}
        unresolved_exclusions: list[dict[str, Any]] = []
        plantowatch_imdb: set[str] = set()
        plantowatch_tmdb: dict[str, set[int]] = {"movie": set(), "series": set()}
        kids_memo_loved: list[str] = []
        kids_memo_disliked: list[str] = []

        endpoints = [("movie", "movies", "movie"), ("series", "shows", "show"), ("series", "anime", "show")]
        ratings_by_simkl: dict[int, int] = {}

        for media_type, simkl_type, item_key in endpoints:
            try:
                r_data = self._get(f"/sync/ratings/{simkl_type}")
                for entry in (r_data.get(simkl_type) or []) if isinstance(r_data, dict) else []:
                    media = entry.get(item_key) or {}
                    ids = media.get("ids") or {}
                    sid = safe_int(ids.get("simkl"))
                    rating = safe_int(entry.get("user_rating"))
                    if sid and rating is not None:
                        ratings_by_simkl[sid] = rating
                    if rating is not None:
                        iid = normalize_imdb(ids.get("imdb"))
                        tid = safe_int(ids.get("tmdb"))
                        tvdb = safe_int(ids.get("tvdb"))
                        if iid:
                            exclusion_imdb.add(iid)
                        if tid:
                            exclusion_tmdb[media_type].add(tid)
                        tkey = normalize_title_key(media.get("title") or "", media.get("year"))
                        if tkey:
                            exclusion_title_keys[media_type].add(tkey)
                        if (not iid or not tid) and (iid or tvdb):
                            unresolved_exclusions.append({"type": media_type, "imdb_id": iid, "tmdb_id": tid, "tvdb_id": tvdb})
            except Exception as exc:
                log.warning("Skipping SIMKL ratings/%s: %s", simkl_type, exc)

        seen_simkl: set[tuple[str, int]] = set()
        for media_type, simkl_type, item_key in endpoints:
            is_anime_bucket = simkl_type == "anime"
            try:
                data = self._get(f"/sync/all-items/{simkl_type}", params={"memos": "yes", "extended": "full"})
            except Exception as exc:
                log.warning("Skipping SIMKL all-items/%s: %s", simkl_type, exc)
                continue

            for entry in (data.get(simkl_type) or []) if isinstance(data, dict) else []:
                media = entry.get(item_key) or {}
                ids = media.get("ids") or {}
                simkl_id = safe_int(ids.get("simkl"))
                imdb_id = normalize_imdb(ids.get("imdb"))
                tmdb_id = safe_int(ids.get("tmdb"))
                tvdb_id = safe_int(ids.get("tvdb"))
                status = (entry.get("status") or "").lower()

                rating = safe_int(entry.get("user_rating"))
                if rating is None and simkl_id in ratings_by_simkl:
                    rating = ratings_by_simkl[simkl_id]

                last_watched_at = (entry.get("last_watched_at") or "").strip()
                watched_eps = safe_int(entry.get("watched_episodes_count")) or 0
                total_eps = safe_int(entry.get("total_episodes_count")) or 0
                seasons_list = entry.get("seasons") or []
                seasons_watched = max((safe_int(s.get("number")) or 0 for s in seasons_list if isinstance(s, dict)), default=0)

                memo = parse_simkl_memo(entry.get("memo"))
                memo_low = memo.lower()
                is_kids_tagged = ("#kids" in memo_low) or ("#dzieci" in memo_low)
                title_str = media.get("title") or "Unknown"
                year_val = safe_int(media.get("year"))

                is_pure_ptw = (status == "plantowatch") and (rating is None) and (not last_watched_at) and (watched_eps == 0)

                if is_pure_ptw:
                    if imdb_id:
                        plantowatch_imdb.add(imdb_id)
                    if tmdb_id:
                        plantowatch_tmdb[media_type].add(tmdb_id)
                else:
                    if imdb_id:
                        exclusion_imdb.add(imdb_id)
                    if tmdb_id:
                        exclusion_tmdb[media_type].add(tmdb_id)
                    tkey = normalize_title_key(title_str, year_val)
                    if tkey:
                        exclusion_title_keys[media_type].add(tkey)
                    if (not imdb_id or not tmdb_id) and (imdb_id or tvdb_id):
                        unresolved_exclusions.append({"type": media_type, "imdb_id": imdb_id, "tmdb_id": tmdb_id, "tvdb_id": tvdb_id})

                if is_kids_tagged:
                    if status == "dropped" or (rating is not None and rating <= 5):
                        kids_memo_disliked.append(title_str)
                    elif status in {"completed", "watching"} and (rating is None or rating >= 7):
                        kids_memo_loved.append(title_str)
                    continue

                if block_anime and is_anime_bucket:
                    continue
                if simkl_id and (media_type, simkl_id) in seen_simkl:
                    continue
                if simkl_id:
                    seen_simkl.add((media_type, simkl_id))

                rec = {
                    "type": media_type, "title": title_str, "year": year_val,
                    "simkl_id": simkl_id, "imdb_id": imdb_id, "tmdb_id": tmdb_id, "tvdb_id": tvdb_id,
                    "status": status, "rating": rating,
                    "last_watched_at": last_watched_at or (entry.get("added_to_watchlist_at") or ""),
                    "watched_eps": watched_eps, "total_eps": total_eps, "seasons_watched": seasons_watched,
                    "memo": memo,
                }
                all_items[media_type].append(rec)
                if is_pure_ptw:
                    plantowatch_items[media_type].append(rec)
                if media_type == "series" and status == "completed" and (rating is None or rating >= 7):
                    completed_fav_series.append(rec)

        return {
            "items": all_items,
            "plantowatch_items": plantowatch_items,
            "completed_fav_series": completed_fav_series,
            "exclusion_imdb": exclusion_imdb,
            "exclusion_tmdb": exclusion_tmdb,
            "exclusion_title_keys": exclusion_title_keys,
            "unresolved_exclusions": unresolved_exclusions,
            "plantowatch_imdb": plantowatch_imdb,
            "plantowatch_tmdb": plantowatch_tmdb,
            "kids_memo_loved": sorted(set(kids_memo_loved)),
            "kids_memo_disliked": sorted(set(kids_memo_disliked)),
        }


# ---------------------------------------------------------------------------
# Ultra-Lean Cached Parallel TMDB Client (v10 Schema: 11 Countries + Credits + Studios)
# ---------------------------------------------------------------------------

def _expand_cached_details(raw: dict[str, Any]) -> dict[str, Any]:
    pp, bp = raw.get("pp"), raw.get("bp")
    return {
        "v": raw.get("v"), "tmdb_id": raw["id"], "imdb_id": raw.get("im"), "type": raw["tp"],
        "title": raw.get("t") or "Unknown", "original_title": raw.get("ot") or "",
        "year": raw.get("y") or "", "release_date": raw.get("rd") or "", "overview": raw.get("ov") or "",
        "has_pl_localization": bool(raw.get("pl_loc")), "has_pl_translation": bool(raw.get("pl_tr")),
        "pl_providers": list(raw.get("prov") or []), "in_pl_vod": bool(raw.get("prov")),
        "genres": list(raw.get("gn") or []), "genre_ids": list(raw.get("gi") or []),
        "keywords": list(raw.get("kw") or []), "origin_country": list(raw.get("oc") or []),
        "production_countries": list(raw.get("pc") or []), "adult": bool(raw.get("ad")),
        "certifications": list(raw.get("cf") or []), "certs_by_country": dict(raw.get("cc") or {}),
        "has_digital_release": bool(raw.get("dig")), "runtime": raw.get("rt"),
        "status": raw.get("st") or "", "series_type": raw.get("stp") or "",
        "number_of_seasons": raw.get("ns"), "number_of_episodes": raw.get("ne"),
        "last_episode_air_date": raw.get("lea") or "", "last_season_number": raw.get("lsn"),
        "collection_id": raw.get("cid"), "studio_ids": list(raw.get("si") or []),
        "creator_ids": list(raw.get("cr") or []), "cast_ids": list(raw.get("ca_i") or []),
        "vote_average": raw.get("va", 0.0), "vote_count": raw.get("vc", 0),
        "popularity": raw.get("pop", 0.0), "original_language": raw.get("ol") or "",
        "poster": f"{TMDB_IMG_POSTER}{pp}" if pp else None,
        "background": f"{TMDB_IMG_BACKDROP}{bp}" if bp else None,
        "cached_at": raw.get("ca"), "last_used": raw.get("lu"),
    }


def _compact_for_disk(det: dict[str, Any], pp: str | None, bp: str | None) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "v": CACHE_SCHEMA_VERSION, "id": det["tmdb_id"], "im": det["imdb_id"], "tp": det["type"],
        "t": det["title"], "y": det["year"], "rd": det["release_date"], "ov": (det.get("overview") or "")[:240],
        "gn": det.get("genres") or [], "gi": det.get("genre_ids") or [],
        "va": det.get("vote_average", 0.0), "vc": det.get("vote_count", 0),
        "pop": det.get("popularity", 0.0), "ol": det.get("original_language") or "",
        "pp": pp, "ca": det.get("cached_at"), "lu": det.get("last_used"),
    }
    optional_map = {
        "ot": det.get("original_title"), "bp": bp, "pl_loc": 1 if det.get("has_pl_localization") else None,
        "pl_tr": 1 if det.get("has_pl_translation") else None, "prov": det.get("pl_providers") or None,
        "kw": (det.get("keywords") or [])[:14] or None, "oc": det.get("origin_country") or None,
        "pc": det.get("production_countries") or None, "ad": 1 if det.get("adult") else None,
        "cf": det.get("certifications") or None, "cc": det.get("certs_by_country") or None,
        "dig": 1 if det.get("has_digital_release") else None, "rt": det.get("runtime"),
        "st": det.get("status") or None, "stp": det.get("series_type") or None,
        "ns": det.get("number_of_seasons"), "ne": det.get("number_of_episodes"),
        "lea": det.get("last_episode_air_date") or None, "lsn": det.get("last_season_number"),
        "cid": det.get("collection_id"), "si": (det.get("studio_ids") or [])[:6] or None,
        "cr": (det.get("creator_ids") or [])[:4] or None, "ca_i": (det.get("cast_ids") or [])[:5] or None,
    }
    for k, v in optional_map.items():
        if v is not None:
            rec[k] = v
    return rec


class TmdbClient:
    def __init__(
        self,
        api_key: str,
        language: str = "pl-PL",
        cert_countries: set[str] | None = None,
        disk_cache: dict[str, Any] | None = None,
        company_cache: dict[str, int] | None = None,
        keyword_cache: dict[str, int] | None = None,
        collection_cache: dict[str, list[dict[str, Any]]] | None = None,
        find_cache: dict[str, int | None] | None = None,
        cache_ttl_days: int = 21,
        prune_unused_days: int = 14,
        max_workers: int = 12,
    ):
        self.api_key = api_key
        self.language = language
        self.cert_countries = cert_countries or {"US", "DE", "GB", "PL", "CA", "AU", "FR", "ES", "NL", "BR", "IT"}
        self.use_query_key = len(api_key) <= 60
        self.cache_ttl_days = cache_ttl_days
        self.prune_unused_days = prune_unused_days
        self.max_workers = max(1, min(max_workers, 15))
        self._local = threading.local()
        self._lock = threading.Lock()
        # Sanitize legacy cache schemas from older versions of state/memory.json
        self.disk_cache: dict[str, Any] = {
            k: v for k, v in (disk_cache or {}).items() if isinstance(v, dict)
        }
        self.company_cache: dict[str, int] = {
            k: int(v) for k, v in (company_cache or {}).items() if isinstance(v, int)
        }
        self.keyword_cache: dict[str, int] = {
            k: int(v) for k, v in (keyword_cache or {}).items() if isinstance(v, int)
        }
        self.collection_cache: dict[str, list[dict[str, Any]]] = {
            k: v for k, v in (collection_cache or {}).items()
            if isinstance(v, list) and all(isinstance(p, dict) and "id" in p for p in v)
        }
        self.find_cache: dict[str, int | None] = {
            k: (int(v) if isinstance(v, int) else None)
            for k, v in (find_cache or {}).items()
            if v is None or isinstance(v, int)
        }
        self._imdb_to_tmdb: dict[str, int] = {}
        for rec in self.disk_cache.values():
            if rec.get("tp") and rec.get("im") and rec.get("id"):
                self._imdb_to_tmdb[f"{rec['tp']}:{rec['im']}"] = int(rec["id"])
        self._cache_hits = 0
        self._cache_misses = 0

    def _session(self) -> requests.Session:
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update({"User-Agent": USER_AGENT})
            if not self.use_query_key:
                sess.headers["Authorization"] = f"Bearer {self.api_key}"
            self._local.session = sess
        return sess

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        q = dict(params or {})
        if self.use_query_key:
            q["api_key"] = self.api_key
        sess = self._session()
        for attempt in range(4):
            try:
                resp = sess.get(f"{TMDB_API}{path}", params=q, timeout=20)
                if resp.status_code == 429:
                    time.sleep(min(float(resp.headers.get("Retry-After") or (1.0 + attempt)), 4.0))
                    continue
                if resp.status_code == 404:
                    return {}
                resp.raise_for_status()
                return resp.json()
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(0.6 * (attempt + 1))
        return {}

    @staticmethod
    def _ep(media_type: Literal["movie", "series"]) -> str:
        return "movie" if media_type == "movie" else "tv"

    def find_tmdb_id(self, ext_id: str, external_source: str, media_type: Literal["movie", "series"]) -> int | None:
        if external_source == "imdb_id":
            cached_tid = self._imdb_to_tmdb.get(f"{media_type}:{ext_id}")
            if cached_tid:
                return cached_tid
        fkey = f"{media_type}:{external_source}:{ext_id}"
        with self._lock:
            if fkey in self.find_cache:
                return self.find_cache[fkey]
        data = self._get(f"/find/{ext_id}", {"external_source": external_source})
        results = data.get("movie_results" if media_type == "movie" else "tv_results") or []
        tid = safe_int(results[0].get("id")) if results else None
        with self._lock:
            self.find_cache[fkey] = tid
        return tid

    def parallel_resolve_exclusions(self, unresolved: list[dict[str, Any]], exclusion_imdb: set[str], exclusion_tmdb: dict[str, set[int]]) -> None:
        tasks = [u for u in unresolved if (u.get("imdb_id") or u.get("tvdb_id"))][:120]
        if not tasks:
            return

        def _resolve(u: dict[str, Any]) -> tuple[str, int | None, str | None]:
            mtype = u["type"]
            tid = u.get("tmdb_id")
            iid = u.get("imdb_id")
            if not tid and iid:
                tid = self.find_tmdb_id(iid, "imdb_id", mtype)
            if not tid and u.get("tvdb_id"):
                tid = self.find_tmdb_id(str(u["tvdb_id"]), "tvdb_id", mtype)
            if tid and not iid:
                det = self.get_details(mtype, tid)
                if det:
                    iid = det.get("imdb_id")
            return mtype, tid, iid

        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            for fut in as_completed([ex.submit(_resolve, u) for u in tasks]):
                try:
                    mtype, tid, iid = fut.result()
                    if tid:
                        exclusion_tmdb[mtype].add(tid)
                    if iid:
                        exclusion_imdb.add(iid)
                except Exception:
                    continue

    def parallel_resolve_cooldowns(self, cooldown_imdb: set[str]) -> dict[str, set[int]]:
        out: dict[str, set[int]] = {"movie": set(), "series": set()}
        ids = list(cooldown_imdb)[:80]
        if not ids:
            return out

        def _res(iid: str) -> tuple[int | None, int | None]:
            return self.find_tmdb_id(iid, "imdb_id", "movie"), self.find_tmdb_id(iid, "imdb_id", "series")

        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            for fut in as_completed([ex.submit(_res, iid) for iid in ids]):
                try:
                    mt, st = fut.result()
                    if mt:
                        out["movie"].add(mt)
                    if st:
                        out["series"].add(st)
                except Exception:
                    continue
        return out

    def resolve_company_ids(self, names: list[str]) -> list[int]:
        ids: list[int] = []
        for name in names:
            key = name.strip().lower()
            if not key:
                continue
            if key in self.company_cache:
                ids.append(self.company_cache[key])
                continue
            results = (self._get("/search/company", {"query": name, "page": 1}).get("results")) or []
            chosen = next((safe_int(r.get("id")) for r in results if (r.get("name") or "").strip().lower() == key), None)
            chosen = chosen or (safe_int(results[0].get("id")) if results else None)
            if chosen:
                self.company_cache[key] = chosen
                ids.append(chosen)
        return sorted(set(ids))

    def resolve_keyword_ids(self, names: list[str]) -> list[int]:
        ids: list[int] = []
        for name in names:
            key = name.strip().lower()
            if not key:
                continue
            if key in self.keyword_cache:
                ids.append(self.keyword_cache[key])
                continue
            results = (self._get("/search/keyword", {"query": name, "page": 1}).get("results")) or []
            chosen = next((safe_int(r.get("id")) for r in results if (r.get("name") or "").strip().lower() == key), None)
            chosen = chosen or (safe_int(results[0].get("id")) if results else None)
            if chosen:
                self.keyword_cache[key] = chosen
                ids.append(chosen)
        return sorted(set(ids))

    def parallel_search_queries(self, media_type: Literal["movie", "series"], queries: list[str], boost: int = 11) -> list[tuple[dict[str, Any], int]]:
        ep = self._ep(media_type)

        def _search(q_text: str) -> list[tuple[dict[str, Any], int]]:
            try:
                data = self._get(f"/search/{ep}", {"query": q_text, "include_adult": "false", "language": self.language, "page": 1})
                return [(item, boost) for item in (data.get("results") or [])[:6]]
            except Exception:
                return []

        out: list[tuple[dict[str, Any], int]] = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            for fut in as_completed([ex.submit(_search, q) for q in queries if q.strip()]):
                out.extend(fut.result())
        return out

    def get_collection_parts(self, collection_id: int) -> list[dict[str, Any]]:
        key = str(collection_id)
        with self._lock:
            cached = self.collection_cache.get(key)
            if isinstance(cached, list) and all(isinstance(p, dict) and "id" in p for p in cached):
                return cached
        data = self._get(f"/collection/{collection_id}", {"language": "en-US"})
        parts = [
            {"id": int(p["id"]), "release_date": p.get("release_date") or "9999-12-31"}
            for p in (data.get("parts") or [])
            if safe_int(p.get("id"))
        ]
        parts.sort(key=lambda x: x["release_date"])
        with self._lock:
            self.collection_cache[key] = parts
        return parts

    def prefetch_collections(self, collection_ids: set[int]) -> None:
        missing = [cid for cid in collection_ids if str(cid) not in self.collection_cache]
        if not missing:
            return

        def _safe_fetch(cid: int) -> None:
            try:
                self.get_collection_parts(cid)
            except Exception:
                pass

        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            list(ex.map(_safe_fetch, missing))

    def _extract_certs_and_digital(self, media_type: Literal["movie", "series"], data: dict[str, Any]) -> tuple[dict[str, list[str]], list[str], bool]:
        today_str = utc_now().strftime("%Y-%m-%d")
        certs_by_country: dict[str, list[str]] = {}
        flat_certs: set[str] = set()
        has_digital = media_type == "series"

        if media_type == "movie":
            for blk in (data.get("release_dates") or {}).get("results") or []:
                iso = (blk.get("iso_3166_1") or "").upper()
                for rd in blk.get("release_dates") or []:
                    if safe_int(rd.get("type")) in {4, 5, 6} and (rd.get("release_date") or "")[:10] <= today_str:
                        has_digital = True
                    if iso in self.cert_countries:
                        c = (rd.get("certification") or "").strip().upper()
                        if c:
                            certs_by_country.setdefault(iso, []).append(c)
                            flat_certs.add(c)
        else:
            for cr in (data.get("content_ratings") or {}).get("results") or []:
                iso = (cr.get("iso_3166_1") or "").upper()
                if iso in self.cert_countries:
                    r = (cr.get("rating") or "").strip().upper()
                    if r:
                        certs_by_country.setdefault(iso, []).append(r)
                        flat_certs.add(r)

        for iso in certs_by_country:
            certs_by_country[iso] = sorted(set(certs_by_country[iso]))
        return certs_by_country, sorted(flat_certs), has_digital

    @staticmethod
    def _extract_pl_providers(data: dict[str, Any]) -> list[str]:
        pl_block = ((data.get("watch/providers") or {}).get("results") or {}).get("PL") or {}
        names, seen = [], set()
        for bucket in ("flatrate", "free", "ads", "rent", "buy"):
            for prov in pl_block.get(bucket) or []:
                pname = (prov.get("provider_name") or "").strip()
                if pname and pname.lower() not in seen:
                    seen.add(pname.lower())
                    names.append(pname)
        return names[:5]

    @staticmethod
    def _parse_translations(data: dict[str, Any]) -> tuple[bool, str]:
        """Extract Polish translation presence AND English fallback overview without a 2nd HTTP request."""
        has_pl, en_ov = False, ""
        for tr in ((data.get("translations") or {}).get("translations") or []):
            iso = (tr.get("iso_639_1") or "").lower()
            tdata = tr.get("data") or {}
            if iso == "pl" and (tdata.get("title") or tdata.get("name") or tdata.get("overview") or "").strip():
                has_pl = True
            if iso == "en" and not en_ov:
                ov = (tdata.get("overview") or "").strip()
                if ov:
                    en_ov = ov
        return has_pl, en_ov

    def _is_cache_fresh(self, entry: dict[str, Any]) -> bool:
        if entry.get("v") != CACHE_SCHEMA_VERSION or not entry.get("ca"):
            return False
        try:
            return (utc_now() - dt.datetime.fromisoformat(entry["ca"].replace("Z", "+00:00"))).days < self.cache_ttl_days
        except ValueError:
            return False

    def get_details(self, media_type: Literal["movie", "series"], tmdb_id: int) -> dict[str, Any] | None:
        ckey = f"{media_type}:{tmdb_id}"
        with self._lock:
            cached = self.disk_cache.get(ckey)
            if cached and self._is_cache_fresh(cached):
                self._cache_hits += 1
                cached["lu"] = iso_now()
                return _expand_cached_details(cached)

        ep = self._ep(media_type)
        append = (
            "external_ids,release_dates,keywords,watch/providers,translations,credits"
            if media_type == "movie"
            else "external_ids,content_ratings,keywords,watch/providers,translations,aggregate_credits"
        )
        data = self._get(f"/{ep}/{tmdb_id}", {"language": self.language, "append_to_response": append})
        if not data or not data.get("id"):
            return None

        pl_ov = (data.get("overview") or "").strip()
        has_pl_translation, en_ov = self._parse_translations(data)
        overview = pl_ov or en_ov

        imdb_id = normalize_imdb(data.get("imdb_id") or (data.get("external_ids") or {}).get("imdb_id"))
        title = (data.get("title") if media_type == "movie" else data.get("name")) or "Unknown"
        orig_title = (data.get("original_title") if media_type == "movie" else data.get("original_name")) or ""
        release_date = (data.get("release_date") if media_type == "movie" else data.get("first_air_date")) or ""
        year = release_date[:4] if len(release_date) >= 4 else ""

        genre_objs = data.get("genres") or []
        genres = [g["name"] for g in genre_objs if g.get("name")]
        genre_ids = [int(g["id"]) for g in genre_objs if g.get("id")]
        origin_country = [str(c).upper() for c in (data.get("origin_country") or []) if c]
        prod_countries = [str(c.get("iso_3166_1")).upper() for c in (data.get("production_countries") or []) if c.get("iso_3166_1")]
        studio_ids = [int(c["id"]) for c in (data.get("production_companies") or []) if safe_int(c.get("id"))]

        kw_block = data.get("keywords") or {}
        kw_list = kw_block.get("keywords") if media_type == "movie" else kw_block.get("results")
        keywords = [str(k["name"]).lower() for k in (kw_list or []) if k.get("name")][:16]

        creator_ids: list[int] = []
        cast_ids: list[int] = []
        if media_type == "movie":
            cred = data.get("credits") or {}
            creator_ids = [int(c["id"]) for c in (cred.get("crew") or []) if c.get("job") == "Director" and safe_int(c.get("id"))][:4]
            cast_ids = [int(c["id"]) for c in (cred.get("cast") or [])[:5] if safe_int(c.get("id"))]
        else:
            creator_ids = [int(c["id"]) for c in (data.get("created_by") or []) if safe_int(c.get("id"))][:4]
            cast_ids = [int(c["id"]) for c in ((data.get("aggregate_credits") or {}).get("cast") or [])[:5] if safe_int(c.get("id"))]

        certs_by_country, flat_certs, has_digital = self._extract_certs_and_digital(media_type, data)
        pl_providers = self._extract_pl_providers(data)
        ep_rts = [safe_int(x) for x in (data.get("episode_run_time") or []) if safe_int(x)]
        runtime = safe_int(data.get("runtime")) if media_type == "movie" else (ep_rts[0] if ep_rts else None)
        last_ep = (data.get("last_episode_to_air") or {}) if media_type == "series" else {}

        pp, bp, now_str = data.get("poster_path"), data.get("backdrop_path"), iso_now()
        full = {
            "v": CACHE_SCHEMA_VERSION, "tmdb_id": int(data["id"]), "imdb_id": imdb_id, "type": media_type,
            "title": title, "original_title": orig_title, "year": year, "release_date": release_date,
            "overview": overview[:240], "has_pl_localization": bool(pl_ov), "has_pl_translation": has_pl_translation,
            "pl_providers": pl_providers, "in_pl_vod": bool(pl_providers), "genres": genres, "genre_ids": genre_ids,
            "keywords": keywords, "origin_country": origin_country, "production_countries": prod_countries,
            "adult": bool(data.get("adult", False)), "certifications": flat_certs, "certs_by_country": certs_by_country,
            "has_digital_release": has_digital, "runtime": runtime, "status": (data.get("status") or "").strip(),
            "series_type": (data.get("type") or "").strip() if media_type == "series" else "",
            "number_of_seasons": safe_int(data.get("number_of_seasons")) if media_type == "series" else None,
            "number_of_episodes": safe_int(data.get("number_of_episodes")) if media_type == "series" else None,
            "last_episode_air_date": (last_ep.get("air_date") or "") if media_type == "series" else "",
            "last_season_number": safe_int(last_ep.get("season_number")) if media_type == "series" else None,
            "collection_id": safe_int((data.get("belongs_to_collection") or {}).get("id")) if media_type == "movie" else None,
            "studio_ids": studio_ids, "creator_ids": creator_ids, "cast_ids": cast_ids,
            "vote_average": round(float(data.get("vote_average") or 0.0), 1),
            "vote_count": int(data.get("vote_count") or 0),
            "popularity": round(float(data.get("popularity") or 0.0), 1),
            "original_language": (data.get("original_language") or "").lower(),
            "poster": f"{TMDB_IMG_POSTER}{pp}" if pp else None,
            "background": f"{TMDB_IMG_BACKDROP}{bp}" if bp else None,
            "cached_at": now_str, "last_used": now_str,
        }
        with self._lock:
            self._cache_misses += 1
            self.disk_cache[ckey] = _compact_for_disk(full, pp, bp)
            if imdb_id:
                self._imdb_to_tmdb[f"{media_type}:{imdb_id}"] = full["tmdb_id"]
        return full

    def batch_get_details(self, media_type: Literal["movie", "series"], tmdb_ids: list[int]) -> dict[int, dict[str, Any]]:
        unique_ids = list(dict.fromkeys(int(x) for x in tmdb_ids if x))
        results: dict[int, dict[str, Any]] = {}
        if not unique_ids:
            return results

        def _fetch(tid: int) -> tuple[int, dict[str, Any] | None]:
            try:
                return tid, self.get_details(media_type, tid)
            except Exception:
                return tid, None

        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            for fut in as_completed([ex.submit(_fetch, tid) for tid in unique_ids]):
                tid, det = fut.result()
                if det:
                    results[tid] = det
        return results

    def parallel_endpoints(self, endpoint_specs: list[tuple[str, dict[str, Any], int, int]]) -> list[tuple[dict[str, Any], int]]:
        tasks = [
            (path, {**base_params, "page": p, "language": base_params.get("language", self.language)}, boost)
            for path, base_params, pages, boost in endpoint_specs
            for p in range(1, pages + 1)
        ]
        out: list[tuple[dict[str, Any], int]] = []

        def _run(path: str, q: dict[str, Any], boost: int) -> list[tuple[dict[str, Any], int]]:
            try:
                return [(item, boost) for item in (self._get(path, q).get("results") or [])]
            except Exception:
                return []

        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            for fut in as_completed([ex.submit(_run, p, q, b) for p, q, b in tasks]):
                out.extend(fut.result())
        return out

    def parallel_discover(self, media_type: Literal["movie", "series"], query_specs: list[tuple[dict[str, Any], int, int]], block_anime: bool = True) -> list[tuple[dict[str, Any], int]]:
        ep = self._ep(media_type)
        specs = []
        for base_params, pages, boost in query_specs:
            q = dict(base_params)
            q.setdefault("include_adult", "false")
            if block_anime:
                q["without_keywords"] = f"{q.get('without_keywords', '')},{TMDB_ANIME_KEYWORD_ID}".strip(",")
            specs.append((f"/discover/{ep}", q, pages, boost))
        return self.parallel_endpoints(specs)

    def parallel_seed_recs(self, media_type: Literal["movie", "series"], seed_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        ep = self._ep(media_type)

        def _run(seed: dict[str, Any]) -> list[dict[str, Any]]:
            tid = seed.get("tmdb_id") or (self.find_tmdb_id(seed["imdb_id"], "imdb_id", media_type) if seed.get("imdb_id") else None)
            if not tid:
                return []
            try:
                return list(self._get(f"/{ep}/{tid}/recommendations", {"page": 1, "language": self.language}).get("results") or [])
            except Exception:
                return []

        out: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            for fut in as_completed([ex.submit(_run, s) for s in seed_items]):
                out.extend(fut.result())
        return out

    def pruned_cache(self, max_entries: int = 4500) -> dict[str, Any]:
        now = utc_now()
        fresh = []
        for k, entry in self.disk_cache.items():
            if entry.get("v") != CACHE_SCHEMA_VERSION:
                continue
            lu = entry.get("lu") or entry.get("ca")
            if not lu:
                continue
            try:
                if (now - dt.datetime.fromisoformat(lu.replace("Z", "+00:00"))).days <= self.prune_unused_days:
                    fresh.append((k, entry))
            except ValueError:
                continue
        fresh.sort(key=lambda kv: kv[1].get("lu") or kv[1].get("ca") or "", reverse=True)
        return dict(fresh[:max_entries])

    @staticmethod
    def compact_raw(media_type: Literal["movie", "series"], item: dict[str, Any], boost: int = 0) -> dict[str, Any]:
        rdate = (item.get("release_date") if media_type == "movie" else item.get("first_air_date")) or ""
        title = (item.get("title") if media_type == "movie" else item.get("name")) or "Unknown"
        gids = [int(g) for g in (item.get("genre_ids") or [])]
        return {
            "tmdb_id": int(item["id"]), "title": title, "year": rdate[:4], "release_date": rdate,
            "genres": [TMDB_GENRE_MAP[g] for g in gids if g in TMDB_GENRE_MAP], "genre_ids": gids,
            "origin_country": [str(c).upper() for c in (item.get("origin_country") or []) if c],
            "vote_average": round(float(item.get("vote_average") or 0.0), 1),
            "vote_count": int(item.get("vote_count") or 0),
            "popularity": round(float(item.get("popularity") or 0.0), 1),
            "original_language": (item.get("original_language") or "").lower(),
            "overview": (item.get("overview") or "")[:190], "boost": boost,
        }


# ---------------------------------------------------------------------------
# Hybrid Local Scorers: Rocchio TF-IDF, Franchise Fatigue, Runtime Match, RRF, Calibrated MMR
# ---------------------------------------------------------------------------

def _doc_tokens(det: dict[str, Any]) -> list[str]:
    toks = [f"g:{g}" for g in (det.get("genre_ids") or [])]
    toks.extend(f"k:{k}" for k in (det.get("keywords") or [])[:12])
    toks.extend(f"c:{c}" for c in (det.get("creator_ids") or [])[:4])
    toks.extend(f"a:{a}" for a in (det.get("cast_ids") or [])[:4])
    toks.extend(f"s:{s}" for s in (det.get("studio_ids") or [])[:3])
    if det.get("original_language"):
        toks.append(f"l:{det['original_language']}")
    return toks


def _recency_weight(ts_str: str, half_life_days: float = 365.0) -> float:
    if not ts_str:
        return 0.65
    try:
        age = max(0.0, (utc_now() - dt.datetime.fromisoformat(ts_str.replace("Z", "+00:00"))).days)
        return math.exp(-math.log(2) * (age / max(30.0, half_life_days)))
    except ValueError:
        return 0.65


class RocchioProfile:
    def __init__(self, idf: dict[str, float], centroid: dict[str, float], genre_dist: dict[int, float]):
        self.idf = idf
        self.centroid = centroid
        self.centroid_norm = math.sqrt(sum(v * v for v in centroid.values())) or 1.0
        self.genre_dist = genre_dist

    @classmethod
    def build(
        cls,
        pos_items: list[tuple[dict[str, Any], float]],
        neg_items: list[tuple[dict[str, Any], float]],
        corpus_docs: list[dict[str, Any]],
        alpha: float = 1.0,
        beta: float = 0.55,
    ) -> "RocchioProfile":
        df: Counter[str] = Counter()
        all_docs = [d for d, _ in pos_items] + [d for d, _ in neg_items] + corpus_docs
        n_docs = max(1, len(all_docs))
        for d in all_docs:
            for tok in set(_doc_tokens(d)):
                df[tok] += 1
        idf = {tok: math.log((n_docs + 1) / (cnt + 1)) + 1.0 for tok, cnt in df.items()}

        def _vec(d: dict[str, Any]) -> dict[str, float]:
            tf = Counter(_doc_tokens(d))
            raw = {tok: (1.0 + math.log(cnt)) * idf.get(tok, 1.0) for tok, cnt in tf.items()}
            norm = math.sqrt(sum(v * v for v in raw.values())) or 1.0
            return {k: v / norm for k, v in raw.items()}

        pos_sum: defaultdict[str, float] = defaultdict(float)
        pos_w = sum(w for _, w in pos_items) or 1.0
        genre_w: defaultdict[int, float] = defaultdict(float)
        for d, w in pos_items:
            for k, v in _vec(d).items():
                pos_sum[k] += (v * w) / pos_w
            for g in (d.get("genre_ids") or []):
                genre_w[int(g)] += w

        neg_sum: defaultdict[str, float] = defaultdict(float)
        neg_w = sum(w for _, w in neg_items) or 1.0
        for d, w in neg_items:
            for k, v in _vec(d).items():
                neg_sum[k] += (v * w) / neg_w

        centroid: dict[str, float] = {}
        for k in set(pos_sum.keys()) | set(neg_sum.keys()):
            val = alpha * pos_sum.get(k, 0.0) - beta * neg_sum.get(k, 0.0)
            if abs(val) > 1e-6:
                centroid[k] = val

        total_g = sum(genre_w.values()) or 1.0
        genre_dist = {g: w / total_g for g, w in genre_w.items()}
        return cls(idf=idf, centroid=centroid, genre_dist=genre_dist)

    def similarity(self, det: dict[str, Any]) -> float:
        if not self.centroid:
            return 0.0
        tf = Counter(_doc_tokens(det))
        raw = {tok: (1.0 + math.log(cnt)) * self.idf.get(tok, 1.0) for tok, cnt in tf.items()}
        norm = math.sqrt(sum(v * v for v in raw.values())) or 1.0
        dot = sum((v / norm) * self.centroid.get(k, 0.0) for k, v in raw.items())
        return dot / self.centroid_norm


def compute_franchise_fatigue(neg_details: list[dict[str, Any]], threshold: int = 2) -> tuple[set[int], set[int]]:
    col_c: Counter[int] = Counter()
    cr_c: Counter[int] = Counter()
    for d in neg_details:
        if d.get("collection_id"):
            col_c[int(d["collection_id"])] += 1
        for cid in (d.get("creator_ids") or []):
            cr_c[int(cid)] += 1
    return ({k for k, v in col_c.items() if v >= threshold}, {k for k, v in cr_c.items() if v >= threshold})


def compute_preferred_movie_runtime(pos_movie_details: list[dict[str, Any]]) -> tuple[float, float] | None:
    rts = [int(d["runtime"]) for d in pos_movie_details if safe_int(d.get("runtime")) and 60 <= int(d["runtime"]) <= 240]
    if len(rts) < 5:
        return None
    med = float(statistics.median(rts))
    spread = max(20.0, float(statistics.pstdev(rts)))
    return med, spread


def apply_rrf_ranking(candidates: list[dict[str, Any]], mode: str, is_kids: bool, rrf_k: int = 60) -> list[dict[str, Any]]:
    """Fuse multiple independent rank signals via Reciprocal Rank Fusion (RRF)."""
    if not candidates:
        return candidates

    def _ranks(key_fn) -> dict[int, int]:
        ordered = sorted(candidates, key=key_fn, reverse=True)
        return {c["tmdb_id"]: idx + 1 for idx, c in enumerate(ordered)}

    r_rocchio = _ranks(lambda c: c.get("rocchio_sim", 0.0))
    r_imdb = _ranks(lambda c: c.get("bayesian_imdb", 6.5))
    r_boost = _ranks(lambda c: (c.get("pool_boost", 0), c.get("popularity", 0.0)))
    r_pop = _ranks(lambda c: c.get("popularity", 0.0))
    r_aux = _ranks(lambda c: c.get("aux_signal", 0.0))

    if mode == "pop_pl":
        weights = {"pop": 1.35, "imdb": 0.9, "rocchio": 0.75, "boost": 0.6, "aux": 0.55 if is_kids else 0.3}
    elif mode == "new":
        weights = {"pop": 0.7, "imdb": 1.0, "rocchio": 1.15, "boost": 0.85, "aux": 0.65 if is_kids else 0.4}
    else:
        weights = {"pop": 0.35, "imdb": 1.25, "rocchio": 1.25, "boost": 0.65, "aux": 0.65 if is_kids else 0.4}

    for c in candidates:
        tid = c["tmdb_id"]
        score = (
            weights["rocchio"] / (rrf_k + r_rocchio[tid])
            + weights["imdb"] / (rrf_k + r_imdb[tid])
            + weights["boost"] / (rrf_k + r_boost[tid])
            + weights["pop"] / (rrf_k + r_pop[tid])
            + weights["aux"] / (rrf_k + r_aux[tid])
        )
        score -= c.get("fatigue_penalty", 0.0) * (1.0 / (rrf_k + 10))
        c["rrf_score"] = score

    return sorted(candidates, key=lambda c: c["rrf_score"], reverse=True)


def _jaccard_item_sim(a: dict[str, Any], b: dict[str, Any]) -> float:
    if a.get("collection_id") and a.get("collection_id") == b.get("collection_id"):
        return 0.92
    sa = {f"g:{g}" for g in (a.get("genre_ids") or [])} | {f"k:{k}" for k in (a.get("keywords") or [])[:8]} | {f"s:{s}" for s in (a.get("studio_ids") or [])[:2]}
    sb = {f"g:{g}" for g in (b.get("genre_ids") or [])} | {f"k:{k}" for k in (b.get("keywords") or [])[:8]} | {f"s:{s}" for s in (b.get("studio_ids") or [])[:2]}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def calibrated_mmr_rerank(
    items: list[dict[str, Any]],
    target_genre_dist: dict[int, float] | None,
    mmr_lambda: float = 0.78,
    window: int = 40,
    cal_weight: float = 0.22,
    cal_window: int = 30,
) -> list[dict[str, Any]]:
    """Greedy MMR diversity reranking with optional Genre Calibration for Adult lists."""
    if len(items) <= 4:
        return items
    head = list(items[:window])
    tail = items[window:]
    selected: list[dict[str, Any]] = []
    remaining = list(head)
    n = len(head)
    rel_map = {c["tmdb_id"]: 1.0 - (idx / max(1, n)) for idx, c in enumerate(head)}
    sel_genre_counts: Counter[int] = Counter()

    while remaining:
        best_idx, best_val = 0, -1e9
        sel_total_g = sum(sel_genre_counts.values()) or 1
        for i, cand in enumerate(remaining):
            rel = rel_map[cand["tmdb_id"]]
            max_sim = max((_jaccard_item_sim(cand, s) for s in selected[-12:]), default=0.0)
            mmr_val = mmr_lambda * rel - (1.0 - mmr_lambda) * max_sim

            cal_bonus = 0.0
            if target_genre_dist and len(selected) < cal_window and cand.get("genre_ids"):
                diffs = []
                for g in cand["genre_ids"]:
                    tgt = target_genre_dist.get(int(g), 0.04)
                    cur = sel_genre_counts.get(int(g), 0) / sel_total_g
                    diffs.append(tgt - cur)
                cal_bonus = cal_weight * (sum(diffs) / len(diffs))

            val = mmr_val + cal_bonus
            if val > best_val:
                best_val, best_idx = val, i

        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        for g in (chosen.get("genre_ids") or []):
            sel_genre_counts[int(g)] += 1

    return selected + tail


# ---------------------------------------------------------------------------
# Candidate Pool Builders + New Seasons Radar
# ---------------------------------------------------------------------------

def detect_new_seasons(
    completed_fav_series: list[dict[str, Any]],
    tmdb: TmdbClient,
    radar_cfg: dict[str, Any],
    blocked_countries_hard: set[str],
    blocked_languages_hard: set[str],
    block_anime: bool,
) -> list[dict[str, Any]]:
    if not radar_cfg.get("enabled", True) or not completed_fav_series:
        return []
    min_rating = int(radar_cfg.get("min_user_rating", 7))
    cutoff_date = days_ago_str(int(radar_cfg.get("lookback_days", 180)))
    eligible = [s for s in completed_fav_series if (s.get("rating") is None or s["rating"] >= min_rating)]

    tids: list[tuple[dict[str, Any], int]] = []
    for s in eligible[:80]:
        tid = s.get("tmdb_id") or (tmdb.find_tmdb_id(s["imdb_id"], "imdb_id", "series") if s.get("imdb_id") else None)
        if tid:
            tids.append((s, tid))

    details_map = tmdb.batch_get_details("series", [tid for _, tid in tids])
    hits: list[dict[str, Any]] = []
    seen: set[int] = set()
    for s, tid in tids:
        if tid in seen:
            continue
        det = details_map.get(tid)
        if not det or not det.get("imdb_id") or not det.get("poster"):
            continue
        if block_anime and is_anime(det):
            continue
        if is_blocked_region(det, blocked_countries_hard, blocked_languages_hard):
            continue
        lea = det.get("last_episode_air_date") or ""
        if not lea or lea < cutoff_date:
            continue
        lw = (s.get("last_watched_at") or "")[:10]
        tmdb_seasons = safe_int(det.get("number_of_seasons")) or 0
        simkl_seasons = safe_int(s.get("seasons_watched")) or 0
        tmdb_eps = safe_int(det.get("number_of_episodes")) or 0
        simkl_eps = safe_int(s.get("watched_eps")) or 0

        has_newer_air = bool(lw and lea > lw)
        has_more_seasons = bool(simkl_seasons > 0 and tmdb_seasons > simkl_seasons)
        has_more_eps = bool(simkl_eps > 0 and tmdb_eps > simkl_eps)
        if has_newer_air or has_more_seasons or has_more_eps:
            seen.add(tid)
            entry = dict(det)
            entry["new_season_badge"] = f"🆕 Nowy sezon · S{det.get('last_season_number') or tmdb_seasons} ({lea})"
            entry["user_prev_rating"] = s.get("rating")
            hits.append(entry)

    hits.sort(key=lambda x: (x.get("last_episode_air_date") or "", x.get("user_prev_rating") or 7), reverse=True)
    log.info("New Seasons Radar detected %d returning favorite series.", len(hits))
    return hits


def build_ptw_pool(tmdb: TmdbClient, media_type: Literal["movie", "series"], ptw_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unresolved = [r for r in ptw_records if not r.get("tmdb_id") and r.get("imdb_id")]
    resolved: dict[str, int] = {}
    if unresolved:
        with ThreadPoolExecutor(max_workers=tmdb.max_workers) as ex:
            for fut in as_completed([ex.submit(lambda r: (r["imdb_id"], tmdb.find_tmdb_id(r["imdb_id"], "imdb_id", media_type)), r) for r in unresolved[:80]]):
                iid, tid = fut.result()
                if tid:
                    resolved[iid] = tid
    pool, seen = [], set()
    for idx, r in enumerate(ptw_records):
        tid = safe_int(r.get("tmdb_id")) or (resolved.get(r["imdb_id"]) if r.get("imdb_id") else None)
        if not tid or tid in seen:
            continue
        seen.add(tid)
        pool.append({"tmdb_id": tid, "title": r.get("title") or "Unknown", "year": str(r.get("year") or ""), "boost": max(1, 10 - (idx // 10)), "in_ptw": True})
    return pool[:140]


def build_adult_pool(
    tmdb: TmdbClient, media_type: Literal["movie", "series"], mode: Literal["new", "top5", "pop_pl"], polish_only: bool,
    cfg: dict[str, Any], seed_recs: list[dict[str, Any]], creator_people: list[int], creator_keywords: list[int],
    plantowatch_tmdb: set[int], blocked_languages_soft: set[str], blocked_countries_hard: set[str],
    blocked_languages_hard: set[str], exclusion_tmdb: set[int], cooldown_tmdb: set[int], block_anime: bool = True,
) -> list[dict[str, Any]]:
    today_str = utc_now().strftime("%Y-%m-%d")
    min_date = months_ago_str(int(cfg.get("lookback_months", 6))) if mode == "new" else (years_ago_str(int(cfg.get("lookback_years", 5))) if mode == "top5" else "")
    max_pool = 320 if mode in {"top5", "pop_pl"} else 200
    min_rating = float(cfg.get("min_tmdb_rating", 6.0))
    min_votes = int(cfg.get("min_tmdb_votes_movies" if media_type == "movie" else "min_tmdb_votes_series", 20))
    excl_langs = {l.lower() for l in (cfg.get("exclude_original_languages") or [])} | blocked_languages_hard | (set() if polish_only else blocked_languages_soft)
    excl_tv_gids = {int(g) for g in (cfg.get("exclude_tv_genre_ids") or [10762, 10763, 10764, 10766, 10767])}

    date_gte = "primary_release_date.gte" if media_type == "movie" else "first_air_date.gte"
    date_lte = "primary_release_date.lte" if media_type == "movie" else "first_air_date.lte"
    base: dict[str, Any] = {date_lte: today_str, "vote_average.gte": min_rating, "vote_count.gte": min_votes}
    if min_date:
        base[date_gte] = min_date
    if polish_only:
        base["with_original_language"] = "pl"
    if media_type == "series":
        base["without_genres"] = ",".join(str(g) for g in excl_tv_gids)

    raw_rows: list[tuple[dict[str, Any], int]] = []
    if mode == "pop_pl":
        specs = [({**base, "watch_region": "PL", "with_watch_monetization_types": "flatrate|free|ads|rent|buy", "sort_by": "popularity.desc"}, 12, 6)]
        if polish_only:
            specs.extend([({**base, "sort_by": "popularity.desc"}, 10, 4), ({**base, "sort_by": "vote_count.desc"}, 6, 3)])
        raw_rows.extend(tmdb.parallel_discover(media_type, specs, block_anime=block_anime))
        if not polish_only:
            ep = tmdb._ep(media_type)
            extra = [(f"/trending/{ep}/week", {}, 5, 8)] + ([("/movie/popular", {"region": "PL"}, 6, 7)] if media_type == "movie" else [("/tv/popular", {}, 5, 5), ("/tv/on_the_air", {}, 3, 5)])
            raw_rows.extend(tmdb.parallel_endpoints(extra))
    elif mode == "new":
        specs = [({**base, "sort_by": "popularity.desc"}, 6, 3), ({**base, "sort_by": "vote_average.desc"}, 5, 3), ({**base, "sort_by": "primary_release_date.desc" if media_type == "movie" else "first_air_date.desc"}, 3, 2)]
        if media_type == "movie":
            specs.append(({**base, "with_release_type": "4|5|6", "release_date.gte": min_date, "release_date.lte": today_str, "sort_by": "popularity.desc"}, 5, 6))
        if creator_people and not polish_only:
            specs.append(({**base, "with_people": "|".join(str(p) for p in creator_people), "sort_by": "vote_average.desc"}, 2, 7))
        if creator_keywords and not polish_only:
            specs.append(({**base, "with_keywords": "|".join(str(k) for k in creator_keywords), "sort_by": "popularity.desc"}, 2, 5))
        raw_rows.extend(tmdb.parallel_discover(media_type, specs, block_anime=block_anime))
        raw_rows.extend((s, 6) for s in seed_recs)
    else:
        specs = [({**base, "sort_by": "vote_average.desc"}, 12, 4), ({**base, "sort_by": "popularity.desc"}, 8, 2), ({**base, "sort_by": "vote_count.desc"}, 6, 3)]
        if creator_people and not polish_only:
            specs.append(({**base, "with_people": "|".join(str(p) for p in creator_people), "sort_by": "vote_average.desc"}, 2, 8))
        if creator_keywords and not polish_only:
            specs.append(({**base, "with_keywords": "|".join(str(k) for k in creator_keywords), "sort_by": "vote_average.desc"}, 2, 6))
        raw_rows.extend(tmdb.parallel_discover(media_type, specs, block_anime=block_anime))
        raw_rows.extend((s, 6) for s in seed_recs)

    pool: dict[int, dict[str, Any]] = {}
    for item, boost in raw_rows:
        cid = safe_int(item.get("id"))
        if not cid or cid in exclusion_tmdb or cid in cooldown_tmdb or not item.get("poster_path") or item.get("adult"):
            continue
        if (block_anime and is_anime(item)) or is_blocked_region(item, blocked_countries_hard, blocked_languages_hard):
            continue
        lang = (item.get("original_language") or "").lower()
        if (polish_only and lang != "pl") or (not polish_only and lang in excl_langs):
            continue
        rdate = (item.get("release_date") if media_type == "movie" else item.get("first_air_date")) or ""
        if not rdate or rdate > today_str or (min_date and rdate < min_date):
            continue
        if float(item.get("vote_average") or 0.0) < min_rating or int(item.get("vote_count") or 0) < min_votes:
            continue
        gids = set(item.get("genre_ids") or [])
        if (media_type == "series" and gids.intersection(excl_tv_gids)) or (media_type == "movie" and 10751 in gids and 16 in gids and not polish_only):
            continue
        if cid in pool:
            pool[cid]["boost"] += boost
        else:
            entry = tmdb.compact_raw(media_type, item, boost + (6 if cid in plantowatch_tmdb else 0))
            entry["in_ptw"] = cid in plantowatch_tmdb
            pool[cid] = entry

    sort_key = (
        (lambda x: (x["popularity"] * (1.0 + min(x["boost"], 15) * 0.06), x["vote_average"])) if mode == "pop_pl"
        else ((lambda x: (x["boost"], x["release_date"][:7], x["vote_average"], x["popularity"])) if mode == "new"
              else (lambda x: (x["vote_average"] * 1.4 + min(x["boost"], 12) * 0.25, x["vote_count"])))
    )
    return sorted(pool.values(), key=sort_key, reverse=True)[:max_pool]


def build_adult_doc_pool(
    tmdb: TmdbClient, cfg: dict[str, Any], plantowatch_tmdb: set[int], blocked_languages_soft: set[str],
    blocked_countries_hard: set[str], blocked_languages_hard: set[str], exclusion_tmdb: set[int], cooldown_tmdb: set[int],
    block_anime: bool = True, max_pool: int = 230,
) -> list[dict[str, Any]]:
    today_str, min_date = utc_now().strftime("%Y-%m-%d"), years_ago_str(int(cfg.get("lookback_years", 2)))
    min_r, min_v = float(cfg.get("min_tmdb_rating", 7.0)), int(cfg.get("min_tmdb_votes", 20))
    pl_r, pl_v = float(cfg.get("polish_min_rating", 6.4)), int(cfg.get("polish_min_votes", 5))
    excl_langs = blocked_languages_soft | blocked_languages_hard

    base = {"with_genres": "99", "primary_release_date.gte": min_date, "primary_release_date.lte": today_str, "vote_average.gte": min_r, "vote_count.gte": min_v}
    specs = [
        ({**base, "sort_by": "vote_average.desc"}, 7, 5),
        ({**base, "sort_by": "popularity.desc"}, 6, 4),
        ({**base, "watch_region": "PL", "with_watch_monetization_types": "flatrate|free|ads|rent|buy", "sort_by": "popularity.desc"}, 5, 7),
        ({"with_genres": "99", "with_original_language": "pl", "primary_release_date.gte": min_date, "primary_release_date.lte": today_str, "vote_average.gte": pl_r, "vote_count.gte": pl_v, "sort_by": "vote_average.desc"}, 3, 6),
    ]
    pool: dict[int, dict[str, Any]] = {}
    for item, boost in tmdb.parallel_discover("movie", specs, block_anime=block_anime):
        cid = safe_int(item.get("id"))
        if not cid or cid in exclusion_tmdb or cid in cooldown_tmdb or not item.get("poster_path") or item.get("adult"):
            continue
        if (block_anime and is_anime(item)) or is_blocked_region(item, blocked_countries_hard, blocked_languages_hard):
            continue
        lang = (item.get("original_language") or "").lower()
        if lang != "pl" and lang in excl_langs:
            continue
        rdate = item.get("release_date") or ""
        if not rdate or rdate < min_date or rdate > today_str or 99 not in set(item.get("genre_ids") or []):
            continue
        va, vc = float(item.get("vote_average") or 0.0), int(item.get("vote_count") or 0)
        if (lang == "pl" and (va < pl_r or vc < pl_v)) or (lang != "pl" and (va < min_r or vc < min_v)):
            continue
        if cid in pool:
            pool[cid]["boost"] += boost
        else:
            entry = tmdb.compact_raw("movie", item, boost + (6 if cid in plantowatch_tmdb else 0))
            entry["in_ptw"] = cid in plantowatch_tmdb
            pool[cid] = entry
    return sorted(pool.values(), key=lambda x: (x["vote_average"] * 1.4 + min(x["boost"], 12) * 0.2, x["vote_count"]), reverse=True)[:max_pool]


def build_kids_pool(
    tmdb: TmdbClient, media_type: Literal["movie", "series"], mode: Literal["new", "top", "pop_pl"],
    kids_cfg: dict[str, Any], studio_ids: list[int], season_ctx: dict[str, Any],
    blocked_countries_hard: set[str], blocked_languages_hard: set[str], exclusion_tmdb: set[int],
    block_anime: bool = True,
) -> list[dict[str, Any]]:
    today_str = utc_now().strftime("%Y-%m-%d")
    min_date = months_ago_str(int(kids_cfg.get("new_lookback_months", 6))) if mode == "new" else (f"{int(kids_cfg.get('top_min_year', 1980))}-01-01" if mode == "top" else "")
    max_pool = 340 if mode in {"top", "pop_pl"} else 200
    min_rating = float(kids_cfg.get({"new": "min_tmdb_rating_new", "top": "min_tmdb_rating_top", "pop_pl": "min_tmdb_rating_pop"}[mode], 6.0))
    votes_suffix = {"new": "new", "top": "top", "pop_pl": "pop"}[mode]
    media_key = "movies" if media_type == "movie" else "series"
    min_votes = int(kids_cfg.get(f"min_tmdb_votes_{media_key}_{votes_suffix}", 20))
    pl_min_votes = int(kids_cfg.get("polish_min_votes", 2))
    blocked_gids = {int(g) for g in (kids_cfg.get("blocked_genre_ids") or [27, 53, 80, 10749, 10752, 10763, 10764, 10766, 10767, 10768])}
    without_g = ",".join(str(g) for g in sorted(blocked_gids))

    req_gids = {int(g) for g in (kids_cfg.get("required_any_genre_ids_movie" if media_type == "movie" else "required_any_genre_ids_series") or ([10751] if media_type == "movie" else [10762, 10751]))}
    gen_genres = ["10751", "10751,16"] if media_type == "movie" else ["10762", "10751", "10762,16", "10751,16"]

    date_gte = "primary_release_date.gte" if media_type == "movie" else "first_air_date.gte"
    date_lte = "primary_release_date.lte" if media_type == "movie" else "first_air_date.lte"
    base_common: dict[str, Any] = {date_lte: today_str, "without_genres": without_g, "vote_average.gte": min_rating}
    if min_date:
        base_common[date_gte] = min_date
    pl_watch = {"watch_region": "PL", "with_watch_monetization_types": "flatrate|free|ads|rent|buy"}

    specs: list[tuple[dict[str, Any], int, int]] = []
    raw_rows: list[tuple[dict[str, Any], int]] = []

    def _cert(q: dict[str, Any]) -> dict[str, Any]:
        if media_type == "movie":
            q["certification_country"] = "US"
            q["certification.lte"] = kids_cfg.get("max_us_movie_cert", "PG")
        return q

    if mode == "pop_pl":
        for gq in gen_genres:
            specs.append((_cert({**base_common, **pl_watch, "with_genres": gq, "vote_count.gte": min_votes, "sort_by": "popularity.desc"}), 6, 7))
            specs.append((_cert({**base_common, "with_genres": gq, "vote_count.gte": min_votes, "sort_by": "popularity.desc"}), 3, 4))
        if kids_cfg.get("enable_seasonality", True) and season_ctx.get("tmdb_keywords") and media_type == "movie":
            specs.append((_cert({**base_common, "with_genres": "10751", "with_keywords": "|".join(season_ctx["tmdb_keywords"]), "vote_count.gte": 100, "sort_by": "popularity.desc"}), 2, 10))
        pl_g = "10751" if media_type == "movie" else "10762|10751"
        specs.append(({**base_common, **pl_watch, "with_original_language": "pl", "with_genres": pl_g, "vote_average.gte": max(5.4, min_rating - 0.6), "vote_count.gte": pl_min_votes, "sort_by": "popularity.desc"}, 4, 8))
        raw_rows.extend(tmdb.parallel_discover(media_type, specs, block_anime=block_anime))
        ep = tmdb._ep(media_type)
        extra = [(f"/trending/{ep}/week", {}, 4, 8)] + ([("/movie/popular", {"region": "PL"}, 5, 7)] if media_type == "movie" else [])
        raw_rows.extend(tmdb.parallel_endpoints(extra))
    else:
        if studio_ids:
            st_base = _cert({**base_common, "with_companies": "|".join(str(s) for s in studio_ids), "with_genres": "10751" if media_type == "movie" else "10762|10751", "vote_count.gte": max(5, min_votes // 2)})
            specs.extend([({**st_base, **pl_watch, "sort_by": "vote_average.desc"}, 5, 10), ({**st_base, "sort_by": "vote_average.desc"}, 4, 7), ({**st_base, "sort_by": "popularity.desc"}, 3, 5)])
        pl_g = "10751" if media_type == "movie" else "10762|10751"
        pl_base = {**base_common, "with_original_language": "pl", "with_genres": pl_g, "vote_average.gte": max(5.2, min_rating - 0.8), "vote_count.gte": pl_min_votes}
        specs.extend([({**pl_base, "sort_by": "popularity.desc"}, 4, 8), ({**pl_base, "sort_by": "vote_average.desc"}, 4, 8)])
        pages_top = 6 if mode == "top" else 4
        for gq in gen_genres:
            g_base = _cert({**base_common, "with_genres": gq, "vote_count.gte": min_votes})
            specs.extend([({**g_base, **pl_watch, "sort_by": "vote_average.desc"}, pages_top, 6), ({**g_base, **pl_watch, "sort_by": "popularity.desc"}, 4, 5), ({**g_base, "sort_by": "vote_average.desc"}, 4, 2)])
        raw_rows.extend(tmdb.parallel_discover(media_type, specs, block_anime=block_anime))

    pool: dict[int, dict[str, Any]] = {}
    for item, boost in raw_rows:
        cid = safe_int(item.get("id"))
        if not cid or cid in exclusion_tmdb or not item.get("poster_path") or item.get("adult"):
            continue
        if (block_anime and is_anime(item)) or is_blocked_region(item, blocked_countries_hard, blocked_languages_hard):
            continue
        gids = set(item.get("genre_ids") or [])
        if gids.intersection(blocked_gids) or not gids.intersection(req_gids):
            continue
        rdate = (item.get("release_date") if media_type == "movie" else item.get("first_air_date")) or ""
        if not rdate or rdate > today_str or (min_date and rdate < min_date):
            continue
        lang = (item.get("original_language") or "").lower()
        va, vc = float(item.get("vote_average") or 0.0), int(item.get("vote_count") or 0)
        eff_min_votes = max(10, min_votes // 2) if boost >= 7 else min_votes
        if (lang == "pl" and (va < max(5.2, min_rating - 0.8) or vc < pl_min_votes)) or (lang != "pl" and (va < min_rating or vc < eff_min_votes)):
            continue
        if cid in pool:
            pool[cid]["boost"] += boost
        else:
            pool[cid] = tmdb.compact_raw(media_type, item, boost)

    sort_key = (
        (lambda x: (x["popularity"] * (1.0 + min(x["boost"], 18) * 0.05), x["vote_average"])) if mode == "pop_pl"
        else ((lambda x: (x["boost"] >= 6, x["vote_average"], x["popularity"])) if mode == "new"
              else (lambda x: (x["vote_average"] * 1.3 + min(x["boost"], 16) * 0.15, x["vote_count"])))
    )
    return sorted(pool.values(), key=sort_key, reverse=True)[:max_pool]


def build_kids_edu_sport_pool(
    tmdb: TmdbClient, media_type: Literal["movie", "series"], kids_cfg: dict[str, Any],
    edu_kw_ids: list[int], edu_studio_ids: list[int],
    blocked_countries_hard: set[str], blocked_languages_hard: set[str],
    exclusion_tmdb: set[int], block_anime: bool = True, max_pool: int = 300,
) -> list[dict[str, Any]]:
    """Nature, Science/Experiments & Football pool for 9yo boys — animations ALLOWED, adult docs blocked."""
    today_str = utc_now().strftime("%Y-%m-%d")
    min_date = f"{int(kids_cfg.get('edu_sport_min_year', 1995))}-01-01"
    min_rating = float(kids_cfg.get("min_tmdb_rating_edu_sport", 6.2))
    media_key = "movies" if media_type == "movie" else "series"
    min_votes = int(kids_cfg.get(f"min_tmdb_votes_{media_key}_edu_sport", 6))
    blocked_gids = {int(g) for g in (kids_cfg.get("blocked_genre_ids") or [27, 53, 80, 10749, 10752, 10763, 10764, 10766, 10767, 10768])}
    without_g = ",".join(str(g) for g in sorted(blocked_gids))

    date_gte = "primary_release_date.gte" if media_type == "movie" else "first_air_date.gte"
    date_lte = "primary_release_date.lte" if media_type == "movie" else "first_air_date.lte"
    pl_watch = {"watch_region": "PL", "with_watch_monetization_types": "flatrate|free|ads|rent|buy"}
    base: dict[str, Any] = {date_gte: min_date, date_lte: today_str, "without_genres": without_g, "vote_average.gte": min_rating}
    if media_type == "movie":
        base["certification_country"] = "US"
        base["certification.lte"] = kids_cfg.get("max_us_movie_cert", "PG")

    specs: list[tuple[dict[str, Any], int, int]] = []
    if edu_kw_ids:
        kw_param = "|".join(str(k) for k in edu_kw_ids)
        specs.append(({**base, **pl_watch, "with_genres": "99", "with_keywords": kw_param, "vote_count.gte": min_votes, "sort_by": "popularity.desc"}, 6, 9))
        specs.append(({**base, "with_genres": "99", "with_keywords": kw_param, "vote_count.gte": min_votes, "sort_by": "vote_average.desc"}, 6, 8))
        fam_g = "10751" if media_type == "movie" else "10762|10751"
        specs.append(({**base, "with_genres": fam_g, "with_keywords": kw_param, "vote_count.gte": min_votes, "sort_by": "vote_average.desc"}, 5, 7))
        pl_base = {k: v for k, v in base.items() if not k.startswith("certification")}
        specs.append(({**pl_base, "with_original_language": "pl", "with_genres": "99|10751", "with_keywords": kw_param, "vote_average.gte": 5.5, "vote_count.gte": 2, "sort_by": "popularity.desc"}, 3, 9))

    if edu_studio_ids:
        st_param = "|".join(str(s) for s in edu_studio_ids)
        specs.append(({**base, "with_genres": "99|10751" if media_type == "movie" else "99|10762|10751", "with_companies": st_param, "vote_count.gte": 5, "sort_by": "vote_average.desc"}, 5, 10))
        specs.append(({**base, "with_genres": "99|10751" if media_type == "movie" else "99|10762|10751", "with_companies": st_param, "vote_count.gte": 5, "sort_by": "popularity.desc"}, 4, 8))

    raw_rows = tmdb.parallel_discover(media_type, specs, block_anime=block_anime)
    if kids_cfg.get("kids_special_queries"):
        raw_rows.extend(tmdb.parallel_search_queries(media_type, list(kids_cfg["kids_special_queries"]), boost=11))

    allowed_key = "edu_sport_allowed_genre_ids_movie" if media_type == "movie" else "edu_sport_allowed_genre_ids_series"
    allowed_any = {int(g) for g in (kids_cfg.get(allowed_key) or ([99, 10751] if media_type == "movie" else [99, 10762, 10751]))}

    pool: dict[int, dict[str, Any]] = {}
    for item, boost in raw_rows:
        cid = safe_int(item.get("id"))
        if not cid or cid in exclusion_tmdb or not item.get("poster_path") or item.get("adult"):
            continue
        if (block_anime and is_anime(item)) or is_blocked_region(item, blocked_countries_hard, blocked_languages_hard):
            continue
        gids = set(item.get("genre_ids") or [])
        if gids.intersection(blocked_gids) or not gids.intersection(allowed_any):
            continue
        rdate = (item.get("release_date") if media_type == "movie" else item.get("first_air_date")) or ""
        if not rdate or rdate > today_str:
            continue
        va, vc = float(item.get("vote_average") or 0.0), int(item.get("vote_count") or 0)
        if boost >= 11:
            if vc >= 10 and va < 5.5:
                continue
        else:
            if rdate < min_date:
                continue
            if (item.get("original_language") or "").lower() == "pl":
                if va < 5.5 or vc < 2:
                    continue
            elif va < min_rating or vc < min_votes:
                continue
        if cid in pool:
            pool[cid]["boost"] += boost
        else:
            pool[cid] = tmdb.compact_raw(media_type, item, boost)

    return sorted(pool.values(), key=lambda x: (x["boost"] >= 10, x["vote_average"] + min(x["boost"], 18) * 0.12, x["popularity"]), reverse=True)[:max_pool]


# ---------------------------------------------------------------------------
# Feedback Loop Reconciliation (Kids Exempt + Legacy Cleanup)
# ---------------------------------------------------------------------------

def reconcile_feedback(memory: dict[str, Any], library: dict[str, Any], stale_after_days: int, cooldown_days: int) -> dict[str, Any]:
    now = utc_now()
    status_by_imdb = {item["imdb_id"]: item for mtype in ("movie", "series") for item in library["items"][mtype] if item.get("imdb_id")}

    cooldown: dict[str, str] = {}
    raw_cd = memory.get("cooldown") if isinstance(memory.get("cooldown"), dict) else {}
    for imdb_id, exp_str in raw_cd.items():
        try:
            if dt.datetime.fromisoformat(str(exp_str).replace("Z", "+00:00")) > now:
                cooldown[imdb_id] = str(exp_str)
        except ValueError:
            continue

    fb_log = memory.get("feedback_log") if isinstance(memory.get("feedback_log"), dict) else {}
    hits = list(fb_log.get("hits") or [])
    misses = list(fb_log.get("misses") or [])
    hit_ids, miss_ids = {h["imdb_id"] for h in hits if isinstance(h, dict) and "imdb_id" in h}, {m["imdb_id"] for m in misses if isinstance(m, dict) and "imdb_id" in m}
    raw_sh = memory.get("shown_history") if isinstance(memory.get("shown_history"), dict) else {}
    shown_history = dict(raw_sh)
    to_remove: list[str] = []

    for imdb_id, rec in shown_history.items():
        if not isinstance(rec, dict) or "kids" in (rec.get("catalog") or ""):
            to_remove.append(imdb_id)
            continue

        simkl_item = status_by_imdb.get(imdb_id)
        if simkl_item:
            st, rating = simkl_item["status"], simkl_item.get("rating")
            if st == "dropped" or (rating is not None and rating <= 5):
                if imdb_id not in miss_ids:
                    misses.append({"imdb_id": imdb_id, "title": simkl_item["title"], "type": simkl_item["type"], "rating": rating, "status": st, "recorded_at": iso_now()})
                    miss_ids.add(imdb_id)
                to_remove.append(imdb_id)
                continue
            if st in {"completed", "watching"} and (rating is None or rating >= 7):
                if imdb_id not in hit_ids:
                    hits.append({"imdb_id": imdb_id, "title": simkl_item["title"], "type": simkl_item["type"], "rating": rating, "status": st, "recorded_at": iso_now()})
                    hit_ids.add(imdb_id)
                to_remove.append(imdb_id)
                continue
            if st == "plantowatch":
                continue

        if rec.get("first_seen"):
            try:
                if (now - dt.datetime.fromisoformat(str(rec["first_seen"]).replace("Z", "+00:00"))).days >= stale_after_days:
                    cooldown[imdb_id] = (now + dt.timedelta(days=cooldown_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
                    to_remove.append(imdb_id)
            except ValueError:
                pass

    for imdb_id in to_remove:
        shown_history.pop(imdb_id, None)

    memory["shown_history"] = shown_history
    memory["cooldown"] = cooldown
    memory["feedback_log"] = {"hits": hits[-40:], "misses": misses[-40:]}
    log.info("Feedback reconciled: %d hits, %d misses, %d cooldown.", len(memory["feedback_log"]["hits"]), len(memory["feedback_log"]["misses"]), len(cooldown))
    return memory


# ---------------------------------------------------------------------------
# Narrow-Window Batched Gemini Curator (Crash-Proof)
# ---------------------------------------------------------------------------

class GeminiCurator:
    def __init__(self, api_key: str, models: list[str], reason_language: str = "Polish", hero_count: int = 15, rerank_window: int = 40, call_delay_sec: float = 1.2, max_rounds: int = 3, model_cooldown_sec: float = 45.0, default_timeout_sec: float = 180.0, model_timeouts_sec: dict[str, float] | None = None, timeout_cooldown_sec: float = 900.0):
        self.client = genai.Client(api_key=api_key)
        self.reason_language = reason_language
        self.hero_count = hero_count
        self.rerank_window = rerank_window
        self.call_delay_sec = max(0.0, call_delay_sec)
        self.max_rounds = max(1, max_rounds)
        self.model_cooldown_sec = max(5.0, model_cooldown_sec)
        self.default_timeout_sec = max(10.0, default_timeout_sec)
        self.model_timeouts_sec = {
            str(model): max(10.0, float(timeout))
            for model, timeout in (model_timeouts_sec or {}).items()
        }
        self.timeout_cooldown_sec = max(self.model_cooldown_sec, timeout_cooldown_sec)
        env_model = os.getenv("GEMINI_MODEL", "").strip()
        self.models = ([env_model] if env_model else []) + [m for m in models if m != env_model]
        self._cooldown_until: dict[str, float] = {}
        self._lock = threading.Lock()
        self._last_call_ts = 0.0
        self.ai_ok_count = 0
        self.ai_fallback_count = 0

    def _ordered_available_models(self) -> list[str]:
        now = time.monotonic()
        with self._lock:
            ready = [m for m in self.models if self._cooldown_until.get(m, 0.0) <= now]
            cooling = sorted([m for m in self.models if self._cooldown_until.get(m, 0.0) > now], key=lambda m: self._cooldown_until[m])
            return ready + cooling

    def _pace(self) -> None:
        if self.call_delay_sec <= 0:
            return
        with self._lock:
            wait = self.call_delay_sec - (time.monotonic() - self._last_call_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_call_ts = time.monotonic()

    def _generate_structured(self, prompt: str, schema: type[BaseModel], temperature: float = 0.5) -> Any:
        last_err: Exception | None = None
        round_waits = [0.0, 12.0, 28.0, 45.0]
        for round_idx in range(self.max_rounds):
            if round_idx > 0:
                w = round_waits[min(round_idx, len(round_waits) - 1)] + random.uniform(1.0, 4.0)
                log.warning("Gemini round %d/%d: backing off %.1fs...", round_idx + 1, self.max_rounds, w)
                time.sleep(w)
            for model_name in self._ordered_available_models():
                self._pace()
                timeout_sec = self.model_timeouts_sec.get(model_name, self.default_timeout_sec)
                started = time.monotonic()
                try:
                    log.info(
                        "Calling Gemini model: %s (round %d/%d, timeout %.0fs)",
                        model_name, round_idx + 1, self.max_rounds, timeout_sec,
                    )
                    resp = self.client.models.generate_content(
                        model=model_name, contents=prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=schema,
                            temperature=temperature,
                            http_options=types.HttpOptions(
                                timeout=int(timeout_sec * 1000),
                                # The curator owns fallback/cooldown; do not let the SDK
                                # silently retry the same slow model inside one call.
                                retry_options=types.HttpRetryOptions(attempts=1),
                            ),
                        ),
                    )
                    parsed = schema.model_validate_json(resp.text)
                    log.info("Gemini model %s responded in %.1fs", model_name, time.monotonic() - started)
                    with self._lock:
                        self._cooldown_until.pop(model_name, None)
                    return parsed
                except Exception as exc:
                    err_str, last_err = str(exc), exc
                    elapsed = time.monotonic() - started
                    err_upper = err_str.upper()
                    if (
                        "DEADLINE_EXCEEDED" in err_upper
                        or "504" in err_str
                        or "TIMEOUT" in err_upper
                        or "TIMED OUT" in err_upper
                    ):
                        with self._lock:
                            self._cooldown_until[model_name] = time.monotonic() + self.timeout_cooldown_sec
                        log.warning(
                            "Model %s timed out after %.1fs (limit %.0fs); cooling down %.0fs and trying fallback...",
                            model_name, elapsed, timeout_sec, self.timeout_cooldown_sec,
                        )
                    elif "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                        with self._lock:
                            self._cooldown_until[model_name] = time.monotonic() + self.model_cooldown_sec + 20.0
                        log.warning("Model %s hit 429; cooling down...", model_name)
                        time.sleep(2.5 + random.uniform(0.5, 1.5))
                    elif "503" in err_str or "UNAVAILABLE" in err_str or "500" in err_str:
                        with self._lock:
                            self._cooldown_until[model_name] = time.monotonic() + self.model_cooldown_sec
                        log.warning("Model %s hit 503; cooling down %.0fs...", model_name, self.model_cooldown_sec)
                        time.sleep(1.5 + random.uniform(0.3, 1.2))
                    else:
                        log.warning("Model %s error (%s); trying next...", model_name, err_str[:140])
                        time.sleep(1.0)
        raise RuntimeError(f"All Gemini models failed after {self.max_rounds} rounds: {last_err}")

    def update_taste_profile(self, previous_profile: str, positives: list[dict[str, Any]], negatives: list[dict[str, Any]], feedback_log: dict[str, Any]) -> TasteProfileResponse:
        pos_lines = [f"- {x['title']} ({x.get('year') or '?'}) [{x['type']}]" + (f" {x['rating']}/10" if x.get("rating") else f" ({x['status']})") + (f" | {x['memo']}" if x.get("memo") else "") for x in positives[:60]]
        neg_lines = [f"- {x['title']} ({x.get('year') or '?'}) [{x['type']}] {x['status']}" + (f" {x['rating']}/10" if x.get("rating") else "") for x in negatives[:40]]
        hit_lines = [f"- {h['title']} ({h['type']}) -> {h['status']} {h.get('rating')}" for h in (feedback_log.get("hits") or [])[-20:]]
        miss_lines = [f"- {m['title']} ({m['type']}) -> {m['status']} {m.get('rating')}" for m in (feedback_log.get("misses") or [])[-20:]]
        prompt = f"""Analyze this adult viewer's watch history, negative signals, and feedback.
Hard dislikes: ZERO Anime, ZERO titles from Japan, South Korea, or India.
Write summary and traits in {self.reason_language}. Be concrete (pacing, tone, realism, subgenres, dealbreakers).

PREVIOUS PROFILE: {previous_profile or "(None yet)"}
POSITIVES:\n{chr(10).join(pos_lines) or "(None)"}
NEGATIVES:\n{chr(10).join(neg_lines) or "(None)"}
HITS:\n{chr(10).join(hit_lines) or "(None)"}
MISSES:\n{chr(10).join(miss_lines) or "(None)"}
"""
        try:
            res = self._generate_structured(prompt, TasteProfileResponse, temperature=0.4)
            self.ai_ok_count += 1
            return res
        except Exception as exc:
            self.ai_fallback_count += 1
            log.warning("Taste profile fallback due to Gemini outage: %s", exc)
            return TasteProfileResponse(
                summary=previous_profile or "Profil oparty na historii SIMKL (tymczasowy fallback).",
                preferred_traits=["Dopasowane do historii SIMKL"],
                avoid_traits=["Anime", "Japonia", "Korea", "Indie", "Odrzucone w SIMKL"],
            )

    def curate_adult_batch(self, batch_label: str, taste_profile: TasteProfileResponse, batch_items: list[tuple[dict[str, Any], list[dict[str, Any]]]]) -> dict[str, SingleCatalogPlan]:
        active = [(j, cands[:self.rerank_window]) for j, cands in batch_items if cands]
        if not active:
            return {}
        sections = []
        for job, cands in active:
            compact = [{"id": c["tmdb_id"], "t": c["title"], "y": c["year"], "g": c["genres"][:3], "r": c["display_rating"], "o": (c.get("overview") or "")[:100]} for c in cands]
            hero_n = min(self.hero_count, len(compact))
            sections.append(f'=== catalog_key="{job["key"]}" | "{job["name"]}" | {job["type"]} | Top {hero_n} hero_picks + remaining ranked_ids ===\n{json.dumps(compact, ensure_ascii=False)}')

        prompt = f"""Rerank {len(active)} pre-scored adult catalogs ({batch_label}) from their Top {self.rerank_window} windows.

TASTE PROFILE:
{taste_profile.summary}
Preferred: {", ".join(taste_profile.preferred_traits)}
Avoid: {", ".join(taste_profile.avoid_traits)}
HARD RULE: Put ANY Anime or title from Japan, South Korea, or India into `reject_ids`.

POOLS (use exact `id` numbers from each catalog's own pool):
{chr(10).join(sections)}

Return one object per `catalog_key`:
1. `hero_picks`: Top picks with a crisp 1-sentence pitch in {self.reason_language} (<=135 chars).
2. `ranked_ids`: Remaining good-fitting `id` integers from that window ordered best to worst (no duplicates with hero_picks).
3. `reject_ids`: Any `id` integers violating rules or clashing with dealbreakers.
"""
        try:
            resp = self._generate_structured(prompt, BatchCatalogCuration, temperature=0.5)
            self.ai_ok_count += 1
            return {p.catalog_key: p for p in resp.catalogs}
        except Exception as exc:
            self.ai_fallback_count += 1
            log.warning("Gemini adult batch [%s] fallback: %s", batch_label, exc)
            return {}

    def curate_kids_batch(self, batch_label: str, is_edu_sport: bool, kids_cfg: dict[str, Any], kids_loved: list[str], kids_disliked: list[str], season_ctx: dict[str, Any], batch_items: list[tuple[dict[str, Any], list[dict[str, Any]]]]) -> dict[str, SingleCatalogPlan]:
        active = [(j, cands[:self.rerank_window]) for j, cands in batch_items if cands]
        if not active:
            return {}
        sections = []
        for job, cands in active:
            compact = [{"id": c["tmdb_id"], "t": c["title"], "y": c["year"], "l": c["original_language"], "pl": c.get("pl_audio_tier", 0), "g": c["genres"][:3], "r": c["display_rating"], "o": (c.get("overview") or "")[:100]} for c in cands]
            hero_n = min(self.hero_count, len(compact))
            sections.append(f'=== catalog_key="{job["key"]}" | "{job["name"]}" | {job["type"]} | Top {hero_n} hero_picks + remaining ranked_ids ===\n{json.dumps(compact, ensure_ascii=False)}')

        season_line = f"\nSEASONALITY: {season_ctx['prompt_hint']}" if (season_ctx.get("prompt_hint") and not is_edu_sport) else ""
        loved_line = f"\nBOYS LOVED BENCHMARKS: {', '.join(kids_loved[:25])}" if kids_loved else ""
        disliked_line = f"\nBOYS DISLIKED: {', '.join(kids_disliked[:25])}" if kids_disliked else ""
        edu_hint = "\nBOTH animations (e.g. Było sobie życie, LEGO, Pixar) AND live-action docs (Ronaldinho, Yamal, Messi, Planet Earth, MythBusters) are welcome; reject adult docs/true-crime/war!" if is_edu_sport else "\nPolish audio guide: pl=3 (PL original/dubbing) > pl=2 (dubbing/lector, welcomed!) > pl=1 (lector/subs)."

        prompt = f"""Rerank {len(active)} pre-scored kid-safe catalogs ({batch_label}) for {int(kids_cfg.get('target_age', 9))}-year-old BOYS in Poland.

GUIDELINES:
- {kids_cfg.get("kids_style_guidance") or ""}{loved_line}{disliked_line}{season_line}{edu_hint}
- Put ANY Anime, Japan/Korea/India title, adult cartoon, girly/doll franchise, toddler show (ages 2-6), or scary/violent/teen-mature title into `reject_ids`.

POOLS (use exact `id` numbers from each catalog's own pool):
{chr(10).join(sections)}

Return one object per `catalog_key`:
1. `hero_picks`: Top picks with a warm 1-sentence reason in {self.reason_language} (<=135 chars).
2. `ranked_ids`: Remaining safe, exciting `id` integers from that window ordered best to worst.
3. `reject_ids`: Any `id` integers violating safety or age-9-boy rules.
"""
        try:
            resp = self._generate_structured(prompt, BatchCatalogCuration, temperature=0.45)
            self.ai_ok_count += 1
            return {p.catalog_key: p for p in resp.catalogs}
        except Exception as exc:
            self.ai_fallback_count += 1
            log.warning("Gemini kids batch [%s] fallback: %s", batch_label, exc)
            return {}


# ---------------------------------------------------------------------------
# Pre-Filter, Finalize & Static Discover Genre Writer
# ---------------------------------------------------------------------------

def is_unwatched_sequel(det: dict[str, Any], tmdb: TmdbClient, exclusion_tmdb_movies: set[int]) -> bool:
    cid = det.get("collection_id")
    if det["type"] != "movie" or not cid:
        return False
    try:
        parts = tmdb.get_collection_parts(cid)
    except Exception:
        return False
    if not isinstance(parts, list) or len(parts) < 2 or not isinstance(parts[0], dict) or "id" not in parts[0]:
        return False
    if det["tmdb_id"] == parts[0]["id"]:
        return False
    return parts[0]["id"] not in exclusion_tmdb_movies


def prefilter_and_score_candidates(
    job: dict[str, Any], details_map: dict[int, dict[str, Any]], tmdb: TmdbClient, imdb_store: ImdbRatingsStore,
    rocchio: RocchioProfile, fatigued_cols: set[int], fatigued_creators: set[int], runtime_pref: tuple[float, float] | None,
    q_cfg: dict[str, Any], r_cfg: dict[str, Any], kids_cfg: dict[str, Any],
    trusted_studio_ids: set[int], compiled_title_blocks: list[re.Pattern[str]],
    blocked_countries_hard: set[str], blocked_languages_hard: set[str],
    exclusion_imdb: set[str], exclusion_tmdb: set[int], exclusion_title_keys: set[str],
    exclusion_tmdb_movies: set[int], cooldown_imdb: set[str], plantowatch_imdb: set[str], block_anime: bool,
) -> list[dict[str, Any]]:
    media_type, mode, is_polish, is_kids = job["type"], job["mode"], job["is_polish"], job["is_kids"]
    is_ptw, is_doc, is_edu = mode == "ptw", mode == "doc_2y", is_kids and mode == "edu_sport"

    min_imdb_votes = int(q_cfg.get("min_imdb_votes_doc", 150) if is_doc else q_cfg.get("min_imdb_votes_for_filter", 300))
    min_imdb_floor = float(
        q_cfg.get("min_imdb_rating_doc", 7.0) if is_doc
        else (q_cfg.get("min_imdb_rating_top5", 6.8) if (mode == "top5" and not is_polish and not is_kids) else q_cfg.get("min_imdb_rating_intl", 6.0))
    )
    prior_m = 150 if (is_polish or is_kids or is_doc) else 1200
    pref_kws = {k.lower() for k in (kids_cfg.get("preferred_keywords") or [])}
    fatigue_pen_val = float(r_cfg.get("franchise_fatigue_penalty", 0.35))
    strict_pl_top_pop = is_kids and mode in {"top", "pop_pl"} and bool(kids_cfg.get("require_pl_vod_or_localization_top_pop", True))

    out: list[dict[str, Any]] = []
    seen_imdb: set[str] = set()

    for cand in job["pool"]:
        tid = cand["tmdb_id"]
        det = details_map.get(tid)
        if not det or not det.get("imdb_id") or not det.get("poster"):
            continue
        iid = det["imdb_id"]
        if iid in exclusion_imdb or tid in exclusion_tmdb or iid in seen_imdb:
            continue
        tkey = normalize_title_key(det.get("title") or "", det.get("year"))
        otkey = normalize_title_key(det.get("original_title") or "", det.get("year"))
        if (tkey and tkey in exclusion_title_keys) or (otkey and otkey in exclusion_title_keys):
            continue
        if not is_ptw and not is_kids and iid in cooldown_imdb:
            continue
        if (block_anime and is_anime(det)) or is_blocked_region(det, blocked_countries_hard, blocked_languages_hard):
            continue
        if is_polish and det.get("original_language") != "pl":
            continue
        if is_polish and mode == "new" and not is_polish_new_streamable(det, q_cfg):
            continue

        imdb_entry = imdb_store.get(iid)
        if not is_ptw:
            if not passes_format_and_runtime(det, q_cfg, is_kids=is_kids, is_doc=is_doc, is_edu_sport=is_edu):
                continue
            if not is_digital_available(det, q_cfg, is_polish=is_polish):
                continue
            if not is_polish and imdb_entry and imdb_entry[1] >= min_imdb_votes and imdb_entry[0] < min_imdb_floor:
                continue
            if not is_kids:
                if media_type == "series" and mode == "top5" and q_cfg.get("exclude_canceled_single_season_top5", True) and (det.get("status") or "").lower() == "canceled" and (safe_int(det.get("number_of_seasons")) or 0) <= 1:
                    continue
                if media_type == "movie" and not is_doc and q_cfg.get("exclude_unwatched_sequels_adult", True) and is_unwatched_sequel(det, tmdb, exclusion_tmdb_movies):
                    continue
            else:
                if not is_safe_for_kids(det, kids_cfg, trusted_studio_ids, compiled_title_blocks, block_anime=block_anime, is_edu_sport=is_edu):
                    continue

        pl_tier, pl_badge = classify_polish_audio_tier(det) if is_kids else (3, "")
        if strict_pl_top_pop and pl_tier == 0:
            continue

        seen_imdb.add(iid)
        enriched = dict(det)
        enriched["in_ptw"] = (not is_kids) and (iid in plantowatch_imdb or is_ptw)
        enriched["pl_audio_tier"] = pl_tier
        enriched["pl_audio_badge"] = pl_badge
        enriched["pool_boost"] = cand.get("boost", 0)
        enriched["display_rating"] = imdb_entry[0] if imdb_entry else det["vote_average"]
        enriched["bayesian_imdb"] = imdb_store.bayesian_score(iid, fallback_tmdb=det["vote_average"], min_votes_weight=prior_m)
        enriched["rocchio_sim"] = rocchio.similarity(det)

        aux = 0.0
        if is_kids:
            if kids_cfg.get("prioritize_pl_audio", True):
                aux += {3: 1.4, 2: 1.05, 1: 0.4, 0: 0.0}[pl_tier]
            aux += 0.12 * len(set(det.get("keywords") or []) & pref_kws)
            rt = safe_int(det.get("runtime"))
            if media_type == "series" and rt and int(kids_cfg.get("preferred_episode_runtime_min", 10)) <= rt <= int(kids_cfg.get("preferred_episode_runtime_max", 45)):
                aux += 0.25
        else:
            if enriched["in_ptw"]:
                aux += 0.8
            if media_type == "movie" and r_cfg.get("enable_runtime_match", True) and runtime_pref and safe_int(det.get("runtime")):
                med, spread = runtime_pref
                z = abs(int(det["runtime"]) - med) / spread
                aux += max(-0.35, 0.35 - 0.2 * z)

        fatigue = 0.0
        if not is_kids:
            if det.get("collection_id") and int(det["collection_id"]) in fatigued_cols:
                fatigue += fatigue_pen_val
            if set(det.get("creator_ids") or []) & fatigued_creators:
                fatigue += fatigue_pen_val * 0.7
        enriched["aux_signal"] = aux
        enriched["fatigue_penalty"] = fatigue
        out.append(enriched)

    return apply_rrf_ranking(out, mode=mode, is_kids=is_kids, rrf_k=int(r_cfg.get("rrf_k", 60)))


def build_stremio_meta(det: dict[str, Any], imdb_store: ImdbRatingsStore, reason: str = "", in_ptw: bool = False, show_kids_badges: bool = False) -> dict[str, Any]:
    header_bits: list[str] = []
    if det.get("new_season_badge"):
        header_bits.append(det["new_season_badge"])
    if in_ptw:
        header_bits.append("📌 Z Twojej listy Do Obejrzenia")
    st_tag = format_series_status_tag(det)
    if st_tag:
        header_bits.append(st_tag)
    if show_kids_badges:
        if det.get("pl_audio_badge"):
            header_bits.append(det["pl_audio_badge"])
        if det.get("pl_providers"):
            header_bits.append(f"📺 {', '.join(det['pl_providers'][:3])}")

    lines = [x for x in (f"✨ AI Pick: {reason.strip()}" if reason.strip() else "", " · ".join(header_bits), det.get("overview") or "") if x]
    imdb_entry = imdb_store.get(det["imdb_id"])
    rating_str = str(imdb_entry[0]) if imdb_entry else (str(det["vote_average"]) if det.get("vote_average") else None)

    meta: dict[str, Any] = {"id": det["imdb_id"], "type": det["type"], "name": det["title"], "posterShape": "poster", "description": "\n\n".join(lines).strip()}
    for k, v in (("poster", det.get("poster")), ("background", det.get("background")), ("releaseInfo", str(det["year"]) if det.get("year") else None), ("imdbRating", rating_str), ("genres", det.get("genres") or None)):
        if v:
            meta[k] = v
    return meta


def finalize_post_gemini_unique(
    verified_all: list[dict[str, Any]], plan: SingleCatalogPlan | None, claimed_set: set[str],
    imdb_store: ImdbRatingsStore, adult_genre_dist: dict[int, float] | None,
    q_cfg: dict[str, Any], r_cfg: dict[str, Any], is_kids: bool, mode: str, target_size: int, dedup_manifest: bool,
) -> tuple[list[dict[str, Any]], int]:
    """True post-Gemini Scarcity-First dedup + backfill + Calibrated MMR + Clean Weekly Rotation."""
    by_tid = {c["tmdb_id"]: c for c in verified_all}
    reject_set = set(plan.reject_ids or []) if plan else set()
    reason_by_tid: dict[int, str] = {}
    hero_tids: set[int] = set()
    ordered: list[dict[str, Any]] = []
    seen_imdb: set[str] = set()
    dedup_skipped = 0

    def _try_add(tid: int) -> None:
        nonlocal dedup_skipped
        if tid in reject_set or tid not in by_tid:
            return
        det = by_tid[tid]
        iid = det["imdb_id"]
        if iid in seen_imdb:
            return
        if dedup_manifest and iid in claimed_set:
            dedup_skipped += 1
            return
        seen_imdb.add(iid)
        ordered.append(det)

    if plan:
        for hp in plan.hero_picks:
            reason_by_tid[hp.tmdb_id] = hp.reason
            hero_tids.add(hp.tmdb_id)
            _try_add(hp.tmdb_id)
        for tid in plan.ranked_ids:
            _try_add(tid)

    for c in verified_all:
        if len(ordered) >= target_size:
            break
        _try_add(c["tmdb_id"])

    if mode not in {"ptw", "new_seasons"} and len(ordered) > 6:
        cal_dist = adult_genre_dist if (not is_kids and r_cfg.get("enable_genre_calibration", True)) else None
        ordered = calibrated_mmr_rerank(
            ordered, target_genre_dist=cal_dist,
            mmr_lambda=float(r_cfg.get("mmr_lambda", 0.78)),
            window=int(r_cfg.get("mmr_window", 40)),
            cal_weight=float(r_cfg.get("calibration_weight", 0.22)),
            cal_window=int(r_cfg.get("calibration_window", 30)),
        )

    if q_cfg.get("weekly_rotation_top_lists", True) and mode in {"top5", "top"}:
        ordered = apply_clean_weekly_rotation(ordered, hero_tids=hero_tids, pool_size=int(q_cfg.get("weekly_rotation_pool_size", 35)))

    final_slice = ordered[:target_size]
    if dedup_manifest:
        claimed_set.update(d["imdb_id"] for d in final_slice)

    metas = [
        build_stremio_meta(d, imdb_store, reason=reason_by_tid.get(d["tmdb_id"], ""), in_ptw=(not is_kids) and (mode == "ptw" or bool(d.get("in_ptw"))), show_kids_badges=is_kids)
        for d in final_slice
    ]
    return metas, dedup_skipped


def write_addon_bundle(
    base_dir: Path, addon_id: str, addon_name: str, addon_desc: str,
    catalogs: list[tuple[str, str, str, list[dict[str, Any]]]], genre_cfg: dict[str, Any],
) -> None:
    manifest_catalogs = []
    enable_gf = bool(genre_cfg.get("enabled", True))
    min_cat_n = int(genre_cfg.get("min_catalog_items", 25))
    min_g_n = int(genre_cfg.get("min_items_per_genre", 5))
    max_g = int(genre_cfg.get("max_genres_per_catalog", 8))

    for media_type, cat_id, cat_name, metas in catalogs:
        save_json(base_dir / "catalog" / media_type / f"{cat_id}.json", {"metas": metas})
        cat_entry: dict[str, Any] = {"type": media_type, "id": cat_id, "name": cat_name}

        if enable_gf and len(metas) >= min_cat_n:
            g_counts: Counter[str] = Counter()
            for m in metas:
                for g in (m.get("genres") or []):
                    if "/" not in g:
                        g_counts[g] += 1
            opts = [g for g, cnt in g_counts.most_common(max_g) if cnt >= min_g_n]
            if len(opts) >= 2:
                cat_entry["extra"] = [{"name": "genre", "options": opts, "isRequired": False}]
                for g in opts:
                    g_metas = [m for m in metas if g in (m.get("genres") or [])]
                    save_json(base_dir / "catalog" / media_type / cat_id / f"genre={g}.json", {"metas": g_metas})

        manifest_catalogs.append(cat_entry)

    save_json(base_dir / "manifest.json", {
        "id": addon_id, "version": "10.1.0", "name": addon_name, "description": addon_desc,
        "resources": ["catalog"], "types": ["movie", "series"], "idPrefixes": ["tt"],
        "catalogs": manifest_catalogs,
    })


def build_status_page(
    addon_name: str, taste_profile: TasteProfileResponse, catalog_counts: list[tuple[str, str, int]],
    new_seasons: list[dict[str, Any]], memory: dict[str, Any], elapsed_sec: float,
    ai_ok: int, ai_fallback: int, imdb_loaded: int, dedup_skipped_total: int,
) -> str:
    hits_n = len((memory.get("feedback_log") or {}).get("hits") or [])
    misses_n = len((memory.get("feedback_log") or {}).get("misses") or [])
    cooldown_n = len(memory.get("cooldown") or {})
    rows_html = "".join(f"<li><strong>{html.escape(n)}</strong> <span class='muted'>({html.escape(t)})</span>: <strong>{c}</strong> tytułów</li>" for t, n, c in catalog_counts)
    traits_html = "".join(f"<span class='tag pos'>{html.escape(t)}</span>" for t in taste_profile.preferred_traits)
    avoid_html = "".join(f"<span class='tag neg'>{html.escape(t)}</span>" for t in taste_profile.avoid_traits)
    radar_html = ""
    if new_seasons:
        items_li = "".join(f"<li><strong>{html.escape(s['title'])}</strong> — {html.escape(s.get('new_season_badge') or '')}</li>" for s in new_seasons[:10])
        radar_html = f"<div class='card'><strong>🆕 Radar Nowych Sezonów ({len(new_seasons)} powracających seriali)</strong><ul>{items_li}</ul></div>"

    return f"""<!DOCTYPE html>
<html lang="pl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(addon_name)} — Nuvio ARC (v10.1)</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0d1117; color: #e6edf3; max-width: 860px; margin: 2rem auto; padding: 0 1.25rem; line-height: 1.55; }}
  h1 {{ font-size: 1.65rem; margin-bottom: 0.25rem; }} .muted {{ color: #8b949e; font-size: 0.9rem; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 1.25rem; margin: 1.25rem 0; }}
  .url-row {{ margin-top: 0.85rem; }} .url-label {{ font-size: 0.85rem; color: #c9d1d9; margin-bottom: 0.25rem; font-weight: 600; }}
  .url-box {{ display: flex; gap: 0.5rem; }}
  input {{ flex: 1; background: #0d1117; color: #58a6ff; border: 1px solid #30363d; border-radius: 8px; padding: 0.55rem 0.75rem; font-family: monospace; font-size: 0.84rem; }}
  button {{ background: #238636; color: #fff; border: none; border-radius: 8px; padding: 0.55rem 0.9rem; font-weight: 600; cursor: pointer; }}
  .tag {{ display: inline-block; padding: 0.2rem 0.6rem; border-radius: 999px; font-size: 0.8rem; margin: 0.2rem 0.25rem 0.2rem 0; }}
  .pos {{ background: #1b3a2b; color: #7ee787; border: 1px solid #2ea043; }} .neg {{ background: #3b1c20; color: #ffa198; border: 1px solid #f85149; }}
</style></head><body>
  <h1>{html.escape(addon_name)} (v10.1 · Hybrid Rocchio+RRF+MMR · Zero Duplikatów)</h1>
  <div class="muted">Aktualizacja: {html.escape(memory.get("last_run_utc") or "Nigdy")} · Czas: {elapsed_sec:.0f}s · AI Batches OK: {ai_ok} · Fallback: {ai_fallback} · Usunięte duplikaty: {dedup_skipped_total} · IMDb: {imdb_loaded:,} · Trafienia: {hits_n} · Pudła: {misses_n} · Cooldown: {cooldown_n}</div>
  <div class="card"><strong>Podłącz do Nuvio ARC (2 manifesty + filtry gatunków w Discover)</strong>
    <div class="url-row"><div class="url-label">1. Dorośli (Nowe Sezony + Do Obejrzenia + Świat + Polskie + Dokumentalne):</div><div class="url-box"><input id="urlAdult" readonly><button onclick="copyField('urlAdult', this)">Kopiuj</button></div></div>
    <div class="url-row"><div class="url-label">2. Dzieci / Chłopcy 9 lat (Animacje + Live-action, Dubbing & Lektor PL, 11-krajowe certyfikaty):</div><div class="url-box"><input id="urlKids" readonly><button onclick="copyField('urlKids', this)">Kopiuj</button></div></div>
  </div>
  {radar_html}
  <div class="card"><strong>Aktywne katalogi ({len(catalog_counts)} osobnych list)</strong><ul>{rows_html}</ul></div>
  <div class="card"><strong>Profil gustu AI</strong><p>{html.escape(taste_profile.summary)}</p><div>{traits_html}</div><div style="margin-top:0.5rem;">{avoid_html}</div></div>
<script>
  document.getElementById('urlAdult').value = new URL('adult/manifest.json', window.location.href).href;
  document.getElementById('urlKids').value = new URL('kids/manifest.json', window.location.href).href;
  function copyField(id, btn) {{ navigator.clipboard.writeText(document.getElementById(id).value); btn.textContent = 'Skopiowano!'; setTimeout(() => btn.textContent = 'Kopiuj', 1500); }}
</script></body></html>"""


def select_seeds(items: list[dict[str, Any]], seed_count: int) -> list[dict[str, Any]]:
    eligible = [x for x in items if x["status"] in {"completed", "watching"} and (x["rating"] is None or x["rating"] >= 7)]
    eligible.sort(key=lambda x: (x["rating"] if x["rating"] is not None else 6.5, x.get("last_watched_at") or ""), reverse=True)
    return eligible[:seed_count]


def compute_blocked_languages_from_details(pos_details: list[dict[str, Any]], q_cfg: dict[str, Any]) -> set[str]:
    blocked = {l.lower() for l in (q_cfg.get("blocked_languages_unless_liked") or [])}
    lang_counts = Counter((d.get("original_language") or "").lower() for d in pos_details if d.get("original_language"))
    for lang, cnt in lang_counts.items():
        if cnt >= 2:
            blocked.discard(lang)
    return blocked


def main() -> None:
    t0 = time.monotonic()
    config = load_json(CONFIG_PATH, {})
    memory = load_json(MEMORY_PATH, {
        "last_run_utc": None, "taste_profile": "", "shown_history": {}, "cooldown": {},
        "feedback_log": {"hits": [], "misses": []}, "tmdb_cache": {}, "company_cache": {},
        "keyword_cache": {}, "collection_cache": {}, "find_cache": {},
    })

    block_anime = bool(config.get("block_anime", True))
    blocked_countries_hard = {str(c).upper() for c in (config.get("blocked_countries_hard") or ["JP", "KR", "KP", "IN"])}
    blocked_languages_hard = {str(l).lower() for l in (config.get("blocked_languages_hard") or ["ja", "ko", "hi", "ta", "te", "ml", "kn", "bn", "mr", "pa"])}

    perf = config.get("performance") or {}
    q_cfg = config.get("quality_guards") or {}
    r_cfg = config.get("ranking") or {}
    simkl_cfg = config.get("simkl") or {}
    filters = config.get("filters") or {}
    kids_cfg = filters.get("kids") or {}
    fb_cfg = config.get("feedback_loop") or {}

    simkl_client_id = os.environ["SIMKL_CLIENT_ID"].strip()
    simkl_refresh = os.getenv("SIMKL_REFRESH_TOKEN", "").strip() or None
    simkl_access = os.getenv("SIMKL_ACCESS_TOKEN", "").strip() or None
    tmdb_api_key = os.environ["TMDB_API_KEY"].strip()
    gemini_api_key = os.environ["GEMINI_API_KEY"].strip()

    imdb_store = ImdbRatingsStore(enabled=bool(perf.get("use_imdb_ratings", True)))
    simkl = SimklClient(simkl_client_id, simkl_refresh, simkl_access)
    simkl.authenticate()
    library = simkl.fetch_library(block_anime=block_anime, simkl_cfg=simkl_cfg, memory=memory)

    memory = reconcile_feedback(memory, library, int(fb_cfg.get("stale_after_days", 21)), int(fb_cfg.get("cooldown_days", 90)))
    cooldown_imdb = set((memory.get("cooldown") or {}).keys())

    cert_countries = {str(c).upper() for c in (kids_cfg.get("cert_countries") or ["US", "DE", "GB", "PL", "CA", "AU", "FR", "ES", "NL", "BR", "IT"])}
    tmdb = TmdbClient(
        api_key=tmdb_api_key, language=config.get("catalog_language", "pl-PL"), cert_countries=cert_countries,
        disk_cache=memory.get("tmdb_cache") or {}, company_cache=memory.get("company_cache") or {},
        keyword_cache=memory.get("keyword_cache") or {}, collection_cache=memory.get("collection_cache") or {},
        find_cache=memory.get("find_cache") or {}, cache_ttl_days=int(perf.get("cache_ttl_days", 21)),
        prune_unused_days=int(perf.get("cache_prune_unused_days", 14)), max_workers=int(perf.get("tmdb_workers", 12)),
    )
    curator = GeminiCurator(
        api_key=gemini_api_key, models=config.get("gemini_models") or ["gemini-3.5-flash-lite", "gemini-3.6-flash"],
        reason_language=config.get("reason_language", "Polish"), hero_count=int(perf.get("hero_picks_per_catalog", 15)),
        rerank_window=int(perf.get("llm_rerank_window", 40)), call_delay_sec=float(perf.get("gemini_call_delay_sec", 1.2)),
        max_rounds=int(perf.get("gemini_max_rounds", 3)), model_cooldown_sec=float(perf.get("gemini_model_cooldown_sec", 45.0)),
        default_timeout_sec=float(perf.get("gemini_default_timeout_sec", 180.0)),
        model_timeouts_sec=perf.get("gemini_model_timeouts_sec") or {},
        timeout_cooldown_sec=float(perf.get("gemini_timeout_cooldown_sec", 900.0)),
    )

    tmdb.parallel_resolve_exclusions(library["unresolved_exclusions"], library["exclusion_imdb"], library["exclusion_tmdb"])
    cooldown_tmdb = tmdb.parallel_resolve_cooldowns(cooldown_imdb)
    log.info(
        "SIMKL exclusions ready: %d IMDb IDs, %dM/%dS TMDB IDs, %dM/%dS title keys.",
        len(library["exclusion_imdb"]), len(library["exclusion_tmdb"]["movie"]), len(library["exclusion_tmdb"]["series"]),
        len(library["exclusion_title_keys"]["movie"]), len(library["exclusion_title_keys"]["series"]),
    )

    all_items_flat = library["items"]["movie"] + library["items"]["series"]
    positives = sorted([x for x in all_items_flat if (x["rating"] is not None and x["rating"] >= 8) or (x["status"] == "completed" and x["rating"] is None)], key=lambda x: (x.get("rating") or 6.5, x.get("last_watched_at") or ""), reverse=True)
    negatives = sorted([x for x in all_items_flat if x["status"] == "dropped" or (x["rating"] is not None and x["rating"] <= 5)], key=lambda x: x.get("last_watched_at") or "", reverse=True)
    taste_profile = curator.update_taste_profile(memory.get("taste_profile") or "", positives, negatives, memory.get("feedback_log") or {})
    memory["taste_profile"] = taste_profile.summary

    pos_m_ids = [x["tmdb_id"] for x in positives[:35] if x["type"] == "movie" and x.get("tmdb_id")]
    pos_s_ids = [x["tmdb_id"] for x in positives[:35] if x["type"] == "series" and x.get("tmdb_id")]
    neg_m_ids = [x["tmdb_id"] for x in negatives[:25] if x["type"] == "movie" and x.get("tmdb_id")]
    neg_s_ids = [x["tmdb_id"] for x in negatives[:25] if x["type"] == "series" and x.get("tmdb_id")]
    hist_m_det = tmdb.batch_get_details("movie", pos_m_ids + neg_m_ids)
    hist_s_det = tmdb.batch_get_details("series", pos_s_ids + neg_s_ids)

    half_life = float(r_cfg.get("recency_half_life_days", 365))
    pos_weighted, neg_weighted, pos_details_all, neg_details_all = [], [], [], []
    for x in positives[:50]:
        det = (hist_m_det if x["type"] == "movie" else hist_s_det).get(x.get("tmdb_id") or -1)
        if det:
            w = _recency_weight(x.get("last_watched_at") or "", half_life) * (1.25 if (x.get("rating") or 0) >= 9 else 1.0)
            pos_weighted.append((det, w))
            pos_details_all.append(det)
    for x in negatives[:35]:
        det = (hist_m_det if x["type"] == "movie" else hist_s_det).get(x.get("tmdb_id") or -1)
        if det:
            neg_weighted.append((det, _recency_weight(x.get("last_watched_at") or "", half_life)))
            neg_details_all.append(det)

    blocked_langs_soft = compute_blocked_languages_from_details(pos_details_all, q_cfg)
    fatigued_cols, fatigued_creators = compute_franchise_fatigue(neg_details_all, int(r_cfg.get("franchise_fatigue_threshold", 2)))
    runtime_pref = compute_preferred_movie_runtime([d for d in pos_details_all if d["type"] == "movie"])

    movie_people = [cid for cid, _ in Counter(c for d in pos_details_all if d["type"] == "movie" for c in (d.get("creator_ids") or [])).most_common(6)] if q_cfg.get("use_creator_graph", True) else []
    series_people = [cid for cid, _ in Counter(c for d in pos_details_all if d["type"] == "series" for c in (d.get("creator_ids") or [])).most_common(6)] if q_cfg.get("use_creator_graph", True) else []
    movie_kw_names = [kw for kw, cnt in Counter(k for d in pos_details_all if d["type"] == "movie" for k in (d.get("keywords") or [])).most_common(8) if cnt >= 2][:5]
    series_kw_names = [kw for kw, cnt in Counter(k for d in pos_details_all if d["type"] == "series" for k in (d.get("keywords") or [])).most_common(8) if cnt >= 2][:5]
    movie_kws = tmdb.resolve_keyword_ids(movie_kw_names) if q_cfg.get("use_creator_graph", True) else []
    series_kws = tmdb.resolve_keyword_ids(series_kw_names) if q_cfg.get("use_creator_graph", True) else []

    studio_ids = tmdb.resolve_company_ids(kids_cfg.get("preferred_studios") or [])
    edu_studio_ids = tmdb.resolve_company_ids(kids_cfg.get("edu_sport_studios") or [])
    trusted_studio_ids = set(studio_ids) | set(edu_studio_ids)
    edu_kw_ids = tmdb.resolve_keyword_ids(kids_cfg.get("edu_sport_discover_keywords") or [])
    compiled_title_blocks = compile_title_blocklist(kids_cfg.get("blocked_title_substrings") or [])
    season_ctx = get_season_context() if kids_cfg.get("enable_seasonality", True) else {"season": "off", "tmdb_keywords": [], "prompt_hint": ""}

    kids_loved = sorted(set((kids_cfg.get("kids_loved_titles") or []) + library["kids_memo_loved"]))
    kids_disliked = sorted(set((kids_cfg.get("kids_disliked_titles") or []) + library["kids_memo_disliked"]))
    kids_loved_raw = tmdb.parallel_search_queries("movie", kids_loved[:10], boost=1) + tmdb.parallel_search_queries("series", kids_loved[:6], boost=1)
    kids_loved_m = tmdb.batch_get_details("movie", [int(it["id"]) for it, _ in kids_loved_raw[:12] if safe_int(it.get("id"))])
    kids_loved_pos = [(d, 1.0) for d in kids_loved_m.values()]

    new_seasons_hits = detect_new_seasons(library["completed_fav_series"], tmdb, config.get("new_seasons_radar") or {}, blocked_countries_hard, blocked_languages_hard, block_anime)

    seed_count = int(fb_cfg.get("seed_count_per_type", 12))
    movie_seed_recs = tmdb.parallel_seed_recs("movie", select_seeds(library["items"]["movie"], seed_count))
    series_seed_recs = tmdb.parallel_seed_recs("series", select_seeds(library["items"]["series"], seed_count))

    names, sizes = config.get("catalog_names") or {}, config.get("catalog_sizes") or {}
    ex_m, ex_s = library["exclusion_tmdb"]["movie"], library["exclusion_tmdb"]["series"]
    cd_m, cd_s = cooldown_tmdb["movie"], cooldown_tmdb["series"]
    ptw_m, ptw_s = library["plantowatch_tmdb"]["movie"], library["plantowatch_tmdb"]["series"]

    catalog_jobs: list[dict[str, Any]] = [
        {"key": "ptw_movies", "id": "ai-ptw-filmy", "type": "movie", "group": "adult_intl", "batch": "adult_ptw", "is_polish": False, "mode": "ptw", "is_kids": False,
         "pool": build_ptw_pool(tmdb, "movie", library["plantowatch_items"]["movie"])},
        {"key": "ptw_series", "id": "ai-ptw-seriale", "type": "series", "group": "adult_intl", "batch": "adult_ptw", "is_polish": False, "mode": "ptw", "is_kids": False,
         "pool": build_ptw_pool(tmdb, "series", library["plantowatch_items"]["series"])},
        {"key": "new_movies", "id": "ai-nowosci-filmy", "type": "movie", "group": "adult_intl", "batch": "adult_intl_m1", "is_polish": False, "mode": "new", "is_kids": False,
         "pool": build_adult_pool(tmdb, "movie", "new", False, filters.get("general_new") or {}, movie_seed_recs, movie_people, movie_kws, ptw_m, blocked_langs_soft, blocked_countries_hard, blocked_languages_hard, ex_m, cd_m, block_anime)},
        {"key": "new_series", "id": "ai-nowosci-seriale", "type": "series", "group": "adult_intl", "batch": "adult_intl_s", "is_polish": False, "mode": "new", "is_kids": False,
         "pool": build_adult_pool(tmdb, "series", "new", False, filters.get("general_new") or {}, series_seed_recs, series_people, series_kws, ptw_s, blocked_langs_soft, blocked_countries_hard, blocked_languages_hard, ex_s, cd_s, block_anime)},
        {"key": "top5_movies", "id": "ai-top5-filmy", "type": "movie", "group": "adult_intl", "batch": "adult_intl_m2", "is_polish": False, "mode": "top5", "is_kids": False,
         "pool": build_adult_pool(tmdb, "movie", "top5", False, filters.get("general_top5") or {}, movie_seed_recs, movie_people, movie_kws, ptw_m, blocked_langs_soft, blocked_countries_hard, blocked_languages_hard, ex_m, cd_m, block_anime)},
        {"key": "top5_series", "id": "ai-top5-seriale", "type": "series", "group": "adult_intl", "batch": "adult_intl_s", "is_polish": False, "mode": "top5", "is_kids": False,
         "pool": build_adult_pool(tmdb, "series", "top5", False, filters.get("general_top5") or {}, series_seed_recs, series_people, series_kws, ptw_s, blocked_langs_soft, blocked_countries_hard, blocked_languages_hard, ex_s, cd_s, block_anime)},
        {"key": "pop_pl_movies", "id": "ai-pop-pl-filmy", "type": "movie", "group": "adult_intl", "batch": "adult_intl_m2", "is_polish": False, "mode": "pop_pl", "is_kids": False,
         "pool": build_adult_pool(tmdb, "movie", "pop_pl", False, filters.get("general_popular_pl") or {}, [], [], [], ptw_m, blocked_langs_soft, blocked_countries_hard, blocked_languages_hard, ex_m, cd_m, block_anime)},
        {"key": "pop_pl_series", "id": "ai-pop-pl-seriale", "type": "series", "group": "adult_intl", "batch": "adult_intl_s", "is_polish": False, "mode": "pop_pl", "is_kids": False,
         "pool": build_adult_pool(tmdb, "series", "pop_pl", False, filters.get("general_popular_pl") or {}, [], [], [], ptw_s, blocked_langs_soft, blocked_countries_hard, blocked_languages_hard, ex_s, cd_s, block_anime)},
        {"key": "doc_2y_movies", "id": "ai-dokumentalne-filmy", "type": "movie", "group": "adult_intl", "batch": "adult_intl_m1", "is_polish": False, "mode": "doc_2y", "is_kids": False,
         "pool": build_adult_doc_pool(tmdb, filters.get("adult_doc_2y") or {}, ptw_m, blocked_langs_soft, blocked_countries_hard, blocked_languages_hard, ex_m, cd_m, block_anime)},
        {"key": "pl_new_movies", "id": "ai-pl-nowosci-filmy", "type": "movie", "group": "adult_pl", "batch": "adult_pl_m", "is_polish": True, "mode": "new", "is_kids": False,
         "pool": build_adult_pool(tmdb, "movie", "new", True, filters.get("polish_new") or {}, movie_seed_recs, [], [], ptw_m, set(), blocked_countries_hard, blocked_languages_hard, ex_m, cd_m, block_anime)},
        {"key": "pl_new_series", "id": "ai-pl-nowosci-seriale", "type": "series", "group": "adult_pl", "batch": "adult_pl_s", "is_polish": True, "mode": "new", "is_kids": False,
         "pool": build_adult_pool(tmdb, "series", "new", True, filters.get("polish_new") or {}, series_seed_recs, [], [], ptw_s, set(), blocked_countries_hard, blocked_languages_hard, ex_s, cd_s, block_anime)},
        {"key": "pl_top5_movies", "id": "ai-pl-top5-filmy", "type": "movie", "group": "adult_pl", "batch": "adult_pl_m", "is_polish": True, "mode": "top5", "is_kids": False,
         "pool": build_adult_pool(tmdb, "movie", "top5", True, filters.get("polish_top5") or {}, movie_seed_recs, [], [], ptw_m, set(), blocked_countries_hard, blocked_languages_hard, ex_m, cd_m, block_anime)},
        {"key": "pl_top5_series", "id": "ai-pl-top5-seriale", "type": "series", "group": "adult_pl", "batch": "adult_pl_s", "is_polish": True, "mode": "top5", "is_kids": False,
         "pool": build_adult_pool(tmdb, "series", "top5", True, filters.get("polish_top5") or {}, series_seed_recs, [], [], ptw_s, set(), blocked_countries_hard, blocked_languages_hard, ex_s, cd_s, block_anime)},
        {"key": "pl_pop_movies", "id": "ai-polskie-pop-filmy", "type": "movie", "group": "adult_pl", "batch": "adult_pl_m", "is_polish": True, "mode": "pop_pl", "is_kids": False,
         "pool": build_adult_pool(tmdb, "movie", "pop_pl", True, filters.get("polish_popular_pl") or {}, [], [], [], ptw_m, set(), blocked_countries_hard, blocked_languages_hard, ex_m, cd_m, block_anime)},
        {"key": "pl_pop_series", "id": "ai-polskie-pop-seriale", "type": "series", "group": "adult_pl", "batch": "adult_pl_s", "is_polish": True, "mode": "pop_pl", "is_kids": False,
         "pool": build_adult_pool(tmdb, "series", "pop_pl", True, filters.get("polish_popular_pl") or {}, [], [], [], ptw_s, set(), blocked_countries_hard, blocked_languages_hard, ex_s, cd_s, block_anime)},
        {"key": "kids_new_movies", "id": "ai-kids-nowe-filmy", "type": "movie", "group": "kids", "batch": "kids_m", "is_polish": False, "mode": "new", "is_kids": True,
         "pool": build_kids_pool(tmdb, "movie", "new", kids_cfg, studio_ids, season_ctx, blocked_countries_hard, blocked_languages_hard, ex_m, block_anime)},
        {"key": "kids_new_series", "id": "ai-kids-nowe-seriale", "type": "series", "group": "kids", "batch": "kids_s", "is_polish": False, "mode": "new", "is_kids": True,
         "pool": build_kids_pool(tmdb, "series", "new", kids_cfg, studio_ids, season_ctx, blocked_countries_hard, blocked_languages_hard, ex_s, block_anime)},
        {"key": "kids_top_movies", "id": "ai-kids-top-filmy", "type": "movie", "group": "kids", "batch": "kids_m", "is_polish": False, "mode": "top", "is_kids": True,
         "pool": build_kids_pool(tmdb, "movie", "top", kids_cfg, studio_ids, season_ctx, blocked_countries_hard, blocked_languages_hard, ex_m, block_anime)},
        {"key": "kids_top_series", "id": "ai-kids-top-seriale", "type": "series", "group": "kids", "batch": "kids_s", "is_polish": False, "mode": "top", "is_kids": True,
         "pool": build_kids_pool(tmdb, "series", "top", kids_cfg, studio_ids, season_ctx, blocked_countries_hard, blocked_languages_hard, ex_s, block_anime)},
        {"key": "kids_pop_movies", "id": "ai-kids-pop-filmy", "type": "movie", "group": "kids", "batch": "kids_m", "is_polish": False, "mode": "pop_pl", "is_kids": True,
         "pool": build_kids_pool(tmdb, "movie", "pop_pl", kids_cfg, studio_ids, season_ctx, blocked_countries_hard, blocked_languages_hard, ex_m, block_anime)},
        {"key": "kids_pop_series", "id": "ai-kids-pop-seriale", "type": "series", "group": "kids", "batch": "kids_s", "is_polish": False, "mode": "pop_pl", "is_kids": True,
         "pool": build_kids_pool(tmdb, "series", "pop_pl", kids_cfg, studio_ids, season_ctx, blocked_countries_hard, blocked_languages_hard, ex_s, block_anime)},
        {"key": "kids_edu_sport_movies", "id": "ai-kids-przyroda-pilka-filmy", "type": "movie", "group": "kids", "batch": "kids_edu", "is_polish": False, "mode": "edu_sport", "is_kids": True,
         "pool": build_kids_edu_sport_pool(tmdb, "movie", kids_cfg, edu_kw_ids, edu_studio_ids, blocked_countries_hard, blocked_languages_hard, ex_m, block_anime)},
        {"key": "kids_edu_sport_series", "id": "ai-kids-przyroda-pilka-seriale", "type": "series", "group": "kids", "batch": "kids_edu", "is_polish": False, "mode": "edu_sport", "is_kids": True,
         "pool": build_kids_edu_sport_pool(tmdb, "series", kids_cfg, edu_kw_ids, edu_studio_ids, blocked_countries_hard, blocked_languages_hard, ex_s, block_anime)},
    ]

    for job in catalog_jobs:
        job["name"] = names.get(job["key"], job["key"])
        job["target_size"] = int(sizes.get(job["key"], 100))

    all_raw_ids = {"movie": [c["tmdb_id"] for j in catalog_jobs if j["type"] == "movie" for c in j["pool"]],
                   "series": [c["tmdb_id"] for j in catalog_jobs if j["type"] == "series" for c in j["pool"]]}
    details_by_type = {"movie": tmdb.batch_get_details("movie", all_raw_ids["movie"]), "series": tmdb.batch_get_details("series", all_raw_ids["series"])}
    tmdb.prefetch_collections({int(d["collection_id"]) for d in details_by_type["movie"].values() if d.get("collection_id")})
    log.info("TMDB cache stats: %d hits, %d fresh fetches.", tmdb._cache_hits, tmdb._cache_misses)

    all_corpus = list(details_by_type["movie"].values()) + list(details_by_type["series"].values())
    adult_rocchio = RocchioProfile.build(pos_weighted, neg_weighted, all_corpus, float(r_cfg.get("rocchio_alpha", 1.0)), float(r_cfg.get("rocchio_beta", 0.55)))
    kids_rocchio = RocchioProfile.build(kids_loved_pos, [], all_corpus, 1.0, 0.0)

    verified_by_key: dict[str, list[dict[str, Any]]] = {}
    for job in catalog_jobs:
        mtype = job["type"]
        verified_by_key[job["key"]] = prefilter_and_score_candidates(
            job, details_by_type[mtype], tmdb, imdb_store,
            kids_rocchio if job["is_kids"] else adult_rocchio,
            fatigued_cols, fatigued_creators, runtime_pref,
            q_cfg, r_cfg, kids_cfg, trusted_studio_ids, compiled_title_blocks,
            blocked_countries_hard, blocked_languages_hard,
            library["exclusion_imdb"], library["exclusion_tmdb"][mtype], library["exclusion_title_keys"][mtype],
            ex_m, cooldown_imdb, library["plantowatch_imdb"], block_anime,
        )
        log.info("Verified & RRF-scored [%s]: %d candidates", job["name"], len(verified_by_key[job["key"]]))

    soft_claimed: dict[tuple[str, str], set[str]] = defaultdict(set)
    llm_input_by_key: dict[str, list[dict[str, Any]]] = {}
    processing_order = sorted(catalog_jobs, key=lambda j: (0 if not j["is_kids"] else 1, j["type"], DEDUP_PRIORITY_ORDER.get(j["key"], 99)))
    for job in processing_order:
        scope = ("kids" if job["is_kids"] else "adult", job["type"])
        avail = [c for c in verified_by_key[job["key"]] if c["imdb_id"] not in soft_claimed[scope]]
        llm_input_by_key[job["key"]] = avail
        soft_claimed[scope].update(c["imdb_id"] for c in avail[:job["target_size"]])

    jobs_by_batch: dict[str, list[tuple[dict[str, Any], list[dict[str, Any]]]]] = defaultdict(list)
    for job in catalog_jobs:
        jobs_by_batch[job["batch"]].append((job, llm_input_by_key[job["key"]]))

    plans_by_key: dict[str, SingleCatalogPlan] = {}
    for bkey, label in (
        ("adult_ptw", "Adult Plan-to-Watch"), ("adult_intl_m1", "Adult Intl New & Doc Movies"),
        ("adult_intl_m2", "Adult Intl Popular & Top5 Movies"), ("adult_intl_s", "Adult Intl Series"),
        ("adult_pl_m", "Adult Polish Movies"), ("adult_pl_s", "Adult Polish Series"),
    ):
        plans_by_key.update(curator.curate_adult_batch(label, taste_profile, jobs_by_batch.get(bkey, [])))
    for bkey, label, is_edu in (
        ("kids_m", "Kids 9yo Boys Movies", False), ("kids_s", "Kids 9yo Boys Series", False),
        ("kids_edu", "Kids 9yo Boys Nature, Experiments & Football", True),
    ):
        plans_by_key.update(curator.curate_kids_batch(label, is_edu, kids_cfg, kids_loved, kids_disliked, season_ctx, jobs_by_batch.get(bkey, [])))

    dedup_manifest = bool(q_cfg.get("deduplicate_across_manifest", True))
    final_claimed: dict[tuple[str, str], set[str]] = defaultdict(set)
    final_metas_by_key: dict[str, list[dict[str, Any]]] = {}
    dedup_skipped_total = 0

    for job in processing_order:
        scope = ("kids" if job["is_kids"] else "adult", job["type"])
        metas, skipped = finalize_post_gemini_unique(
            verified_by_key[job["key"]], plans_by_key.get(job["key"]), final_claimed[scope],
            imdb_store, adult_rocchio.genre_dist, q_cfg, r_cfg,
            job["is_kids"], job["mode"], job["target_size"], dedup_manifest,
        )
        final_metas_by_key[job["key"]] = metas
        dedup_skipped_total += skipped
        log.info("Finalized [%s]: %d unique titles (post-Gemini deduped: %d)", job["name"], len(metas), skipped)

    built_by_group: dict[str, list[tuple[str, str, str, list[dict[str, Any]]]]] = {"adult_intl": [], "adult_pl": [], "kids": []}
    catalog_counts: list[tuple[str, str, int]] = []
    now_iso = iso_now()
    shown_history = dict(memory.get("shown_history") or {})

    if (config.get("new_seasons_radar") or {}).get("enabled", True) and new_seasons_hits:
        ns_name = names.get("new_seasons_series", "Nowe Sezony Ulubionych Seriali")
        ns_metas = [build_stremio_meta(d, imdb_store) for d in new_seasons_hits[:int(sizes.get("new_seasons_series", 50))]]
        built_by_group["adult_intl"].append(("series", "ai-nowe-sezony-seriale", ns_name, ns_metas))
        catalog_counts.append(("Seriale", ns_name, len(ns_metas)))

    for job in catalog_jobs:
        metas = final_metas_by_key[job["key"]]
        built_by_group[job["group"]].append((job["type"], job["id"], job["name"], metas))
        catalog_counts.append(("Filmy" if job["type"] == "movie" else "Seriale", job["name"], len(metas)))
        if (not job["is_kids"]) and job["mode"] not in {"pop_pl", "ptw"}:
            for m in metas[:30]:
                iid = m["id"]
                if iid not in shown_history:
                    shown_history[iid] = {"first_seen": now_iso, "last_seen": now_iso, "title": m["name"], "catalog": job["id"]}
                else:
                    shown_history[iid]["last_seen"] = now_iso

    if DOCS_DIR.exists():
        shutil.rmtree(DOCS_DIR)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    base_id = config.get("addon_id", "community.nuvio.ai.simkl.pl.v10_1")
    base_name = config.get("addon_name", "AI Polecane (SIMKL)")
    genre_cfg = config.get("discover_genre_filters") or {}

    write_addon_bundle(DOCS_DIR / "adult", f"{base_id}.adult", f"{base_name} — Dorośli",
                       "Katalogi AI bez powtórzeń (Nowe Sezony, Do Obejrzenia, Nowości 6m VOD/HD, Top 5 lat, Popularne w Polsce, Dokumentalne; bez JP/KR/IN/Anime).",
                       built_by_group["adult_intl"] + built_by_group["adult_pl"], genre_cfg)
    write_addon_bundle(DOCS_DIR / "kids", f"{base_id}.kids", "AI Dla Dzieci (Chłopcy 9 lat)",
                       "8 katalogów dla 9-letnich chłopców (Animacje + Live-action, PL dubbing/lektor, 11-krajowe certyfikaty; bez JP/KR/IN/Anime).",
                       built_by_group["kids"], genre_cfg)

    elapsed = time.monotonic() - t0
    memory["shown_history"] = shown_history
    memory["last_run_utc"] = now_iso
    memory["tmdb_cache"] = tmdb.pruned_cache(int(perf.get("max_cache_entries", 4500)))
    memory["company_cache"] = tmdb.company_cache
    memory["keyword_cache"] = tmdb.keyword_cache
    memory["collection_cache"] = tmdb.collection_cache
    memory["find_cache"] = dict(list(tmdb.find_cache.items())[-2000:])
    save_json(MEMORY_PATH, memory)

    (DOCS_DIR / "index.html").write_text(
        build_status_page(base_name, taste_profile, catalog_counts, new_seasons_hits, memory, elapsed, curator.ai_ok_count, curator.ai_fallback_count, len(imdb_store.ratings), dedup_skipped_total),
        encoding="utf-8",
    )
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")
    log.info("ALL DONE in %.1fs! Published %d catalogs across 2 manifests (AI OK=%d, Fallback=%d, Deduped=%d).",
             elapsed, len(catalog_counts), curator.ai_ok_count, curator.ai_fallback_count, dedup_skipped_total)


if __name__ == "__main__":
    main()
