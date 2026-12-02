#!/usr/bin/env python3
"""
Nuvio ARC + SIMKL High-Speed, Crash-Proof Self-Improving AI Engine (v7).

New in v7 (on top of all v6 quality & anti-503 upgrades):
1. Hard Regional Exclusion (ALL 21 catalogs):
   - Unconditionally blocks Japan (JP/ja), South/North Korea (KR/KP/ko), and India (IN/Indian langs),
     plus all Anime, across TMDB pools, AI prompts, and final verification.
2. Adult High-Rated Recent Documentaries:
   - New dedicated catalog: "Dokumentalne Filmy (do 2 lat)" (TMDB >= 7.0, IMDb >= 7.0, VOD/HD verified,
     runtime >= 55m, excluding concerts/stand-ups/making-of), curated to your SIMKL taste profile.
3. Kids (9-year-old Boys) Upgrades:
   - Tailored specifically for 9-year-old boys (adventure, football, science, space, robots, dinosaurs,
     nature, inventions, smart family comedies; avoids girly/princess/doll franchises & toddler shows).
   - 2 new dedicated Kids catalogs:
     * "Przyroda, Eksperymenty i Piłka — Filmy (9 lat)"
     * "Przyroda, Eksperymenty i Piłka — Seriale (9 lat)"
     combining TMDB nature/wildlife/science/experiment/football keyword discovery + targeted search for
     famous footballers (Ronaldinho, Lamine Yamal, Messi, Lewandowski, Ronaldo, Pelé, Mbappé, Haaland)
     and iconic science/nature series (Planet Earth, Our Planet, Prehistoric Planet, MythBusters,
     Brain Games, Było sobie życie, etc.) — while strictly blocking true-crime/war/adult documentaries.
4. Strictly 2 Nuvio ARC Manifests:
   - /adult/manifest.json (13 separate adult catalogs)
   - /kids/manifest.json  (8 separate kids catalogs)
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import gzip
import html
import io
import json
import logging
import os
import random
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Literal

import requests
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("nuvio-ai-v7")

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "config.json"
MEMORY_PATH = ROOT_DIR / "state" / "memory.json"
DOCS_DIR = ROOT_DIR / "docs"

SIMKL_API = "https://api.simkl.com"
TMDB_API = "https://api.themoviedb.org/3"
IMDB_RATINGS_URL = "https://datasets.imdbws.com/title.ratings.tsv.gz"
TMDB_IMG_POSTER = "https://image.tmdb.org/t/p/w500"
TMDB_IMG_BACKDROP = "https://image.tmdb.org/t/p/w1280"
USER_AGENT = "nuvio-ai-catalogs/7.0"

CACHE_SCHEMA_VERSION = 7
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


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------

class TasteProfileResponse(BaseModel):
    summary: str = Field(
        description="Concise 160-260 word evolving profile of the adult viewer's taste: themes, "
                    "pacing, atmosphere, storytelling styles, Polish & international preferences, and dealbreakers."
    )
    preferred_traits: list[str] = Field(description="6 to 10 concrete positive taste signals.")
    avoid_traits: list[str] = Field(description="4 to 8 concrete negative signals / dealbreakers.")


class HeroPick(BaseModel):
    tmdb_id: int = Field(description="Exact TMDB ID from the provided candidate list.")
    reason: str = Field(description="Crisp 1-sentence personalized pitch (max 140 chars).")


class FastCatalogCuration(BaseModel):
    hero_picks: list[HeroPick] = Field(
        description="Top 20 best-fitting titles ranked #1 to #20 with crisp 1-sentence pitches."
    )
    ranked_ids: list[int] = Field(
        description="Up to 90 additional good-fitting tmdb_id integers from the pool, ordered best to worst (no duplicates with hero_picks)."
    )
    reject_ids: list[int] = Field(
        description="Any tmdb_id integers from the pool that strongly conflict with the profile, are from Japan/Korea/India, are Anime, or violate kids 9yo-boy/safety rules."
    )


TasteProfileResponse.model_rebuild()
HeroPick.model_rebuild()
FastCatalogCuration.model_rebuild()


# ---------------------------------------------------------------------------
# Helpers & Global Guards (Hard JP/KR/IN Block + Anime + Digital + Kids Safety)
# ---------------------------------------------------------------------------

def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def iso_now() -> str:
    return utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")


def months_ago_str(months: int) -> str:
    return (utc_now() - dt.timedelta(days=int(months * 30.5))).strftime("%Y-%m-%d")


def years_ago_str(years: int) -> str:
    return (utc_now() - dt.timedelta(days=int(years * 365.25))).strftime("%Y-%m-%d")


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
    if val.startswith("tt") and len(val) >= 7:
        return val
    return None


def safe_int(val: Any) -> int | None:
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def get_season_context(now: dt.datetime | None = None) -> dict[str, Any]:
    m = (now or utc_now()).month
    if m in {11, 12}:
        return {
            "season": "winter_christmas",
            "tmdb_keywords": [TMDB_CHRISTMAS_KEYWORD_ID],
            "prompt_hint": (
                "Current season: November/December (Christmas & Winter in Poland) — strongly welcome & highlight "
                "beloved Christmas/winter family classics (Home Alone / Kevin sam w domu, Home Alone 2, Klaus, "
                "Polar Express, Arthur Christmas, Grinch, Paddington) when present in the pool!"
            ),
        }
    if m == 10:
        return {
            "season": "autumn_friendly",
            "tmdb_keywords": [],
            "prompt_hint": (
                "Current season: October (Autumn) — welcome warm, friendly-magic and lighthearted non-scary "
                "family picks (like Coco, Hotel Transylvania, Paddington, magic adventures), never real horror."
            ),
        }
    if m in {6, 7, 8}:
        return {
            "season": "summer_adventure",
            "tmdb_keywords": [],
            "prompt_hint": (
                "Current season: Summer holidays — favor outdoor adventures, nature, sports, football, "
                "travel, summer camp, and upbeat stories for 9-year-old boys."
            ),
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


def is_blocked_region(
    item: dict[str, Any],
    blocked_countries: set[str],
    blocked_languages: set[str],
) -> bool:
    """Hard unconditional blocker for Japan, Korea, and India (all movies & series)."""
    lang = (item.get("original_language") or "").lower()
    if lang and lang in blocked_languages:
        return True
    origins = {str(c).upper() for c in (item.get("origin_country") or [])}
    if origins.intersection(blocked_countries):
        return True
    # Fallback for older TMDB movie records where origin_country is empty: check sole production_country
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
            rel_dt = dt.date.fromisoformat(rdate[:10])
            age_days = (utc_now().date() - rel_dt).days
            fallback_days = int(
                q_cfg.get("digital_fallback_days_pl", 45)
                if is_polish
                else q_cfg.get("digital_fallback_days_intl", 60)
            )
            return age_days >= fallback_days
        except ValueError:
            return True
    return True


def passes_format_and_runtime(
    details: dict[str, Any],
    q_cfg: dict[str, Any],
    is_kids: bool,
    is_doc: bool = False,
) -> bool:
    kws = {str(k).lower() for k in (details.get("keywords") or [])}
    blocked_kws = {str(k).lower() for k in (q_cfg.get("blocked_format_keywords") or [])}
    if kws.intersection(blocked_kws):
        return False
    if details["type"] == "movie":
        runtime = safe_int(details.get("runtime"))
        if is_kids:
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
    block_anime: bool = True,
    allow_edu_doc: bool = False,
) -> bool:
    """Multi-layer age-9 safety gate supporting both Family/Animation and verified Nature/Science/Football Docs."""
    if details.get("adult"):
        return False
    if block_anime and is_anime(details):
        return False

    gids = {int(g) for g in (details.get("genre_ids") or [])}
    blocked_gids = {int(g) for g in (kids_cfg.get("blocked_genre_ids") or [27, 53, 80, 10749, 10763, 10764, 10766, 10767, 10768])}
    if gids.intersection(blocked_gids):
        return False

    req_key = "required_any_genre_ids_movie" if details["type"] == "movie" else "required_any_genre_ids_series"
    req_gids = {int(g) for g in (kids_cfg.get(req_key) or ([10751, 16] if details["type"] == "movie" else [10762, 10751, 16]))}
    if allow_edu_doc:
        # In the dedicated Nature/Experiments/Football catalog, allow Documentary (99) + Sports/Adventure/Sci-Fi/Family
        req_gids = req_gids.union({99, 12})
    if req_gids and not gids.intersection(req_gids):
        return False

    # Keyword safety (blocks preschool/toddler, gore, true crime, war, girly doll franchises)
    kws = {str(k).lower() for k in (details.get("keywords") or [])}
    title_low = (details.get("title") or "").lower()
    blocked_kws = {str(k).lower() for k in (kids_cfg.get("blocked_keywords") or [])}
    if kws.intersection(blocked_kws):
        return False
    for girly_brand in ("barbie", "monster high", "bratz", "polly pocket", "winx club", "my little pony", "rainbow high", "peppa pig", "świnka peppa", "cocomelon"):
        if girly_brand in title_low:
            return False

    # Multi-country European + US age certification check
    blocked_global = {c.upper() for c in (kids_cfg.get("blocked_certs_global") or [
        "PG-13", "R", "NC-17", "TV-14", "TV-MA", "15", "15+", "16", "16+", "18", "18+", "R18", "MA15+", "X", "AO"
    ])}
    certs_by_country: dict[str, list[str]] = details.get("certs_by_country") or {}
    all_certs = {c.upper() for c in (details.get("certifications") or [])}
    for c_list in certs_by_country.values():
        all_certs.update(c.upper() for c in c_list)

    if all_certs.intersection(blocked_global):
        return False

    gb_certs = {c.upper() for c in (certs_by_country.get("GB") or [])}
    us_certs = {c.upper() for c in (certs_by_country.get("US") or [])}
    if gb_certs.intersection({"12", "12A"}):
        if not (us_certs.intersection({"G", "PG"}) and (10751 in gids or (allow_edu_doc and 99 in gids))):
            return False

    return True


def format_series_status_tag(details: dict[str, Any]) -> str:
    if details["type"] != "series":
        return ""
    status = (details.get("status") or "").lower()
    stype = (details.get("series_type") or "").lower()
    seasons = safe_int(details.get("number_of_seasons")) or 0
    episodes = safe_int(details.get("number_of_episodes")) or 0

    if stype == "miniseries" or (status == "ended" and seasons == 1 and 2 <= episodes <= 10):
        ep_part = f" · {episodes} odc." if episodes else ""
        return f"[Miniserial{ep_part}]"
    if status == "ended":
        s_part = f" · {seasons} sez." if seasons else ""
        return f"[Zakończony{s_part}]"
    if status == "returning series":
        s_part = f" · {seasons} sez." if seasons else ""
        return f"[W trakcie{s_part}]"
    if status == "canceled":
        s_part = f" · {seasons} sez." if seasons else ""
        return f"[Anulowany{s_part}]"
    return ""


# ---------------------------------------------------------------------------
# Official Free IMDb Ratings Store (title.ratings.tsv.gz)
# ---------------------------------------------------------------------------

class ImdbRatingsStore:
    def __init__(self, enabled: bool = True):
        self.ratings: dict[str, tuple[float, int]] = {}
        if enabled:
            self._load()

    def _load(self) -> None:
        t0 = time.monotonic()
        try:
            log.info("Downloading official IMDb ratings dataset (title.ratings.tsv.gz)...")
            resp = requests.get(IMDB_RATINGS_URL, headers={"User-Agent": USER_AGENT}, timeout=35)
            resp.raise_for_status()
            count = 0
            with gzip.GzipFile(fileobj=io.BytesIO(resp.content)) as gz:
                next(gz, None)
                for raw_line in gz:
                    parts = raw_line.decode("utf-8", errors="ignore").rstrip("\n").split("\t")
                    if len(parts) < 3:
                        continue
                    votes = int(parts[2])
                    if votes < 20:
                        continue
                    self.ratings[parts[0]] = (float(parts[1]), votes)
                    count += 1
            log.info("Loaded %d IMDb ratings (>=20 votes) in %.1fs.", count, time.monotonic() - t0)
        except Exception as exc:
            log.warning("Could not load IMDb dataset (%s); continuing with TMDB ratings.", exc)

    def get(self, imdb_id: str | None) -> tuple[float, int] | None:
        if not imdb_id:
            return None
        return self.ratings.get(imdb_id)

    def bayesian_score(
        self,
        imdb_id: str | None,
        fallback_tmdb: float = 6.5,
        prior_mean: float = 6.6,
        min_votes_weight: int = 1200,
    ) -> float:
        entry = self.get(imdb_id)
        if not entry:
            return fallback_tmdb
        r, v = entry
        return round((v / (v + min_votes_weight)) * r + (min_votes_weight / (v + min_votes_weight)) * prior_mean, 3)


# ---------------------------------------------------------------------------
# SIMKL AUTH V2 Client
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
                data={
                    "grant_type": "refresh_token",
                    "client_id": self.client_id,
                    "refresh_token": self.refresh_token,
                },
                timeout=25,
            )
            if not resp.ok:
                raise RuntimeError(
                    f"SIMKL token refresh failed ({resp.status_code}): {resp.text}. "
                    "Re-run scripts/get_simkl_token.py and update SIMKL_REFRESH_TOKEN secret."
                )
            data = resp.json()
            self.access_token = data["access_token"]
            new_refresh = data.get("refresh_token")
            if new_refresh and new_refresh != self.refresh_token:
                self._maybe_update_github_secret("SIMKL_REFRESH_TOKEN", new_refresh)
            log.info("SIMKL access token refreshed successfully.")
        elif self.access_token:
            log.warning("Using static SIMKL_ACCESS_TOKEN without refresh_token.")
        else:
            raise RuntimeError("Missing SIMKL_REFRESH_TOKEN environment variable.")

        self.session.headers.update({
            "Authorization": f"Bearer {self.access_token}",
            "simkl-api-key": self.client_id,
        })

    @staticmethod
    def _maybe_update_github_secret(secret_name: str, secret_value: str) -> None:
        gh_pat = os.getenv("GH_SECRETS_PAT")
        repo = os.getenv("GITHUB_REPOSITORY")
        if not gh_pat or not repo:
            return
        env = os.environ.copy()
        env["GH_TOKEN"] = gh_pat
        subprocess.run(
            ["gh", "secret", "set", secret_name, "--repo", repo, "--body", secret_value],
            env=env,
            capture_output=True,
            text=True,
        )

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        q = {"client_id": self.client_id, "app-name": "nuvio-ai-catalogs", "app-version": "7.0"}
        if params:
            q.update(params)
        resp = self.session.get(f"{SIMKL_API}{path}", params=q, timeout=30)
        if resp.status_code in {204, 404}:
            return {}
        resp.raise_for_status()
        return resp.json()

    def fetch_library(self, block_anime: bool = True) -> dict[str, Any]:
        all_items: dict[str, list[dict[str, Any]]] = {"movie": [], "series": []}
        exclusion_imdb: set[str] = set()
        exclusion_tmdb: dict[str, set[int]] = {"movie": set(), "series": set()}
        plantowatch_imdb: set[str] = set()
        plantowatch_tmdb: dict[str, set[int]] = {"movie": set(), "series": set()}
        kids_memo_loved: list[str] = []
        kids_memo_disliked: list[str] = []

        excl_endpoints = [
            ("movie", "movies", "movie"),
            ("series", "shows", "show"),
            ("series", "anime", "show"),
        ]

        ratings_by_simkl: dict[int, int] = {}
        for media_type, simkl_type, item_key in excl_endpoints:
            try:
                r_data = self._get(f"/sync/ratings/{simkl_type}")
                for entry in r_data.get(simkl_type, []) or []:
                    media = entry.get(item_key) or {}
                    ids = media.get("ids") or {}
                    sid = safe_int(ids.get("simkl"))
                    rating = safe_int(entry.get("user_rating"))
                    if sid and rating is not None:
                        ratings_by_simkl[sid] = rating
                    if rating is not None and rating <= 5:
                        iid = normalize_imdb(ids.get("imdb"))
                        tid = safe_int(ids.get("tmdb"))
                        if iid:
                            exclusion_imdb.add(iid)
                        if tid:
                            exclusion_tmdb[media_type].add(tid)
            except Exception as exc:
                log.warning("Skipping SIMKL ratings/%s: %s", simkl_type, exc)

        seen_simkl: set[tuple[str, int]] = set()
        for media_type, simkl_type, item_key in excl_endpoints:
            is_anime_bucket = simkl_type == "anime"
            paths_to_try = [
                (f"/sync/all-items/{simkl_type}", {"memos": "yes"}),
                (f"/sync/all-items/{simkl_type}/notinteresting", {}),
            ]
            for path, extra_params in paths_to_try:
                try:
                    data = self._get(path, params=extra_params)
                except Exception:
                    continue

                for entry in data.get(simkl_type, []) or []:
                    media = entry.get(item_key) or {}
                    ids = media.get("ids") or {}
                    simkl_id = safe_int(ids.get("simkl"))
                    imdb_id = normalize_imdb(ids.get("imdb"))
                    tmdb_id = safe_int(ids.get("tmdb"))
                    status = (entry.get("status") or "").lower()
                    if path.endswith("/notinteresting") and not status:
                        status = "notinteresting"

                    rating = safe_int(entry.get("user_rating"))
                    if rating is None and simkl_id in ratings_by_simkl:
                        rating = ratings_by_simkl[simkl_id]

                    memo = (entry.get("memo") or "").strip()
                    memo_low = memo.lower()
                    is_kids_tagged = ("#kids" in memo_low) or ("#dzieci" in memo_low)

                    if status == "plantowatch" and (rating is None or rating > 5):
                        if imdb_id:
                            plantowatch_imdb.add(imdb_id)
                        if tmdb_id:
                            plantowatch_tmdb[media_type].add(tmdb_id)
                    else:
                        if imdb_id:
                            exclusion_imdb.add(imdb_id)
                        if tmdb_id:
                            exclusion_tmdb[media_type].add(tmdb_id)

                    title_str = media.get("title") or "Unknown"
                    if is_kids_tagged:
                        if status in {"dropped", "notinteresting"} or (rating is not None and rating <= 5):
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

                    all_items[media_type].append({
                        "type": media_type,
                        "title": title_str,
                        "year": safe_int(media.get("year")),
                        "simkl_id": simkl_id,
                        "imdb_id": imdb_id,
                        "tmdb_id": tmdb_id,
                        "status": status,
                        "rating": rating,
                        "last_watched_at": entry.get("last_watched_at") or entry.get("added_to_watchlist_at") or "",
                        "memo": memo,
                    })

        return {
            "items": all_items,
            "exclusion_imdb": exclusion_imdb,
            "exclusion_tmdb": exclusion_tmdb,
            "plantowatch_imdb": plantowatch_imdb,
            "plantowatch_tmdb": plantowatch_tmdb,
            "kids_memo_loved": sorted(set(kids_memo_loved)),
            "kids_memo_disliked": sorted(set(kids_memo_disliked)),
        }


# ---------------------------------------------------------------------------
# High-Speed Parallel & Cached TMDB Client
# ---------------------------------------------------------------------------

class TmdbClient:
    def __init__(
        self,
        api_key: str,
        language: str = "pl-PL",
        disk_cache: dict[str, Any] | None = None,
        company_cache: dict[str, int] | None = None,
        keyword_cache: dict[str, int] | None = None,
        collection_cache: dict[str, list[dict[str, Any]]] | None = None,
        creator_cache: dict[str, dict[str, Any]] | None = None,
        cache_ttl_days: int = 30,
        max_workers: int = 12,
    ):
        self.api_key = api_key
        self.language = language
        self.use_query_key = len(api_key) <= 60
        self.cache_ttl_days = cache_ttl_days
        self.max_workers = max(1, min(max_workers, 15))
        self._local = threading.local()
        self._lock = threading.Lock()
        self.disk_cache: dict[str, Any] = dict(disk_cache or {})
        self.company_cache: dict[str, int] = dict(company_cache or {})
        self.keyword_cache: dict[str, int] = dict(keyword_cache or {})
        self.collection_cache: dict[str, list[dict[str, Any]]] = dict(collection_cache or {})
        self.creator_cache: dict[str, dict[str, Any]] = dict(creator_cache or {})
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
                    retry_after = float(resp.headers.get("Retry-After") or (1.0 + attempt))
                    time.sleep(min(retry_after, 4.0))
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

    def find_tmdb_id_by_imdb(self, imdb_id: str, media_type: Literal["movie", "series"]) -> int | None:
        data = self._get(f"/find/{imdb_id}", {"external_source": "imdb_id"})
        key = "movie_results" if media_type == "movie" else "tv_results"
        results = data.get(key) or []
        return safe_int(results[0].get("id")) if results else None

    def resolve_company_ids(self, names: list[str]) -> list[int]:
        ids: list[int] = []
        for name in names:
            key = name.strip().lower()
            if not key:
                continue
            if key in self.company_cache:
                ids.append(self.company_cache[key])
                continue
            data = self._get("/search/company", {"query": name, "page": 1})
            results = data.get("results") or []
            chosen = None
            for r in results:
                if (r.get("name") or "").strip().lower() == key:
                    chosen = safe_int(r.get("id"))
                    break
            if not chosen and results:
                chosen = safe_int(results[0].get("id"))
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
            data = self._get("/search/keyword", {"query": name, "page": 1})
            results = data.get("results") or []
            chosen = None
            for r in results:
                if (r.get("name") or "").strip().lower() == key:
                    chosen = safe_int(r.get("id"))
                    break
            if not chosen and results:
                chosen = safe_int(results[0].get("id"))
            if chosen:
                self.keyword_cache[key] = chosen
                ids.append(chosen)
        return sorted(set(ids))

    def parallel_search_queries(
        self,
        media_type: Literal["movie", "series"],
        queries: list[str],
        boost: int = 9,
    ) -> list[tuple[dict[str, Any], int]]:
        """Run targeted TMDB /search queries in parallel (e.g. Ronaldinho, Lamine Yamal, Planet Earth)."""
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
            if key in self.collection_cache:
                return self.collection_cache[key]
        data = self._get(f"/collection/{collection_id}", {"language": "en-US"})
        parts = []
        for p in data.get("parts") or []:
            pid = safe_int(p.get("id"))
            if pid:
                parts.append({"id": pid, "release_date": p.get("release_date") or "9999-12-31"})
        parts.sort(key=lambda x: x["release_date"])
        with self._lock:
            self.collection_cache[key] = parts
        return parts

    def extract_creator_graph(
        self,
        media_type: Literal["movie", "series"],
        top_seeds: list[dict[str, Any]],
    ) -> tuple[list[int], list[int]]:
        ep = self._ep(media_type)
        people_counter: Counter[int] = Counter()
        kw_counter: Counter[int] = Counter()

        def _inspect(seed: dict[str, Any]) -> tuple[list[int], list[int]]:
            tid = seed.get("tmdb_id")
            if not tid and seed.get("imdb_id"):
                tid = self.find_tmdb_id_by_imdb(seed["imdb_id"], media_type)
            if not tid:
                return [], []
            ckey = f"{media_type}:{tid}"
            with self._lock:
                cached = self.creator_cache.get(ckey)
            if cached:
                return list(cached.get("people") or []), list(cached.get("kw_ids") or [])

            append = "credits,keywords" if media_type == "movie" else "keywords"
            data = self._get(f"/{ep}/{tid}", {"language": "en-US", "append_to_response": append})
            p_ids: list[int] = []
            if media_type == "movie":
                for crew in (data.get("credits") or {}).get("crew") or []:
                    if crew.get("job") == "Director" and safe_int(crew.get("id")):
                        p_ids.append(int(crew["id"]))
            else:
                for cr in data.get("created_by") or []:
                    if safe_int(cr.get("id")):
                        p_ids.append(int(cr["id"]))

            kw_block = data.get("keywords") or {}
            kw_list = kw_block.get("keywords") if media_type == "movie" else kw_block.get("results")
            k_ids = [int(k["id"]) for k in (kw_list or []) if safe_int(k.get("id"))][:8]

            with self._lock:
                self.creator_cache[ckey] = {"people": p_ids, "kw_ids": k_ids}
            return p_ids, k_ids

        with ThreadPoolExecutor(max_workers=min(self.max_workers, 8)) as ex:
            for fut in as_completed([ex.submit(_inspect, s) for s in top_seeds[:8]]):
                try:
                    pids, kids = fut.result()
                    for p in pids:
                        people_counter[p] += 1
                    for k in kids:
                        kw_counter[k] += 1
                except Exception:
                    continue

        top_people = [pid for pid, _ in people_counter.most_common(6)]
        top_kws = [kid for kid, cnt in kw_counter.most_common(10) if cnt >= 2][:6]
        if not top_kws:
            top_kws = [kid for kid, _ in kw_counter.most_common(4)]
        return top_people, top_kws

    @staticmethod
    def _extract_certs_and_digital(
        media_type: Literal["movie", "series"],
        data: dict[str, Any],
    ) -> tuple[dict[str, list[str]], list[str], bool]:
        today_str = utc_now().strftime("%Y-%m-%d")
        certs_by_country: dict[str, list[str]] = {}
        flat_certs: set[str] = set()
        has_digital = False

        if media_type == "movie":
            for country_block in (data.get("release_dates") or {}).get("results") or []:
                iso = (country_block.get("iso_3166_1") or "").upper()
                for rd in country_block.get("release_dates") or []:
                    rtype = safe_int(rd.get("type"))
                    rdate = (rd.get("release_date") or "")[:10]
                    if rtype in {4, 5, 6} and rdate and rdate <= today_str:
                        has_digital = True
                    if iso in {"US", "DE", "GB", "PL"}:
                        c = (rd.get("certification") or "").strip().upper()
                        if c:
                            certs_by_country.setdefault(iso, []).append(c)
                            flat_certs.add(c)
        else:
            has_digital = True
            for cr in (data.get("content_ratings") or {}).get("results") or []:
                iso = (cr.get("iso_3166_1") or "").upper()
                if iso in {"US", "DE", "GB", "PL"}:
                    r = (cr.get("rating") or "").strip().upper()
                    if r:
                        certs_by_country.setdefault(iso, []).append(r)
                        flat_certs.add(r)

        for iso in list(certs_by_country.keys()):
            certs_by_country[iso] = sorted(set(certs_by_country[iso]))
        return certs_by_country, sorted(flat_certs), has_digital

    @staticmethod
    def _extract_pl_providers(data: dict[str, Any]) -> list[str]:
        pl_block = ((data.get("watch/providers") or {}).get("results") or {}).get("PL") or {}
        names: list[str] = []
        seen: set[str] = set()
        for bucket in ("flatrate", "free", "ads", "rent", "buy"):
            for prov in pl_block.get(bucket) or []:
                pname = (prov.get("provider_name") or "").strip()
                if pname and pname.lower() not in seen:
                    seen.add(pname.lower())
                    names.append(pname)
        return names[:5]

    def _is_cache_fresh(self, entry: dict[str, Any]) -> bool:
        if entry.get("v") != CACHE_SCHEMA_VERSION:
            return False
        ts = entry.get("cached_at")
        if not ts:
            return False
        try:
            dt_val = dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))
            return (utc_now() - dt_val).days < self.cache_ttl_days
        except ValueError:
            return False

    def get_details(self, media_type: Literal["movie", "series"], tmdb_id: int) -> dict[str, Any] | None:
        ckey = f"{media_type}:{tmdb_id}"
        with self._lock:
            cached = self.disk_cache.get(ckey)
            if cached and self._is_cache_fresh(cached):
                self._cache_hits += 1
                cached["last_used"] = iso_now()
                return cached

        ep = self._ep(media_type)
        append = (
            "external_ids,release_dates,keywords,watch/providers"
            if media_type == "movie"
            else "external_ids,content_ratings,keywords,watch/providers"
        )
        data = self._get(f"/{ep}/{tmdb_id}", {"language": self.language, "append_to_response": append})
        if not data or not data.get("id"):
            return None

        pl_overview = (data.get("overview") or "").strip()
        has_pl_localization = bool(pl_overview)
        overview = pl_overview
        if not overview and self.language != "en-US":
            en_data = self._get(f"/{ep}/{tmdb_id}", {"language": "en-US"})
            overview = (en_data.get("overview") or "").strip()

        imdb_id = normalize_imdb(
            data.get("imdb_id") or (data.get("external_ids") or {}).get("imdb_id")
        )
        title = data.get("title") if media_type == "movie" else data.get("name")
        release_date = (data.get("release_date") if media_type == "movie" else data.get("first_air_date")) or ""
        year = release_date[:4] if len(release_date) >= 4 else ""
        genre_objs = data.get("genres") or []
        genres = [g["name"] for g in genre_objs if g.get("name")]
        genre_ids = [int(g["id"]) for g in genre_objs if g.get("id")]

        origin_country = [str(c).upper() for c in (data.get("origin_country") or []) if c]
        production_countries = [
            str(c.get("iso_3166_1")).upper()
            for c in (data.get("production_countries") or [])
            if c.get("iso_3166_1")
        ]

        kw_block = data.get("keywords") or {}
        kw_list = kw_block.get("keywords") if media_type == "movie" else kw_block.get("results")
        keywords = [str(k["name"]).lower() for k in (kw_list or []) if k.get("name")][:20]

        certs_by_country, flat_certs, has_digital = self._extract_certs_and_digital(media_type, data)
        pl_providers = self._extract_pl_providers(data)

        ep_runtimes = [safe_int(x) for x in (data.get("episode_run_time") or []) if safe_int(x)]
        runtime = (
            safe_int(data.get("runtime"))
            if media_type == "movie"
            else (ep_runtimes[0] if ep_runtimes else None)
        )
        collection_id = (
            safe_int((data.get("belongs_to_collection") or {}).get("id"))
            if media_type == "movie"
            else None
        )

        now_str = iso_now()
        parsed = {
            "v": CACHE_SCHEMA_VERSION,
            "tmdb_id": int(data["id"]),
            "imdb_id": imdb_id,
            "type": media_type,
            "title": title or "Unknown",
            "year": year,
            "release_date": release_date,
            "overview": overview[:360],
            "has_pl_localization": has_pl_localization,
            "pl_providers": pl_providers,
            "in_pl_vod": bool(pl_providers),
            "genres": genres,
            "genre_ids": genre_ids,
            "keywords": keywords,
            "origin_country": origin_country,
            "production_countries": production_countries,
            "adult": bool(data.get("adult", False)),
            "certifications": flat_certs,
            "certs_by_country": certs_by_country,
            "has_digital_release": has_digital,
            "runtime": runtime,
            "status": (data.get("status") or "").strip(),
            "series_type": (data.get("type") or "").strip() if media_type == "series" else "",
            "number_of_seasons": safe_int(data.get("number_of_seasons")) if media_type == "series" else None,
            "number_of_episodes": safe_int(data.get("number_of_episodes")) if media_type == "series" else None,
            "collection_id": collection_id,
            "vote_average": round(float(data.get("vote_average") or 0.0), 1),
            "vote_count": int(data.get("vote_count") or 0),
            "popularity": round(float(data.get("popularity") or 0.0), 1),
            "original_language": (data.get("original_language") or "").lower(),
            "poster": f"{TMDB_IMG_POSTER}{data['poster_path']}" if data.get("poster_path") else None,
            "background": f"{TMDB_IMG_BACKDROP}{data['backdrop_path']}" if data.get("backdrop_path") else None,
            "cached_at": now_str,
            "last_used": now_str,
        }
        with self._lock:
            self._cache_misses += 1
            self.disk_cache[ckey] = parsed
        return parsed

    def batch_get_details(
        self,
        media_type: Literal["movie", "series"],
        tmdb_ids: list[int],
    ) -> dict[int, dict[str, Any]]:
        unique_ids = list(dict.fromkeys(tmdb_ids))
        results: dict[int, dict[str, Any]] = {}
        if not unique_ids:
            return results

        def _fetch(tid: int) -> tuple[int, dict[str, Any] | None]:
            try:
                return tid, self.get_details(media_type, tid)
            except Exception as exc:
                log.debug("TMDB detail fetch failed for %s:%s (%s)", media_type, tid, exc)
                return tid, None

        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            futs = [ex.submit(_fetch, tid) for tid in unique_ids]
            for fut in as_completed(futs):
                tid, det = fut.result()
                if det:
                    results[tid] = det
        return results

    def parallel_endpoints(
        self,
        endpoint_specs: list[tuple[str, dict[str, Any], int, int]],
    ) -> list[tuple[dict[str, Any], int]]:
        tasks: list[tuple[str, dict[str, Any], int]] = []
        for path, base_params, pages, boost in endpoint_specs:
            for p in range(1, pages + 1):
                q = dict(base_params)
                q["page"] = p
                q.setdefault("language", self.language)
                tasks.append((path, q, boost))

        out: list[tuple[dict[str, Any], int]] = []

        def _run(path: str, q: dict[str, Any], boost: int) -> list[tuple[dict[str, Any], int]]:
            try:
                data = self._get(path, q)
                return [(item, boost) for item in (data.get("results") or [])]
            except Exception:
                return []

        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            futs = [ex.submit(_run, path, q, boost) for path, q, boost in tasks]
            for fut in as_completed(futs):
                out.extend(fut.result())
        return out

    def parallel_discover(
        self,
        media_type: Literal["movie", "series"],
        query_specs: list[tuple[dict[str, Any], int, int]],
        block_anime: bool = True,
    ) -> list[tuple[dict[str, Any], int]]:
        ep = self._ep(media_type)
        specs: list[tuple[str, dict[str, Any], int, int]] = []
        for base_params, pages, boost in query_specs:
            q = dict(base_params)
            q.setdefault("include_adult", "false")
            if block_anime:
                existing_kw = q.get("without_keywords", "")
                q["without_keywords"] = f"{existing_kw},{TMDB_ANIME_KEYWORD_ID}".strip(",")
            specs.append((f"/discover/{ep}", q, pages, boost))
        return self.parallel_endpoints(specs)

    def parallel_seed_recs(
        self,
        media_type: Literal["movie", "series"],
        seed_items: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        ep = self._ep(media_type)

        def _run(seed: dict[str, Any]) -> list[dict[str, Any]]:
            tid = seed.get("tmdb_id")
            if not tid and seed.get("imdb_id"):
                tid = self.find_tmdb_id_by_imdb(seed["imdb_id"], media_type)
            if not tid:
                return []
            try:
                data = self._get(f"/{ep}/{tid}/recommendations", {"page": 1, "language": self.language})
                return list(data.get("results") or [])
            except Exception:
                return []

        out: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            for fut in as_completed([ex.submit(_run, s) for s in seed_items]):
                out.extend(fut.result())
        return out

    def pruned_cache(self, max_entries: int = 5500) -> dict[str, Any]:
        if len(self.disk_cache) <= max_entries:
            return self.disk_cache
        ordered = sorted(
            self.disk_cache.items(),
            key=lambda kv: kv[1].get("last_used") or kv[1].get("cached_at") or "",
            reverse=True,
        )
        return dict(ordered[:max_entries])

    @staticmethod
    def compact_raw(media_type: Literal["movie", "series"], item: dict[str, Any], boost: int = 0) -> dict[str, Any]:
        rdate = (item.get("release_date") if media_type == "movie" else item.get("first_air_date")) or ""
        title = item.get("title") if media_type == "movie" else item.get("name")
        gids = [int(g) for g in (item.get("genre_ids") or [])]
        genres = [TMDB_GENRE_MAP[g] for g in gids if g in TMDB_GENRE_MAP]
        return {
            "tmdb_id": int(item["id"]),
            "title": title or "Unknown",
            "year": rdate[:4],
            "release_date": rdate,
            "genres": genres,
            "genre_ids": gids,
            "origin_country": [str(c).upper() for c in (item.get("origin_country") or []) if c],
            "vote_average": round(float(item.get("vote_average") or 0.0), 1),
            "vote_count": int(item.get("vote_count") or 0),
            "popularity": round(float(item.get("popularity") or 0.0), 1),
            "original_language": (item.get("original_language") or "").lower(),
            "overview": (item.get("overview") or "")[:190],
            "boost": boost,
        }


# ---------------------------------------------------------------------------
# Candidate Pool Builders (Adult, Adult Docs 2y, Kids, Kids Nature/Science/Football)
# ---------------------------------------------------------------------------

def build_adult_pool(
    tmdb: TmdbClient,
    media_type: Literal["movie", "series"],
    mode: Literal["new", "top5", "pop_pl"],
    polish_only: bool,
    cfg: dict[str, Any],
    seed_recs: list[dict[str, Any]],
    creator_people: list[int],
    creator_keywords: list[int],
    plantowatch_tmdb: set[int],
    blocked_languages: set[str],
    blocked_countries_hard: set[str],
    blocked_languages_hard: set[str],
    exclusion_tmdb: set[int],
    cooldown_tmdb: set[int],
    block_anime: bool = True,
    max_pool: int = 210,
) -> list[dict[str, Any]]:
    today_str = utc_now().strftime("%Y-%m-%d")
    min_date = ""
    if mode == "new":
        min_date = months_ago_str(int(cfg.get("lookback_months", 6)))
    elif mode == "top5":
        min_date = years_ago_str(int(cfg.get("lookback_years", 5)))

    min_rating = float(cfg.get("min_tmdb_rating", 6.0))
    min_votes = int(cfg.get("min_tmdb_votes_movies" if media_type == "movie" else "min_tmdb_votes_series", 20))
    excl_langs = {l.lower() for l in (cfg.get("exclude_original_languages") or [])}
    if not polish_only:
        excl_langs.update(blocked_languages)
    excl_langs.update(blocked_languages_hard)
    excl_tv_gids = {int(g) for g in (cfg.get("exclude_tv_genre_ids") or [10762, 10763, 10764, 10766, 10767])}

    date_gte = "primary_release_date.gte" if media_type == "movie" else "first_air_date.gte"
    date_lte = "primary_release_date.lte" if media_type == "movie" else "first_air_date.lte"
    without_g = ",".join(str(g) for g in excl_tv_gids) if media_type == "series" else None

    base: dict[str, Any] = {
        date_lte: today_str,
        "vote_average.gte": min_rating,
        "vote_count.gte": min_votes,
    }
    if min_date:
        base[date_gte] = min_date
    if polish_only:
        base["with_original_language"] = "pl"
    if without_g:
        base["without_genres"] = without_g

    raw_rows: list[tuple[dict[str, Any], int]] = []

    if mode == "pop_pl":
        pl_stream_base = {
            **base,
            "watch_region": "PL",
            "with_watch_monetization_types": "flatrate|free|ads|rent|buy",
            "sort_by": "popularity.desc",
        }
        specs: list[tuple[dict[str, Any], int, int]] = [(pl_stream_base, 8, 6)]
        if polish_only:
            specs.append(({**base, "sort_by": "popularity.desc"}, 6, 3))
        raw_rows.extend(tmdb.parallel_discover(media_type, specs, block_anime=block_anime))

        if not polish_only:
            ep = tmdb._ep(media_type)
            extra_eps: list[tuple[str, dict[str, Any], int, int]] = [(f"/trending/{ep}/week", {}, 4, 8)]
            if media_type == "movie":
                extra_eps.append(("/movie/popular", {"region": "PL"}, 4, 7))
            else:
                extra_eps.append(("/tv/popular", {}, 3, 5))
                extra_eps.append(("/tv/on_the_air", {}, 2, 5))
            raw_rows.extend(tmdb.parallel_endpoints(extra_eps))
    elif mode == "new":
        specs = [
            ({**base, "sort_by": "popularity.desc"}, 6, 3),
            ({**base, "sort_by": "vote_average.desc"}, 5, 3),
            ({**base, "sort_by": "primary_release_date.desc" if media_type == "movie" else "first_air_date.desc"}, 3, 2),
        ]
        if media_type == "movie":
            vod_q = {
                **base,
                "with_release_type": "4|5|6",
                "release_date.gte": min_date,
                "release_date.lte": today_str,
                "sort_by": "popularity.desc",
            }
            specs.append((vod_q, 5, 6))
        if creator_people and not polish_only:
            specs.append(({**base, "with_people": "|".join(str(p) for p in creator_people), "sort_by": "vote_average.desc"}, 2, 7))
        if creator_keywords and not polish_only:
            specs.append(({**base, "with_keywords": "|".join(str(k) for k in creator_keywords), "sort_by": "popularity.desc"}, 2, 5))
        raw_rows.extend(tmdb.parallel_discover(media_type, specs, block_anime=block_anime))
        for s_item in seed_recs:
            raw_rows.append((s_item, 6))
    else:  # top5
        specs = [
            ({**base, "sort_by": "vote_average.desc"}, 8, 4),
            ({**base, "sort_by": "popularity.desc"}, 5, 2),
        ]
        if creator_people and not polish_only:
            specs.append(({**base, "with_people": "|".join(str(p) for p in creator_people), "sort_by": "vote_average.desc"}, 2, 8))
        if creator_keywords and not polish_only:
            specs.append(({**base, "with_keywords": "|".join(str(k) for k in creator_keywords), "sort_by": "vote_average.desc"}, 2, 6))
        raw_rows.extend(tmdb.parallel_discover(media_type, specs, block_anime=block_anime))
        for s_item in seed_recs:
            raw_rows.append((s_item, 6))

    pool: dict[int, dict[str, Any]] = {}
    for item, boost in raw_rows:
        cid = safe_int(item.get("id"))
        if not cid or cid in exclusion_tmdb or cid in cooldown_tmdb or not item.get("poster_path"):
            continue
        if item.get("adult"):
            continue
        if block_anime and is_anime(item):
            continue
        if is_blocked_region(item, blocked_countries_hard, blocked_languages_hard):
            continue
        lang = (item.get("original_language") or "").lower()
        if polish_only and lang != "pl":
            continue
        if not polish_only and lang in excl_langs:
            continue
        rdate = (item.get("release_date") if media_type == "movie" else item.get("first_air_date")) or ""
        if not rdate or rdate > today_str:
            continue
        if min_date and rdate < min_date:
            continue
        v_avg = float(item.get("vote_average") or 0.0)
        v_cnt = int(item.get("vote_count") or 0)
        if v_avg < min_rating or v_cnt < min_votes:
            continue
        gids = set(item.get("genre_ids") or [])
        if media_type == "series" and gids.intersection(excl_tv_gids):
            continue
        if media_type == "movie" and 10751 in gids and 16 in gids and not polish_only:
            continue

        ptw_bonus = 8 if cid in plantowatch_tmdb else 0
        if cid in pool:
            pool[cid]["boost"] += boost
        else:
            entry = tmdb.compact_raw(media_type, item, boost + ptw_bonus)
            entry["in_ptw"] = cid in plantowatch_tmdb
            pool[cid] = entry

    if mode == "pop_pl":
        ranked = sorted(
            pool.values(),
            key=lambda x: (x["popularity"] * (1.0 + min(x["boost"], 15) * 0.06), x["vote_average"]),
            reverse=True,
        )
    elif mode == "new":
        ranked = sorted(
            pool.values(),
            key=lambda x: (x["boost"], x["release_date"][:7], x["vote_average"], x["popularity"]),
            reverse=True,
        )
    else:
        ranked = sorted(
            pool.values(),
            key=lambda x: (x["vote_average"] * 1.4 + min(x["boost"], 12) * 0.25, x["vote_count"]),
            reverse=True,
        )
    return ranked[:max_pool]


def build_adult_doc_pool(
    tmdb: TmdbClient,
    cfg: dict[str, Any],
    plantowatch_tmdb: set[int],
    blocked_languages: set[str],
    blocked_countries_hard: set[str],
    blocked_languages_hard: set[str],
    exclusion_tmdb: set[int],
    cooldown_tmdb: set[int],
    block_anime: bool = True,
    max_pool: int = 210,
) -> list[dict[str, Any]]:
    """Build pool of high-rated documentary movies released in the last 2 years (international + Polish)."""
    today_str = utc_now().strftime("%Y-%m-%d")
    min_date = years_ago_str(int(cfg.get("lookback_years", 2)))
    min_rating = float(cfg.get("min_tmdb_rating", 7.0))
    min_votes = int(cfg.get("min_tmdb_votes", 20))
    pl_min_rating = float(cfg.get("polish_min_rating", 6.4))
    pl_min_votes = int(cfg.get("polish_min_votes", 5))
    excl_langs = set(blocked_languages).union(blocked_languages_hard)

    base = {
        "with_genres": "99",
        "primary_release_date.gte": min_date,
        "primary_release_date.lte": today_str,
        "vote_average.gte": min_rating,
        "vote_count.gte": min_votes,
    }
    specs: list[tuple[dict[str, Any], int, int]] = [
        ({**base, "sort_by": "vote_average.desc"}, 6, 5),
        ({**base, "sort_by": "popularity.desc"}, 6, 4),
        ({**base, "watch_region": "PL", "with_watch_monetization_types": "flatrate|free|ads|rent|buy", "sort_by": "popularity.desc"}, 5, 7),
        # Also include high-rated Polish documentaries from last 2 years
        ({
            "with_genres": "99",
            "with_original_language": "pl",
            "primary_release_date.gte": min_date,
            "primary_release_date.lte": today_str,
            "vote_average.gte": pl_min_rating,
            "vote_count.gte": pl_min_votes,
            "sort_by": "vote_average.desc",
        }, 3, 6),
    ]
    raw_rows = tmdb.parallel_discover("movie", specs, block_anime=block_anime)
    pool: dict[int, dict[str, Any]] = {}

    for item, boost in raw_rows:
        cid = safe_int(item.get("id"))
        if not cid or cid in exclusion_tmdb or cid in cooldown_tmdb or not item.get("poster_path"):
            continue
        if item.get("adult"):
            continue
        if block_anime and is_anime(item):
            continue
        if is_blocked_region(item, blocked_countries_hard, blocked_languages_hard):
            continue
        lang = (item.get("original_language") or "").lower()
        if lang != "pl" and lang in excl_langs:
            continue
        rdate = item.get("release_date") or ""
        if not rdate or rdate < min_date or rdate > today_str:
            continue
        v_avg = float(item.get("vote_average") or 0.0)
        v_cnt = int(item.get("vote_count") or 0)
        if lang == "pl":
            if v_avg < pl_min_rating or v_cnt < pl_min_votes:
                continue
        else:
            if v_avg < min_rating or v_cnt < min_votes:
                continue
        if 99 not in set(item.get("genre_ids") or []):
            continue

        ptw_bonus = 8 if cid in plantowatch_tmdb else 0
        if cid in pool:
            pool[cid]["boost"] += boost
        else:
            entry = tmdb.compact_raw("movie", item, boost + ptw_bonus)
            entry["in_ptw"] = cid in plantowatch_tmdb
            pool[cid] = entry

    ranked = sorted(
        pool.values(),
        key=lambda x: (x["vote_average"] * 1.4 + min(x["boost"], 12) * 0.2, x["vote_count"]),
        reverse=True,
    )
    return ranked[:max_pool]


def build_kids_pool(
    tmdb: TmdbClient,
    media_type: Literal["movie", "series"],
    mode: Literal["new", "top", "pop_pl"],
    kids_cfg: dict[str, Any],
    studio_ids: list[int],
    season_ctx: dict[str, Any],
    blocked_countries_hard: set[str],
    blocked_languages_hard: set[str],
    exclusion_tmdb: set[int],
    cooldown_tmdb: set[int],
    block_anime: bool = True,
    max_pool: int = 230,
) -> list[dict[str, Any]]:
    today_str = utc_now().strftime("%Y-%m-%d")
    min_date = ""
    if mode == "new":
        min_date = months_ago_str(int(kids_cfg.get("new_lookback_months", 6)))
    elif mode == "top":
        min_date = f"{int(kids_cfg.get('top_min_year', 1980))}-01-01"

    min_rating_key = {"new": "min_tmdb_rating_new", "top": "min_tmdb_rating_top", "pop_pl": "min_tmdb_rating_pop"}[mode]
    min_rating = float(kids_cfg.get(min_rating_key, 6.0))
    votes_suffix = {"new": "new", "top": "top", "pop_pl": "pop"}[mode]
    min_votes = int(kids_cfg.get(f"min_tmdb_votes_{'movies' if media_type == 'movie' else 'series'}_{votes_suffix}", 20))
    pl_min_votes = int(kids_cfg.get("polish_min_votes", 2))
    blocked_gids = {int(g) for g in (kids_cfg.get("blocked_genre_ids") or [27, 53, 80, 10749, 10763, 10764, 10766, 10767, 10768])}
    without_g = ",".join(str(g) for g in sorted(blocked_gids))

    date_gte = "primary_release_date.gte" if media_type == "movie" else "first_air_date.gte"
    date_lte = "primary_release_date.lte" if media_type == "movie" else "first_air_date.lte"

    base_common: dict[str, Any] = {
        date_lte: today_str,
        "without_genres": without_g,
        "vote_average.gte": min_rating,
    }
    if min_date:
        base_common[date_gte] = min_date

    pl_watch = {"watch_region": "PL", "with_watch_monetization_types": "flatrate|free|ads|rent|buy"}
    specs: list[tuple[dict[str, Any], int, int]] = []
    raw_rows: list[tuple[dict[str, Any], int]] = []

    if mode == "pop_pl":
        gen_genres = ["10751", "16"] if media_type == "movie" else ["10762", "10751", "16"]
        for gq in gen_genres:
            q = {**base_common, **pl_watch, "with_genres": gq, "vote_count.gte": min_votes, "sort_by": "popularity.desc"}
            if media_type == "movie":
                q["certification_country"] = "US"
                q["certification.lte"] = kids_cfg.get("max_us_movie_cert", "PG")
            specs.append((q, 6, 7))
            q2 = {**base_common, "with_genres": gq, "vote_count.gte": min_votes, "sort_by": "popularity.desc"}
            if media_type == "movie":
                q2["certification_country"] = "US"
                q2["certification.lte"] = kids_cfg.get("max_us_movie_cert", "PG")
            specs.append((q2, 3, 4))

        if kids_cfg.get("enable_seasonality", True) and season_ctx.get("tmdb_keywords") and media_type == "movie":
            sq = {
                **base_common,
                "with_genres": "10751",
                "with_keywords": "|".join(season_ctx["tmdb_keywords"]),
                "vote_count.gte": 100,
                "certification_country": "US",
                "certification.lte": "PG",
                "sort_by": "popularity.desc",
            }
            specs.append((sq, 2, 10))

        pl_genres = "10751|16" if media_type == "movie" else "10762|10751|16"
        specs.append((
            {**base_common, **pl_watch, "with_original_language": "pl", "with_genres": pl_genres,
             "vote_average.gte": max(5.4, min_rating - 0.6), "vote_count.gte": pl_min_votes, "sort_by": "popularity.desc"},
            3, 8
        ))
        raw_rows.extend(tmdb.parallel_discover(media_type, specs, block_anime=block_anime))

        ep = tmdb._ep(media_type)
        extra_eps: list[tuple[str, dict[str, Any], int, int]] = [(f"/trending/{ep}/week", {}, 4, 8)]
        if media_type == "movie":
            extra_eps.append(("/movie/popular", {"region": "PL"}, 4, 7))
        raw_rows.extend(tmdb.parallel_endpoints(extra_eps))
    else:
        if studio_ids:
            studio_param = "|".join(str(s) for s in studio_ids)
            st_base = {**base_common, "with_companies": studio_param, "vote_count.gte": max(5, min_votes // 3)}
            if media_type == "movie":
                st_base["certification_country"] = "US"
                st_base["certification.lte"] = kids_cfg.get("max_us_movie_cert", "PG")
            specs.append(({**st_base, **pl_watch, "sort_by": "vote_average.desc"}, 4, 10))
            specs.append(({**st_base, "sort_by": "vote_average.desc"}, 3, 7))
            specs.append(({**st_base, "sort_by": "popularity.desc"}, 2, 5))

        pl_genres = "10751|16" if media_type == "movie" else "10762|10751|16"
        pl_base = {
            **base_common,
            "with_original_language": "pl",
            "with_genres": pl_genres,
            "vote_average.gte": max(5.2, min_rating - 0.8),
            "vote_count.gte": pl_min_votes,
        }
        specs.append(({**pl_base, "sort_by": "popularity.desc"}, 3, 8))
        specs.append(({**pl_base, "sort_by": "vote_average.desc"}, 3, 8))

        gen_genres = ["10751", "16"] if media_type == "movie" else ["10762", "10751", "16"]
        for gq in gen_genres:
            g_base = {**base_common, "with_genres": gq, "vote_count.gte": min_votes}
            if media_type == "movie":
                g_base["certification_country"] = "US"
                g_base["certification.lte"] = kids_cfg.get("max_us_movie_cert", "PG")
            specs.append(({**g_base, **pl_watch, "sort_by": "vote_average.desc"}, 4, 6))
            specs.append(({**g_base, **pl_watch, "sort_by": "popularity.desc"}, 4, 5))
            specs.append(({**g_base, "sort_by": "vote_average.desc"}, 3, 2))

        raw_rows.extend(tmdb.parallel_discover(media_type, specs, block_anime=block_anime))

    req_gids = {10751, 16} if media_type == "movie" else {10762, 10751, 16}
    pool: dict[int, dict[str, Any]] = {}

    for item, boost in raw_rows:
        cid = safe_int(item.get("id"))
        if not cid or cid in exclusion_tmdb or cid in cooldown_tmdb or not item.get("poster_path"):
            continue
        if item.get("adult"):
            continue
        if block_anime and is_anime(item):
            continue
        if is_blocked_region(item, blocked_countries_hard, blocked_languages_hard):
            continue
        gids = set(item.get("genre_ids") or [])
        if gids.intersection(blocked_gids) or not gids.intersection(req_gids):
            continue
        rdate = (item.get("release_date") if media_type == "movie" else item.get("first_air_date")) or ""
        if not rdate or rdate > today_str:
            continue
        if min_date and rdate < min_date:
            continue
        lang = (item.get("original_language") or "").lower()
        v_avg = float(item.get("vote_average") or 0.0)
        v_cnt = int(item.get("vote_count") or 0)
        if lang == "pl":
            if v_avg < max(5.2, min_rating - 0.8) or v_cnt < pl_min_votes:
                continue
        else:
            if v_avg < min_rating or v_cnt < max(5, min_votes // 3):
                continue

        if cid in pool:
            pool[cid]["boost"] += boost
        else:
            pool[cid] = tmdb.compact_raw(media_type, item, boost)

    if mode == "pop_pl":
        ranked = sorted(
            pool.values(),
            key=lambda x: (x["popularity"] * (1.0 + min(x["boost"], 18) * 0.05), x["vote_average"]),
            reverse=True,
        )
    elif mode == "new":
        ranked = sorted(
            pool.values(),
            key=lambda x: (x["boost"] >= 6, x["vote_average"], x["popularity"]),
            reverse=True,
        )
    else:
        ranked = sorted(
            pool.values(),
            key=lambda x: (x["vote_average"] * 1.3 + min(x["boost"], 16) * 0.15, x["vote_count"]),
            reverse=True,
        )
    return ranked[:max_pool]


def build_kids_edu_sport_pool(
    tmdb: TmdbClient,
    media_type: Literal["movie", "series"],
    kids_cfg: dict[str, Any],
    edu_kw_ids: list[int],
    studio_ids: list[int],
    blocked_countries_hard: set[str],
    blocked_languages_hard: set[str],
    exclusion_tmdb: set[int],
    cooldown_tmdb: set[int],
    block_anime: bool = True,
    max_pool: int = 230,
) -> list[dict[str, Any]]:
    """Build dedicated Nature, Science/Experiments & Football/Footballers pool for 9-year-old boys."""
    today_str = utc_now().strftime("%Y-%m-%d")
    min_date = f"{int(kids_cfg.get('edu_sport_min_year', 1995))}-01-01"
    min_rating = float(kids_cfg.get("min_tmdb_rating_edu_sport", 6.3))
    min_votes = int(kids_cfg.get(f"min_tmdb_votes_{'movies' if media_type == 'movie' else 'series'}_edu_sport", 8))
    blocked_gids = {int(g) for g in (kids_cfg.get("blocked_genre_ids") or [27, 53, 80, 10749, 10763, 10764, 10766, 10767, 10768])}
    without_g = ",".join(str(g) for g in sorted(blocked_gids))

    date_gte = "primary_release_date.gte" if media_type == "movie" else "first_air_date.gte"
    date_lte = "primary_release_date.lte" if media_type == "movie" else "first_air_date.lte"
    pl_watch = {"watch_region": "PL", "with_watch_monetization_types": "flatrate|free|ads|rent|buy"}

    base = {
        date_gte: min_date,
        date_lte: today_str,
        "without_genres": without_g,
        "vote_average.gte": min_rating,
    }
    specs: list[tuple[dict[str, Any], int, int]] = []

    # 1. Nature / Science / Experiments / Football keyword discover (Documentary + Family/Kids)
    if edu_kw_ids:
        kw_param = "|".join(str(k) for k in edu_kw_ids)
        specs.append(({**base, **pl_watch, "with_genres": "99", "with_keywords": kw_param, "vote_count.gte": min_votes, "sort_by": "popularity.desc"}, 4, 9))
        specs.append(({**base, "with_genres": "99", "with_keywords": kw_param, "vote_count.gte": min_votes, "sort_by": "vote_average.desc"}, 4, 8))
        fam_g = "10751|16" if media_type == "movie" else "10762|10751|16"
        specs.append(({**base, "with_genres": fam_g, "with_keywords": kw_param, "vote_count.gte": min_votes, "sort_by": "vote_average.desc"}, 4, 7))
        # Polish nature/science/football docs
        specs.append(({
            **base, "with_original_language": "pl", "with_genres": "99|10751", "with_keywords": kw_param,
            "vote_average.gte": 5.5, "vote_count.gte": 2, "sort_by": "popularity.desc"
        }, 2, 9))

    # 2. Disneynature / BBC Natural History / National Geographic studios
    if studio_ids:
        st_param = "|".join(str(s) for s in studio_ids)
        specs.append(({**base, "with_genres": "99", "with_companies": st_param, "vote_count.gte": 5, "sort_by": "vote_average.desc"}, 3, 9))

    raw_rows = tmdb.parallel_discover(media_type, specs, block_anime=block_anime)

    # 3. Targeted search for famous footballers (Ronaldinho, Lamine Yamal, Messi, Lewandowski...) & iconic edu shows
    special_queries = list(kids_cfg.get("kids_special_queries") or [])
    if special_queries:
        raw_rows.extend(tmdb.parallel_search_queries(media_type, special_queries, boost=11))

    allowed_any = {99, 10751, 16, 12} if media_type == "movie" else {99, 10762, 10751, 16, 12}
    pool: dict[int, dict[str, Any]] = {}

    for item, boost in raw_rows:
        cid = safe_int(item.get("id"))
        if not cid or cid in exclusion_tmdb or cid in cooldown_tmdb or not item.get("poster_path"):
            continue
        if item.get("adult"):
            continue
        if block_anime and is_anime(item):
            continue
        if is_blocked_region(item, blocked_countries_hard, blocked_languages_hard):
            continue
        gids = set(item.get("genre_ids") or [])
        if gids.intersection(blocked_gids) or not gids.intersection(allowed_any):
            continue
        rdate = (item.get("release_date") if media_type == "movie" else item.get("first_air_date")) or ""
        if not rdate or rdate > today_str:
            continue
        # Allow targeted footballer/iconic hits (boost >= 11) even with lower vote counts (e.g. brand new Yamal doc)
        v_avg = float(item.get("vote_average") or 0.0)
        v_cnt = int(item.get("vote_count") or 0)
        if boost >= 11:
            if v_cnt >= 10 and v_avg < 5.5:
                continue
        else:
            if rdate < min_date:
                continue
            if (item.get("original_language") or "").lower() == "pl":
                if v_avg < 5.5 or v_cnt < 2:
                    continue
            else:
                if v_avg < min_rating or v_cnt < min_votes:
                    continue

        if cid in pool:
            pool[cid]["boost"] += boost
        else:
            pool[cid] = tmdb.compact_raw(media_type, item, boost)

    ranked = sorted(
        pool.values(),
        key=lambda x: (x["boost"] >= 10, x["vote_average"] + min(x["boost"], 18) * 0.12, x["popularity"]),
        reverse=True,
    )
    return ranked[:max_pool]


# ---------------------------------------------------------------------------
# Feedback Loop Reconciliation
# ---------------------------------------------------------------------------

def reconcile_feedback(
    memory: dict[str, Any],
    library: dict[str, Any],
    stale_after_days: int,
    cooldown_days: int,
) -> dict[str, Any]:
    now = utc_now()
    status_by_imdb: dict[str, dict[str, Any]] = {}
    for mtype in ("movie", "series"):
        for item in library["items"][mtype]:
            if item.get("imdb_id"):
                status_by_imdb[item["imdb_id"]] = item

    cooldown: dict[str, str] = {}
    for imdb_id, exp_str in (memory.get("cooldown") or {}).items():
        try:
            exp_dt = dt.datetime.fromisoformat(exp_str.replace("Z", "+00:00"))
            if exp_dt > now:
                cooldown[imdb_id] = exp_str
        except ValueError:
            continue

    hits: list[dict[str, Any]] = list((memory.get("feedback_log") or {}).get("hits") or [])
    misses: list[dict[str, Any]] = list((memory.get("feedback_log") or {}).get("misses") or [])
    hit_ids = {h["imdb_id"] for h in hits}
    miss_ids = {m["imdb_id"] for m in misses}

    shown_history: dict[str, dict[str, Any]] = dict(memory.get("shown_history") or {})
    to_remove: list[str] = []

    for imdb_id, rec in shown_history.items():
        simkl_item = status_by_imdb.get(imdb_id)
        if simkl_item:
            st = simkl_item["status"]
            rating = simkl_item.get("rating")
            is_kids_cat = "kids" in (rec.get("catalog") or "")
            if st in {"dropped", "notinteresting"} or (rating is not None and rating <= 5):
                if not is_kids_cat and imdb_id not in miss_ids:
                    misses.append({
                        "imdb_id": imdb_id, "title": simkl_item["title"],
                        "type": simkl_item["type"], "rating": rating,
                        "status": st, "recorded_at": iso_now(),
                    })
                    miss_ids.add(imdb_id)
                to_remove.append(imdb_id)
                continue
            elif st in {"completed", "watching"} and (rating is None or rating >= 7):
                if not is_kids_cat and imdb_id not in hit_ids:
                    hits.append({
                        "imdb_id": imdb_id, "title": simkl_item["title"],
                        "type": simkl_item["type"], "rating": rating,
                        "status": st, "recorded_at": iso_now(),
                    })
                    hit_ids.add(imdb_id)
                to_remove.append(imdb_id)
                continue
            elif st == "plantowatch":
                continue

        first_seen_str = rec.get("first_seen")
        if first_seen_str:
            try:
                first_seen = dt.datetime.fromisoformat(first_seen_str.replace("Z", "+00:00"))
                if (now - first_seen).days >= stale_after_days:
                    exp = (now + dt.timedelta(days=cooldown_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
                    cooldown[imdb_id] = exp
                    to_remove.append(imdb_id)
            except ValueError:
                pass

    for imdb_id in to_remove:
        shown_history.pop(imdb_id, None)

    memory["shown_history"] = shown_history
    memory["cooldown"] = cooldown
    memory["feedback_log"] = {"hits": hits[-40:], "misses": misses[-40:]}
    log.info(
        "Feedback reconciled: %d hits, %d misses, %d cooldown.",
        len(memory["feedback_log"]["hits"]),
        len(memory["feedback_log"]["misses"]),
        len(cooldown),
    )
    return memory


# ---------------------------------------------------------------------------
# Crash-Proof Gemini Curator
# ---------------------------------------------------------------------------

class GeminiCurator:
    def __init__(
        self,
        api_key: str,
        models: list[str],
        reason_language: str = "Polish",
        hero_count: int = 20,
        call_delay_sec: float = 1.5,
        max_rounds: int = 3,
        model_cooldown_sec: float = 45.0,
    ):
        self.client = genai.Client(api_key=api_key)
        self.reason_language = reason_language
        self.hero_count = hero_count
        self.call_delay_sec = max(0.0, call_delay_sec)
        self.max_rounds = max(1, max_rounds)
        self.model_cooldown_sec = max(5.0, model_cooldown_sec)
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
            cooling = sorted(
                [m for m in self.models if self._cooldown_until.get(m, 0.0) > now],
                key=lambda m: self._cooldown_until[m],
            )
            return ready + cooling

    def _mark_cooldown(self, model_name: str, extra_sec: float = 0.0) -> None:
        with self._lock:
            self._cooldown_until[model_name] = time.monotonic() + self.model_cooldown_sec + extra_sec

    def _clear_cooldown(self, model_name: str) -> None:
        with self._lock:
            self._cooldown_until.pop(model_name, None)

    def _pace(self) -> None:
        if self.call_delay_sec <= 0:
            return
        with self._lock:
            elapsed = time.monotonic() - self._last_call_ts
            wait = self.call_delay_sec - elapsed
            if wait > 0:
                time.sleep(wait)
            self._last_call_ts = time.monotonic()

    def _generate_structured(self, prompt: str, schema: type[BaseModel], temperature: float = 0.55) -> Any:
        last_err: Exception | None = None
        round_waits = [0.0, 12.0, 28.0, 45.0]

        for round_idx in range(self.max_rounds):
            if round_idx > 0:
                base_w = round_waits[min(round_idx, len(round_waits) - 1)]
                jitter = random.uniform(1.0, 4.0)
                log.warning("Gemini round %d/%d: backing off %.1fs...", round_idx + 1, self.max_rounds, base_w + jitter)
                time.sleep(base_w + jitter)

            for model_name in self._ordered_available_models():
                self._pace()
                try:
                    log.info("Calling Gemini model: %s (round %d/%d)", model_name, round_idx + 1, self.max_rounds)
                    resp = self.client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=schema,
                            temperature=temperature,
                        ),
                    )
                    parsed = schema.model_validate_json(resp.text)
                    self._clear_cooldown(model_name)
                    return parsed
                except Exception as exc:
                    err_str = str(exc)
                    last_err = exc
                    is_429 = "429" in err_str or "RESOURCE_EXHAUSTED" in err_str
                    is_503 = "503" in err_str or "UNAVAILABLE" in err_str or "500" in err_str
                    if is_429:
                        self._mark_cooldown(model_name, extra_sec=20.0)
                        log.warning("Model %s hit 429; cooling down and trying next...", model_name)
                        time.sleep(2.5 + random.uniform(0.5, 1.5))
                    elif is_503:
                        self._mark_cooldown(model_name)
                        log.warning("Model %s hit 503 high demand; cooling down %.0fs...", model_name, self.model_cooldown_sec)
                        time.sleep(1.5 + random.uniform(0.3, 1.2))
                    else:
                        log.warning("Model %s error (%s); trying next...", model_name, err_str[:160])
                        time.sleep(1.0)

        raise RuntimeError(f"All Gemini models failed after {self.max_rounds} rounds. Last error: {last_err}")

    def update_taste_profile(
        self,
        previous_profile: str,
        positives: list[dict[str, Any]],
        negatives: list[dict[str, Any]],
        feedback_log: dict[str, Any],
    ) -> TasteProfileResponse:
        pos_lines = [
            f"- {x['title']} ({x.get('year') or '?'}) [{x['type']}]"
            + (f" {x['rating']}/10" if x.get("rating") else f" ({x['status']})")
            + (f" | {x['memo']}" if x.get("memo") else "")
            for x in positives[:60]
        ]
        neg_lines = [
            f"- {x['title']} ({x.get('year') or '?'}) [{x['type']}] {x['status']}"
            + (f" {x['rating']}/10" if x.get("rating") else "")
            for x in negatives[:40]
        ]
        hit_lines = [f"- {h['title']} ({h['type']}) -> {h['status']} {h.get('rating')}" for h in (feedback_log.get("hits") or [])[-20:]]
        miss_lines = [f"- {m['title']} ({m['type']}) -> {m['status']} {m.get('rating')}" for m in (feedback_log.get("misses") or [])[-20:]]

        prompt = f"""Analyze this adult viewer's watch history, negative signals, and past feedback.
Hard dislikes: ZERO Anime, ZERO movies/series from Japan, South Korea, or India.
Write the summary and traits in {self.reason_language}. Be concrete (pacing, atmosphere, sub-genres, realism, dealbreakers).

PREVIOUS PROFILE:
{previous_profile or "(None yet)"}

POSITIVES:
{chr(10).join(pos_lines) or "(None)"}

NEGATIVES (Dropped, Not Interesting & 1-5/10):
{chr(10).join(neg_lines) or "(None)"}

HITS:
{chr(10).join(hit_lines) or "(None)"}

MISSES:
{chr(10).join(miss_lines) or "(None)"}
"""
        try:
            res = self._generate_structured(prompt, TasteProfileResponse, temperature=0.4)
            self.ai_ok_count += 1
            return res
        except Exception as exc:
            self.ai_fallback_count += 1
            log.warning("Taste profile update fell back to cached profile: %s", exc)
            return TasteProfileResponse(
                summary=previous_profile or "Profil bazujący na Twojej historii SIMKL (tymczasowy fallback podczas przeciążenia Gemini).",
                preferred_traits=["Dopasowane do historii SIMKL"],
                avoid_traits=["Anime", "Japonia", "Korea", "Indie", "Odrzucone w SIMKL"],
            )

    def curate_adult_fast(
        self,
        catalog_label: str,
        media_type: Literal["movie", "series"],
        is_polish: bool,
        mode: Literal["new", "top5", "pop_pl", "doc_2y"],
        taste_profile: TasteProfileResponse,
        candidates: list[dict[str, Any]],
        target_size: int,
    ) -> FastCatalogCuration:
        if not candidates:
            return FastCatalogCuration(hero_picks=[], ranked_ids=[], reject_ids=[])

        compact = [
            {
                "id": c["tmdb_id"],
                "t": c["title"],
                "y": c["year"],
                "g": c["genres"][:3],
                "r": c["vote_average"],
                "ptw": bool(c.get("in_ptw")),
                "o": c["overview"][:120],
            }
            for c in candidates[:150]
        ]
        hero_n = min(self.hero_count, len(compact))
        tail_n = max(0, min(target_size - hero_n, len(compact) - hero_n))
        mode_desc = {
            "new": "NEW RELEASES (LAST 6 MONTHS, VOD/HD)",
            "top5": "TOP RATED (LAST 5 YEARS)",
            "pop_pl": "TRENDING & POPULAR RIGHT NOW IN POLAND",
            "doc_2y": "HIGH-RATED DOCUMENTARY FILMS RELEASED IN THE LAST 2 YEARS (science, sports, crime/mystery, society, history, nature — NO concerts/making-of)",
        }[mode]

        prompt = f"""Curate the catalog "{catalog_label}" ({'Polish' if is_polish else 'International'} {mode_desc} {'MOVIES' if media_type == 'movie' else 'TV SERIES'}).

TASTE PROFILE:
{taste_profile.summary}
Preferred: {", ".join(taste_profile.preferred_traits)}
Avoid: {", ".join(taste_profile.avoid_traits)}
HARD RULE: NEVER include Anime or ANY title from Japan, South Korea, or India — put them into `reject_ids`.
BONUS: Items with `"ptw": true` are on the viewer's Plan-to-Watch list — boost them if they fit!

CANDIDATE POOL (use exact `id` values):
{json.dumps(compact, ensure_ascii=False)}

TASK:
1. `hero_picks`: Select and rank the TOP {hero_n} best-fitting titles with a sharp 1-sentence reason in {self.reason_language} (<=140 chars).
2. `ranked_ids`: Return up to {tail_n} additional good-fitting `id` integers from the pool, ordered best to worst (no duplicates with hero_picks).
3. `reject_ids`: List `id` integers from the pool that are from Japan/Korea/India, Anime, clash with dealbreakers, or are filler.
"""
        try:
            res = self._generate_structured(prompt, FastCatalogCuration, temperature=0.55)
            self.ai_ok_count += 1
            return res
        except Exception as exc:
            self.ai_fallback_count += 1
            log.warning("Gemini failed for [%s] (%s) — using deterministic fallback!", catalog_label, exc)
            return FastCatalogCuration(hero_picks=[], ranked_ids=[], reject_ids=[])

    def curate_kids_fast(
        self,
        catalog_label: str,
        media_type: Literal["movie", "series"],
        mode: Literal["new", "top", "pop_pl", "edu_sport"],
        kids_cfg: dict[str, Any],
        kids_loved: list[str],
        kids_disliked: list[str],
        season_ctx: dict[str, Any],
        candidates: list[dict[str, Any]],
        target_size: int,
    ) -> FastCatalogCuration:
        if not candidates:
            return FastCatalogCuration(hero_picks=[], ranked_ids=[], reject_ids=[])

        compact = [
            {
                "id": c["tmdb_id"],
                "t": c["title"],
                "y": c["year"],
                "l": c["original_language"],
                "g": c["genres"][:3],
                "r": c["vote_average"],
                "o": c["overview"][:120],
            }
            for c in candidates[:160]
        ]
        age = int(kids_cfg.get("target_age", 9))
        guidance = kids_cfg.get("kids_style_guidance") or "Calm, wise, educational productions for 9-year-old boys."
        hero_n = min(self.hero_count, len(compact))
        tail_n = max(0, min(target_size - hero_n, len(compact) - hero_n))
        mode_hint = {
            "new": "NEW RELEASES (LAST 6 MONTHS) FOR 9-YEAR-OLD BOYS",
            "top": "ALL-TIME TOP RATED FOR 9-YEAR-OLD BOYS",
            "pop_pl": "POPULAR RIGHT NOW IN POLAND FOR 9-YEAR-OLD BOYS (include beloved family classics when in pool)",
            "edu_sport": (
                "NATURE, SCIENCE EXPERIMENTS & FOOTBALL / FAMOUS FOOTBALLERS (Ronaldinho, Lamine Yamal, Messi, "
                "Lewandowski, Ronaldo, Pelé, Planet Earth, Our Planet, Prehistoric Planet, MythBusters, Brain Games, "
                "Było sobie życie, LEGO, space/robots/dinosaurs) — strictly age-appropriate for 9-year-old boys! "
                "REJECT any true crime, dark history, war, politics, or adult-oriented documentaries!"
            ),
        }[mode]
        season_line = f"\nSEASONALITY: {season_ctx['prompt_hint']}" if (season_ctx.get("prompt_hint") and mode != "edu_sport") else ""
        loved_line = f"\nBOYS LOVED TITLES: {', '.join(kids_loved[:25])}" if kids_loved else ""
        disliked_line = f"\nBOYS DISLIKED TITLES: {', '.join(kids_disliked[:25])}" if kids_disliked else ""

        prompt = f"""Curate the kid-safe catalog "{catalog_label}" ({mode_hint}, {'MOVIES' if media_type == 'movie' else 'TV SERIES'} for {age}-year-old BOYS in Poland).

GUIDELINES (STRICT):
- {guidance}{season_line}{loved_line}{disliked_line}
- Prioritize calm, inspiring, smart, boy-friendly picks (adventure, football, nature, experiments, space, robots, Pixar/Disney/DreamWorks/Aardman/Laika/Cartoon Saloon, AND Polish hits `l == "pl"`).
- Put ALL titles from Japan/Korea/India, ALL Anime, overly girly princess/doll/fashion titles (Barbie, Winx, Bratz, My Little Pony, Monster High), toddler shows (2-5yo), brainrot cartoons, and scary/violent/mature titles into `reject_ids`!

CANDIDATE POOL (use exact `id` values):
{json.dumps(compact, ensure_ascii=False)}

TASK:
1. `hero_picks`: Select and rank the TOP {hero_n} safe, exciting picks for 9-year-old boys with a warm 1-sentence reason in {self.reason_language} (<=140 chars).
2. `ranked_ids`: Return up to {tail_n} additional strong, safe `id` integers from the pool ordered best to worst (no duplicates with hero_picks).
3. `reject_ids`: List all `id` integers from the pool that violate any rule above.
"""
        try:
            res = self._generate_structured(prompt, FastCatalogCuration, temperature=0.5)
            self.ai_ok_count += 1
            return res
        except Exception as exc:
            self.ai_fallback_count += 1
            log.warning("Gemini failed for kids [%s] (%s) — using deterministic age-safe fallback!", catalog_label, exc)
            return FastCatalogCuration(hero_picks=[], ranked_ids=[], reject_ids=[])


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

def build_stremio_meta(
    details: dict[str, Any],
    imdb_store: ImdbRatingsStore,
    reason: str = "",
    in_ptw: bool = False,
    show_pl_providers: bool = False,
) -> dict[str, Any]:
    overview = details.get("overview") or ""
    header_bits: list[str] = []
    if in_ptw:
        header_bits.append("📌 Z Twojej listy Do Obejrzenia")
    status_tag = format_series_status_tag(details)
    if status_tag:
        header_bits.append(status_tag)
    if show_pl_providers and details.get("pl_providers"):
        header_bits.append(f"📺 PL: {', '.join(details['pl_providers'][:3])}")

    lines: list[str] = []
    if reason.strip():
        lines.append(f"✨ AI Pick: {reason.strip()}")
    if header_bits:
        lines.append(" · ".join(header_bits))
    if overview:
        lines.append(overview)

    imdb_entry = imdb_store.get(details["imdb_id"])
    rating_str = str(imdb_entry[0]) if imdb_entry else (str(details["vote_average"]) if details.get("vote_average") else None)

    meta: dict[str, Any] = {
        "id": details["imdb_id"],
        "type": details["type"],
        "name": details["title"],
        "posterShape": "poster",
        "description": "\n\n".join(lines).strip(),
    }
    if details.get("poster"):
        meta["poster"] = details["poster"]
    if details.get("background"):
        meta["background"] = details["background"]
    if details.get("year"):
        meta["releaseInfo"] = str(details["year"])
    if rating_str:
        meta["imdbRating"] = rating_str
    if details.get("genres"):
        meta["genres"] = details["genres"]
    return meta


def is_unwatched_sequel(
    details: dict[str, Any],
    tmdb: TmdbClient,
    exclusion_tmdb_movies: set[int],
) -> bool:
    cid = details.get("collection_id")
    if details["type"] != "movie" or not cid:
        return False
    parts = tmdb.get_collection_parts(cid)
    if len(parts) < 2:
        return False
    first_part_id = parts[0]["id"]
    if details["tmdb_id"] == first_part_id:
        return False
    return first_part_id not in exclusion_tmdb_movies


def assemble_catalog(
    media_type: Literal["movie", "series"],
    mode: str,
    is_polish: bool,
    is_kids: bool,
    candidates: list[dict[str, Any]],
    curation: FastCatalogCuration,
    details_map: dict[int, dict[str, Any]],
    tmdb: TmdbClient,
    imdb_store: ImdbRatingsStore,
    q_cfg: dict[str, Any],
    kids_cfg: dict[str, Any],
    blocked_countries_hard: set[str],
    blocked_languages_hard: set[str],
    exclusion_imdb: set[str],
    exclusion_tmdb: set[int],
    exclusion_tmdb_movies: set[int],
    cooldown_imdb: set[str],
    plantowatch_imdb: set[str],
    dedup_against_imdb: set[str] | None,
    target_size: int,
    block_anime: bool = True,
) -> list[dict[str, Any]]:
    reject_set = set(curation.reject_ids or [])
    reason_by_tid: dict[int, str] = {}
    base_rank_tids: list[int] = []
    seen_tids: set[int] = set()

    for hp in curation.hero_picks:
        if hp.tmdb_id in reject_set or hp.tmdb_id in seen_tids:
            continue
        seen_tids.add(hp.tmdb_id)
        reason_by_tid[hp.tmdb_id] = hp.reason
        base_rank_tids.append(hp.tmdb_id)

    for tid in curation.ranked_ids:
        if tid in reject_set or tid in seen_tids:
            continue
        seen_tids.add(tid)
        base_rank_tids.append(tid)

    is_doc_mode = mode == "doc_2y"
    is_kids_edu_sport = is_kids and mode == "edu_sport"

    fallback_cands = [c for c in candidates if c["tmdb_id"] not in reject_set and c["tmdb_id"] not in seen_tids]
    prior_m = 150 if (is_polish or is_kids or is_doc_mode) else 1200

    def _fallback_key(c: dict[str, Any]) -> tuple[float, float]:
        det = details_map.get(c["tmdb_id"])
        iid = det.get("imdb_id") if det else None
        b_score = imdb_store.bayesian_score(iid, fallback_tmdb=c["vote_average"], min_votes_weight=prior_m)
        bonus = 0.0
        if det and is_kids:
            if det.get("in_pl_vod"):
                bonus += 0.7
            if det.get("has_pl_localization"):
                bonus += 0.4
            kws = set(det.get("keywords") or [])
            pref_kws = {k.lower() for k in (kids_cfg.get("preferred_keywords") or [])}
            bonus += 0.15 * len(kws.intersection(pref_kws))
            rt = safe_int(det.get("runtime"))
            if media_type == "series" and rt and int(kids_cfg.get("preferred_episode_runtime_min", 10)) <= rt <= int(kids_cfg.get("preferred_episode_runtime_max", 45)):
                bonus += 0.25
        if det and not is_kids and iid and iid in plantowatch_imdb:
            bonus += 0.8
        return (b_score + bonus + min(c.get("boost", 0), 14) * 0.06, c.get("popularity", 0.0))

    fallback_cands.sort(key=_fallback_key, reverse=True)
    for c in fallback_cands:
        base_rank_tids.append(c["tmdb_id"])

    primary_items: list[tuple[dict[str, Any], str]] = []
    secondary_items: list[tuple[dict[str, Any], str]] = []
    used_imdb: set[str] = set()

    if is_doc_mode:
        min_imdb_votes = int(q_cfg.get("min_imdb_votes_doc", 150))
        min_imdb_floor = float(q_cfg.get("min_imdb_rating_doc", 7.0))
    else:
        min_imdb_votes = int(q_cfg.get("min_imdb_votes_for_filter", 300))
        min_imdb_floor = float(
            q_cfg.get("min_imdb_rating_top5", 6.8)
            if (mode == "top5" and not is_polish and not is_kids)
            else q_cfg.get("min_imdb_rating_intl", 6.0)
        )

    for tid in base_rank_tids:
        det = details_map.get(tid)
        if not det or not det.get("imdb_id") or not det.get("poster"):
            continue
        iid = det["imdb_id"]
        if iid in exclusion_imdb or tid in exclusion_tmdb or iid in cooldown_imdb or iid in used_imdb:
            continue
        if dedup_against_imdb is not None and iid in dedup_against_imdb:
            continue
        if block_anime and is_anime(det):
            continue
        if is_blocked_region(det, blocked_countries_hard, blocked_languages_hard):
            continue
        if is_polish and det.get("original_language") != "pl":
            continue
        if not passes_format_and_runtime(det, q_cfg, is_kids=is_kids, is_doc=is_doc_mode):
            continue
        if not is_digital_available(det, q_cfg, is_polish=is_polish):
            continue

        if not is_polish:
            imdb_entry = imdb_store.get(iid)
            if imdb_entry and imdb_entry[1] >= min_imdb_votes and imdb_entry[0] < min_imdb_floor:
                continue

        if not is_kids:
            if (
                media_type == "series"
                and mode == "top5"
                and q_cfg.get("exclude_canceled_single_season_top5", True)
                and (det.get("status") or "").lower() == "canceled"
                and (safe_int(det.get("number_of_seasons")) or 0) <= 1
            ):
                continue
            if (
                media_type == "movie"
                and not is_doc_mode
                and q_cfg.get("exclude_unwatched_sequels_adult", True)
                and is_unwatched_sequel(det, tmdb, exclusion_tmdb_movies)
            ):
                continue

        if is_kids:
            if not is_safe_for_kids(det, kids_cfg, block_anime=block_anime, allow_edu_doc=is_kids_edu_sport):
                continue
            has_pl_ready = bool(det.get("in_pl_vod") or det.get("has_pl_localization") or det.get("original_language") == "pl")
            used_imdb.add(iid)
            if has_pl_ready or not kids_cfg.get("prioritize_pl_vod_and_dubbing", True):
                primary_items.append((det, reason_by_tid.get(tid, "")))
            else:
                secondary_items.append((det, reason_by_tid.get(tid, "")))
        else:
            used_imdb.add(iid)
            primary_items.append((det, reason_by_tid.get(tid, "")))

    if is_kids and mode in {"top", "pop_pl"} and kids_cfg.get("require_pl_vod_or_localization_top_pop", True):
        ordered_final = primary_items + (secondary_items if len(primary_items) < target_size else [])
    else:
        ordered_final = primary_items + secondary_items

    metas: list[dict[str, Any]] = []
    for det, reason in ordered_final[:target_size]:
        in_ptw = (not is_kids) and bool(q_cfg.get("prioritize_plantowatch", True)) and (det["imdb_id"] in plantowatch_imdb)
        metas.append(
            build_stremio_meta(
                details=det,
                imdb_store=imdb_store,
                reason=reason,
                in_ptw=in_ptw,
                show_pl_providers=is_kids,
            )
        )
    return metas


def write_addon_bundle(
    base_dir: Path,
    addon_id: str,
    addon_name: str,
    addon_desc: str,
    catalogs: list[tuple[str, str, str, list[dict[str, Any]]]],
) -> None:
    manifest_catalogs = []
    for media_type, cat_id, cat_name, metas in catalogs:
        save_json(base_dir / "catalog" / media_type / f"{cat_id}.json", {"metas": metas})
        manifest_catalogs.append({"type": media_type, "id": cat_id, "name": cat_name})

    manifest = {
        "id": addon_id,
        "version": "7.0.0",
        "name": addon_name,
        "description": addon_desc,
        "resources": ["catalog"],
        "types": ["movie", "series"],
        "idPrefixes": ["tt"],
        "catalogs": manifest_catalogs,
    }
    save_json(base_dir / "manifest.json", manifest)


def build_status_page(
    addon_name: str,
    taste_profile: TasteProfileResponse,
    catalog_counts: list[tuple[str, str, int]],
    memory: dict[str, Any],
    elapsed_sec: float,
    ai_ok: int,
    ai_fallback: int,
    imdb_loaded: int,
) -> str:
    hits_n = len((memory.get("feedback_log") or {}).get("hits") or [])
    misses_n = len((memory.get("feedback_log") or {}).get("misses") or [])
    cooldown_n = len(memory.get("cooldown") or {})
    rows_html = "".join(
        f"<li><strong>{html.escape(name)}</strong> <span class='muted'>({html.escape(mtype)})</span>: <strong>{count}</strong> tytułów</li>"
        for mtype, name, count in catalog_counts
    )
    traits_html = "".join(f"<span class='tag pos'>{html.escape(t)}</span>" for t in taste_profile.preferred_traits)
    avoid_html = "".join(f"<span class='tag neg'>{html.escape(t)}</span>" for t in taste_profile.avoid_traits)

    return f"""<!DOCTYPE html>
<html lang="pl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(addon_name)} — Nuvio ARC (v7)</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0d1117; color: #e6edf3; max-width: 860px; margin: 2rem auto; padding: 0 1.25rem; line-height: 1.55; }}
  h1 {{ font-size: 1.7rem; margin-bottom: 0.25rem; }}
  .muted {{ color: #8b949e; font-size: 0.9rem; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 1.25rem; margin: 1.25rem 0; }}
  .url-row {{ margin-top: 0.85rem; }}
  .url-label {{ font-size: 0.85rem; color: #c9d1d9; margin-bottom: 0.25rem; font-weight: 600; }}
  .url-box {{ display: flex; gap: 0.5rem; }}
  input {{ flex: 1; background: #0d1117; color: #58a6ff; border: 1px solid #30363d; border-radius: 8px; padding: 0.55rem 0.75rem; font-family: monospace; font-size: 0.84rem; }}
  button {{ background: #238636; color: #fff; border: none; border-radius: 8px; padding: 0.55rem 0.9rem; font-weight: 600; cursor: pointer; white-space: nowrap; }}
  button:hover {{ background: #2ea043; }}
  .tag {{ display: inline-block; padding: 0.2rem 0.6rem; border-radius: 999px; font-size: 0.8rem; margin: 0.2rem 0.25rem 0.2rem 0; }}
  .pos {{ background: #1b3a2b; color: #7ee787; border: 1px solid #2ea043; }}
  .neg {{ background: #3b1c20; color: #ffa198; border: 1px solid #f85149; }}
  ul {{ padding-left: 1.2rem; }}
</style>
</head>
<body>
  <h1>{html.escape(addon_name)} (v7 · 21 list · Bez JP/KR/IN/Anime)</h1>
  <div class="muted">Aktualizacja: {html.escape(memory.get("last_run_utc") or "Nigdy")} · Czas: {elapsed_sec:.0f}s · AI OK: {ai_ok} · Fallback: {ai_fallback} · IMDb: {imdb_loaded:,} · Trafienia: {hits_n} · Pudła: {misses_n} · Cooldown: {cooldown_n}</div>

  <div class="card">
    <strong>Podłącz do Nuvio ARC (2 osobne pliki manifest.json)</strong>
    <div class="url-row">
      <div class="url-label">1. Dorośli — 13 osobnych list (Świat + Polskie + Dokumentalne 2 lata):</div>
      <div class="url-box"><input id="urlAdult" readonly><button onclick="copyField('urlAdult', this)">Kopiuj</button></div>
    </div>
    <div class="url-row">
      <div class="url-label">2. Dzieci / Chłopcy (9 lat) — 8 osobnych list (w tym Przyroda, Eksperymenty i Piłka):</div>
      <div class="url-box"><input id="urlKids" readonly><button onclick="copyField('urlKids', this)">Kopiuj</button></div>
    </div>
  </div>

  <div class="card">
    <strong>Aktywne katalogi (21 osobnych list: Filmy i Seriale oddzielnie)</strong>
    <ul>{rows_html}</ul>
  </div>

  <div class="card">
    <strong>Profil gustu AI (katalogi dla dorosłych)</strong>
    <p>{html.escape(taste_profile.summary)}</p>
    <div>{traits_html}</div>
    <div style="margin-top:0.5rem;">{avoid_html}</div>
  </div>

<script>
  document.getElementById('urlAdult').value = new URL('adult/manifest.json', window.location.href).href;
  document.getElementById('urlKids').value = new URL('kids/manifest.json', window.location.href).href;
  function copyField(id, btn) {{
    navigator.clipboard.writeText(document.getElementById(id).value);
    btn.textContent = 'Skopiowano!';
    setTimeout(() => btn.textContent = 'Kopiuj', 1500);
  }}
</script>
</body>
</html>
"""


def select_seeds(items: list[dict[str, Any]], seed_count: int) -> list[dict[str, Any]]:
    eligible = [
        x for x in items
        if x["status"] in {"completed", "watching"} and (x["rating"] is None or x["rating"] >= 7)
    ]
    eligible.sort(
        key=lambda x: (x["rating"] if x["rating"] is not None else 6.5, x.get("last_watched_at") or ""),
        reverse=True,
    )
    return eligible[:seed_count]


def compute_blocked_languages(
    tmdb: TmdbClient,
    positives: list[dict[str, Any]],
    q_cfg: dict[str, Any],
) -> set[str]:
    blocked = {l.lower() for l in (q_cfg.get("blocked_languages_unless_liked") or [])}
    if not blocked:
        return set()
    lang_counts: Counter[str] = Counter()
    for item in positives[:40]:
        tid = item.get("tmdb_id")
        if tid:
            det = tmdb.disk_cache.get(f"{item['type']}:{tid}")
            if det and det.get("original_language"):
                lang_counts[det["original_language"].lower()] += 1
    for lang, cnt in lang_counts.items():
        if cnt >= 2:
            blocked.discard(lang)
    return blocked


def main() -> None:
    t0 = time.monotonic()
    config = load_json(CONFIG_PATH, {})
    memory = load_json(MEMORY_PATH, {
        "last_run_utc": None,
        "taste_profile": "",
        "shown_history": {},
        "cooldown": {},
        "feedback_log": {"hits": [], "misses": []},
        "tmdb_cache": {},
        "company_cache": {},
        "keyword_cache": {},
        "collection_cache": {},
        "creator_cache": {},
    })

    block_anime = bool(config.get("block_anime", True))
    blocked_countries_hard = {str(c).upper() for c in (config.get("blocked_countries_hard") or ["JP", "KR", "KP", "IN"])}
    blocked_languages_hard = {str(l).lower() for l in (config.get("blocked_languages_hard") or ["ja", "ko", "hi", "ta", "te", "ml", "kn", "bn", "mr", "pa"])}

    perf = config.get("performance") or {}
    q_cfg = config.get("quality_guards") or {}
    tmdb_workers = int(perf.get("tmdb_workers", 12))
    gemini_workers = int(perf.get("gemini_workers", 1))
    hero_count = int(perf.get("hero_picks_with_reason", 20))
    cache_ttl_days = int(perf.get("cache_ttl_days", 30))
    max_cache_entries = int(perf.get("max_cache_entries", 5500))

    simkl_client_id = os.environ["SIMKL_CLIENT_ID"].strip()
    simkl_refresh = os.getenv("SIMKL_REFRESH_TOKEN", "").strip() or None
    simkl_access = os.getenv("SIMKL_ACCESS_TOKEN", "").strip() or None
    tmdb_api_key = os.environ["TMDB_API_KEY"].strip()
    gemini_api_key = os.environ["GEMINI_API_KEY"].strip()

    # 1. Load official IMDb ratings dataset
    imdb_store = ImdbRatingsStore(enabled=bool(perf.get("use_imdb_ratings", True)))

    # 2. Authenticate & load SIMKL library
    simkl = SimklClient(simkl_client_id, simkl_refresh, simkl_access)
    simkl.authenticate()
    library = simkl.fetch_library(block_anime=block_anime)
    log.info(
        "Loaded SIMKL: %d movies, %d series, %d hard-excluded IMDb IDs, %d Plan-to-Watch.",
        len(library["items"]["movie"]),
        len(library["items"]["series"]),
        len(library["exclusion_imdb"]),
        len(library["plantowatch_imdb"]),
    )

    # 3. Reconcile learning feedback loop
    fb_cfg = config.get("feedback_loop") or {}
    memory = reconcile_feedback(
        memory=memory,
        library=library,
        stale_after_days=int(fb_cfg.get("stale_after_days", 21)),
        cooldown_days=int(fb_cfg.get("cooldown_days", 90)),
    )
    cooldown_imdb = set((memory.get("cooldown") or {}).keys())

    # 4. Initialize cached parallel TMDB + crash-proof Gemini curator
    tmdb = TmdbClient(
        api_key=tmdb_api_key,
        language=config.get("catalog_language", "pl-PL"),
        disk_cache=memory.get("tmdb_cache") or {},
        company_cache=memory.get("company_cache") or {},
        keyword_cache=memory.get("keyword_cache") or {},
        collection_cache=memory.get("collection_cache") or {},
        creator_cache=memory.get("creator_cache") or {},
        cache_ttl_days=cache_ttl_days,
        max_workers=tmdb_workers,
    )
    curator = GeminiCurator(
        api_key=gemini_api_key,
        models=config.get("gemini_models") or ["gemini-3.5-flash-lite", "gemini-3.6-flash"],
        reason_language=config.get("reason_language", "Polish"),
        hero_count=hero_count,
        call_delay_sec=float(perf.get("gemini_call_delay_sec", 1.5)),
        max_rounds=int(perf.get("gemini_max_rounds", 3)),
        model_cooldown_sec=float(perf.get("gemini_model_cooldown_sec", 45.0)),
    )

    # 5. Update adult taste profile
    all_items_flat = library["items"]["movie"] + library["items"]["series"]
    positives = sorted(
        [x for x in all_items_flat if (x["rating"] is not None and x["rating"] >= 8) or (x["status"] == "completed" and x["rating"] is None)],
        key=lambda x: (x.get("rating") or 6.5, x.get("last_watched_at") or ""),
        reverse=True,
    )
    negatives = sorted(
        [x for x in all_items_flat if x["status"] in {"dropped", "notinteresting"} or (x["rating"] is not None and x["rating"] <= 5)],
        key=lambda x: x.get("last_watched_at") or "",
        reverse=True,
    )
    taste_profile = curator.update_taste_profile(
        previous_profile=memory.get("taste_profile") or "",
        positives=positives,
        negatives=negatives,
        feedback_log=memory.get("feedback_log") or {},
    )
    memory["taste_profile"] = taste_profile.summary

    # 6. Resolve cooldown IDs, SIMKL seeds, Creator Graph, Kids studios, Edu/Sport keywords & Seasonality
    filters = config.get("filters") or {}
    kids_cfg = filters.get("kids") or {}
    seed_count = int(fb_cfg.get("seed_count_per_type", 12))
    movie_seeds = select_seeds(library["items"]["movie"], seed_count)
    series_seeds = select_seeds(library["items"]["series"], seed_count)

    cooldown_tmdb: dict[str, set[int]] = {"movie": set(), "series": set()}
    for imdb_id in list(cooldown_imdb)[:60]:
        for mtype in ("movie", "series"):
            tid = tmdb.find_tmdb_id_by_imdb(imdb_id, mtype)
            if tid:
                cooldown_tmdb[mtype].add(tid)

    studio_ids = tmdb.resolve_company_ids(kids_cfg.get("preferred_studios") or [])
    edu_kw_ids = tmdb.resolve_keyword_ids(kids_cfg.get("edu_sport_discover_keywords") or [])
    movie_seed_recs = tmdb.parallel_seed_recs("movie", movie_seeds)
    series_seed_recs = tmdb.parallel_seed_recs("series", series_seeds)

    if q_cfg.get("use_creator_graph", True):
        movie_people, movie_kws = tmdb.extract_creator_graph("movie", movie_seeds)
        series_people, series_kws = tmdb.extract_creator_graph("series", series_seeds)
    else:
        movie_people, movie_kws, series_people, series_kws = [], [], [], []

    blocked_langs_soft = compute_blocked_languages(tmdb, positives, q_cfg)
    season_ctx = get_season_context() if kids_cfg.get("enable_seasonality", True) else {"season": "off", "tmdb_keywords": [], "prompt_hint": ""}

    kids_loved = sorted(set((kids_cfg.get("kids_loved_titles") or []) + library["kids_memo_loved"]))
    kids_disliked = sorted(set((kids_cfg.get("kids_disliked_titles") or []) + library["kids_memo_disliked"]))
    log.info(
        "Context ready: %d kids studios, %d edu/sport keywords, season=%s, hard-blocked countries=%s.",
        len(studio_ids), len(edu_kw_ids), season_ctx["season"], sorted(blocked_countries_hard),
    )

    # 7. Build all 21 candidate pools
    names = config.get("catalog_names") or {}
    sizes = config.get("catalog_sizes") or {}
    gen_new_cfg = filters.get("general_new") or {}
    gen_top5_cfg = filters.get("general_top5") or {}
    gen_pop_cfg = filters.get("general_popular_pl") or {}
    doc_2y_cfg = filters.get("adult_doc_2y") or {}
    pl_new_cfg = filters.get("polish_new") or {}
    pl_top5_cfg = filters.get("polish_top5") or {}
    pl_pop_cfg = filters.get("polish_popular_pl") or {}

    ex_m = library["exclusion_tmdb"]["movie"]
    ex_s = library["exclusion_tmdb"]["series"]
    cd_m = cooldown_tmdb["movie"]
    cd_s = cooldown_tmdb["series"]
    ptw_m = library["plantowatch_tmdb"]["movie"]
    ptw_s = library["plantowatch_tmdb"]["series"]

    catalog_jobs: list[dict[str, Any]] = [
        # --- Adult International + Documentaries (7) ---
        {"key": "new_movies", "id": "ai-nowosci-filmy", "type": "movie", "group": "adult_intl", "is_polish": False, "mode": "new", "is_kids": False,
         "pool": build_adult_pool(tmdb, "movie", "new", False, gen_new_cfg, movie_seed_recs, movie_people, movie_kws, ptw_m, blocked_langs_soft, blocked_countries_hard, blocked_languages_hard, ex_m, cd_m, block_anime)},
        {"key": "new_series", "id": "ai-nowosci-seriale", "type": "series", "group": "adult_intl", "is_polish": False, "mode": "new", "is_kids": False,
         "pool": build_adult_pool(tmdb, "series", "new", False, gen_new_cfg, series_seed_recs, series_people, series_kws, ptw_s, blocked_langs_soft, blocked_countries_hard, blocked_languages_hard, ex_s, cd_s, block_anime)},
        {"key": "top5_movies", "id": "ai-top5-filmy", "type": "movie", "group": "adult_intl", "is_polish": False, "mode": "top5", "is_kids": False,
         "pool": build_adult_pool(tmdb, "movie", "top5", False, gen_top5_cfg, movie_seed_recs, movie_people, movie_kws, ptw_m, blocked_langs_soft, blocked_countries_hard, blocked_languages_hard, ex_m, cd_m, block_anime)},
        {"key": "top5_series", "id": "ai-top5-seriale", "type": "series", "group": "adult_intl", "is_polish": False, "mode": "top5", "is_kids": False,
         "pool": build_adult_pool(tmdb, "series", "top5", False, gen_top5_cfg, series_seed_recs, series_people, series_kws, ptw_s, blocked_langs_soft, blocked_countries_hard, blocked_languages_hard, ex_s, cd_s, block_anime)},
        {"key": "pop_pl_movies", "id": "ai-pop-pl-filmy", "type": "movie", "group": "adult_intl", "is_polish": False, "mode": "pop_pl", "is_kids": False,
         "pool": build_adult_pool(tmdb, "movie", "pop_pl", False, gen_pop_cfg, [], [], [], ptw_m, blocked_langs_soft, blocked_countries_hard, blocked_languages_hard, ex_m, cd_m, block_anime)},
        {"key": "pop_pl_series", "id": "ai-pop-pl-seriale", "type": "series", "group": "adult_intl", "is_polish": False, "mode": "pop_pl", "is_kids": False,
         "pool": build_adult_pool(tmdb, "series", "pop_pl", False, gen_pop_cfg, [], [], [], ptw_s, blocked_langs_soft, blocked_countries_hard, blocked_languages_hard, ex_s, cd_s, block_anime)},
        {"key": "doc_2y_movies", "id": "ai-dokumentalne-filmy", "type": "movie", "group": "adult_intl", "is_polish": False, "mode": "doc_2y", "is_kids": False,
         "pool": build_adult_doc_pool(tmdb, doc_2y_cfg, ptw_m, blocked_langs_soft, blocked_countries_hard, blocked_languages_hard, ex_m, cd_m, block_anime)},

        # --- Adult Polish (6) ---
        {"key": "pl_new_movies", "id": "ai-pl-nowosci-filmy", "type": "movie", "group": "adult_pl", "is_polish": True, "mode": "new", "is_kids": False,
         "pool": build_adult_pool(tmdb, "movie", "new", True, pl_new_cfg, movie_seed_recs, [], [], ptw_m, set(), blocked_countries_hard, blocked_languages_hard, ex_m, cd_m, block_anime)},
        {"key": "pl_new_series", "id": "ai-pl-nowosci-seriale", "type": "series", "group": "adult_pl", "is_polish": True, "mode": "new", "is_kids": False,
         "pool": build_adult_pool(tmdb, "series", "new", True, pl_new_cfg, series_seed_recs, [], [], ptw_s, set(), blocked_countries_hard, blocked_languages_hard, ex_s, cd_s, block_anime)},
        {"key": "pl_top5_movies", "id": "ai-pl-top5-filmy", "type": "movie", "group": "adult_pl", "is_polish": True, "mode": "top5", "is_kids": False,
         "pool": build_adult_pool(tmdb, "movie", "top5", True, pl_top5_cfg, movie_seed_recs, [], [], ptw_m, set(), blocked_countries_hard, blocked_languages_hard, ex_m, cd_m, block_anime)},
        {"key": "pl_top5_series", "id": "ai-pl-top5-seriale", "type": "series", "group": "adult_pl", "is_polish": True, "mode": "top5", "is_kids": False,
         "pool": build_adult_pool(tmdb, "series", "top5", True, pl_top5_cfg, series_seed_recs, [], [], ptw_s, set(), blocked_countries_hard, blocked_languages_hard, ex_s, cd_s, block_anime)},
        {"key": "pl_pop_movies", "id": "ai-polskie-pop-filmy", "type": "movie", "group": "adult_pl", "is_polish": True, "mode": "pop_pl", "is_kids": False,
         "pool": build_adult_pool(tmdb, "movie", "pop_pl", True, pl_pop_cfg, [], [], [], ptw_m, set(), blocked_countries_hard, blocked_languages_hard, ex_m, cd_m, block_anime)},
        {"key": "pl_pop_series", "id": "ai-polskie-pop-seriale", "type": "series", "group": "adult_pl", "is_polish": True, "mode": "pop_pl", "is_kids": False,
         "pool": build_adult_pool(tmdb, "series", "pop_pl", True, pl_pop_cfg, [], [], [], ptw_s, set(), blocked_countries_hard, blocked_languages_hard, ex_s, cd_s, block_anime)},

        # --- Kids / Boys 9 lat (8) ---
        {"key": "kids_new_movies", "id": "ai-kids-nowe-filmy", "type": "movie", "group": "kids", "is_polish": False, "mode": "new", "is_kids": True,
         "pool": build_kids_pool(tmdb, "movie", "new", kids_cfg, studio_ids, season_ctx, blocked_countries_hard, blocked_languages_hard, ex_m, cd_m, block_anime)},
        {"key": "kids_new_series", "id": "ai-kids-nowe-seriale", "type": "series", "group": "kids", "is_polish": False, "mode": "new", "is_kids": True,
         "pool": build_kids_pool(tmdb, "series", "new", kids_cfg, studio_ids, season_ctx, blocked_countries_hard, blocked_languages_hard, ex_s, cd_s, block_anime)},
        {"key": "kids_top_movies", "id": "ai-kids-top-filmy", "type": "movie", "group": "kids", "is_polish": False, "mode": "top", "is_kids": True,
         "pool": build_kids_pool(tmdb, "movie", "top", kids_cfg, studio_ids, season_ctx, blocked_countries_hard, blocked_languages_hard, ex_m, cd_m, block_anime)},
        {"key": "kids_top_series", "id": "ai-kids-top-seriale", "type": "series", "group": "kids", "is_polish": False, "mode": "top", "is_kids": True,
         "pool": build_kids_pool(tmdb, "series", "top", kids_cfg, studio_ids, season_ctx, blocked_countries_hard, blocked_languages_hard, ex_s, cd_s, block_anime)},
        {"key": "kids_pop_movies", "id": "ai-kids-pop-filmy", "type": "movie", "group": "kids", "is_polish": False, "mode": "pop_pl", "is_kids": True,
         "pool": build_kids_pool(tmdb, "movie", "pop_pl", kids_cfg, studio_ids, season_ctx, blocked_countries_hard, blocked_languages_hard, ex_m, cd_m, block_anime)},
        {"key": "kids_pop_series", "id": "ai-kids-pop-seriale", "type": "series", "group": "kids", "is_polish": False, "mode": "pop_pl", "is_kids": True,
         "pool": build_kids_pool(tmdb, "series", "pop_pl", kids_cfg, studio_ids, season_ctx, blocked_countries_hard, blocked_languages_hard, ex_s, cd_s, block_anime)},
        {"key": "kids_edu_sport_movies", "id": "ai-kids-przyroda-pilka-filmy", "type": "movie", "group": "kids", "is_polish": False, "mode": "edu_sport", "is_kids": True,
         "pool": build_kids_edu_sport_pool(tmdb, "movie", kids_cfg, edu_kw_ids, studio_ids, blocked_countries_hard, blocked_languages_hard, ex_m, cd_m, block_anime)},
        {"key": "kids_edu_sport_series", "id": "ai-kids-przyroda-pilka-seriale", "type": "series", "group": "kids", "is_polish": False, "mode": "edu_sport", "is_kids": True,
         "pool": build_kids_edu_sport_pool(tmdb, "series", kids_cfg, edu_kw_ids, studio_ids, blocked_countries_hard, blocked_languages_hard, ex_s, cd_s, block_anime)},
    ]

    for job in catalog_jobs:
        job["name"] = names.get(job["key"], job["key"])
        job["target_size"] = int(sizes.get(job["key"], 100))
        log.info("Pool ready [%s]: %d candidates", job["name"], len(job["pool"]))

    # 8. Curate all 21 catalogs
    def _curate_one(job: dict[str, Any]) -> tuple[str, FastCatalogCuration]:
        if job["is_kids"]:
            res = curator.curate_kids_fast(
                job["name"], job["type"], job["mode"], kids_cfg, kids_loved, kids_disliked, season_ctx, job["pool"], job["target_size"]
            )
        else:
            res = curator.curate_adult_fast(
                job["name"], job["type"], job["is_polish"], job["mode"], taste_profile, job["pool"], job["target_size"]
            )
        return job["key"], res

    curations: dict[str, FastCatalogCuration] = {}
    if gemini_workers <= 1:
        for j in catalog_jobs:
            k, c = _curate_one(j)
            curations[k] = c
    else:
        with ThreadPoolExecutor(max_workers=gemini_workers) as ex:
            for fut in as_completed([ex.submit(_curate_one, j) for j in catalog_jobs]):
                k, c = fut.result()
                curations[k] = c

    # 9. Batch-enrich all needed TMDB IDs in parallel
    needed_ids: dict[str, list[int]] = {"movie": [], "series": []}
    for job in catalog_jobs:
        cur = curations[job["key"]]
        rej = set(cur.reject_ids or [])
        mtype = job["type"]
        cand_ids = [hp.tmdb_id for hp in cur.hero_picks] + list(cur.ranked_ids) + [c["tmdb_id"] for c in job["pool"]]
        picked: list[int] = []
        seen_local: set[int] = set()
        for tid in cand_ids:
            if tid in rej or tid in seen_local:
                continue
            seen_local.add(tid)
            picked.append(tid)
            if len(picked) >= job["target_size"] + 65:
                break
        needed_ids[mtype].extend(picked)

    log.info(
        "Batch-enriching %d unique movies and %d unique series on TMDB (workers=%d)...",
        len(set(needed_ids["movie"])),
        len(set(needed_ids["series"])),
        tmdb_workers,
    )
    details_by_type = {
        "movie": tmdb.batch_get_details("movie", needed_ids["movie"]),
        "series": tmdb.batch_get_details("series", needed_ids["series"]),
    }
    log.info("TMDB cache stats: %d hits, %d fresh API fetches.", tmdb._cache_hits, tmdb._cache_misses)

    # 10. Assemble all 21 catalogs
    built_by_group: dict[str, list[tuple[str, str, str, list[dict[str, Any]]]]] = {
        "adult_intl": [],
        "adult_pl": [],
        "kids": [],
    }
    new_used_by_group_type: dict[tuple[str, str], set[str]] = {}
    dedup_new_top = bool(q_cfg.get("deduplicate_new_vs_top5", True))
    catalog_counts: list[tuple[str, str, int]] = []
    now_iso = iso_now()
    shown_history = dict(memory.get("shown_history") or {})

    for job in catalog_jobs:
        mtype = job["type"]
        dedup_set: set[str] | None = None
        if dedup_new_top and job["mode"] in {"top5", "top"}:
            dedup_set = new_used_by_group_type.get((job["group"], mtype), set())

        metas = assemble_catalog(
            media_type=mtype,
            mode=job["mode"],
            is_polish=job["is_polish"],
            is_kids=job["is_kids"],
            candidates=job["pool"],
            curation=curations[job["key"]],
            details_map=details_by_type[mtype],
            tmdb=tmdb,
            imdb_store=imdb_store,
            q_cfg=q_cfg,
            kids_cfg=kids_cfg,
            blocked_countries_hard=blocked_countries_hard,
            blocked_languages_hard=blocked_languages_hard,
            exclusion_imdb=library["exclusion_imdb"],
            exclusion_tmdb=library["exclusion_tmdb"][mtype],
            exclusion_tmdb_movies=ex_m,
            cooldown_imdb=cooldown_imdb,
            plantowatch_imdb=library["plantowatch_imdb"],
            dedup_against_imdb=dedup_set,
            target_size=job["target_size"],
            block_anime=block_anime,
        )
        if job["mode"] == "new":
            new_used_by_group_type[(job["group"], mtype)] = {m["id"] for m in metas}

        built_by_group[job["group"]].append((mtype, job["id"], job["name"], metas))
        catalog_counts.append(("Filmy" if mtype == "movie" else "Seriale", job["name"], len(metas)))
        log.info("Finalized [%s]: %d titles", job["name"], len(metas))

        if job["mode"] != "pop_pl":
            for m in metas[:30]:
                iid = m["id"]
                if iid not in shown_history:
                    shown_history[iid] = {
                        "first_seen": now_iso,
                        "last_seen": now_iso,
                        "title": m["name"],
                        "catalog": job["id"],
                    }
                else:
                    shown_history[iid]["last_seen"] = now_iso

    # 11. Clean docs/ and publish STRICTLY 2 manifests: adult (13) & kids (8)
    if DOCS_DIR.exists():
        shutil.rmtree(DOCS_DIR)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    base_id = config.get("addon_id", "community.nuvio.ai.simkl.pl.v7")
    base_name = config.get("addon_name", "AI Polecane (SIMKL)")

    adult_all = built_by_group["adult_intl"] + built_by_group["adult_pl"]
    kids_only = built_by_group["kids"]

    write_addon_bundle(
        DOCS_DIR / "adult",
        f"{base_id}.adult",
        f"{base_name} — Dorośli",
        "13 osobnych katalogów: Nowości 6 mies. VOD/HD, Top 5 lat, Popularne w Polsce, Dokumentalne 2 lata (Świat + Polskie; bez JP/KR/IN/Anime).",
        adult_all,
    )
    write_addon_bundle(
        DOCS_DIR / "kids",
        f"{base_id}.kids",
        "AI Dla Dzieci (Chłopcy 9 lat)",
        "8 osobnych katalogów dla 9-letnich chłopców: Spokojne, przygoda, Przyroda/Eksperymenty/Piłka (Ronaldinho, Yamal...), PL VOD (bez JP/KR/IN/Anime).",
        kids_only,
    )

    # 12. Persist memory, caches & dashboard
    elapsed = time.monotonic() - t0
    memory["shown_history"] = shown_history
    memory["last_run_utc"] = now_iso
    memory["tmdb_cache"] = tmdb.pruned_cache(max_cache_entries)
    memory["company_cache"] = tmdb.company_cache
    memory["keyword_cache"] = tmdb.keyword_cache
    memory["collection_cache"] = tmdb.collection_cache
    memory["creator_cache"] = tmdb.creator_cache
    save_json(MEMORY_PATH, memory)

    index_html = build_status_page(
        base_name,
        taste_profile,
        catalog_counts,
        memory,
        elapsed,
        curator.ai_ok_count,
        curator.ai_fallback_count,
        len(imdb_store.ratings),
    )
    (DOCS_DIR / "index.html").write_text(index_html, encoding="utf-8")
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")
    log.info(
        "ALL DONE in %.1fs! Published 21 catalogs across 2 manifests (AI OK=%d, Fallback=%d).",
        elapsed, curator.ai_ok_count, curator.ai_fallback_count,
    )


if __name__ == "__main__":
    main()
