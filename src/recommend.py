#!/usr/bin/env python3
"""Nuvio ARC + SIMKL Hybrid AI Recommendation Engine (v10)."""

from __future__ import annotations

import array
import base64
from collections import Counter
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
log = logging.getLogger("nuvio-ai-v10")

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "config.json"
MEMORY_PATH = ROOT_DIR / "state" / "memory.json"
DOCS_DIR = ROOT_DIR / "docs"

SIMKL_API = "https://api.simkl.com"
TMDB_API = "https://api.themoviedb.org/3"
IMDB_RATINGS_URL = "https://datasets.imdbws.com/title.ratings.tsv.gz"
TMDB_IMG_POSTER = "https://image.tmdb.org/t/p/w500"
TMDB_IMG_BACKDROP = "https://image.tmdb.org/t/p/w1280"
USER_AGENT = "nuvio-ai-catalogs/10.0"

CACHE_SCHEMA_VERSION = 10
SIMKL_SYNC_SCHEMA = 10
TMDB_ANIME_KEYWORD_ID = "210024"
TMDB_CHRISTMAS_KEYWORD_ID = "207317"
UNRATED_CERT_MARKERS = {"", "NR", "NOT RATED", "UNRATED", "N/A", "NONE", "UNKNOWN"}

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
    "ptw_movies": 5, "pl_new_movies": 10, "doc_2y_movies": 20, "new_movies": 30,
    "pl_top5_movies": 40, "pl_pop_movies": 50, "pop_pl_movies": 60, "top5_movies": 70,
    "ptw_series": 5, "pl_new_series": 10, "new_series": 20, "pl_top5_series": 30,
    "pl_pop_series": 40, "pop_pl_series": 50, "top5_series": 60,
    "kids_new_movies": 10, "kids_edu_sport_movies": 20, "kids_pop_movies": 30, "kids_top_movies": 40,
    "kids_new_series": 10, "kids_edu_sport_series": 20, "kids_pop_series": 30, "kids_top_series": 40,
}

EDU_TOPIC_BUCKETS: dict[str, set[str]] = {
    "nature": {
        "nature", "wildlife", "animal", "animals", "ocean", "sea", "marine", "forest",
        "jungle", "dinosaur", "dinosaurs", "planet earth", "our planet", "prehistoric",
        "penguin", "lion", "bird", "whale", "shark", "earth", "ecology", "volcano",
        "attenborough", "disneynature", "wild kratts", "octonauts", "przyroda", "zwierzeta",
    },
    "science": {
        "science", "experiment", "space", "astronomy", "universe", "planet", "robot",
        "robots", "invention", "engineering", "physics", "chemistry", "biology", "apollo",
        "nasa", "mars", "rocket", "mythbusters", "cosmos", "brain", "wonder lab",
        "magic school bus", "storybots", "bylo sobie zycie", "byl sobie czlowiek",
        "once upon a time", "how it s made", "eksperyment", "nauka", "kosmos",
    },
    "football": {
        "football", "soccer", "sports", "sport", "world cup", "fifa",
        "barcelona", "real madrid", "ronaldinho", "messi", "ronaldo", "lewandowski",
        "yamal", "pele", "mbappe", "haaland", "beckham", "blaszczykowski",
        "supa strikas", "galactik football", "pilka", "mecz", "bramkarz", "stadion",
    },
}


class TasteProfileResponse(BaseModel):
    summary: str = Field(description="Concise 160-260 word evolving profile of the adult viewer's taste.")
    preferred_traits: list[str] = Field(description="6 to 10 concrete positive taste signals.")
    avoid_traits: list[str] = Field(description="4 to 8 concrete negative signals / dealbreakers.")


class CandidateAssessment(BaseModel):
    tmdb_id: int = Field(description="Exact integer `id` from that catalog's candidate shortlist.")
    fit_score: float = Field(description="Calibrated fit score from 1.0 (poor) to 10.0 (exceptional match).")
    reject: bool = Field(default=False, description="True ONLY if violating hard rules or dealbreakers.")
    topic: str = Field(default="", description="Optional bucket ('nature', 'science', 'football', 'adventure') or empty.")
    reason: str = Field(default="", description="1-sentence Polish pitch (<=135 chars) ONLY for top 15 picks; empty otherwise.")


class CatalogRerankPlan(BaseModel):
    catalog_key: str = Field(description="Exact `catalog_key` string provided in the input.")
    assessments: list[CandidateAssessment] = Field(description="Assessments covering top candidates plus any rejects.")


class BatchRerankResponse(BaseModel):
    catalogs: list[CatalogRerankPlan] = Field(description="One rerank plan for EVERY requested `catalog_key`.")


TasteProfileResponse.model_rebuild()
CandidateAssessment.model_rebuild()
CatalogRerankPlan.model_rebuild()
BatchRerankResponse.model_rebuild()


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def iso_now() -> str:
    return utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")


def months_ago_str(months: int) -> str:
    return (utc_now() - dt.timedelta(days=int(months * 30.5))).strftime("%Y-%m-%d")


def years_ago_str(years: int) -> str:
    return (utc_now() - dt.timedelta(days=int(years * 365.25))).strftime("%Y-%m-%d")


def shift_iso_minus_sec(iso_str: str, seconds: int = 120) -> str:
    try:
        return (dt.datetime.fromisoformat(iso_str.replace("Z", "+00:00")) - dt.timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return iso_str


def load_json(path: Path, default: Any) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def save_json(path: Path, data: Any, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (json.dumps(data, ensure_ascii=False, separators=(",", ":")) if compact else json.dumps(data, indent=2, ensure_ascii=False)) + "\n"
    path.write_text(text, encoding="utf-8")


def normalize_imdb(raw: Any) -> str | None:
    val = str(raw or "").strip()
    return val if (val.startswith("tt") and len(val) >= 7) else None


def safe_int(val: Any) -> int | None:
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def normalize_text(text: str | None) -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFD", str(text).replace("ł", "l").replace("Ł", "l"))
    return re.sub(r"[^a-z0-9]+", " ", "".join(ch for ch in s if unicodedata.category(ch) != "Mn").lower()).strip()


def normalize_cert(raw: Any) -> str:
    return re.sub(r"\s+", " ", str(raw or "").strip().upper())


def make_title_year_keys(title: str | None, year: Any) -> set[tuple[str, int]]:
    nt, yi = normalize_text(title), safe_int(year)
    return {(nt, yi), (nt, yi - 1), (nt, yi + 1)} if (nt and len(nt) >= 2 and yi) else set()


def parse_simkl_memo(raw_memo: Any) -> str:
    if isinstance(raw_memo, dict):
        return str(raw_memo.get("text") or "").strip()
    return raw_memo.strip() if isinstance(raw_memo, str) else ""


def get_season_context(now: dt.datetime | None = None) -> dict[str, Any]:
    m = (now or utc_now()).month
    if m in {11, 12}:
        return {
            "season": "winter_christmas",
            "tmdb_keywords": [TMDB_CHRISTMAS_KEYWORD_ID],
            "prompt_hint": "November/December (Christmas & Winter in Poland) — welcome beloved Christmas/winter classics (Home Alone, Klaus, Polar Express, Paddington) when present.",
        }
    if m == 10:
        return {
            "season": "autumn_friendly",
            "tmdb_keywords": [],
            "prompt_hint": "October (Autumn) — welcome friendly-magic, non-scary family picks (Coco, Paddington), never real horror.",
        }
    if m in {6, 7, 8}:
        return {
            "season": "summer_adventure",
            "tmdb_keywords": [],
            "prompt_hint": "Summer holidays — favor outdoor adventures, nature, sports, football, travel, and upbeat stories for 9-year-old boys.",
        }
    return {"season": "standard", "tmdb_keywords": [], "prompt_hint": ""}


def is_anime(item: dict[str, Any]) -> bool:
    if 16 not in {int(g) for g in (item.get("genre_ids") or [])}:
        return False
    lang = (item.get("original_language") or "").lower()
    countries = {str(c).upper() for c in (item.get("origin_country") or [])}
    prod = {str(c).upper() for c in (item.get("production_countries") or [])}
    kws = {str(k).lower() for k in (item.get("keywords") or [])}
    return lang == "ja" or "JP" in countries or "JP" in prod or "anime" in kws


def is_blocked_region(item: dict[str, Any], blocked_countries: set[str], blocked_languages: set[str], block_co_prod: bool = True) -> bool:
    lang = (item.get("original_language") or "").lower()
    if lang and lang in blocked_languages:
        return True
    origins = {str(c).upper() for c in (item.get("origin_country") or [])}
    if origins.intersection(blocked_countries):
        return True
    if not origins:
        prod = {str(c).upper() for c in (item.get("production_countries") or [])}
        if prod and ((block_co_prod and prod.intersection(blocked_countries)) or prod.issubset(blocked_countries)):
            return True
    return False


def is_digital_available(details: dict[str, Any], q_cfg: dict[str, Any], is_polish: bool, is_new_mode: bool = False) -> bool:
    if details["type"] != "movie" or not q_cfg.get("require_digital_release_movies", True):
        return True
    if details.get("has_digital_release") or details.get("in_pl_vod"):
        return True
    ref_date = details.get("theatrical_date") or ""
    if not ref_date:
        pdate = details.get("release_date") or ""
        if len(pdate) >= 10:
            try:
                if (utc_now().date() - dt.date.fromisoformat(pdate[:10])).days >= 365:
                    return True
            except ValueError:
                pass
        return False
    if is_polish:
        fallback_days = int(q_cfg.get("digital_fallback_days_pl", 75))
    elif is_new_mode and q_cfg.get("strict_digital_for_new_movies", True):
        fallback_days = int(q_cfg.get("digital_fallback_days_intl", 110))
    else:
        fallback_days = max(90, int(q_cfg.get("digital_fallback_days_intl", 110)) - 20)
    try:
        return (utc_now().date() - dt.date.fromisoformat(ref_date[:10])).days >= fallback_days
    except ValueError:
        return False


def is_polish_new_streamable(details: dict[str, Any], q_cfg: dict[str, Any]) -> bool:
    if not q_cfg.get("polish_new_require_vod_or_mature", True) or details.get("in_pl_vod") or details.get("has_digital_release"):
        return True
    ref_date = (details.get("theatrical_date") if details["type"] == "movie" else details.get("release_date")) or ""
    if len(ref_date) < 10:
        return False
    try:
        age = (utc_now().date() - dt.date.fromisoformat(ref_date[:10])).days
        min_v = int(q_cfg.get("polish_new_mature_min_votes_movie", 8) if details["type"] == "movie" else q_cfg.get("polish_new_mature_min_votes_series", 3))
        return age >= int(q_cfg.get("polish_new_mature_days", 30)) and int(details.get("vote_count") or 0) >= min_v
    except ValueError:
        return False


def passes_format_and_runtime(details: dict[str, Any], q_cfg: dict[str, Any], is_kids: bool, is_doc: bool = False, is_edu_sport: bool = False) -> bool:
    if {str(k).lower() for k in (details.get("keywords") or [])}.intersection({str(k).lower() for k in (q_cfg.get("blocked_format_keywords") or [])}):
        return False
    if details["type"] == "movie":
        rt = safe_int(details.get("runtime"))
        if is_edu_sport:
            min_rt = int(q_cfg.get("min_movie_runtime_edu_sport", 38))
        elif is_kids:
            min_rt = int(q_cfg.get("min_movie_runtime_kids", 50))
        elif is_doc:
            min_rt = int(q_cfg.get("min_movie_runtime_doc", 55))
        else:
            min_rt = int(q_cfg.get("min_movie_runtime_adult", 75))
        if rt is not None and 0 < rt < min_rt:
            return False
    return True


def infer_edu_sport_topic(details: dict[str, Any]) -> str:
    blob = " " + " ".join([
        normalize_text(details.get("title")), normalize_text(details.get("original_title")),
        " ".join(normalize_text(k) for k in (details.get("keywords") or [])),
        " ".join(normalize_text(c) for c in (details.get("companies") or [])),
        normalize_text(details.get("overview")),
    ]) + " "
    scores = {b: sum(1 for t in terms if f" {t} " in blob) for b, terms in EDU_TOPIC_BUCKETS.items()}
    best = max(scores, key=lambda b: scores[b])
    return best if scores[best] > 0 else ""


def is_safe_for_kids(details: dict[str, Any], kids_cfg: dict[str, Any], loved_norm_titles: set[str], block_anime: bool = True, allow_edu_doc: bool = False) -> bool:
    if details.get("adult") or (block_anime and is_anime(details)):
        return False
    gids = {int(g) for g in (details.get("genre_ids") or [])}
    if gids.intersection({int(g) for g in (kids_cfg.get("blocked_genre_ids") or [27, 53, 80, 10749, 10752, 10763, 10764, 10766, 10767, 10768])}):
        return False

    req_key = "required_any_genre_ids_movie" if details["type"] == "movie" else "required_any_genre_ids_series"
    req_gids = {int(g) for g in (kids_cfg.get(req_key) or ([10751, 16] if details["type"] == "movie" else [10762, 10751, 16]))}
    if allow_edu_doc:
        req_gids |= {99, 12}
    if req_gids and not gids.intersection(req_gids):
        return False

    nt, not_ = normalize_text(details.get("title")), normalize_text(details.get("original_title"))
    is_loved = (nt in loved_norm_titles) or (not_ in loved_norm_titles)
    if not is_loved:
        exact_b = {normalize_text(x) for x in (kids_cfg.get("blocked_exact_titles") or []) if x}
        if nt in exact_b or not_ in exact_b:
            return False
        pt, pot = f" {nt} ", f" {not_} "
        for raw_p in (kids_cfg.get("blocked_title_phrases") or []):
            bp = normalize_text(raw_p)
            if bp and (f" {bp} " in pt or f" {bp} " in pot):
                return False

    if {str(k).lower() for k in (details.get("keywords") or [])}.intersection({str(k).lower() for k in (kids_cfg.get("blocked_keywords") or [])}):
        return False
    comp_low = {str(c).lower() for c in (details.get("companies") or [])}
    if comp_low.intersection({str(s).lower() for s in (kids_cfg.get("blocked_adult_animation_studios") or [])}):
        return False

    trusted = {str(s).lower() for s in ((kids_cfg.get("preferred_studios") or []) + (kids_cfg.get("edu_sport_studios") or []))}
    has_trusted = any(any(ts in comp for ts in trusted) for comp in comp_low)

    certs_by_c: dict[str, list[str]] = details.get("certs_by_country") or {}
    raw_c = {normalize_cert(c) for c in (details.get("certifications") or [])}
    for cl in certs_by_c.values():
        raw_c.update(normalize_cert(c) for c in cl)
    all_certs = raw_c - UNRATED_CERT_MARKERS

    blocked_global = {normalize_cert(c) for c in (kids_cfg.get("blocked_certs_global") or ["PG-13", "R", "NC-17", "TV-14", "TV-MA", "13", "13+", "14", "14+", "14A", "15", "15+", "16", "16+", "18", "18+", "18A", "M", "MA15+", "MA 15+", "R18", "R18+", "R 18+", "NC16", "M18", "VM14", "VM18", "FSK 16", "FSK 18", "X", "AO"])}
    if all_certs.intersection(blocked_global):
        return False

    if kids_cfg.get("block_preschool_tv_y", True) and not is_loved:
        us_c = {normalize_cert(c) for c in (certs_by_c.get("US") or [])}
        if "TV-Y" in us_c and not us_c.intersection({"TV-Y7", "TV-Y7-FV", "TV-G", "TV-PG"}):
            return False

    safe_allow = {normalize_cert(c) for c in (kids_cfg.get("safe_certs_allowlist") or ["G", "PG", "U", "TV-Y7", "TV-Y7-FV", "TV-G", "TV-PG", "0", "6", "7", "8", "9", "10", "BO", "AL", "TP", "A", "L", "ALL", "APTA", "FSK 0", "FSK 6", "K-7"])}
    cert_12 = {normalize_cert(c) for c in (kids_cfg.get("cert_12_values") or ["12", "12+", "12A", "FSK 12"])}
    has_safe = bool(all_certs.intersection(safe_allow))
    has_12 = bool(all_certs.intersection(cert_12))
    has_fk = bool(gids.intersection({10751, 10762}))
    edu_topic = infer_edu_sport_topic(details) if allow_edu_doc else ""

    if has_12 and (not kids_cfg.get("allow_cert_12", True) or not (has_fk or has_safe or has_trusted or (allow_edu_doc and bool(edu_topic)))):
        return False
    if 16 in gids and not has_fk and not (has_safe and (has_trusted or (allow_edu_doc and bool(edu_topic)) or is_loved)):
        return False
    if allow_edu_doc and not (bool(edu_topic) or has_trusted):
        return False
    if not all_certs:
        is_pl_fam = (details.get("original_language") == "pl") and has_fk
        if allow_edu_doc:
            if not (has_trusted or (bool(edu_topic) and (has_fk or 99 in gids)) or is_pl_fam):
                return False
        elif not (has_fk or has_trusted or is_pl_fam or is_loved):
            return False
    return True


def classify_polish_audio_likelihood(details: dict[str, Any], preferred_studios: set[str]) -> tuple[int, str]:
    if (details.get("original_language") or "").lower() == "pl":
        return 3, "🎙️ Polski oryginał"
    gids = {int(g) for g in (details.get("genre_ids") or [])}
    in_flat, in_vod = bool(details.get("pl_flatrate")), bool(details.get("in_pl_vod"))
    pl_loc, pl_th = bool(details.get("has_pl_localization")), bool(details.get("has_pl_theatrical"))
    major_st = any(any(ps in str(c).lower() for ps in preferred_studios) for c in (details.get("companies") or []))
    if gids.intersection({16, 10762}) and (in_flat or pl_th or (in_vod and pl_loc)):
        return 2, "🎙️ Dubbing PL prawdopodobny"
    if 10751 in gids and (pl_th or (major_st and in_flat)):
        return 2, "🎙️ Dubbing PL prawdopodobny"
    if in_flat or (in_vod and pl_loc) or pl_th:
        return 1, "🔊 Lektor / Audio PL prawdopodobne"
    return (0, "📝 Możliwe tylko napisy PL") if pl_loc else (0, "")


def format_series_status_tag(details: dict[str, Any]) -> str:
    if details["type"] != "series":
        return ""
    st, stp = (details.get("status") or "").lower(), (details.get("series_type") or "").lower()
    ns, ne = safe_int(details.get("number_of_seasons")) or 0, safe_int(details.get("number_of_episodes")) or 0
    ep_s = f" · {ne} odc." if ne else ""
    se_s = f" · {ns} sez." if ns else ""
    if stp == "miniseries" or (st == "ended" and ns == 1 and 2 <= ne <= 10):
        return f"[Miniserial{ep_s}]"
    if st == "ended":
        return f"[Zakończony{se_s}]"
    if st == "returning series":
        return f"[W trakcie{se_s}]"
    if st == "canceled":
        return f"[Anulowany{se_s}]"
    return ""


def apply_weekly_rotation(items: list[dict[str, Any]], pool_size: int = 35) -> list[dict[str, Any]]:
    if len(items) < 12:
        return items
    hn = min(pool_size, len(items))
    head, tail = list(items[:hn]), items[hn:]
    iso_cal = utc_now().isocalendar()
    if len(head) > 4:
        anchors, rot = head[:2], head[2:]
        random.Random(iso_cal[0] * 100 + iso_cal[1]).shuffle(rot)
        head = anchors + rot
    return head + tail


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
            cnt = 0
            with gzip.GzipFile(fileobj=io.BytesIO(resp.content)) as gz:
                next(gz, None)
                for line in gz:
                    p = line.decode("utf-8", errors="ignore").rstrip("\n").split("\t")
                    if len(p) >= 3 and (v := int(p[2])) >= 20:
                        self.ratings[p[0]] = (float(p[1]), v)
                        cnt += 1
            log.info("Loaded %d IMDb ratings in %.1fs.", cnt, time.monotonic() - t0)
        except Exception as exc:
            log.warning("IMDb dataset unavailable (%s); using TMDB ratings.", exc)

    def get(self, imdb_id: str | None) -> tuple[float, int] | None:
        return self.ratings.get(imdb_id) if imdb_id else None

    def bayesian_score(self, imdb_id: str | None, fallback_tmdb: float = 6.5, prior_mean: float = 6.6, min_votes_weight: int = 1200) -> float:
        e = self.get(imdb_id)
        return round((e[1] / (e[1] + min_votes_weight)) * e[0] + (min_votes_weight / (e[1] + min_votes_weight)) * prior_mean, 3) if e else fallback_tmdb


class SimklClient:
    def __init__(self, client_id: str, refresh_token: str | None, access_token: str | None = None, secret_name: str = "SIMKL_REFRESH_TOKEN", label: str = "primary"):
        self.client_id, self.refresh_token, self.access_token = client_id, refresh_token, access_token
        self.secret_name, self.label = secret_name, label
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})

    def _request(self, method: str, path: str, **kwargs: Any) -> requests.Response:
        url, last_exc = f"{SIMKL_API}{path}", None
        for attempt in range(4):
            try:
                resp = self.session.request(method, url, timeout=30, **kwargs)
                if resp.status_code in {429, 500, 502, 503, 504}:
                    wait = min(float(resp.headers.get("Retry-After") or (1.5 * (attempt + 1))), 8.0)
                    log.warning("SIMKL[%s] %s %s -> %d; retry in %.1fs", self.label, method, path, resp.status_code, wait)
                    time.sleep(wait)
                    continue
                return resp
            except requests.RequestException as exc:
                last_exc = exc
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
        raise last_exc or RuntimeError(f"SIMKL[{self.label}] failed: {method} {path}")

    def authenticate(self) -> None:
        if self.refresh_token:
            log.info("Refreshing SIMKL[%s] AUTH V2 token...", self.label)
            resp = self._request(
                "POST", "/oauth2/token",
                headers={"Content-Type": "application/x-www-form-urlencoded", "User-Agent": USER_AGENT},
                data={"grant_type": "refresh_token", "client_id": self.client_id, "refresh_token": self.refresh_token},
            )
            if not resp.ok:
                raise RuntimeError(f"SIMKL[{self.label}] token refresh failed ({resp.status_code}): {resp.text}. Update {self.secret_name}.")
            data = resp.json()
            self.access_token = data["access_token"]
            if (nr := data.get("refresh_token")) and nr != self.refresh_token:
                self._maybe_update_github_secret(self.secret_name, nr)
        elif not self.access_token:
            raise RuntimeError(f"Missing {self.secret_name}.")
        self.session.headers.update({"Authorization": f"Bearer {self.access_token}", "simkl-api-key": self.client_id})

    @staticmethod
    def _maybe_update_github_secret(secret_name: str, secret_value: str) -> None:
        gh_pat, repo = os.getenv("GH_SECRETS_PAT"), os.getenv("GITHUB_REPOSITORY")
        if not gh_pat or not repo:
            log.warning("SIMKL rotated %s, but GH_SECRETS_PAT is unset; rotated token not persisted!", secret_name)
            return
        env = {**os.environ, "GH_TOKEN": gh_pat}
        proc = subprocess.run(["gh", "secret", "set", secret_name, "--repo", repo, "--body", secret_value], env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            log.warning("Failed updating secret %s (rc=%d): %s", secret_name, proc.returncode, proc.stderr.strip())
        else:
            log.info("Auto-updated rotated secret %s.", secret_name)

    def _get_json(self, path: str, params: dict[str, Any] | None = None, allow_not_found: bool = False) -> Any:
        q = {"client_id": self.client_id, "app-name": "nuvio-ai-catalogs", "app-version": "10.0", **(params or {})}
        resp = self._request("GET", path, params=q)
        if resp.status_code == 204 or (allow_not_found and resp.status_code == 404):
            return {}
        resp.raise_for_status()
        return resp.json() if resp.text.strip() else {}

    def _get_activities(self) -> dict[str, Any]:
        q = {"client_id": self.client_id, "app-name": "nuvio-ai-catalogs", "app-version": "10.0"}
        resp = self._request("GET", "/sync/activities", params=q)
        if resp.status_code == 405:
            resp = self._request("POST", "/sync/activities", params=q)
        resp.raise_for_status()
        return resp.json() if resp.text.strip() else {}

    @staticmethod
    def _extract_simkl_id(entry: Any, item_key: str) -> int | None:
        if isinstance(entry, int):
            return entry
        if not isinstance(entry, dict):
            return None
        nested = entry.get(item_key)
        if isinstance(nested, dict):
            sid = safe_int((nested.get("ids") or {}).get("simkl") or nested.get("simkl"))
            if sid:
                return sid
        return safe_int((entry.get("ids") or {}).get("simkl") or entry.get("simkl"))

    @staticmethod
    def _normalize_entry(simkl_type: str, item_key: str, entry: dict[str, Any]) -> dict[str, Any] | None:
        media = entry.get(item_key) or {}
        ids = media.get("ids") or {}
        sid = safe_int(ids.get("simkl"))
        if not sid:
            return None
        at = (entry.get("anime_type") or "").lower() if simkl_type == "anime" else ""
        mt = "movie" if (simkl_type == "movies" or (simkl_type == "anime" and at == "movie")) else "series"
        return {
            "simkl_id": sid, "simkl_type": simkl_type, "anime_type": at, "type": mt,
            "title": str(media.get("title") or "Unknown"), "year": safe_int(media.get("year")),
            "imdb_id": normalize_imdb(ids.get("imdb")), "tmdb_id": safe_int(ids.get("tmdb")),
            "status": str(entry.get("status") or "").lower(), "rating": safe_int(entry.get("user_rating")),
            "watched_episodes_count": safe_int(entry.get("watched_episodes_count")) or 0,
            "last_watched_at": str(entry.get("last_watched_at") or ""),
            "added_at": str(entry.get("added_to_watchlist_at") or ""),
            "memo": parse_simkl_memo(entry.get("memo")),
        }

    def _fetch_paused_playbacks(self) -> list[dict[str, Any]]:
        try:
            data = self._get_json("/sync/playback", allow_not_found=True)
        except Exception as exc:
            log.warning("SIMKL[%s] /sync/playback error (%s); continuing.", self.label, exc)
            return []
        rows = data if isinstance(data, list) else (data.get("playback") or data.get("items") or []) if isinstance(data, dict) else []
        out = []
        for e in rows:
            if not isinstance(e, dict):
                continue
            media, mt = (e.get("movie") or {}, "movie") if (e.get("movie") or str(e.get("type") or "").lower() == "movie") else (e.get("show") or e.get("anime") or {}, "series")
            ids = media.get("ids") or {}
            out.append({"type": mt, "title": str(media.get("title") or ""), "year": safe_int(media.get("year")), "simkl_id": safe_int(ids.get("simkl")), "imdb_id": normalize_imdb(ids.get("imdb")), "tmdb_id": safe_int(ids.get("tmdb"))})
        return out

    def fetch_library(self, sync_state: dict[str, Any] | None = None, block_anime: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
        state = sync_state if (isinstance(sync_state, dict) and sync_state.get("schema") == SIMKL_SYNC_SCHEMA) else {}
        prev_act = dict(state.get("activities") or {})
        snap = {k: dict((state.get("snapshot") or {}).get(k) or {}) for k in ("movies", "shows", "anime")}
        new_act = self._get_activities()
        has_base = bool(prev_act) and any(snap.values())

        for ep, ak, ik in (("movies", "movies", "movie"), ("shows", "tv_shows", "show"), ("anime", "anime", "show")):
            pb, cb = prev_act.get(ak) or {}, new_act.get(ak) or {}
            if not has_base:
                log.info("SIMKL[%s] initial full sync: %s", self.label, ep)
                data = self._get_json(f"/sync/all-items/{ep}", params={"memos": "yes"})
                snap[ep] = {str(r["simkl_id"]): r for e in ((data.get(ep) or []) if isinstance(data, dict) else []) if (r := self._normalize_entry(ep, ik, e))}
                continue
            if cb.get("removed_from_list") and cb.get("removed_from_list") != pb.get("removed_from_list"):
                id_data = self._get_json(f"/sync/all-items/{ep}", params={"extended": "simkl_ids_only"})
                raw_l = id_data.get(ep) if isinstance(id_data, dict) else (id_data if isinstance(id_data, list) else None)
                if isinstance(raw_l, list):
                    live = {str(s) for e in raw_l if (s := self._extract_simkl_id(e, ik))}
                    if live or len(raw_l) == 0:
                        snap[ep] = {sid: rec for sid, rec in snap[ep].items() if sid in live}
            if {k: v for k, v in cb.items() if k != "removed_from_list"} != {k: v for k, v in pb.items() if k != "removed_from_list"}:
                pts = pb.get("all") or prev_act.get("all")
                params = {"memos": "yes", **({"date_from": shift_iso_minus_sec(str(pts), 120)} if pts else {})}
                log.info("SIMKL[%s] delta sync %s (%s)", self.label, ep, params.get("date_from", "full"))
                data = self._get_json(f"/sync/all-items/{ep}", params=params)
                for e in ((data.get(ep) or []) if isinstance(data, dict) else []):
                    if (r := self._normalize_entry(ep, ik, e)):
                        snap[ep][str(r["simkl_id"])] = r
            else:
                log.info("SIMKL[%s] %s unchanged (%d cached).", self.label, ep, len(snap[ep]))

        paused = self._fetch_paused_playbacks()
        pb_sids: set[int] = set()
        all_items: dict[str, list[dict[str, Any]]] = {"movie": [], "series": []}
        ptw_items: dict[str, list[dict[str, Any]]] = {"movie": [], "series": []}
        ex_imdb: set[str] = set()
        ex_tmdb: dict[str, set[int]] = {"movie": set(), "series": set()}
        ex_ty: dict[str, set[tuple[str, int]]] = {"movie": set(), "series": set()}
        ptw_imdb: set[str] = set()
        ptw_tmdb: dict[str, set[int]] = {"movie": set(), "series": set()}
        km_loved, km_disliked, seen_s = [], [], set()

        for pb in paused:
            mt = pb["type"]
            if pb.get("simkl_id"):
                pb_sids.add(pb["simkl_id"])
            if pb.get("imdb_id"):
                ex_imdb.add(pb["imdb_id"])
            if pb.get("tmdb_id"):
                ex_tmdb[mt].add(pb["tmdb_id"])
            ex_ty[mt].update(make_title_year_keys(pb.get("title"), pb.get("year")))

        for ep in ("movies", "shows", "anime"):
            for rec in snap[ep].values():
                mt, sid, iid, tid = rec["type"], rec["simkl_id"], rec.get("imdb_id"), rec.get("tmdb_id")
                st, rtg, memo, title = rec.get("status") or "", rec.get("rating"), rec.get("memo") or "", rec.get("title") or "Unknown"
                has_w = (rtg is not None) or (int(rec.get("watched_episodes_count") or 0) > 0) or bool(rec.get("last_watched_at")) or (sid in pb_sids)
                is_ptw = (st == "plantowatch") and (not has_w)
                if is_ptw:
                    if iid:
                        ptw_imdb.add(iid)
                    if tid:
                        ptw_tmdb[mt].add(tid)
                else:
                    if iid:
                        ex_imdb.add(iid)
                    if tid:
                        ex_tmdb[mt].add(tid)
                    ex_ty[mt].update(make_title_year_keys(title, rec.get("year")))
                if ("#kids" in memo.lower()) or ("#dzieci" in memo.lower()):
                    if st in {"dropped", "notinteresting"} or (rtg is not None and rtg <= 5):
                        km_disliked.append(title)
                    elif st in {"completed", "watching"} and (rtg is None or rtg >= 7):
                        km_loved.append(title)
                    continue
                if (block_anime and ep == "anime") or (mt, sid) in seen_s:
                    continue
                seen_s.add((mt, sid))
                out_i = {"type": mt, "title": title, "year": rec.get("year"), "simkl_id": sid, "imdb_id": iid, "tmdb_id": tid, "status": st, "rating": rtg, "last_watched_at": rec.get("last_watched_at") or rec.get("added_at") or "", "memo": memo}
                all_items[mt].append(out_i)
                if is_ptw:
                    ptw_items[mt].append(out_i)

        return (
            {"items": all_items, "plantowatch_items": ptw_items, "exclusion_imdb": ex_imdb, "exclusion_tmdb": ex_tmdb, "exclusion_title_year": ex_ty, "plantowatch_imdb": ptw_imdb, "plantowatch_tmdb": ptw_tmdb, "kids_memo_loved": sorted(set(km_loved)), "kids_memo_disliked": sorted(set(km_disliked)), "paused_count": len(paused)},
            {"schema": SIMKL_SYNC_SCHEMA, "activities": new_act, "snapshot": snap},
        )


def _expand_cached_details(raw: dict[str, Any]) -> dict[str, Any]:
    pp, bp = raw.get("pp"), raw.get("bp")
    pf, pt = list(raw.get("pf") or []), list(raw.get("pt") or [])
    pall = list(dict.fromkeys(pf + pt))
    return {
        "v": raw.get("v"), "tmdb_id": raw["id"], "imdb_id": raw.get("im"), "type": raw["tp"],
        "title": raw.get("t") or "Unknown", "original_title": raw.get("ot") or raw.get("t") or "Unknown",
        "year": raw.get("y") or "", "release_date": raw.get("rd") or "", "theatrical_date": raw.get("th") or "",
        "overview": raw.get("ov") or "", "has_pl_localization": bool(raw.get("pl_loc")),
        "has_pl_translation": bool(raw.get("pl_tr")), "has_pl_theatrical": bool(raw.get("plt")),
        "pl_flatrate": pf, "pl_tvod": pt, "pl_providers": pall[:5], "in_pl_vod": bool(pall),
        "genres": list(raw.get("gn") or []), "genre_ids": list(raw.get("gi") or []),
        "keywords": list(raw.get("kw") or []), "companies": list(raw.get("co") or []),
        "origin_country": list(raw.get("oc") or []), "production_countries": list(raw.get("pc") or []),
        "adult": bool(raw.get("ad")), "certifications": list(raw.get("cf") or []),
        "certs_by_country": dict(raw.get("cc") or {}), "has_digital_release": bool(raw.get("dig")),
        "runtime": raw.get("rt"), "status": raw.get("st") or "", "series_type": raw.get("stp") or "",
        "number_of_seasons": raw.get("ns"), "number_of_episodes": raw.get("ne"), "collection_id": raw.get("cid"),
        "vote_average": raw.get("va", 0.0), "vote_count": raw.get("vc", 0), "popularity": raw.get("pop", 0.0),
        "original_language": raw.get("ol") or "",
        "poster": f"{TMDB_IMG_POSTER}{pp}" if pp else None, "background": f"{TMDB_IMG_BACKDROP}{bp}" if bp else None,
        "cached_at": raw.get("ca"), "last_used": raw.get("lu"),
    }


def _compact_for_disk(det: dict[str, Any], pp: str | None, bp: str | None) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "v": CACHE_SCHEMA_VERSION, "id": det["tmdb_id"], "im": det["imdb_id"], "tp": det["type"],
        "t": det["title"], "y": det["year"], "rd": det["release_date"], "ov": (det.get("overview") or "")[:240],
        "gn": det.get("genres") or [], "gi": det.get("genre_ids") or [], "va": det.get("vote_average", 0.0),
        "vc": det.get("vote_count", 0), "pop": det.get("popularity", 0.0), "ol": det.get("original_language") or "",
        "pp": pp, "ca": det.get("cached_at"), "lu": det.get("last_used"),
    }
    for k, v in (
        ("ot", det.get("original_title") if det.get("original_title") != det["title"] else None),
        ("th", det.get("theatrical_date")), ("bp", bp), ("pl_loc", 1 if det.get("has_pl_localization") else None),
        ("pl_tr", 1 if det.get("has_pl_translation") else None), ("plt", 1 if det.get("has_pl_theatrical") else None),
        ("pf", (det.get("pl_flatrate") or [])[:4] or None), ("pt", (det.get("pl_tvod") or [])[:3] or None),
        ("kw", (det.get("keywords") or [])[:14] or None), ("co", (det.get("companies") or [])[:8] or None),
        ("oc", det.get("origin_country") or None), ("pc", det.get("production_countries") or None),
        ("ad", 1 if det.get("adult") else None), ("cf", det.get("certifications") or None),
        ("cc", det.get("certs_by_country") or None), ("dig", 1 if det.get("has_digital_release") else None),
        ("rt", det.get("runtime")), ("st", det.get("status") or None), ("stp", det.get("series_type") or None),
        ("ns", det.get("number_of_seasons")), ("ne", det.get("number_of_episodes")), ("cid", det.get("collection_id")),
    ):
        if v:
            rec[k] = v
    return rec


class TmdbClient:
    def __init__(
        self, api_key: str, language: str = "pl-PL", extracted_cert_countries: set[str] | None = None,
        disk_cache: dict[str, Any] | None = None, company_cache: dict[str, int] | None = None,
        keyword_cache: dict[str, int] | None = None, collection_cache: dict[str, Any] | None = None,
        creator_cache: dict[str, Any] | None = None, cache_ttl_days: int = 21,
        cache_ttl_recent_days: int = 3, aux_cache_ttl_days: int = 14, prune_unused_days: int = 14, max_workers: int = 12,
    ):
        self.api_key, self.language = api_key, language
        self.cert_countries = extracted_cert_countries or {"US", "GB", "DE", "PL", "CA", "AU", "FR", "NL", "ES", "BR", "IT", "NZ"}
        self.use_query_key = len(api_key) <= 60
        self.cache_ttl_days, self.cache_ttl_recent_days = cache_ttl_days, cache_ttl_recent_days
        self.aux_cache_ttl_days, self.prune_unused_days = aux_cache_ttl_days, prune_unused_days
        self.max_workers = max(1, min(max_workers, 15))
        self._local, self._lock = threading.local(), threading.Lock()
        self.disk_cache, self.company_cache, self.keyword_cache = dict(disk_cache or {}), dict(company_cache or {}), dict(keyword_cache or {})
        self.collection_cache, self.creator_cache = dict(collection_cache or {}), dict(creator_cache or {})
        self._cache_hits = self._cache_misses = 0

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
        q = {**(params or {}), **({"api_key": self.api_key} if self.use_query_key else {})}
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
    def _ep(mt: Literal["movie", "series"]) -> str:
        return "movie" if mt == "movie" else "tv"

    def find_tmdb_both_by_imdb(self, imdb_id: str) -> tuple[int | None, int | None]:
        d = self._get(f"/find/{imdb_id}", {"external_source": "imdb_id"})
        mr, tr = d.get("movie_results") or [], d.get("tv_results") or []
        return (safe_int(mr[0].get("id")) if mr else None), (safe_int(tr[0].get("id")) if tr else None)

    def find_tmdb_id_by_imdb(self, imdb_id: str, mt: Literal["movie", "series"]) -> int | None:
        m, s = self.find_tmdb_both_by_imdb(imdb_id)
        return m if mt == "movie" else s

    def resolve_company_ids(self, names: list[str]) -> list[int]:
        ids = []
        for name in names:
            k = name.strip().lower()
            if not k:
                continue
            if k in self.company_cache:
                ids.append(self.company_cache[k])
                continue
            res = (self._get("/search/company", {"query": name, "page": 1}) or {}).get("results") or []
            ch = next((safe_int(r.get("id")) for r in res if (r.get("name") or "").strip().lower() == k), None) or (safe_int(res[0].get("id")) if res else None)
            if ch:
                self.company_cache[k] = ch
                ids.append(ch)
        return sorted(set(ids))

    def resolve_keyword_ids(self, names: list[str]) -> list[int]:
        ids = []
        for name in names:
            k = name.strip().lower()
            if not k:
                continue
            if k in self.keyword_cache:
                ids.append(self.keyword_cache[k])
                continue
            res = (self._get("/search/keyword", {"query": name, "page": 1}) or {}).get("results") or []
            ch = next((safe_int(r.get("id")) for r in res if (r.get("name") or "").strip().lower() == k), None) or (safe_int(res[0].get("id")) if res else None)
            if ch:
                self.keyword_cache[k] = ch
                ids.append(ch)
        return sorted(set(ids))

    def _is_aux_fresh(self, entry: Any) -> bool:
        if not isinstance(entry, dict) or not entry.get("ts"):
            return False
        try:
            return (utc_now() - dt.datetime.fromisoformat(str(entry["ts"]).replace("Z", "+00:00"))).days < self.aux_cache_ttl_days
        except ValueError:
            return False

    def get_collection_parts(self, collection_id: int) -> list[dict[str, Any]]:
        k = str(collection_id)
        with self._lock:
            cached = self.collection_cache.get(k)
            if self._is_aux_fresh(cached):
                return list(cached.get("parts") or [])
        d = self._get(f"/collection/{collection_id}", {"language": "en-US"})
        parts = sorted([{"id": pid, "release_date": p.get("release_date") or "9999-12-31"} for p in (d.get("parts") or []) if (pid := safe_int(p.get("id")))], key=lambda x: x["release_date"])
        with self._lock:
            self.collection_cache[k] = {"ts": iso_now(), "parts": parts}
        return parts

    def extract_creator_graph(self, mt: Literal["movie", "series"], top_seeds: list[dict[str, Any]]) -> tuple[list[int], list[int]]:
        ep, pc, kc = self._ep(mt), Counter(), Counter()

        def _inspect(seed: dict[str, Any]):
            tid = seed.get("tmdb_id") or (self.find_tmdb_id_by_imdb(seed["imdb_id"], mt) if seed.get("imdb_id") else None)
            if not tid:
                return [], []
            ck = f"{mt}:{tid}"
            with self._lock:
                c = self.creator_cache.get(ck)
            if self._is_aux_fresh(c):
                return list(c.get("people") or []), list(c.get("kw_ids") or [])
            d = self._get(f"/{ep}/{tid}", {"language": "en-US", "append_to_response": "credits,keywords" if mt == "movie" else "keywords"})
            pids = [int(x["id"]) for x in ((d.get("credits") or {}).get("crew") or []) if x.get("job") == "Director" and safe_int(x.get("id"))] if mt == "movie" else [int(x["id"]) for x in (d.get("created_by") or []) if safe_int(x.get("id"))]
            kb = d.get("keywords") or {}
            kids = [int(k["id"]) for k in ((kb.get("keywords") if mt == "movie" else kb.get("results")) or []) if safe_int(k.get("id"))][:8]
            with self._lock:
                self.creator_cache[ck] = {"ts": iso_now(), "people": pids, "kw_ids": kids}
            return pids, kids

        with ThreadPoolExecutor(max_workers=min(self.max_workers, 8)) as ex:
            for fut in as_completed([ex.submit(_inspect, s) for s in top_seeds[:8]]):
                try:
                    p, k = fut.result()
                    pc.update(p)
                    kc.update(k)
                except Exception:
                    continue
        return [p for p, _ in pc.most_common(6)], ([k for k, c in kc.most_common(10) if c >= 2][:6] or [k for k, _ in kc.most_common(4)])

    def _extract_certs_and_releases(self, mt: Literal["movie", "series"], data: dict[str, Any]):
        today, cbc, flat = utc_now().strftime("%Y-%m-%d"), {}, set()
        has_dig, th_date, pl_th = False, "", False
        if mt == "movie":
            for cb in (data.get("release_dates") or {}).get("results") or []:
                iso = (cb.get("iso_3166_1") or "").upper()
                for rd in cb.get("release_dates") or []:
                    rt, rdt = safe_int(rd.get("type")), (rd.get("release_date") or "")[:10]
                    if rt in {4, 5, 6} and rdt and rdt <= today:
                        has_dig = True
                    if rt in {2, 3} and rdt and rdt <= today:
                        if not th_date or rdt < th_date:
                            th_date = rdt
                        if iso == "PL":
                            pl_th = True
                    if iso in self.cert_countries:
                        c = normalize_cert(rd.get("certification"))
                        if c not in UNRATED_CERT_MARKERS:
                            cbc.setdefault(iso, []).append(c)
                            flat.add(c)
        else:
            has_dig = True
            for cr in (data.get("content_ratings") or {}).get("results") or []:
                iso = (cr.get("iso_3166_1") or "").upper()
                if iso in self.cert_countries:
                    r = normalize_cert(cr.get("rating"))
                    if r not in UNRATED_CERT_MARKERS:
                        cbc.setdefault(iso, []).append(r)
                        flat.add(r)
        return {k: sorted(set(v)) for k, v in cbc.items()}, sorted(flat), has_dig, th_date, pl_th

    @staticmethod
    def _extract_pl_providers_split(data: dict[str, Any]) -> tuple[list[str], list[str]]:
        pl_b = ((data.get("watch/providers") or {}).get("results") or {}).get("PL") or {}
        flat, tvod, seen = [], [], set()
        for b in ("flatrate", "free", "ads"):
            for p in pl_b.get(b) or []:
                pn = (p.get("provider_name") or "").strip()
                if pn and pn.lower() not in seen:
                    seen.add(pn.lower())
                    flat.append(pn)
        for b in ("rent", "buy"):
            for p in pl_b.get(b) or []:
                pn = (p.get("provider_name") or "").strip()
                if pn and pn.lower() not in seen:
                    seen.add(pn.lower())
                    tvod.append(pn)
        return flat[:4], tvod[:3]

    @staticmethod
    def _has_polish_translation(data: dict[str, Any]) -> bool:
        return any((tr.get("iso_639_1") or "").lower() == "pl" and ((tr.get("data") or {}).get("title") or (tr.get("data") or {}).get("name") or (tr.get("data") or {}).get("overview") or "").strip() for tr in ((data.get("translations") or {}).get("translations") or []))

    def _is_cache_fresh(self, e: dict[str, Any]) -> bool:
        if e.get("v") != CACHE_SCHEMA_VERSION or not e.get("ca"):
            return False
        try:
            age = (utc_now() - dt.datetime.fromisoformat(str(e["ca"]).replace("Z", "+00:00"))).days
        except ValueError:
            return False
        rd, rec, yr = str(e.get("rd") or ""), False, False
        if len(rd) >= 10:
            try:
                ra = (utc_now().date() - dt.date.fromisoformat(rd[:10])).days
                rec, yr = ra <= 180, ra <= 365
            except ValueError:
                pass
        imm = rec or (e.get("tp") == "movie" and not e.get("dig")) or (int(e.get("vc") or 0) < 30) or (yr and not e.get("pf") and not e.get("pt"))
        return age < (self.cache_ttl_recent_days if imm else self.cache_ttl_days)

    def get_details(self, mt: Literal["movie", "series"], tmdb_id: int) -> dict[str, Any] | None:
        ck = f"{mt}:{tmdb_id}"
        with self._lock:
            cached = self.disk_cache.get(ck)
            if cached and self._is_cache_fresh(cached):
                self._cache_hits += 1
                cached["lu"] = iso_now()
                return _expand_cached_details(cached)
        ep = self._ep(mt)
        app = "external_ids,release_dates,keywords,watch/providers,translations" if mt == "movie" else "external_ids,content_ratings,keywords,watch/providers,translations"
        data = self._get(f"/{ep}/{tmdb_id}", {"language": self.language, "append_to_response": app})
        if not data or not data.get("id"):
            return None
        pl_ov = (data.get("overview") or "").strip()
        ov = pl_ov or (((self._get(f"/{ep}/{tmdb_id}", {"language": "en-US"}) or {}).get("overview") or "").strip() if self.language != "en-US" else "")
        title = data.get("title") if mt == "movie" else data.get("name")
        ot = data.get("original_title") if mt == "movie" else data.get("original_name")
        rd = (data.get("release_date") if mt == "movie" else data.get("first_air_date")) or ""
        g_objs = data.get("genres") or []
        kb = data.get("keywords") or {}
        kws = [str(k["name"]).lower() for k in ((kb.get("keywords") if mt == "movie" else kb.get("results")) or []) if k.get("name")][:16]
        cos, sc = [], set()
        for src in ((data.get("production_companies") or [])[:6], (data.get("networks") or [])[:4]):
            for co in src:
                cn = (co.get("name") or "").strip()
                if cn and cn.lower() not in sc:
                    sc.add(cn.lower())
                    cos.append(cn)
        cbc, fc, dig, thd, pl_th = self._extract_certs_and_releases(mt, data)
        pf, pt = self._extract_pl_providers_split(data)
        pall = list(dict.fromkeys(pf + pt))
        epr = [x for x in (safe_int(v) for v in (data.get("episode_run_time") or [])) if x]
        pp, bp, now_s = data.get("poster_path"), data.get("backdrop_path"), iso_now()
        full = {
            "v": CACHE_SCHEMA_VERSION, "tmdb_id": int(data["id"]),
            "imdb_id": normalize_imdb(data.get("imdb_id") or (data.get("external_ids") or {}).get("imdb_id")),
            "type": mt, "title": title or "Unknown", "original_title": ot or title or "Unknown",
            "year": rd[:4] if len(rd) >= 4 else "", "release_date": rd, "theatrical_date": thd, "overview": ov[:240],
            "has_pl_localization": bool(pl_ov), "has_pl_translation": self._has_polish_translation(data), "has_pl_theatrical": pl_th,
            "pl_flatrate": pf, "pl_tvod": pt, "pl_providers": pall[:5], "in_pl_vod": bool(pall),
            "genres": [g["name"] for g in g_objs if g.get("name")], "genre_ids": [int(g["id"]) for g in g_objs if g.get("id")],
            "keywords": kws, "companies": cos[:8],
            "origin_country": [str(c).upper() for c in (data.get("origin_country") or []) if c],
            "production_countries": [str(c.get("iso_3166_1")).upper() for c in (data.get("production_countries") or []) if c.get("iso_3166_1")],
            "adult": bool(data.get("adult", False)), "certifications": fc, "certs_by_country": cbc,
            "has_digital_release": dig, "runtime": safe_int(data.get("runtime")) if mt == "movie" else (epr[0] if epr else None),
            "status": (data.get("status") or "").strip(), "series_type": (data.get("type") or "").strip() if mt == "series" else "",
            "number_of_seasons": safe_int(data.get("number_of_seasons")) if mt == "series" else None,
            "number_of_episodes": safe_int(data.get("number_of_episodes")) if mt == "series" else None,
            "collection_id": safe_int((data.get("belongs_to_collection") or {}).get("id")) if mt == "movie" else None,
            "vote_average": round(float(data.get("vote_average") or 0.0), 1), "vote_count": int(data.get("vote_count") or 0),
            "popularity": round(float(data.get("popularity") or 0.0), 1), "original_language": (data.get("original_language") or "").lower(),
            "poster": f"{TMDB_IMG_POSTER}{pp}" if pp else None, "background": f"{TMDB_IMG_BACKDROP}{bp}" if bp else None,
            "cached_at": now_s, "last_used": now_s,
        }
        crec = _compact_for_disk(full, pp, bp)
        with self._lock:
            self._cache_misses += 1
            self.disk_cache[ck] = crec
        return full

    def batch_get_details(self, mt: Literal["movie", "series"], tids: list[int]) -> dict[int, dict[str, Any]]:
        uids, res = list(dict.fromkeys(tids)), {}
        if not uids:
            return res

        def _f(tid: int):
            try:
                return tid, self.get_details(mt, tid)
            except Exception:
                return tid, None

        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            for fut in as_completed([ex.submit(_f, tid) for tid in uids]):
                tid, det = fut.result()
                if det:
                    res[tid] = det
        return res

    def parallel_ranked_endpoints(self, specs: list[tuple[str, dict[str, Any], int, float, str]]) -> list[tuple[str, float, list[dict[str, Any]]]]:
        tasks = [(f"{sn}_{i}", path, {**bp, "page": p, "language": bp.get("language", self.language)}, p, w) for i, (path, bp, pages, w, sn) in enumerate(specs) for p in range(1, pages + 1)]
        by_src, wts = {}, {}

        def _r(src, path, q, p, w):
            try:
                return src, p, w, list((self._get(path, q) or {}).get("results") or [])
            except Exception:
                return src, p, w, []

        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            for fut in as_completed([ex.submit(_r, *t) for t in tasks]):
                src, p, w, items = fut.result()
                wts[src] = w
                by_src.setdefault(src, []).append((p, items))
        out = []
        for s, pr in by_src.items():
            merged = [it for _, its in sorted(pr) for it in its]
            if merged:
                out.append((s, wts[s], merged))
        return out

    def parallel_discover_rrf(self, mt: Literal["movie", "series"], qspecs: list[tuple[dict[str, Any], int, float, str]], block_anime: bool = True):
        ep = self._ep(mt)
        ep_specs = []
        for bp, pg, w, sn in qspecs:
            q = {**bp, "include_adult": "false"}
            if block_anime:
                existing_kw = q.get("without_keywords", "")
                q["without_keywords"] = f"{existing_kw},{TMDB_ANIME_KEYWORD_ID}".strip(",")
            ep_specs.append((f"/discover/{ep}", q, pg, w, sn))
        return self.parallel_ranked_endpoints(ep_specs)

    def parallel_search_queries_rrf(self, mt: Literal["movie", "series"], queries: list[str], weight: float = 2.2):
        ep = self._ep(mt)

        def _s(qt: str):
            try:
                data = self._get(f"/search/{ep}", {"query": qt, "include_adult": "false", "language": self.language, "page": 1})
                return f"search:{qt}", weight, list((data or {}).get("results") or [])[:5]
            except Exception:
                return f"search:{qt}", weight, []

        out = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            for fut in as_completed([ex.submit(_s, q) for q in queries if q.strip()]):
                res = fut.result()
                if res[2]:
                    out.append(res)
        return out

    def parallel_seed_recs_rrf(self, mt: Literal["movie", "series"], seeds: list[dict[str, Any]], weight: float = 1.6):
        ep = self._ep(mt)

        def _r(seed: dict[str, Any]):
            tid = seed.get("tmdb_id") or (self.find_tmdb_id_by_imdb(seed["imdb_id"], mt) if seed.get("imdb_id") else None)
            if not tid:
                return "", weight, []
            try:
                data = self._get(f"/{ep}/{tid}/recommendations", {"page": 1, "language": self.language})
                return f"seed:{tid}", weight, list((data or {}).get("results") or [])
            except Exception:
                return f"seed:{tid}", weight, []

        out = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            for fut in as_completed([ex.submit(_r, s) for s in seeds]):
                res = fut.result()
                if res[0] and res[2]:
                    out.append(res)
        return out

    def pruned_cache(self, max_entries: int = 4200) -> dict[str, Any]:
        now, fresh = utc_now(), []
        for k, e in self.disk_cache.items():
            lu = e.get("lu") or e.get("ca")
            if e.get("v") != CACHE_SCHEMA_VERSION or not lu:
                continue
            try:
                if (now - dt.datetime.fromisoformat(str(lu).replace("Z", "+00:00"))).days <= self.prune_unused_days:
                    fresh.append((k, e))
            except ValueError:
                continue
        fresh.sort(key=lambda kv: str(kv[1].get("lu") or kv[1].get("ca") or ""), reverse=True)
        return dict(fresh[:max_entries])

    def pruned_aux_cache(self, raw: dict[str, Any], max_entries: int = 600) -> dict[str, Any]:
        return dict(sorted([(k, v) for k, v in raw.items() if self._is_aux_fresh(v)], key=lambda kv: str(kv[1].get("ts") or ""), reverse=True)[:max_entries])

    @staticmethod
    def compact_raw(mt: Literal["movie", "series"], item: dict[str, Any], rrf_score: float = 0.0) -> dict[str, Any]:
        rd = (item.get("release_date") if mt == "movie" else item.get("first_air_date")) or ""
        gids = [int(g) for g in (item.get("genre_ids") or [])]
        return {
            "tmdb_id": int(item["id"]), "title": (item.get("title") if mt == "movie" else item.get("name")) or "Unknown",
            "year": rd[:4], "release_date": rd, "genres": [TMDB_GENRE_MAP[g] for g in gids if g in TMDB_GENRE_MAP],
            "genre_ids": gids, "origin_country": [str(c).upper() for c in (item.get("origin_country") or []) if c],
            "vote_average": round(float(item.get("vote_average") or 0.0), 1), "vote_count": int(item.get("vote_count") or 0),
            "popularity": round(float(item.get("popularity") or 0.0), 1), "original_language": (item.get("original_language") or "").lower(),
            "overview": (item.get("overview") or "")[:190], "rrf_score": round(rrf_score, 6),
        }


def _tokenize_tfidf(text: str) -> list[str]:
    return [t for t in normalize_text(text).split() if len(t) >= 3]


def _l2_normalize(vec: list[float]) -> list[float]:
    n = math.sqrt(sum(v * v for v in vec))
    return [v / n for v in vec] if n > 1e-12 else vec


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _encode_int8_b64(vec: list[float]) -> str:
    return base64.b64encode(array.array("b", (max(-127, min(127, int(round(v * 127.0)))) for v in _l2_normalize(vec))).tobytes()).decode("ascii")


def _decode_int8_b64(b64_str: str) -> list[float]:
    arr = array.array("b")
    arr.frombytes(base64.b64decode(b64_str.encode("ascii")))
    return _l2_normalize([v / 127.0 for v in arr])


def build_semantic_text(det: dict[str, Any]) -> str:
    t_line = f"{det.get('title', '')} ({det.get('original_title', '')}) {det.get('year', '')}".strip()
    parts = [t_line]
    if det.get("genres"):
        parts.append("Genres: " + ", ".join(det["genres"]))
    if det.get("keywords"):
        parts.append("Keywords: " + ", ".join(det["keywords"][:10]))
    if det.get("companies"):
        parts.append("Studios: " + ", ".join(det["companies"][:5]))
    if det.get("overview"):
        parts.append("Overview: " + det["overview"][:220])
    return " | ".join(p for p in parts if p)


class SemanticEngine:
    def __init__(self, api_key: str, emb_cfg: dict[str, Any], disk_cache: dict[str, Any] | None = None, cached_model: str = ""):
        self.enabled = bool(emb_cfg.get("enabled", True))
        self.primary_model = str(emb_cfg.get("model") or "gemini-embedding-2")
        self.fallback_model = str(emb_cfg.get("fallback_model") or "gemini-embedding-001")
        self.dim = int(emb_cfg.get("output_dimensionality", 256))
        self.batch_size = max(8, min(int(emb_cfg.get("batch_size", 64)), 100))
        self.max_new_per_run = int(emb_cfg.get("max_new_per_run", 600))
        self.max_cache_entries = int(emb_cfg.get("max_cache_entries", 2000))
        self.prune_unused_days = int(emb_cfg.get("prune_unused_days", 21))
        self.num_clusters = max(2, int(emb_cfg.get("num_taste_clusters", 4)))
        self.neg_alpha = float(emb_cfg.get("negative_penalty_alpha", 0.45))
        self.client = genai.Client(api_key=api_key) if self.enabled else None
        self.active_model = cached_model or self.primary_model
        self.disk_cache: dict[str, dict[str, Any]] = dict(disk_cache or {}) if cached_model == self.active_model else {}
        self._mem_vecs: dict[str, list[float]] = {}
        self.embedded_new_count, self.api_failed = 0, False

    def get_vector(self, key: str) -> list[float] | None:
        if key in self._mem_vecs:
            return self._mem_vecs[key]
        raw = self.disk_cache.get(key)
        if raw and raw.get("v"):
            try:
                vec = _decode_int8_b64(raw["v"])
                if len(vec) == self.dim:
                    raw["lu"] = iso_now()
                    self._mem_vecs[key] = vec
                    return vec
            except Exception:
                return None
        return None

    def ensure_embeddings(self, key_text_pairs: list[tuple[str, str]]) -> None:
        if not self.enabled or self.api_failed or not self.client:
            return
        missing, seen = [], set()
        for k, t in key_text_pairs:
            if k and t and k not in seen and self.get_vector(k) is None:
                seen.add(k)
                missing.append((k, t[:600]))
        to_embed = missing[: max(0, self.max_new_per_run - self.embedded_new_count)]
        if not to_embed:
            return
        log.info("Embedding %d new records via %s (dim=%d)...", len(to_embed), self.active_model, self.dim)
        now_s = iso_now()
        for i in range(0, len(to_embed), self.batch_size):
            batch = to_embed[i : i + self.batch_size]
            vecs = self._call_embed_api([t for _, t in batch])
            if vecs is None:
                self.api_failed = True
                log.warning("Gemini embeddings unavailable; falling back to local TF-IDF.")
                return
            for (k, _), vec in zip(batch, vecs):
                n = _l2_normalize(vec)
                self._mem_vecs[k] = n
                self.disk_cache[k] = {"v": _encode_int8_b64(n), "lu": now_s}
                self.embedded_new_count += 1
            time.sleep(0.35)

    def _call_embed_api(self, texts: list[str]) -> list[list[float]] | None:
        assert self.client is not None
        models = [self.active_model]
        if self.active_model == self.primary_model and self.fallback_model and self.fallback_model != self.primary_model:
            models.append(self.fallback_model)
        for m in models:
            hard_fail = False
            for attempt in range(3):
                for use_tt in (True, False):
                    try:
                        kw: dict[str, Any] = {"output_dimensionality": self.dim}
                        if use_tt:
                            kw["task_type"] = "SEMANTIC_SIMILARITY"
                        resp = self.client.models.embed_content(model=m, contents=texts, config=types.EmbedContentConfig(**kw))
                        vecs = [list(e.values) for e in (resp.embeddings or [])]
                        if len(vecs) == len(texts):
                            if m != self.active_model:
                                log.warning("Switched embedding model to %s; resetting incompatible cache.", m)
                                self.active_model = m
                                self.disk_cache.clear()
                                self._mem_vecs.clear()
                            return vecs
                    except Exception as exc:
                        es = str(exc)
                        if use_tt and ("task_type" in es.lower() or "INVALID_ARGUMENT" in es):
                            continue
                        if "429" in es or "503" in es or "RESOURCE_EXHAUSTED" in es:
                            time.sleep(2.0 * (attempt + 1))
                            break
                        log.warning("Embed error on %s (%s); trying fallback if available.", m, es[:140])
                        hard_fail = True
                        break
                if hard_fail:
                    break
        return None

    @staticmethod
    def _weighted_mean(wvecs: list[tuple[list[float], float]]) -> list[float]:
        acc = [0.0] * len(wvecs[0][0])
        for v, w in wvecs:
            for i, x in enumerate(v):
                acc[i] += x * w
        return _l2_normalize(acc)

    def build_clusters(self, wvecs: list[tuple[list[float], float]], k: int | None = None) -> list[list[float]]:
        if not wvecs:
            return []
        ku = min(k or self.num_clusters, len(wvecs))
        if ku == 1:
            return [self._weighted_mean(wvecs)]
        ordered = sorted(wvecs, key=lambda x: x[1], reverse=True)
        cents = [ordered[0][0]]
        while len(cents) < ku:
            cents.append(max(ordered, key=lambda vw: min(1.0 - _dot(vw[0], c) for c in cents))[0])
        for _ in range(6):
            bks: list[list[tuple[list[float], float]]] = [[] for _ in range(len(cents))]
            for v, w in wvecs:
                bks[max(range(len(cents)), key=lambda i: _dot(v, cents[i]))].append((v, w))
            cents = [self._weighted_mean(b) if b else cents[i] for i, b in enumerate(bks)]
        return cents

    def score_dense(self, key: str, pos_c: list[list[float]], neg_c: list[float] | None) -> float | None:
        v = self.get_vector(key)
        if v is None or not pos_c:
            return None
        return max(_dot(v, c) for c in pos_c) - self.neg_alpha * max(0.0, _dot(v, neg_c) if neg_c else 0.0)

    def pair_similarity(self, ka: str, da: dict[str, Any], kb: str, db: dict[str, Any]) -> float:
        va, vb = self.get_vector(ka), self.get_vector(kb)
        if va is not None and vb is not None:
            return max(0.0, _dot(va, vb))
        sa = set(da.get("genre_ids") or []) | set((da.get("keywords") or [])[:8]) | set((da.get("companies") or [])[:3])
        sb = set(db.get("genre_ids") or []) | set((db.get("keywords") or [])[:8]) | set((db.get("companies") or [])[:3])
        return (len(sa & sb) / len(sa | sb)) if (sa and sb) else 0.0

    def pruned_cache(self) -> dict[str, dict[str, Any]]:
        now, fresh = utc_now(), []
        for k, e in self.disk_cache.items():
            lu = e.get("lu")
            if not lu:
                continue
            try:
                if (now - dt.datetime.fromisoformat(str(lu).replace("Z", "+00:00"))).days <= self.prune_unused_days:
                    fresh.append((k, e))
            except ValueError:
                continue
        return dict(sorted(fresh, key=lambda kv: str(kv[1].get("lu") or ""), reverse=True)[: self.max_cache_entries])


class LocalTfidfScorer:
    def __init__(self, pos_docs: list[tuple[str, float]], neg_docs: list[str], neg_alpha: float = 0.45):
        self.neg_alpha = neg_alpha
        all_d = [t for t, _ in pos_docs] + list(neg_docs)
        df = Counter()
        for d in all_d:
            df.update(set(_tokenize_tfidf(d)))
        nd = max(1, len(all_d))
        self.idf = {tok: math.log((nd + 1.0) / (c + 1.0)) + 1.0 for tok, c in df.items()}
        self.pos_p = self._merge(pos_docs)
        self.neg_p = self._merge([(d, 1.0) for d in neg_docs]) if neg_docs else {}

    def _vec(self, text: str) -> dict[str, float]:
        toks = _tokenize_tfidf(text)
        if not toks:
            return {}
        v = {t: (1.0 + math.log(c)) * self.idf.get(t, 1.0) for t, c in Counter(toks).items()}
        n = math.sqrt(sum(x * x for x in v.values()))
        return {k: x / n for k, x in v.items()} if n > 1e-12 else {}

    def _merge(self, docs: list[tuple[str, float]]) -> dict[str, float]:
        acc: dict[str, float] = {}
        for d, w in docs:
            for k, x in self._vec(d).items():
                acc[k] = acc.get(k, 0.0) + x * w
        n = math.sqrt(sum(x * x for x in acc.values()))
        return {k: x / n for k, x in acc.items()} if n > 1e-12 else {}

    @staticmethod
    def _sdot(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        if len(a) > len(b):
            a, b = b, a
        return sum(v * b[k] for k, v in a.items() if k in b)

    def score(self, text: str) -> float:
        if not self.pos_p:
            return 0.0
        sv = self._vec(text)
        return (self._sdot(sv, self.pos_p) - self.neg_alpha * self._sdot(sv, self.neg_p)) if sv else 0.0


def _fuse_rrf(ranked_lists: list[tuple[str, float, list[dict[str, Any]]]], rrf_k: int = 60):
    items_by_id, scores = {}, {}
    for _, w, items in ranked_lists:
        seen, rank = set(), 0
        for it in items:
            cid = safe_int(it.get("id"))
            if not cid or cid in seen:
                continue
            seen.add(cid)
            rank += 1
            scores[cid] = scores.get(cid, 0.0) + (w / (rrf_k + rank))
            items_by_id.setdefault(cid, it)
    return items_by_id, scores


def build_ptw_pool(tmdb: TmdbClient, mt: Literal["movie", "series"], recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unres = [r for r in recs if not r.get("tmdb_id") and r.get("imdb_id")]
    rmap: dict[str, int] = {}
    if unres:
        with ThreadPoolExecutor(max_workers=tmdb.max_workers) as ex:
            futs = {ex.submit(tmdb.find_tmdb_id_by_imdb, r["imdb_id"], mt): r["imdb_id"] for r in unres[:80]}
            for f in as_completed(futs):
                tid = f.result()
                if tid:
                    rmap[futs[f]] = tid
    pool, seen = [], set()
    for i, r in enumerate(recs):
        tid = safe_int(r.get("tmdb_id")) or (rmap.get(r["imdb_id"]) if r.get("imdb_id") else None)
        if not tid or tid in seen:
            continue
        seen.add(tid)
        pool.append({"tmdb_id": tid, "title": r.get("title") or "Unknown", "year": str(r.get("year") or ""), "rrf_score": round(1.5 / (60 + i + 1), 6), "in_ptw": True})
    return pool[:150]


def build_adult_pool(
    tmdb: TmdbClient, mt: Literal["movie", "series"], mode: Literal["new", "top5", "pop_pl"], polish_only: bool,
    cfg: dict[str, Any], q_cfg: dict[str, Any], seed_rrf, c_people: list[int], c_kws: list[int], ptw_tmdb: set[int],
    bl_soft: set[str], bc_hard: set[str], bl_hard: set[str], ex_tmdb: set[int], cd_tmdb: set[int], rrf_k: int = 60, block_anime: bool = True,
) -> list[dict[str, Any]]:
    today = utc_now().strftime("%Y-%m-%d")
    min_d = months_ago_str(int(cfg.get("lookback_months", 6))) if mode == "new" else (years_ago_str(int(cfg.get("lookback_years", 5))) if mode == "top5" else "")
    vod_min_d = months_ago_str(int(q_cfg.get("new_movie_vod_primary_lookback_months", 15))) if mode == "new" else ""
    max_p = 340 if mode in {"top5", "pop_pl"} else 220
    min_r = float(cfg.get("min_tmdb_rating", 6.0))
    min_v = int(cfg.get("min_tmdb_votes_movies" if mt == "movie" else "min_tmdb_votes_series", 20))
    excl_l = {l.lower() for l in (cfg.get("exclude_original_languages") or [])} | (set() if polish_only else bl_soft) | bl_hard
    excl_tv = {int(g) for g in (cfg.get("exclude_tv_genre_ids") or [10762, 10763, 10764, 10766, 10767])}

    dgte, dlte = ("primary_release_date.gte", "primary_release_date.lte") if mt == "movie" else ("first_air_date.gte", "first_air_date.lte")
    base: dict[str, Any] = {dlte: today, "vote_average.gte": min_r, "vote_count.gte": min_v}
    if min_d:
        base[dgte] = min_d
    if polish_only:
        base["with_original_language"] = "pl"
    if mt == "series":
        base["without_genres"] = ",".join(str(g) for g in excl_tv)

    rlists, vod_ids = [], set()
    if mode == "pop_pl":
        specs = [({**base, "watch_region": "PL", "with_watch_monetization_types": "flatrate|free|ads|rent|buy", "sort_by": "popularity.desc"}, 12, 2.2, "plv")]
        if polish_only:
            specs += [({**base, "sort_by": "popularity.desc"}, 10, 1.5, "plp"), ({**base, "sort_by": "vote_count.desc"}, 6, 1.2, "plvc")]
        rlists += tmdb.parallel_discover_rrf(mt, specs, block_anime)
        if not polish_only:
            ep = tmdb._ep(mt)
            ex_ep = [(f"/trending/{ep}/week", {}, 5, 2.5, "tr"), ("/movie/popular", {"region": "PL"}, 6, 2.2, "mp") if mt == "movie" else ("/tv/popular", {}, 5, 1.6, "tp")]
            if mt == "series":
                ex_ep.append(("/tv/on_the_air", {}, 3, 1.7, "oa"))
            rlists += tmdb.parallel_ranked_endpoints(ex_ep)
    elif mode == "new":
        specs = [({**base, "sort_by": "popularity.desc"}, 6, 1.4, "np"), ({**base, "sort_by": "vote_average.desc"}, 5, 1.5, "nt"), ({**base, "sort_by": "primary_release_date.desc" if mt == "movie" else "first_air_date.desc"}, 3, 1.0, "nd")]
        if mt == "movie":
            vq = {**{k: v for k, v in base.items() if k != "primary_release_date.gte"}, "primary_release_date.gte": vod_min_d, "with_release_type": "4|5", "release_date.gte": min_d, "release_date.lte": today, "sort_by": "popularity.desc"}
            vres = tmdb.parallel_discover_rrf(mt, [(vq, 6, 2.2, "fvod")], block_anime)
            for _, _, vits in vres:
                for vi in vits:
                    vid = safe_int(vi.get("id"))
                    if vid:
                        vod_ids.add(vid)
            rlists += vres
        if c_people and not polish_only:
            specs.append(({**base, "with_people": "|".join(map(str, c_people)), "sort_by": "vote_average.desc"}, 2, 2.4, "cp"))
        if c_kws and not polish_only:
            specs.append(({**base, "with_keywords": "|".join(map(str, c_kws)), "sort_by": "popularity.desc"}, 2, 1.8, "ck"))
        rlists += tmdb.parallel_discover_rrf(mt, specs, block_anime) + seed_rrf
    else:
        specs = [({**base, "sort_by": "vote_average.desc"}, 12, 1.8, "t5r"), ({**base, "sort_by": "popularity.desc"}, 8, 1.2, "t5p"), ({**base, "sort_by": "vote_count.desc"}, 6, 1.5, "t5v")]
        if c_people and not polish_only:
            specs.append(({**base, "with_people": "|".join(map(str, c_people)), "sort_by": "vote_average.desc"}, 2, 2.6, "cp"))
        if c_kws and not polish_only:
            specs.append(({**base, "with_keywords": "|".join(map(str, c_kws)), "sort_by": "vote_average.desc"}, 2, 2.0, "ck"))
        rlists += tmdb.parallel_discover_rrf(mt, specs, block_anime) + seed_rrf

    by_id, rrf = _fuse_rrf(rlists, rrf_k)
    bco, pool = bool(q_cfg.get("block_co_production_with_blocked_country", True)), []
    for cid, it in by_id.items():
        if cid in ex_tmdb or cid in cd_tmdb or not it.get("poster_path") or it.get("adult") or (block_anime and is_anime(it)) or is_blocked_region(it, bc_hard, bl_hard, bco):
            continue
        lang = (it.get("original_language") or "").lower()
        if (polish_only and lang != "pl") or (not polish_only and lang in excl_l):
            continue
        rd = (it.get("release_date") if mt == "movie" else it.get("first_air_date")) or ""
        emin = vod_min_d if (mode == "new" and cid in vod_ids) else min_d
        if not rd or rd > today or (emin and rd < emin) or float(it.get("vote_average") or 0.0) < min_r or int(it.get("vote_count") or 0) < min_v:
            continue
        gids = set(it.get("genre_ids") or [])
        if (mt == "series" and gids.intersection(excl_tv)) or (mt == "movie" and 10751 in gids and 16 in gids and not polish_only):
            continue
        e = tmdb.compact_raw(mt, it, rrf.get(cid, 0.0) + (0.025 if cid in ptw_tmdb else 0.0))
        e["in_ptw"] = cid in ptw_tmdb
        pool.append(e)
    return sorted(pool, key=lambda x: (x["rrf_score"], x["vote_average"], x["popularity"]), reverse=True)[:max_p]


def build_adult_doc_pool(
    tmdb: TmdbClient, cfg: dict[str, Any], q_cfg: dict[str, Any], ptw_tmdb: set[int], bl_soft: set[str],
    bc_hard: set[str], bl_hard: set[str], ex_tmdb: set[int], cd_tmdb: set[int], rrf_k: int = 60, block_anime: bool = True, max_pool: int = 240,
) -> list[dict[str, Any]]:
    today, min_d = utc_now().strftime("%Y-%m-%d"), years_ago_str(int(cfg.get("lookback_years", 2)))
    min_r, min_v = float(cfg.get("min_tmdb_rating", 7.0)), int(cfg.get("min_tmdb_votes", 20))
    pl_r, pl_v = float(cfg.get("polish_min_rating", 6.4)), int(cfg.get("polish_min_votes", 5))
    excl_l = set(bl_soft) | set(bl_hard)
    base = {"with_genres": "99", "primary_release_date.gte": min_d, "primary_release_date.lte": today, "vote_average.gte": min_r, "vote_count.gte": min_v}
    specs = [
        ({**base, "sort_by": "vote_average.desc"}, 7, 1.8, "dt"), ({**base, "sort_by": "popularity.desc"}, 6, 1.4, "dp"),
        ({**base, "watch_region": "PL", "with_watch_monetization_types": "flatrate|free|ads|rent|buy", "sort_by": "popularity.desc"}, 5, 2.0, "dv"),
        ({"with_genres": "99", "with_original_language": "pl", "primary_release_date.gte": min_d, "primary_release_date.lte": today, "vote_average.gte": pl_r, "vote_count.gte": pl_v, "sort_by": "vote_average.desc"}, 3, 1.8, "dpl"),
    ]
    by_id, rrf = _fuse_rrf(tmdb.parallel_discover_rrf("movie", specs, block_anime), rrf_k)
    bco, pool = bool(q_cfg.get("block_co_production_with_blocked_country", True)), []
    for cid, it in by_id.items():
        if cid in ex_tmdb or cid in cd_tmdb or not it.get("poster_path") or it.get("adult") or (block_anime and is_anime(it)) or is_blocked_region(it, bc_hard, bl_hard, bco):
            continue
        lang = (it.get("original_language") or "").lower()
        rd = it.get("release_date") or ""
        if (lang != "pl" and lang in excl_l) or not rd or rd < min_d or rd > today or 99 not in set(it.get("genre_ids") or []):
            continue
        va, vc = float(it.get("vote_average") or 0.0), int(it.get("vote_count") or 0)
        if (lang == "pl" and (va < pl_r or vc < pl_v)) or (lang != "pl" and (va < min_r or vc < min_v)):
            continue
        e = tmdb.compact_raw("movie", it, rrf.get(cid, 0.0) + (0.025 if cid in ptw_tmdb else 0.0))
        e["in_ptw"] = cid in ptw_tmdb
        pool.append(e)
    return sorted(pool, key=lambda x: (x["rrf_score"], x["vote_average"], x["vote_count"]), reverse=True)[:max_pool]


def build_kids_pool(
    tmdb: TmdbClient, mt: Literal["movie", "series"], mode: Literal["new", "top", "pop_pl"],
    kids_cfg: dict[str, Any], q_cfg: dict[str, Any], studio_ids: list[int], season_ctx: dict[str, Any],
    bc_hard: set[str], bl_hard: set[str], ex_tmdb: set[int], cd_tmdb: set[int], rrf_k: int = 60, block_anime: bool = True,
) -> list[dict[str, Any]]:
    today = utc_now().strftime("%Y-%m-%d")
    top_yr = int(kids_cfg.get("top_min_year", 1980))
    min_d = months_ago_str(int(kids_cfg.get("new_lookback_months", 6))) if mode == "new" else (f"{top_yr}-01-01" if mode == "top" else "")
    max_p = 360 if mode in {"top", "pop_pl"} else 220
    rating_key = {"new": "min_tmdb_rating_new", "top": "min_tmdb_rating_top", "pop_pl": "min_tmdb_rating_pop"}[mode]
    min_r = float(kids_cfg.get(rating_key, 6.0))
    m_plural = "movies" if mt == "movie" else "series"
    mode_sfx = {"new": "new", "top": "top", "pop_pl": "pop"}[mode]
    min_v = int(kids_cfg.get(f"min_tmdb_votes_{m_plural}_{mode_sfx}", 20))
    pl_v = int(kids_cfg.get("polish_min_votes", 2))
    bgids = {int(g) for g in (kids_cfg.get("blocked_genre_ids") or [27, 53, 80, 10749, 10752, 10763, 10764, 10766, 10767, 10768])}
    dgte, dlte = ("primary_release_date.gte", "primary_release_date.lte") if mt == "movie" else ("first_air_date.gte", "first_air_date.lte")
    base: dict[str, Any] = {dlte: today, "without_genres": ",".join(map(str, sorted(bgids))), "vote_average.gte": min_r}
    if min_d:
        base[dgte] = min_d
    plw = {"watch_region": "PL", "with_watch_monetization_types": "flatrate|free|ads|rent|buy"}
    cert_m = {"certification_country": "US", "certification.lte": kids_cfg.get("max_us_movie_cert", "PG")} if mt == "movie" else {}
    gen_g = ["10751", "16,10751"] if mt == "movie" else ["10762", "10751", "16,10762", "16,10751"]
    pl_g = "10751" if mt == "movie" else "10762|10751"
    specs, rlists = [], []

    if mode == "pop_pl":
        for gq in gen_g:
            specs += [({**base, **plw, **cert_m, "with_genres": gq, "vote_count.gte": min_v, "sort_by": "popularity.desc"}, 7, 2.2, f"kp_{gq}"), ({**base, **cert_m, "with_genres": gq, "vote_count.gte": min_v, "sort_by": "popularity.desc"}, 3, 1.3, f"kg_{gq}")]
        if kids_cfg.get("enable_seasonality", True) and season_ctx.get("tmdb_keywords") and mt == "movie":
            specs.append(({**base, **cert_m, "with_genres": "10751", "with_keywords": "|".join(season_ctx["tmdb_keywords"]), "vote_count.gte": 100, "sort_by": "popularity.desc"}, 2, 2.4, "seas"))
        specs.append(({**base, **plw, "with_original_language": "pl", "with_genres": pl_g, "vote_average.gte": max(5.4, min_r - 0.6), "vote_count.gte": pl_v, "sort_by": "popularity.desc"}, 4, 2.2, "kplo"))
        rlists += tmdb.parallel_discover_rrf(mt, specs, block_anime)
        ep = tmdb._ep(mt)
        ep_list = [(f"/trending/{ep}/week", {}, 4, 2.0, "kt")]
        if mt == "movie":
            ep_list.append(("/movie/popular", {"region": "PL"}, 5, 1.9, "kmp"))
        rlists += tmdb.parallel_ranked_endpoints(ep_list)
    else:
        if studio_ids:
            sb = {**base, **cert_m, "with_companies": "|".join(map(str, studio_ids)), "vote_count.gte": max(5, min_v // 3)}
            specs += [({**sb, **plw, "sort_by": "vote_average.desc"}, 6, 2.6, "kstp"), ({**sb, "sort_by": "vote_average.desc"}, 5, 2.0, "kstt"), ({**sb, "sort_by": "popularity.desc"}, 3, 1.5, "kstpop")]
        pb = {**base, "with_original_language": "pl", "with_genres": pl_g, "vote_average.gte": max(5.2, min_r - 0.8), "vote_count.gte": pl_v}
        specs += [({**pb, "sort_by": "popularity.desc"}, 4, 2.0, "kplp"), ({**pb, "sort_by": "vote_average.desc"}, 4, 2.1, "kplt")]
        pt = 6 if mode == "top" else 4
        for gq in gen_g:
            gb = {**base, **cert_m, "with_genres": gq, "vote_count.gte": min_v}
            specs += [({**gb, **plw, "sort_by": "vote_average.desc"}, pt, 1.8, f"gpt_{gq}"), ({**gb, **plw, "sort_by": "popularity.desc"}, 4, 1.5, f"gpp_{gq}"), ({**gb, "sort_by": "vote_average.desc"}, 4, 1.1, f"ggt_{gq}")]
        rlists += tmdb.parallel_discover_rrf(mt, specs, block_anime)

    by_id, rrf = _fuse_rrf(rlists, rrf_k)
    req_g, bco, pool = ({10751, 16} if mt == "movie" else {10762, 10751, 16}), bool(q_cfg.get("block_co_production_with_blocked_country", True)), []
    for cid, it in by_id.items():
        if cid in ex_tmdb or cid in cd_tmdb or not it.get("poster_path") or it.get("adult") or (block_anime and is_anime(it)) or is_blocked_region(it, bc_hard, bl_hard, bco):
            continue
        gids = set(it.get("genre_ids") or [])
        rd = (it.get("release_date") if mt == "movie" else it.get("first_air_date")) or ""
        if gids.intersection(bgids) or not gids.intersection(req_g) or not rd or rd > today or (min_d and rd < min_d):
            continue
        lang, va, vc = (it.get("original_language") or "").lower(), float(it.get("vote_average") or 0.0), int(it.get("vote_count") or 0)
        if (lang == "pl" and (va < max(5.2, min_r - 0.8) or vc < pl_v)) or (lang != "pl" and (va < min_r or vc < max(5, min_v // 3))):
            continue
        pool.append(tmdb.compact_raw(mt, it, rrf.get(cid, 0.0)))
    return sorted(pool, key=lambda x: (x["rrf_score"], x["vote_average"], x["popularity"]), reverse=True)[:max_p]


def build_kids_edu_sport_pool(
    tmdb: TmdbClient, mt: Literal["movie", "series"], kids_cfg: dict[str, Any], q_cfg: dict[str, Any],
    edu_kw_ids: list[int], edu_st_ids: list[int], bc_hard: set[str], bl_hard: set[str],
    ex_tmdb: set[int], cd_tmdb: set[int], rrf_k: int = 60, block_anime: bool = True, max_pool: int = 340,
) -> list[dict[str, Any]]:
    today = utc_now().strftime("%Y-%m-%d")
    edu_yr = int(kids_cfg.get("edu_sport_min_year", 1978))
    min_d = f"{edu_yr}-01-01"
    min_r = float(kids_cfg.get("min_tmdb_rating_edu_sport", 6.2))
    m_plural = "movies" if mt == "movie" else "series"
    min_v = int(kids_cfg.get(f"min_tmdb_votes_{m_plural}_edu_sport", 6))
    bgids = {int(g) for g in (kids_cfg.get("blocked_genre_ids") or [27, 53, 80, 10749, 10752, 10763, 10764, 10766, 10767, 10768])}
    dgte, dlte = ("primary_release_date.gte", "primary_release_date.lte") if mt == "movie" else ("first_air_date.gte", "first_air_date.lte")
    plw = {"watch_region": "PL", "with_watch_monetization_types": "flatrate|free|ads|rent|buy"}
    cert_m = {"certification_country": "US", "certification.lte": kids_cfg.get("max_us_movie_cert", "PG")} if mt == "movie" else {}
    base = {dgte: min_d, dlte: today, "without_genres": ",".join(map(str, sorted(bgids))), "vote_average.gte": min_r}
    specs = []
    if edu_kw_ids:
        kwp = "|".join(map(str, edu_kw_ids))
        dq = {**base, **cert_m, "with_genres": "99", "with_keywords": kwp, "vote_count.gte": min_v}
        fg, ag = ("10751", "16,10751") if mt == "movie" else ("10762|10751", "16,10762")
        specs += [
            ({**dq, **plw, "sort_by": "popularity.desc"}, 6, 2.2, "edp"), ({**dq, "sort_by": "vote_average.desc"}, 5, 1.9, "edt"),
            ({**base, **plw, "with_genres": "99", "with_keywords": kwp, "vote_count.gte": min_v, "sort_by": "vote_average.desc"}, 5, 1.8, "edi"),
            ({**base, **plw, "with_genres": fg, "with_keywords": kwp, "vote_count.gte": min_v, "sort_by": "vote_average.desc"}, 5, 2.0, "efp"),
            ({**base, "with_genres": ag, "with_keywords": kwp, "vote_count.gte": max(4, min_v // 2), "sort_by": "vote_average.desc"}, 5, 2.1, "eaf"),
            ({**base, "with_original_language": "pl", "with_genres": "99|10751|16", "with_keywords": kwp, "vote_average.gte": 5.5, "vote_count.gte": 2, "sort_by": "popularity.desc"}, 3, 2.2, "epl"),
        ]
    if edu_st_ids:
        stp = "|".join(map(str, edu_st_ids))
        specs += [({**base, "with_companies": stp, "vote_count.gte": 5, "sort_by": "vote_average.desc"}, 5, 2.5, "est"), ({**base, "with_companies": stp, "vote_count.gte": 5, "sort_by": "popularity.desc"}, 4, 2.0, "esp")]

    rlists = tmdb.parallel_discover_rrf(mt, specs, block_anime)
    special_q = list(kids_cfg.get("kids_special_queries") or [])
    if special_q:
        rlists += tmdb.parallel_search_queries_rrf(mt, special_q, 2.2)

    by_id, rrf = _fuse_rrf(rlists, rrf_k)
    allow_g, bco, pool = ({99, 10751, 16, 12} if mt == "movie" else {99, 10762, 10751, 16, 12}), bool(q_cfg.get("block_co_production_with_blocked_country", True)), []
    for cid, it in by_id.items():
        if cid in ex_tmdb or cid in cd_tmdb or not it.get("poster_path") or it.get("adult") or (block_anime and is_anime(it)) or is_blocked_region(it, bc_hard, bl_hard, bco):
            continue
        gids = set(it.get("genre_ids") or [])
        rd = (it.get("release_date") if mt == "movie" else it.get("first_air_date")) or ""
        if gids.intersection(bgids) or not gids.intersection(allow_g) or not rd or rd > today or rd < min_d:
            continue
        lang, va, vc = (it.get("original_language") or "").lower(), float(it.get("vote_average") or 0.0), int(it.get("vote_count") or 0)
        if (lang == "pl" and (va < 5.5 or vc < 2)) or (lang != "pl" and (va < max(5.8, min_r - 0.3) or vc < max(4, min_v // 2))):
            continue
        pool.append(tmdb.compact_raw(mt, it, rrf.get(cid, 0.0)))
    return sorted(pool, key=lambda x: (x["rrf_score"], x["vote_average"], x["popularity"]), reverse=True)[:max_pool]


def reconcile_feedback(memory: dict[str, Any], library: dict[str, Any], stale_after_days: int, cooldown_days: int, apply_cooldown_to_kids_evergreen: bool = False) -> dict[str, Any]:
    now = utc_now()
    st_by_imdb = {it["imdb_id"]: it for mt in ("movie", "series") for it in library["items"][mt] if it.get("imdb_id")}
    cooldown = {}
    for iid, val in (memory.get("cooldown") or {}).items():
        es = val.get("expires_at") if isinstance(val, dict) else str(val)
        try:
            if dt.datetime.fromisoformat(es.replace("Z", "+00:00")) > now:
                cooldown[iid] = val
        except ValueError:
            continue

    hits, misses = list((memory.get("feedback_log") or {}).get("hits") or []), list((memory.get("feedback_log") or {}).get("misses") or [])
    hids, mids = {h["imdb_id"] for h in hits}, {m["imdb_id"] for m in misses}
    shown, rem = dict(memory.get("shown_history") or {}), []

    for iid, rec in shown.items():
        cid = rec.get("catalog") or ""
        is_k = "kids" in cid
        si = st_by_imdb.get(iid)
        if si:
            st, rtg = si["status"], si.get("rating")
            if st in {"dropped", "notinteresting"} or (rtg is not None and rtg <= 5):
                if not is_k and iid not in mids:
                    misses.append({"imdb_id": iid, "title": si["title"], "type": si["type"], "rating": rtg, "status": st, "recorded_at": iso_now()})
                    mids.add(iid)
                rem.append(iid)
                continue
            if st in {"completed", "watching"} and (rtg is None or rtg >= 7):
                if not is_k and iid not in hids:
                    hits.append({"imdb_id": iid, "title": si["title"], "type": si["type"], "rating": rtg, "status": st, "recorded_at": iso_now()})
                    hids.add(iid)
                rem.append(iid)
                continue
            if st == "plantowatch":
                continue
        if is_k and any(t in cid for t in ("top", "przyroda")) and not apply_cooldown_to_kids_evergreen:
            continue
        d_exp = safe_int(rec.get("days_exposed"))
        if d_exp is None:
            try:
                d_exp = (now - dt.datetime.fromisoformat(str(rec.get("first_seen") or "").replace("Z", "+00:00"))).days
            except ValueError:
                d_exp = 0
        if d_exp >= stale_after_days:
            cooldown[iid] = {"expires_at": (now + dt.timedelta(days=cooldown_days)).strftime("%Y-%m-%dT%H:%M:%SZ"), "tmdb_id": rec.get("tmdb_id"), "type": rec.get("type")}
            rem.append(iid)

    for iid in rem:
        shown.pop(iid, None)
    memory["shown_history"], memory["cooldown"], memory["feedback_log"] = shown, cooldown, {"hits": hits[-40:], "misses": misses[-40:]}
    log.info("Feedback: %d hits, %d misses, %d cooldown.", len(memory["feedback_log"]["hits"]), len(memory["feedback_log"]["misses"]), len(cooldown))
    return memory


class GeminiCurator:
    def __init__(
        self, api_key: str, models: list[str], reason_language: str = "Polish", hero_count: int = 15, top_k: int = 45,
        call_delay_sec: float = 2.5, max_rounds: int = 3, model_cooldown_sec: float = 45.0,
        thinking_profile: str = "MEDIUM", thinking_rerank: str = "LOW",
    ):
        self.client, self.reason_language, self.hero_count, self.top_k = genai.Client(api_key=api_key), reason_language, hero_count, top_k
        self.call_delay_sec, self.max_rounds, self.model_cooldown_sec = max(0.0, call_delay_sec), max(1, max_rounds), max(5.0, model_cooldown_sec)
        self.thinking_profile, self.thinking_rerank = thinking_profile.upper(), thinking_rerank.upper()
        em = os.getenv("GEMINI_MODEL", "").strip()
        self.models = ([em] if em else []) + [m for m in models if m != em]
        self._cd_until: dict[str, float] = {}
        self._lock, self._last_ts = threading.Lock(), 0.0
        self.ai_ok_count = self.ai_fallback_count = 0

    def _avail_models(self) -> list[str]:
        now = time.monotonic()
        with self._lock:
            return [m for m in self.models if self._cd_until.get(m, 0.0) <= now] + sorted([m for m in self.models if self._cd_until.get(m, 0.0) > now], key=lambda m: self._cd_until[m])

    def _pace(self) -> None:
        if self.call_delay_sec > 0:
            with self._lock:
                wait = self.call_delay_sec - (time.monotonic() - self._last_ts)
                if wait > 0:
                    time.sleep(wait)
                self._last_ts = time.monotonic()

    @staticmethod
    def _cfg(schema: type[BaseModel], temp: float, th: str | None) -> types.GenerateContentConfig:
        kw: dict[str, Any] = {"response_mime_type": "application/json", "response_schema": schema, "temperature": temp, "max_output_tokens": 8192}
        if th and th != "NONE":
            try:
                kw["thinking_config"] = types.ThinkingConfig(thinking_level=th)
            except Exception:
                pass
        return types.GenerateContentConfig(**kw)

    def _gen(self, prompt: str, schema: type[BaseModel], temp: float = 0.45, th: str | None = None) -> Any:
        last_err, waits = None, [0.0, 12.0, 28.0, 45.0]
        for r in range(self.max_rounds):
            if r > 0:
                time.sleep(waits[min(r, len(waits) - 1)] + random.uniform(1.0, 4.0))
            for m in self._avail_models():
                self._pace()
                use_th = th if any(t in m for t in ("hydrogen", "3.8", "3.6")) else None
                for strip in (False, True):
                    if strip and not use_th:
                        break
                    try:
                        log.info("Gemini: %s (round %d/%d, thinking=%s)", m, r + 1, self.max_rounds, "none" if (strip or not use_th) else use_th)
                        resp = self.client.models.generate_content(model=m, contents=prompt, config=self._cfg(schema, temp, None if strip else use_th))
                        parsed = schema.model_validate_json(resp.text)
                        with self._lock:
                            self._cd_until.pop(m, None)
                        return parsed
                    except Exception as exc:
                        es, last_err = str(exc), exc
                        if not strip and use_th and ("thinking" in es.lower() or "INVALID_ARGUMENT" in es):
                            continue
                        if "429" in es or "RESOURCE_EXHAUSTED" in es:
                            with self._lock:
                                self._cd_until[m] = time.monotonic() + self.model_cooldown_sec + 20.0
                            time.sleep(2.5 + random.uniform(0.5, 1.5))
                        elif "404" in es or "NOT_FOUND" in es:
                            log.warning("%s not found; disabling for this run.", m)
                            with self._lock:
                                self._cd_until[m] = time.monotonic() + 3600.0
                        elif "503" in es or "UNAVAILABLE" in es or "500" in es:
                            with self._lock:
                                self._cd_until[m] = time.monotonic() + self.model_cooldown_sec
                            time.sleep(1.5 + random.uniform(0.3, 1.2))
                        else:
                            log.warning("%s error (%s)", m, es[:160])
                            time.sleep(1.0)
                        break
        raise RuntimeError(f"All Gemini models failed: {last_err}")

    def update_taste_profile(self, prev: str, pos: list[dict[str, Any]], neg: list[dict[str, Any]], fb: dict[str, Any]) -> TasteProfileResponse:
        pl = [f"- {x['title']} ({x.get('year') or '?'}) [{x['type']}]" + (f" {x['rating']}/10" if x.get("rating") else f" ({x['status']})") + (f" | {x['memo']}" if x.get("memo") else "") for x in pos[:60]]
        nl = [f"- {x['title']} ({x.get('year') or '?'}) [{x['type']}] {x['status']}" + (f" {x['rating']}/10" if x.get("rating") else "") for x in neg[:40]]
        hl = [f"- {h['title']} ({h['type']}) -> {h['status']} {h.get('rating')}" for h in (fb.get("hits") or [])[-20:]]
        ml = [f"- {m['title']} ({m['type']}) -> {m['status']} {m.get('rating')}" for m in (fb.get("misses") or [])[-20:]]
        p_txt = "\n".join(pl) or "(None)"
        n_txt = "\n".join(nl) or "(None)"
        h_txt = "\n".join(hl) or "(None)"
        m_txt = "\n".join(ml) or "(None)"
        prev_txt = prev or "(None)"
        prompt = (
            f"Analyze this adult viewer's watch history & feedback. Hard dislikes: ZERO Anime, ZERO Japan/South Korea/India titles. "
            f"Write summary & traits in {self.reason_language}.\n\n"
            f"PREVIOUS:\n{prev_txt}\n\nPOSITIVES:\n{p_txt}\n\nNEGATIVES:\n{n_txt}\n\nHITS:\n{h_txt}\n\nMISSES:\n{m_txt}"
        )
        try:
            res = self._gen(prompt, TasteProfileResponse, 0.4, self.thinking_profile)
            self.ai_ok_count += 1
            return res
        except Exception as exc:
            self.ai_fallback_count += 1
            log.warning("Taste profile fallback: %s", exc)
            return TasteProfileResponse(summary=prev or "Profil bazujący na historii SIMKL (tymczasowy fallback).", preferred_traits=["Dopasowane do SIMKL"], avoid_traits=["Anime", "Japonia", "Korea", "Indie"])

    def rerank_adult_batch(self, label: str, tp: TasteProfileResponse, items: list[tuple[dict[str, Any], list[dict[str, Any]]]]) -> dict[str, CatalogRerankPlan]:
        active = [(j, cs) for j, cs in items if cs]
        if not active:
            return {}
        ic = utc_now().isocalendar()
        rng = random.Random(ic[0] * 1000 + ic[1] * 13 + len(label))
        secs = []
        for j, cs in active:
            sl = list(cs[: self.top_k])
            rng.shuffle(sl)
            comp = [{"id": c["tmdb_id"], "t": c["title"], "ot": c["original_title"] if c["original_title"] != c["title"] else "", "y": c["year"], "g": c["genres"][:3], "r": c["display_rating"], "o": (c.get("overview") or "")[:115]} for c in sl]
            comp_json = json.dumps(comp, ensure_ascii=False)
            secs.append(f'=== CATALOG catalog_key="{j["key"]}" | Name: "{j["name"]}" | Type: {j["type"]} ===\n{comp_json}')
        pref_s = ", ".join(tp.preferred_traits)
        avoid_s = ", ".join(tp.avoid_traits)
        secs_s = "\n".join(secs)
        prompt = (
            f"Score & audit {len(active)} adult catalogs ({label}). Shortlists are shuffled — judge strictly on merits!\n\n"
            f"TASTE PROFILE:\n{tp.summary}\nPreferred: {pref_s}\nAvoid: {avoid_s}\n"
            f"HARD RULE: Set `reject=true` for ANY Anime or Japan/South Korea/India title or dealbreaker.\n\n"
            f"SHORTLISTS:\n{secs_s}\n\n"
            f"Return one object per `catalog_key` with `assessments`: calibrated `fit_score` (1.0-10.0), `reject`, "
            f"and 1-sentence {self.reason_language} `reason` (<=135 chars) ONLY for top {self.hero_count} picks (empty string for others)."
        )
        try:
            resp = self._gen(prompt, BatchRerankResponse, 0.45, self.thinking_rerank)
            plans = {p.catalog_key: p for p in resp.catalogs}
            miss = [j["key"] for j, _ in active if j["key"] not in plans]
            if miss:
                log.warning("Gemini adult batch [%s] omitted keys: %s", label, miss)
                self.ai_fallback_count += len(miss)
            self.ai_ok_count += 1
            return plans
        except Exception as exc:
            self.ai_fallback_count += len(active)
            log.warning("Gemini adult batch [%s] fallback: %s", label, exc)
            return {}

    def rerank_kids_batch(self, label: str, is_edu: bool, kcfg: dict[str, Any], loved: list[str], disliked: list[str], sctx: dict[str, Any], items: list[tuple[dict[str, Any], list[dict[str, Any]]]]) -> dict[str, CatalogRerankPlan]:
        active = [(j, cs) for j, cs in items if cs]
        if not active:
            return {}
        ic = utc_now().isocalendar()
        rng = random.Random(ic[0] * 1000 + ic[1] * 29 + len(label))
        secs = []
        for j, cs in active:
            sl = list(cs[: self.top_k])
            rng.shuffle(sl)
            comp = [{"id": c["tmdb_id"], "t": c["title"], "ot": c["original_title"] if c["original_title"] != c["title"] else "", "y": c["year"], "l": c["original_language"], "pl_aud": c.get("pl_audio_tier", 0), "g": c["genres"][:3], "r": c["display_rating"], "o": (c.get("overview") or "")[:115]} for c in sl]
            comp_json = json.dumps(comp, ensure_ascii=False)
            secs.append(f'=== CATALOG catalog_key="{j["key"]}" | Name: "{j["name"]}" | Type: {j["type"]} ===\n{comp_json}')
        age = int(kcfg.get("target_age", 9))
        guid = kcfg.get("kids_style_guidance") or ""
        loved_s = ", ".join(loved[:25])
        disliked_s = ", ".join(disliked[:25])
        season_s = sctx.get("prompt_hint") if not is_edu else ""
        secs_s = "\n".join(secs)
        extra = (
            "BOTH live-action AND quality non-anime animations are WELCOMED! Set `topic` to 'nature', 'science', 'football', or 'adventure'. Reject true-crime, war, scandal, dark adult docs, adult animation."
            if is_edu
            else "`pl_aud`: 3=Polish original, 2=likely dubbing, 1=likely lektor, 0=subtitles-only. Both dubbing & lektor welcome; gently favor 3>2>1>0."
        )
        prompt = (
            f"Score & safety-audit {len(active)} kid-safe catalogs ({label}) for {age}-year-old BOYS in Poland. Shortlists are shuffled!\n\n"
            f"GUIDELINES:\n- {guid}\n- Loved: {loved_s}\n- Disliked: {disliked_s}\n- {season_s}\n- {extra}\n"
            f"- Set `reject=true` for ALL JP/KR/IN titles, Anime, adult animation, toddler/preschool (2-5yo), girly doll/princess franchises, scary/violent/war/mature (13+/PG-13/TV-14/R).\n\n"
            f"SHORTLISTS:\n{secs_s}\n\n"
            f"Return one object per `catalog_key` with `assessments`: calibrated `fit_score` (1.0-10.0), `reject`, `topic`, "
            f"and warm 1-sentence {self.reason_language} `reason` (<=135 chars) ONLY for top {self.hero_count} picks (empty string for others)."
        )
        try:
            resp = self._gen(prompt, BatchRerankResponse, 0.4, self.thinking_rerank)
            plans = {p.catalog_key: p for p in resp.catalogs}
            miss = [j["key"] for j, _ in active if j["key"] not in plans]
            if miss:
                log.warning("Gemini kids batch [%s] omitted keys: %s", label, miss)
                self.ai_fallback_count += len(miss)
            self.ai_ok_count += 1
            return plans
        except Exception as exc:
            self.ai_fallback_count += len(active)
            log.warning("Gemini kids batch [%s] fallback: %s", label, exc)
            return {}


def is_unwatched_sequel(det: dict[str, Any], tmdb: TmdbClient, ex_movies: set[int]) -> bool:
    cid = det.get("collection_id")
    if det["type"] != "movie" or not cid:
        return False
    parts = tmdb.get_collection_parts(cid)
    return len(parts) >= 2 and det["tmdb_id"] != parts[0]["id"] and parts[0]["id"] not in ex_movies


def _matches_excl_ty(det: dict[str, Any], excl_ty: set[tuple[str, int]]) -> bool:
    yi = safe_int(det.get("year"))
    if not excl_ty or not yi:
        return False
    for rt in (det.get("title"), det.get("original_title")):
        nt = normalize_text(rt)
        if nt and (nt, yi) in excl_ty:
            return True
    return False


def prefilter_verified_candidates(
    job: dict[str, Any], details_map: dict[int, dict[str, Any]], tmdb: TmdbClient, imdb_store: ImdbRatingsStore,
    q_cfg: dict[str, Any], kids_cfg: dict[str, Any], loved_norm: set[str], pref_st_low: set[str],
    bc_hard: set[str], bl_hard: set[str], ex_imdb: set[str], ex_tmdb: set[int], ex_ty: set[tuple[str, int]],
    ex_tmdb_movies: set[int], cd_imdb: set[str], ptw_imdb: set[str], shown_hist: dict[str, dict[str, Any]],
    decay_gamma: float = 0.14, block_anime: bool = True,
) -> list[dict[str, Any]]:
    mt, mode, is_pl, is_k = job["type"], job["mode"], job["is_polish"], job["is_kids"]
    is_ptw, is_doc, is_edu = mode == "ptw", mode == "doc_2y", is_k and mode == "edu_sport"
    bco = bool(q_cfg.get("block_co_production_with_blocked_country", True))
    min_iv = int(q_cfg.get("min_imdb_votes_doc", 150) if is_doc else q_cfg.get("min_imdb_votes_for_filter", 300))
    min_ir = float(q_cfg.get("min_imdb_rating_doc", 7.0) if is_doc else (q_cfg.get("min_imdb_rating_top5", 6.8) if (mode == "top5" and not is_pl and not is_k) else q_cfg.get("min_imdb_rating_intl", 6.0)))
    prior_m = 150 if (is_pl or is_k or is_doc) else 1200
    pkws = {k.lower() for k in (kids_cfg.get("preferred_keywords") or [])}
    verified, seen = [], set()

    for c in job["pool"]:
        det = details_map.get(c["tmdb_id"])
        if not det or not det.get("imdb_id") or not det.get("poster"):
            continue
        iid = det["imdb_id"]
        if iid in ex_imdb or c["tmdb_id"] in ex_tmdb or iid in seen or _matches_excl_ty(det, ex_ty) or (not is_ptw and iid in cd_imdb):
            continue
        if (block_anime and is_anime(det)) or is_blocked_region(det, bc_hard, bl_hard, bco) or (is_pl and det.get("original_language") != "pl"):
            continue
        if is_pl and mode == "new" and not is_polish_new_streamable(det, q_cfg):
            continue

        ie = imdb_store.get(iid)
        if not is_ptw:
            if not passes_format_and_runtime(det, q_cfg, is_k, is_doc, is_edu) or not is_digital_available(det, q_cfg, is_pl, mode == "new"):
                continue
            if not is_pl and ie and ie[1] >= min_iv and ie[0] < min_ir:
                continue
            if not is_k:
                if mt == "series" and mode == "top5" and q_cfg.get("exclude_canceled_single_season_top5", True) and (det.get("status") or "").lower() == "canceled" and (safe_int(det.get("number_of_seasons")) or 0) <= 1:
                    continue
                if mt == "movie" and not is_doc and q_cfg.get("exclude_unwatched_sequels_adult", True) and is_unwatched_sequel(det, tmdb, ex_tmdb_movies):
                    continue
            elif not is_safe_for_kids(det, kids_cfg, loved_norm, block_anime, is_edu):
                continue

        seen.add(iid)
        bs = imdb_store.bayesian_score(iid, det["vote_average"], min_votes_weight=prior_m)
        bonus, pl_tier, pl_badge = 0.0, 1, ""
        if is_k:
            pl_tier, pl_badge = classify_polish_audio_likelihood(det, pref_st_low)
            if kids_cfg.get("prioritize_pl_audio", True):
                bonus += {3: 1.15, 2: 0.95, 1: 0.55, 0: 0.0}.get(pl_tier, 0.0)
            bonus += min(0.6, 0.15 * len(set(det.get("keywords") or []).intersection(pkws)))
            rt = safe_int(det.get("runtime"))
            if mt == "series" and rt and int(kids_cfg.get("preferred_episode_runtime_min", 10)) <= rt <= int(kids_cfg.get("preferred_episode_runtime_max", 45)):
                bonus += 0.25

        decay = 0.0
        if not is_k and mode not in {"pop_pl", "ptw"}:
            sh = shown_hist.get(iid)
            if sh and int(sh.get("days_exposed") or 0) > 0:
                decay = decay_gamma * math.log1p(int(sh["days_exposed"]))

        verified.append({
            **det, "in_ptw": (not is_k) and (iid in ptw_imdb or is_ptw), "pl_audio_tier": pl_tier, "pl_audio_badge": pl_badge,
            "rrf_score": float(c.get("rrf_score") or 0.0), "imdb_votes": ie[1] if ie else int(det.get("vote_count") or 0),
            "display_rating": ie[0] if ie else det["vote_average"], "bayesian_rating": bs, "meta_bonus": bonus - decay,
            "edu_topic": infer_edu_sport_topic(det) if is_edu else "", "sem_key": f"{mt}:{c['tmdb_id']}", "sem_text": build_semantic_text(det),
        })

    max_rrf, r3m = max((c["rrf_score"] for c in verified), default=1.0) or 1.0, months_ago_str(3)
    for c in verified:
        rn = c["rrf_score"] / max_rrf
        if mode == "pop_pl":
            c["stage1_base"] = 3.2 * rn + 2.4 * (math.log1p(max(0.0, c["popularity"])) / 6.5) + 0.45 * c["bayesian_rating"] + c["meta_bonus"]
        elif mode == "new":
            c["stage1_base"] = 2.4 * rn + 0.65 * c["bayesian_rating"] + (0.45 if (c.get("release_date") or "") >= r3m else 0.0) + c["meta_bonus"]
        elif mode == "ptw":
            c["stage1_base"] = 1.6 * rn + 0.70 * c["bayesian_rating"] + c["meta_bonus"]
        else:
            c["stage1_base"] = 1.8 * rn + 0.85 * c["bayesian_rating"] + c["meta_bonus"]
        c["stage1_score"] = c["stage1_base"]
    return sorted(verified, key=lambda x: x["stage1_score"], reverse=True)


def apply_semantic_scores(cands: list[dict[str, Any]], sem: SemanticEngine, pos_c, neg_c, tfidf: LocalTfidfScorer, weight: float) -> None:
    if not cands:
        return
    vals = []
    for c in cands:
        ds = sem.score_dense(c["sem_key"], pos_c, neg_c)
        c["sem_raw"] = ds if ds is not None else tfidf.score(c["sem_text"])
        vals.append(c["sem_raw"])
    lo, hi = min(vals), max(vals)
    span = (hi - lo) if (hi - lo) > 1e-6 else 1.0
    for c in cands:
        c["sem_norm"] = (c["sem_raw"] - lo) / span
        c["stage1_score"] = c["stage1_base"] + weight * c["sem_norm"]
    cands.sort(key=lambda x: x["stage1_score"], reverse=True)


def _select_mmr_calibrated(
    pool: list[dict[str, Any]], target: int, sem: SemanticEngine, lam: float, max_col20: int,
    tdist: dict[Any, float] | None, dext: Any, cal_w: float, exp_slots: int = 0,
) -> list[dict[str, Any]]:
    if len(pool) <= 2:
        return pool[:target]
    rels = [c["final_score"] for c in pool]
    lo, span = min(rels), (max(rels) - min(rels)) or 1.0
    for c in pool:
        c["_rn"] = (c["final_score"] - lo) / span
    cap, rem, sel = min(target, 60, len(pool)), list(pool), []
    col20, bcnt = Counter(), Counter()
    exp_pos = {9, 13, 17} if exp_slots >= 3 else ({9, 14} if exp_slots == 2 else ({11} if exp_slots == 1 else set()))

    for pos in range(cap):
        if not rem:
            break
        if pos in exp_pos:
            gems = [c for c in rem[:70] if c["display_rating"] >= 7.3 and 150 <= c["imdb_votes"] <= 35000 and c.get("sem_norm", 0.5) >= 0.55]
            if gems:
                bg = max(gems, key=lambda g: g["_rn"] + 0.25 * g.get("sem_norm", 0.0))
                sel.append(bg)
                rem.remove(bg)
                if pos < 20 and bg.get("collection_id"):
                    col20[int(bg["collection_id"])] += 1
                bcnt.update(dext(bg))
                continue

        best, bval = None, -1e9
        for cand in rem[: min(55, len(rem))]:
            cid = cand.get("collection_id")
            if pos < 20 and cid and col20[int(cid)] >= max_col20:
                continue
            mmr = cand["_rn"] if not sel else (lam * cand["_rn"] - (1.0 - lam) * max(sem.pair_similarity(cand["sem_key"], cand, s["sem_key"], s) for s in sel[-14:]))
            cal = 0.0
            if tdist and cal_w > 0:
                cb = dext(cand)
                if cb:
                    total_b = sum(bcnt.values()) + 1.0
                    cal = cal_w * max(tdist.get(b, 0.0) - (bcnt[b] / total_b) for b in cb)
            val = mmr + cal
            if val > bval:
                bval, best = val, cand
        best = best or rem[0]
        sel.append(best)
        rem.remove(best)
        if pos < 20 and best.get("collection_id"):
            col20[int(best["collection_id"])] += 1
        bcnt.update(dext(best))
    return (sel + rem)[:target]


def build_stremio_meta(det: dict[str, Any], imdb: ImdbRatingsStore, reason: str = "", in_ptw: bool = False, show_kids_badges: bool = False) -> dict[str, Any]:
    bits = []
    if in_ptw:
        bits.append("📌 Z Twojej listy Do Obejrzenia")
    st_tag = format_series_status_tag(det)
    if st_tag:
        bits.append(st_tag)
    if show_kids_badges:
        if det.get("pl_audio_badge"):
            bits.append(det["pl_audio_badge"])
        if det.get("pl_providers"):
            provs = ", ".join(det["pl_providers"][:3])
            bits.append(f"📺 {provs}")
    lines = []
    if reason.strip():
        lines.append(f"✨ AI Pick: {reason.strip()}")
    if bits:
        lines.append(" · ".join(bits))
    if det.get("overview"):
        lines.append(det["overview"])
    ie = imdb.get(det["imdb_id"])
    rtg = str(ie[0]) if ie else (str(det["vote_average"]) if det.get("vote_average") else None)
    meta = {"id": det["imdb_id"], "type": det["type"], "name": det["title"], "posterShape": "poster", "description": "\n\n".join(lines).strip()}
    for k, v in (("poster", det.get("poster")), ("background", det.get("background")), ("releaseInfo", str(det["year"]) if det.get("year") else None), ("imdbRating", rtg), ("genres", det.get("genres"))):
        if v:
            meta[k] = v
    return meta


def write_addon_bundle(base: Path, aid: str, name: str, desc: str, catalogs: list[tuple[str, str, str, list[dict[str, Any]]]]) -> None:
    mc = []
    for mt, cid, cname, metas in catalogs:
        save_json(base / "catalog" / mt / f"{cid}.json", {"metas": metas})
        mc.append({"type": mt, "id": cid, "name": cname})
    save_json(base / "manifest.json", {"id": aid, "version": "10.0.0", "name": name, "description": desc, "resources": ["catalog"], "types": ["movie", "series"], "idPrefixes": ["tt"], "catalogs": mc})


def verify_zero_duplicates(label: str, catalogs: list[tuple[str, str, str, list[dict[str, Any]]]]) -> None:
    seen: dict[str, set[str]] = {"movie": set(), "series": set()}
    dups = 0
    for mt, cid, _, metas in catalogs:
        for m in metas:
            if m["id"] in seen[mt]:
                dups += 1
                log.error("Duplicate in %s (%s): %s", label, cid, m["id"])
            seen[mt].add(m["id"])
    if dups:
        raise RuntimeError(f"Zero-duplicate invariant violated in {label}: {dups} duplicates!")
    log.info("Verified 0 duplicates in %s (%d movies, %d series).", label, len(seen["movie"]), len(seen["series"]))


def build_status_page(name: str, tp: TasteProfileResponse, counts: list[tuple[str, str, int]], mem: dict[str, Any], sec: float, ok: int, fb: int, imdb_n: int, dedup_n: int, em: str, ec: int) -> str:
    rows = "".join(f"<li><strong>{html.escape(n)}</strong> <span class='muted'>({html.escape(mt)})</span>: <strong>{c}</strong> tytułów</li>" for mt, n, c in counts)
    tr = "".join(f"<span class='tag pos'>{html.escape(t)}</span>" for t in tp.preferred_traits)
    av = "".join(f"<span class='tag neg'>{html.escape(t)}</span>" for t in tp.avoid_traits)
    esc_name = html.escape(name)
    esc_run = html.escape(mem.get("last_run_utc") or "Nigdy")
    esc_em = html.escape(em)
    esc_sum = html.escape(tp.summary)
    cd_n = len(mem.get("cooldown") or {})
    return f"""<!DOCTYPE html><html lang="pl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc_name} — Nuvio ARC (v10)</title><style>
body{{font-family:system-ui,-apple-system,sans-serif;background:#0d1117;color:#e6edf3;max-width:860px;margin:2rem auto;padding:0 1.25rem;line-height:1.55}}
.muted{{color:#8b949e;font-size:.9rem}}.card{{background:#161b22;border:1px solid #30363d;border-radius:12px;padding:1.25rem;margin:1.25rem 0}}
.url-row{{margin-top:.85rem}}.url-label{{font-size:.85rem;color:#c9d1d9;margin-bottom:.25rem;font-weight:600}}.url-box{{display:flex;gap:.5rem}}
input{{flex:1;background:#0d1117;color:#58a6ff;border:1px solid #30363d;border-radius:8px;padding:.55rem .75rem;font-family:monospace;font-size:.84rem}}
button{{background:#238636;color:#fff;border:none;border-radius:8px;padding:.55rem .9rem;font-weight:600;cursor:pointer}}
.tag{{display:inline-block;padding:.2rem .6rem;border-radius:999px;font-size:.8rem;margin:.2rem .25rem .2rem 0}}.pos{{background:#1b3a2b;color:#7ee787;border:1px solid #2ea043}}.neg{{background:#3b1c20;color:#ffa198;border:1px solid #f85149}}
</style></head><body><h1>{esc_name} (v10 · Hybrid AI · Zero Duplikatów)</h1>
<div class="muted">Aktualizacja: {esc_run} · Czas: {sec:.0f}s · AI OK: {ok} · Fallback: {fb} · Emb ({esc_em}): {ec} · Dedup: {dedup_n} · IMDb: {imdb_n:,} · Cooldown: {cd_n}</div>
<div class="card"><strong>Podłącz do Nuvio ARC</strong>
<div class="url-row"><div class="url-label">1. Dorośli (15 list bez powtórzeń):</div><div class="url-box"><input id="uA" readonly><button onclick="cp('uA',this)">Kopiuj</button></div></div>
<div class="url-row"><div class="url-label">2. Dzieci / Chłopcy 9 lat (8 list bez powtórzeń):</div><div class="url-box"><input id="uK" readonly><button onclick="cp('uK',this)">Kopiuj</button></div></div></div>
<div class="card"><strong>Aktywne katalogi (23)</strong><ul>{rows}</ul></div>
<div class="card"><strong>Profil gustu AI</strong><p>{esc_sum}</p><div>{tr}</div><div style="margin-top:.5rem">{av}</div></div>
<script>document.getElementById('uA').value=new URL('adult/manifest.json',location.href).href;document.getElementById('uK').value=new URL('kids/manifest.json',location.href).href;
function cp(i,b){{navigator.clipboard.writeText(document.getElementById(i).value);b.textContent='Skopiowano!';setTimeout(()=>b.textContent='Kopiuj',1500)}}</script></body></html>"""


def select_seeds(items: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    el = [x for x in items if x["status"] in {"completed", "watching"} and (x["rating"] is None or x["rating"] >= 7)]
    return sorted(el, key=lambda x: (x["rating"] if x["rating"] is not None else 6.5, x.get("last_watched_at") or ""), reverse=True)[:n]


def compute_blocked_languages(tmdb: TmdbClient, pos: list[dict[str, Any]], q_cfg: dict[str, Any]) -> set[str]:
    bl = {l.lower() for l in (q_cfg.get("blocked_languages_unless_liked") or [])}
    lc: Counter[str] = Counter()
    for it in pos[:40]:
        tid = it.get("tmdb_id")
        if tid:
            r = tmdb.disk_cache.get(f"{it['type']}:{tid}")
            if r:
                ol = (r.get("ol") or r.get("original_language") or "").lower()
                if ol:
                    lc[ol] += 1
    return {l for l in bl if lc[l] < 2}


def compute_recency_weight(it: dict[str, Any], half_life: float = 180.0) -> float:
    rtg = safe_int(it.get("rating"))
    rw = {10: 1.5, 9: 1.3, 8: 1.0, 7: 0.75}.get(rtg, 0.7) if rtg is not None else 0.7
    try:
        age = max(0.0, (utc_now() - dt.datetime.fromisoformat(str(it.get("last_watched_at") or "").replace("Z", "+00:00"))).days)
        aw = max(0.3, 0.5 ** (age / max(30.0, half_life)))
    except ValueError:
        aw = 0.65
    return rw * aw


def main() -> None:
    t0 = time.monotonic()
    cfg = load_json(CONFIG_PATH, {})
    mem = load_json(MEMORY_PATH, {"last_run_utc": None, "taste_profile": "", "shown_history": {}, "cooldown": {}, "feedback_log": {"hits": [], "misses": []}, "simkl_sync": {}, "simkl_kids_sync": {}, "tmdb_cache": {}, "emb_cache": {}, "emb_model": "", "company_cache": {}, "keyword_cache": {}, "collection_cache": {}, "creator_cache": {}})

    block_anime = bool(cfg.get("block_anime", True))
    bc_hard = {str(c).upper() for c in (cfg.get("blocked_countries_hard") or ["JP", "KR", "KP", "IN"])}
    bl_hard = {str(l).lower() for l in (cfg.get("blocked_languages_hard") or ["ja", "ko", "hi", "ta", "te", "ml", "kn", "bn", "mr", "pa", "gu", "or", "as"])}
    perf, q_cfg, rk_cfg = cfg.get("performance") or {}, cfg.get("quality_guards") or {}, cfg.get("ranking") or {}
    emb_cfg, flt, fb_cfg = cfg.get("embeddings") or {}, cfg.get("filters") or {}, cfg.get("feedback_loop") or {}
    kcfg = flt.get("kids") or {}
    rrf_k, workers = int(rk_cfg.get("rrf_k", 60)), int(perf.get("tmdb_workers", 12))

    cid = os.environ["SIMKL_CLIENT_ID"].strip()
    simkl = SimklClient(cid, os.getenv("SIMKL_REFRESH_TOKEN", "").strip() or None, os.getenv("SIMKL_ACCESS_TOKEN", "").strip() or None, "SIMKL_REFRESH_TOKEN", "adult")
    imdb_store = ImdbRatingsStore(enabled=bool(perf.get("use_imdb_ratings", True)))

    simkl.authenticate()
    lib, new_sync = simkl.fetch_library(mem.get("simkl_sync"), block_anime)
    log.info("SIMKL[adult]: %dM/%dS, %d excl, %d paused, %d PTW.", len(lib["items"]["movie"]), len(lib["items"]["series"]), len(lib["exclusion_imdb"]), lib["paused_count"], len(lib["plantowatch_imdb"]))

    kids_rt = os.getenv("SIMKL_KIDS_REFRESH_TOKEN", "").strip()
    if kids_rt:
        ksimkl = SimklClient(cid, kids_rt, secret_name="SIMKL_KIDS_REFRESH_TOKEN", label="kids")
        ksimkl.authenticate()
        klib, new_ksync = ksimkl.fetch_library(mem.get("simkl_kids_sync"), block_anime)
    else:
        new_ksync = mem.get("simkl_kids_sync") or {}
        klib = lib if kcfg.get("kids_exclude_adult_watched", True) else {"items": {"movie": [], "series": []}, "plantowatch_items": {"movie": [], "series": []}, "exclusion_imdb": set(), "exclusion_tmdb": {"movie": set(), "series": set()}, "exclusion_title_year": {"movie": set(), "series": set()}, "plantowatch_imdb": set(), "plantowatch_tmdb": {"movie": set(), "series": set()}, "kids_memo_loved": lib["kids_memo_loved"], "kids_memo_disliked": lib["kids_memo_disliked"]}

    mem = reconcile_feedback(mem, lib, int(fb_cfg.get("stale_after_days", 21)), int(fb_cfg.get("cooldown_days", 90)), bool(fb_cfg.get("apply_cooldown_to_kids_evergreen", False)))
    cd_dict = mem.get("cooldown") or {}
    cd_imdb = set(cd_dict.keys())

    tmdb = TmdbClient(
        os.environ["TMDB_API_KEY"].strip(), cfg.get("catalog_language", "pl-PL"),
        {str(c).upper() for c in (kcfg.get("extracted_cert_countries") or [])} or None,
        mem.get("tmdb_cache"), mem.get("company_cache"), mem.get("keyword_cache"), mem.get("collection_cache"), mem.get("creator_cache"),
        int(perf.get("cache_ttl_days", 21)), int(perf.get("cache_ttl_recent_days", 3)), int(perf.get("aux_cache_ttl_days", 14)), int(perf.get("cache_prune_unused_days", 14)), workers,
    )
    gkey = os.environ["GEMINI_API_KEY"].strip()
    sem = SemanticEngine(gkey, emb_cfg, mem.get("emb_cache"), str(mem.get("emb_model") or ""))
    curator = GeminiCurator(
        gkey, cfg.get("gemini_models") or ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"],
        cfg.get("reason_language", "Polish"), int(perf.get("hero_picks_per_catalog", 15)), int(perf.get("gemini_top_k_per_catalog", 45)),
        float(perf.get("gemini_call_delay_sec", 2.5)), int(perf.get("gemini_max_rounds", 3)), float(perf.get("gemini_model_cooldown_sec", 45.0)),
        str(perf.get("gemini_thinking_level_profile", "MEDIUM")), str(perf.get("gemini_thinking_level_rerank", "LOW")),
    )

    flat_it = lib["items"]["movie"] + lib["items"]["series"]
    pos = sorted([x for x in flat_it if (x["rating"] is not None and x["rating"] >= 8) or (x["status"] == "completed" and x["rating"] is None)], key=lambda x: (x.get("rating") or 6.5, x.get("last_watched_at") or ""), reverse=True)
    neg = sorted([x for x in flat_it if x["status"] in {"dropped", "notinteresting"} or (x["rating"] is not None and x["rating"] <= 5)], key=lambda x: x.get("last_watched_at") or "", reverse=True)
    tp = curator.update_taste_profile(mem.get("taste_profile") or "", pos, neg, mem.get("feedback_log") or {})
    mem["taste_profile"] = tp.summary

    cd_tmdb: dict[str, set[int]] = {"movie": set(), "series": set()}
    leg_find = []
    for iid, val in cd_dict.items():
        if isinstance(val, dict) and val.get("tmdb_id") and val.get("type") in cd_tmdb:
            cd_tmdb[val["type"]].add(int(val["tmdb_id"]))
        else:
            leg_find.append(iid)
    if leg_find:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for f in as_completed([ex.submit(tmdb.find_tmdb_both_by_imdb, i) for i in leg_find[:50]]):
                m_i, s_i = f.result()
                if m_i:
                    cd_tmdb["movie"].add(m_i)
                if s_i:
                    cd_tmdb["series"].add(s_i)

    sc = int(fb_cfg.get("seed_count_per_type", 12))
    m_seeds, s_seeds = select_seeds(lib["items"]["movie"], sc), select_seeds(lib["items"]["series"], sc)
    st_ids, edu_st_ids, edu_kw_ids = tmdb.resolve_company_ids(kcfg.get("preferred_studios") or []), tmdb.resolve_company_ids(kcfg.get("edu_sport_studios") or []), tmdb.resolve_keyword_ids(kcfg.get("edu_sport_discover_keywords") or [])
    m_srrf, s_srrf = tmdb.parallel_seed_recs_rrf("movie", m_seeds), tmdb.parallel_seed_recs_rrf("series", s_seeds)
    mp, mk = tmdb.extract_creator_graph("movie", m_seeds) if q_cfg.get("use_creator_graph", True) else ([], [])
    sp, sk = tmdb.extract_creator_graph("series", s_seeds) if q_cfg.get("use_creator_graph", True) else ([], [])

    bl_soft = compute_blocked_languages(tmdb, pos, q_cfg)
    sctx = get_season_context() if kcfg.get("enable_seasonality", True) else {"season": "off", "tmdb_keywords": [], "prompt_hint": ""}
    kloved = sorted(set((kcfg.get("kids_loved_titles") or []) + lib["kids_memo_loved"] + klib.get("kids_memo_loved", [])))
    kdisliked = sorted(set((kcfg.get("kids_disliked_titles") or []) + lib["kids_memo_disliked"] + klib.get("kids_memo_disliked", [])))
    loved_norm, pref_st_low = {normalize_text(t) for t in kloved if t}, {str(s).lower() for s in (kcfg.get("preferred_studios") or [])}

    ex_m, ex_s, kex_m, kex_s = lib["exclusion_tmdb"]["movie"], lib["exclusion_tmdb"]["series"], klib["exclusion_tmdb"]["movie"], klib["exclusion_tmdb"]["series"]
    cd_m, cd_s, ptw_m, ptw_s = cd_tmdb["movie"], cd_tmdb["series"], lib["plantowatch_tmdb"]["movie"], lib["plantowatch_tmdb"]["series"]

    jobs = [
        {"key": "ptw_movies", "id": "ai-ptw-filmy", "type": "movie", "group": "adult_intl", "batch": "adult_ptw", "is_polish": False, "mode": "ptw", "is_kids": False, "pool": build_ptw_pool(tmdb, "movie", lib["plantowatch_items"]["movie"])},
        {"key": "ptw_series", "id": "ai-ptw-seriale", "type": "series", "group": "adult_intl", "batch": "adult_ptw", "is_polish": False, "mode": "ptw", "is_kids": False, "pool": build_ptw_pool(tmdb, "series", lib["plantowatch_items"]["series"])},
        {"key": "new_movies", "id": "ai-nowosci-filmy", "type": "movie", "group": "adult_intl", "batch": "adult_intl_movies_a", "is_polish": False, "mode": "new", "is_kids": False, "pool": build_adult_pool(tmdb, "movie", "new", False, flt.get("general_new") or {}, q_cfg, m_srrf, mp, mk, ptw_m, bl_soft, bc_hard, bl_hard, ex_m, cd_m, rrf_k, block_anime)},
        {"key": "new_series", "id": "ai-nowosci-seriale", "type": "series", "group": "adult_intl", "batch": "adult_intl_series", "is_polish": False, "mode": "new", "is_kids": False, "pool": build_adult_pool(tmdb, "series", "new", False, flt.get("general_new") or {}, q_cfg, s_srrf, sp, sk, ptw_s, bl_soft, bc_hard, bl_hard, ex_s, cd_s, rrf_k, block_anime)},
        {"key": "top5_movies", "id": "ai-top5-filmy", "type": "movie", "group": "adult_intl", "batch": "adult_intl_movies_b", "is_polish": False, "mode": "top5", "is_kids": False, "pool": build_adult_pool(tmdb, "movie", "top5", False, flt.get("general_top5") or {}, q_cfg, m_srrf, mp, mk, ptw_m, bl_soft, bc_hard, bl_hard, ex_m, cd_m, rrf_k, block_anime)},
        {"key": "top5_series", "id": "ai-top5-seriale", "type": "series", "group": "adult_intl", "batch": "adult_intl_series", "is_polish": False, "mode": "top5", "is_kids": False, "pool": build_adult_pool(tmdb, "series", "top5", False, flt.get("general_top5") or {}, q_cfg, s_srrf, sp, sk, ptw_s, bl_soft, bc_hard, bl_hard, ex_s, cd_s, rrf_k, block_anime)},
        {"key": "pop_pl_movies", "id": "ai-pop-pl-filmy", "type": "movie", "group": "adult_intl", "batch": "adult_intl_movies_b", "is_polish": False, "mode": "pop_pl", "is_kids": False, "pool": build_adult_pool(tmdb, "movie", "pop_pl", False, flt.get("general_popular_pl") or {}, q_cfg, [], [], [], ptw_m, bl_soft, bc_hard, bl_hard, ex_m, cd_m, rrf_k, block_anime)},
        {"key": "pop_pl_series", "id": "ai-pop-pl-seriale", "type": "series", "group": "adult_intl", "batch": "adult_intl_series", "is_polish": False, "mode": "pop_pl", "is_kids": False, "pool": build_adult_pool(tmdb, "series", "pop_pl", False, flt.get("general_popular_pl") or {}, q_cfg, [], [], [], ptw_s, bl_soft, bc_hard, bl_hard, ex_s, cd_s, rrf_k, block_anime)},
        {"key": "doc_2y_movies", "id": "ai-dokumentalne-filmy", "type": "movie", "group": "adult_intl", "batch": "adult_intl_movies_a", "is_polish": False, "mode": "doc_2y", "is_kids": False, "pool": build_adult_doc_pool(tmdb, flt.get("adult_doc_2y") or {}, q_cfg, ptw_m, bl_soft, bc_hard, bl_hard, ex_m, cd_m, rrf_k, block_anime)},
        {"key": "pl_new_movies", "id": "ai-pl-nowosci-filmy", "type": "movie", "group": "adult_pl", "batch": "adult_pl_movies", "is_polish": True, "mode": "new", "is_kids": False, "pool": build_adult_pool(tmdb, "movie", "new", True, flt.get("polish_new") or {}, q_cfg, m_srrf, [], [], ptw_m, set(), bc_hard, bl_hard, ex_m, cd_m, rrf_k, block_anime)},
        {"key": "pl_new_series", "id": "ai-pl-nowosci-seriale", "type": "series", "group": "adult_pl", "batch": "adult_pl_series", "is_polish": True, "mode": "new", "is_kids": False, "pool": build_adult_pool(tmdb, "series", "new", True, flt.get("polish_new") or {}, q_cfg, s_srrf, [], [], ptw_s, set(), bc_hard, bl_hard, ex_s, cd_s, rrf_k, block_anime)},
        {"key": "pl_top5_movies", "id": "ai-pl-top5-filmy", "type": "movie", "group": "adult_pl", "batch": "adult_pl_movies", "is_polish": True, "mode": "top5", "is_kids": False, "pool": build_adult_pool(tmdb, "movie", "top5", True, flt.get("polish_top5") or {}, q_cfg, m_srrf, [], [], ptw_m, set(), bc_hard, bl_hard, ex_m, cd_m, rrf_k, block_anime)},
        {"key": "pl_top5_series", "id": "ai-pl-top5-seriale", "type": "series", "group": "adult_pl", "batch": "adult_pl_series", "is_polish": True, "mode": "top5", "is_kids": False, "pool": build_adult_pool(tmdb, "series", "top5", True, flt.get("polish_top5") or {}, q_cfg, s_srrf, [], [], ptw_s, set(), bc_hard, bl_hard, ex_s, cd_s, rrf_k, block_anime)},
        {"key": "pl_pop_movies", "id": "ai-polskie-pop-filmy", "type": "movie", "group": "adult_pl", "batch": "adult_pl_movies", "is_polish": True, "mode": "pop_pl", "is_kids": False, "pool": build_adult_pool(tmdb, "movie", "pop_pl", True, flt.get("polish_popular_pl") or {}, q_cfg, [], [], [], ptw_m, set(), bc_hard, bl_hard, ex_m, cd_m, rrf_k, block_anime)},
        {"key": "pl_pop_series", "id": "ai-polskie-pop-seriale", "type": "series", "group": "adult_pl", "batch": "adult_pl_series", "is_polish": True, "mode": "pop_pl", "is_kids": False, "pool": build_adult_pool(tmdb, "series", "pop_pl", True, flt.get("polish_popular_pl") or {}, q_cfg, [], [], [], ptw_s, set(), bc_hard, bl_hard, ex_s, cd_s, rrf_k, block_anime)},
        {"key": "kids_new_movies", "id": "ai-kids-nowe-filmy", "type": "movie", "group": "kids", "batch": "kids_movies", "is_polish": False, "mode": "new", "is_kids": True, "pool": build_kids_pool(tmdb, "movie", "new", kcfg, q_cfg, st_ids, sctx, bc_hard, bl_hard, kex_m, cd_m, rrf_k, block_anime)},
        {"key": "kids_new_series", "id": "ai-kids-nowe-seriale", "type": "series", "group": "kids", "batch": "kids_series", "is_polish": False, "mode": "new", "is_kids": True, "pool": build_kids_pool(tmdb, "series", "new", kcfg, q_cfg, st_ids, sctx, bc_hard, bl_hard, kex_s, cd_s, rrf_k, block_anime)},
        {"key": "kids_top_movies", "id": "ai-kids-top-filmy", "type": "movie", "group": "kids", "batch": "kids_movies", "is_polish": False, "mode": "top", "is_kids": True, "pool": build_kids_pool(tmdb, "movie", "top", kcfg, q_cfg, st_ids, sctx, bc_hard, bl_hard, kex_m, set(), rrf_k, block_anime)},
        {"key": "kids_top_series", "id": "ai-kids-top-seriale", "type": "series", "group": "kids", "batch": "kids_series", "is_polish": False, "mode": "top", "is_kids": True, "pool": build_kids_pool(tmdb, "series", "top", kcfg, q_cfg, st_ids, sctx, bc_hard, bl_hard, kex_s, set(), rrf_k, block_anime)},
        {"key": "kids_pop_movies", "id": "ai-kids-pop-filmy", "type": "movie", "group": "kids", "batch": "kids_movies", "is_polish": False, "mode": "pop_pl", "is_kids": True, "pool": build_kids_pool(tmdb, "movie", "pop_pl", kcfg, q_cfg, st_ids, sctx, bc_hard, bl_hard, kex_m, set(), rrf_k, block_anime)},
        {"key": "kids_pop_series", "id": "ai-kids-pop-seriale", "type": "series", "group": "kids", "batch": "kids_series", "is_polish": False, "mode": "pop_pl", "is_kids": True, "pool": build_kids_pool(tmdb, "series", "pop_pl", kcfg, q_cfg, st_ids, sctx, bc_hard, bl_hard, kex_s, set(), rrf_k, block_anime)},
        {"key": "kids_edu_sport_movies", "id": "ai-kids-przyroda-pilka-filmy", "type": "movie", "group": "kids", "batch": "kids_edu_sport", "is_polish": False, "mode": "edu_sport", "is_kids": True, "pool": build_kids_edu_sport_pool(tmdb, "movie", kcfg, q_cfg, edu_kw_ids, edu_st_ids, bc_hard, bl_hard, kex_m, set(), rrf_k, block_anime)},
        {"key": "kids_edu_sport_series", "id": "ai-kids-przyroda-pilka-seriale", "type": "series", "group": "kids", "batch": "kids_edu_sport", "is_polish": False, "mode": "edu_sport", "is_kids": True, "pool": build_kids_edu_sport_pool(tmdb, "series", kcfg, q_cfg, edu_kw_ids, edu_st_ids, bc_hard, bl_hard, kex_s, set(), rrf_k, block_anime)},
    ]
    names, sizes = cfg.get("catalog_names") or {}, cfg.get("catalog_sizes") or {}
    for j in jobs:
        j["name"], j["target_size"] = names.get(j["key"], j["key"]), int(sizes.get(j["key"], 100))

    raw_ids: dict[str, list[int]] = {"movie": [], "series": []}
    for j in jobs:
        raw_ids[j["type"]].extend(c["tmdb_id"] for c in j["pool"][:140])
    for hi in (pos[:45] + neg[:25]):
        if hi.get("tmdb_id"):
            raw_ids[hi["type"]].append(int(hi["tmdb_id"]))
    dets_by_t = {"movie": tmdb.batch_get_details("movie", raw_ids["movie"]), "series": tmdb.batch_get_details("series", raw_ids["series"])}
    log.info("TMDB details: %d hits, %d fresh.", tmdb._cache_hits, tmdb._cache_misses)

    shown, decay_g = dict(mem.get("shown_history") or {}), float(fb_cfg.get("exposure_decay_gamma", 0.14))
    verified = {}
    for j in jobs:
        mt, lref = j["type"], klib if j["is_kids"] else lib
        cdref = set() if (j["is_kids"] and j["mode"] in {"top", "edu_sport", "pop_pl"}) else cd_imdb
        verified[j["key"]] = prefilter_verified_candidates(j, dets_by_t[mt], tmdb, imdb_store, q_cfg, kcfg, loved_norm, pref_st_low, bc_hard, bl_hard, lref["exclusion_imdb"], lref["exclusion_tmdb"][mt], lref["exclusion_title_year"][mt], ex_m, cdref, lib["plantowatch_imdb"], shown, decay_g, block_anime)
        log.info("Verified [%s]: %d", j["name"], len(verified[j["key"]]))

    hl = float(rk_cfg.get("recency_half_life_days", 180.0))
    apos_d, apos_p, agc = [], [], Counter()
    for it in pos[:45]:
        det = dets_by_t[it["type"]].get(int(it["tmdb_id"])) if it.get("tmdb_id") else None
        w = compute_recency_weight(it, hl)
        if det:
            txt = build_semantic_text(det)
            apos_p.append((f"{it['type']}:{det['tmdb_id']}", txt, w))
            apos_d.append((txt, w))
            for g in (det.get("genre_ids") or []):
                agc[int(g)] += w
        else:
            apos_d.append((f"{it['title']} {it.get('year') or ''}", w))
    aneg_d, aneg_p = [], []
    for it in neg[:25]:
        det = dets_by_t[it["type"]].get(int(it["tmdb_id"])) if it.get("tmdb_id") else None
        if det:
            txt = build_semantic_text(det)
            aneg_p.append((f"{it['type']}:{det['tmdb_id']}", txt))
            aneg_d.append(txt)
        else:
            aneg_d.append(f"{it['title']} {it.get('year') or ''}")
    ag_tgt = {g: w / (sum(agc.values()) or 1.0) for g, w in agc.items()}

    kpos_a, kneg_a = list(kcfg.get("kids_positive_semantic_anchors") or []), list(kcfg.get("kids_negative_semantic_anchors") or [])
    kpos_p, kneg_p = [(f"anchor:kpos:{i}", t, 1.0) for i, t in enumerate(kpos_a)], [(f"anchor:kneg:{i}", t) for i, t in enumerate(kneg_a)]
    eq = [(k, t) for k, t, _ in apos_p] + aneg_p + [(k, t) for k, t, _ in kpos_p] + kneg_p + [(c["sem_key"], c["sem_text"]) for j in jobs for c in verified[j["key"]][:55]]
    sem.ensure_embeddings(eq)

    apv = [(v, w) for k, _, w in apos_p if (v := sem.get_vector(k)) is not None]
    anv = [(v, 1.0) for k, _ in aneg_p if (v := sem.get_vector(k)) is not None]
    ac = sem.build_clusters(apv)
    anc = sem._weighted_mean(anv) if anv else None
    atf = LocalTfidfScorer(apos_d, aneg_d, sem.neg_alpha)

    kpv = [(v, w) for k, _, w in kpos_p if (v := sem.get_vector(k)) is not None]
    knv = [(v, 1.0) for k, _ in kneg_p if (v := sem.get_vector(k)) is not None]
    kc = sem.build_clusters(kpv, k=len(kpv) or 1)
    knc = sem._weighted_mean(knv) if knv else None
    ktf = LocalTfidfScorer([(t, 1.0) for t in kpos_a], kneg_a, sem.neg_alpha)

    for j in jobs:
        sw = 1.1 if j["mode"] == "pop_pl" else 1.85
        apply_semantic_scores(verified[j["key"]], sem, kc if j["is_kids"] else ac, knc if j["is_kids"] else anc, ktf if j["is_kids"] else atf, sw)

    jbb: dict[str, list[tuple[dict[str, Any], list[dict[str, Any]]]]] = {}
    for j in jobs:
        jbb.setdefault(j["batch"], []).append((j, verified[j["key"]]))
    plans: dict[str, CatalogRerankPlan] = {}
    adult_batches = (
        ("adult_ptw", "Adult PTW"),
        ("adult_intl_movies_a", "Adult New Movies & Docs"),
        ("adult_intl_movies_b", "Adult Top-5 & Pop Movies"),
        ("adult_intl_series", "Adult Intl Series"),
        ("adult_pl_movies", "Adult Polish Movies"),
        ("adult_pl_series", "Adult Polish Series"),
    )
    kids_batches = (
        ("kids_movies", "Kids Movies", False),
        ("kids_series", "Kids Series", False),
        ("kids_edu_sport", "Kids Nature/Science/Football", True),
    )
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(curator.rerank_adult_batch, bl, tp, jbb.get(bk, [])) for bk, bl in adult_batches]
        futs += [ex.submit(curator.rerank_kids_batch, bl, ie, kcfg, kloved, kdisliked, sctx, jbb.get(bk, [])) for bk, bl, ie in kids_batches]
        for fut in as_completed(futs):
            plans.update(fut.result())

    dedup = bool(q_cfg.get("deduplicate_across_manifest", True))
    alloc: dict[tuple[str, str], set[str]] = {}
    f_metas, f_dets, dedup_n = {}, {}, 0
    edu_tgt = {"nature": 0.34, "science": 0.33, "football": 0.33}

    for j in sorted(jobs, key=lambda x: (1 if x["is_kids"] else 0, x["type"], DEDUP_PRIORITY_ORDER.get(x["key"], 99))):
        claimed = alloc.setdefault(("kids" if j["is_kids"] else "adult", j["type"]), set())
        ab = {a.tmdb_id: a for a in plans[j["key"]].assessments} if j["key"] in plans else {}
        clean = []
        for c in verified[j["key"]]:
            if dedup and c["imdb_id"] in claimed:
                dedup_n += 1
                continue
            a = ab.get(c["tmdb_id"])
            if a and a.reject:
                continue
            cand = dict(c)
            if a:
                cand["final_score"] = cand["stage1_score"] + 0.55 * max(1.0, min(10.0, float(a.fit_score)))
                cand["ai_reason"] = (a.reason or "").strip()
                if a.topic and a.topic.strip().lower() in edu_tgt:
                    cand["edu_topic"] = a.topic.strip().lower()
            else:
                cand["final_score"], cand["ai_reason"] = cand["stage1_score"], ""
            clean.append(cand)
        clean.sort(key=lambda x: x["final_score"], reverse=True)

        mc20 = int(rk_cfg.get("max_same_collection_top20", 1))
        if j["is_kids"] and j["mode"] == "edu_sport":
            sel = _select_mmr_calibrated(clean, j["target_size"], sem, float(rk_cfg.get("mmr_lambda_edu_sport", 0.68)), mc20, edu_tgt, lambda x: [x["edu_topic"]] if x.get("edu_topic") in edu_tgt else [], 0.32, 0)
        elif j["is_kids"]:
            sel = _select_mmr_calibrated(clean, j["target_size"], sem, float(rk_cfg.get("mmr_lambda_kids", 0.75)), mc20, None, lambda _: [], 0.0, 0)
        else:
            sel = _select_mmr_calibrated(clean, j["target_size"], sem, float(rk_cfg.get("mmr_lambda_adult", 0.78)), mc20, ag_tgt if j["mode"] in {"top5", "new"} else None, lambda x: x.get("genre_ids") or [], float(rk_cfg.get("calibration_weight_adult", 0.18)), int(rk_cfg.get("exploration_slots_adult", 3)) if j["mode"] in {"top5", "new", "doc_2y"} else 0)

        if q_cfg.get("weekly_rotation_top_lists", True) and j["mode"] in {"top5", "top"}:
            sel = apply_weekly_rotation(sel, int(q_cfg.get("weekly_rotation_pool_size", 35)))
        if dedup:
            claimed.update(c["imdb_id"] for c in sel)
        f_dets[j["key"]] = sel
        f_metas[j["key"]] = [build_stremio_meta(d, imdb_store, d.get("ai_reason", ""), (not j["is_kids"]) and (j["mode"] == "ptw" or bool(d.get("in_ptw"))), j["is_kids"]) for d in sel]

    groups: dict[str, list[tuple[str, str, str, list[dict[str, Any]]]]] = {"adult_intl": [], "adult_pl": [], "kids": []}
    counts, now_s, today_d = [], iso_now(), utc_now().strftime("%Y-%m-%d")
    for j in jobs:
        ms, ds = f_metas.get(j["key"], []), f_dets.get(j["key"], [])
        groups[j["group"]].append((j["type"], j["id"], j["name"], ms))
        counts.append(("Filmy" if j["type"] == "movie" else "Seriale", j["name"], len(ms)))
        if j["mode"] not in {"pop_pl", "ptw"} and not (j["is_kids"] and j["mode"] in {"top", "edu_sport"}):
            for d in ds[:20]:
                iid = d["imdb_id"]
                if iid not in shown:
                    shown[iid] = {"first_seen": now_s, "last_seen": now_s, "last_day": today_d, "days_exposed": 1, "title": d["title"], "catalog": j["id"], "tmdb_id": d["tmdb_id"], "type": d["type"]}
                else:
                    r = shown[iid]
                    r["last_seen"], r["tmdb_id"], r["type"] = now_s, d["tmdb_id"], d["type"]
                    if r.get("last_day") != today_d:
                        r["days_exposed"], r["last_day"] = int(r.get("days_exposed") or 0) + 1, today_d

    adult_all, kids_only = groups["adult_intl"] + groups["adult_pl"], groups["kids"]
    verify_zero_duplicates("adult/manifest.json", adult_all)
    verify_zero_duplicates("kids/manifest.json", kids_only)

    elapsed = time.monotonic() - t0
    mem.update({
        "shown_history": shown, "last_run_utc": now_s, "simkl_sync": new_sync, "simkl_kids_sync": new_ksync,
        "tmdb_cache": tmdb.pruned_cache(int(perf.get("max_cache_entries", 4200))),
        "emb_cache": sem.pruned_cache(), "emb_model": sem.active_model,
        "company_cache": tmdb.company_cache, "keyword_cache": tmdb.keyword_cache,
        "collection_cache": tmdb.pruned_aux_cache(tmdb.collection_cache, 600),
        "creator_cache": tmdb.pruned_aux_cache(tmdb.creator_cache, 400),
    })

    bid, bname = cfg.get("addon_id", "community.nuvio.ai.simkl.pl.v10"), cfg.get("addon_name", "AI Polecane (SIMKL)")
    dtmp, dold = ROOT_DIR / "docs_tmp", ROOT_DIR / "docs_old"
    if dtmp.exists():
        shutil.rmtree(dtmp)
    dtmp.mkdir(parents=True, exist_ok=True)
    write_addon_bundle(dtmp / "adult", f"{bid}.adult", f"{bname} — Dorośli", "15 osobnych katalogów bez powtórzeń (Do Obejrzenia, Nowości 6m VOD/HD, Top 5 lat, Popularne w Polsce, Dokumentalne 2 lata; bez JP/KR/IN/Anime).", adult_all)
    write_addon_bundle(dtmp / "kids", f"{bid}.kids", "AI Dla Dzieci (Chłopcy 9 lat)", "8 osobnych katalogów bez powtórzeń dla 9-letnich chłopców (Dubbing > Lektor > Napisy PL; Przyroda/Eksperymenty/Piłka z animacjami; bez JP/KR/IN/Anime).", kids_only)
    (dtmp / "index.html").write_text(build_status_page(bname, tp, counts, mem, elapsed, curator.ai_ok_count, curator.ai_fallback_count, len(imdb_store.ratings), dedup_n, sem.active_model, len(mem["emb_cache"])), encoding="utf-8")
    (dtmp / ".nojekyll").write_text("", encoding="utf-8")

    if dold.exists():
        shutil.rmtree(dold)
    if DOCS_DIR.exists():
        DOCS_DIR.rename(dold)
    dtmp.rename(DOCS_DIR)
    if dold.exists():
        shutil.rmtree(dold)

    save_json(MEMORY_PATH, mem, compact=True)
    log.info("ALL DONE in %.1fs! Published 23 zero-duplicate catalogs (AI OK=%d, Fallback=%d, NewEmb=%d, Dedup=%d).", elapsed, curator.ai_ok_count, curator.ai_fallback_count, sem.embedded_new_count, dedup_n)


if __name__ == "__main__":
    main()
