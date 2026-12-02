#!/usr/bin/env python3
"""
Nuvio ARC + SIMKL High-Speed Self-Improving AI Recommendation Engine (v4).

18 strictly separated Movie & Series catalogs (targeting 100 titles each):
  Adult International (6):
    1.  Nowości Filmy
    2.  Nowości Seriale
    3.  Najlepiej Oceniane Filmy (do 5 lat)
    4.  Najlepiej Oceniane Seriale (do 5 lat)
    5.  Filmy Popularne teraz w Polsce
    6.  Seriale Popularne teraz w Polsce
  Adult Polish (6):
    7.  Polskie Nowości Filmy
    8.  Polskie Nowości Seriale
    9.  Polskie Najlepiej Oceniane Filmy (do 5 lat)
    10. Polskie Najlepiej Oceniane Seriale (do 5 lat)
    11. Filmy Polskie Popularne teraz w Polsce
    12. Seriale Polskie Popularne teraz w Polsce
  Kids 9 lat — Calm, Educational, Prestige Studios + Polish + Popular Family Classics (e.g. Home Alone) (6):
    13. Nowe Filmy dla Dzieci (9 lat)
    14. Nowe Seriale dla Dzieci (9 lat)
    15. Najlepiej Oceniane Filmy dla Dzieci (9 lat)
    16. Najlepiej Oceniane Seriale dla Dzieci (9 lat)
    17. Filmy dla Dzieci Popularne teraz w Polsce
    18. Seriale dla Dzieci Popularne teraz w Polsce

Hard Rules Enforced Globally:
- ZERO already watched, currently watching, on-hold, dropped, "not interesting", or low-rated (<=5/10) SIMKL titles.
- ZERO Anime (Japanese animation blocked at TMDB discover, pool filter, AI prompt, and final verification).
- Strict age-9 safety gate on all 6 Kids catalogs (blocks PG-13/R/TV-14/TV-MA/15/16/18, mature genres, toddler shows, and Anime).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import html
import json
import logging
import os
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
log = logging.getLogger("nuvio-ai-v5")

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "config.json"
MEMORY_PATH = ROOT_DIR / "state" / "memory.json"
DOCS_DIR = ROOT_DIR / "docs"

SIMKL_API = "https://api.simkl.com"
TMDB_API = "https://api.themoviedb.org/3"
TMDB_IMG_POSTER = "https://image.tmdb.org/t/p/w500"
TMDB_IMG_BACKDROP = "https://image.tmdb.org/t/p/w1280"
USER_AGENT = "nuvio-ai-catalogs/5.0"

TMDB_ANIME_KEYWORD_ID = "210024"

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
        description="Any tmdb_id integers from the pool that strongly conflict with the profile, are Anime, or violate kids calm/age-9 rules."
    )


TasteProfileResponse.model_rebuild()
HeroPick.model_rebuild()
FastCatalogCuration.model_rebuild()


# ---------------------------------------------------------------------------
# Helpers & Global Guards (Anime Blocker + Kids Safety)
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


def is_anime(item: dict[str, Any]) -> bool:
    """Detect Japanese anime reliably across raw TMDB discover items and enriched TMDB details."""
    gids = {int(g) for g in (item.get("genre_ids") or [])}
    if 16 not in gids:
        return False
    lang = (item.get("original_language") or "").lower()
    countries = {str(c).upper() for c in (item.get("origin_country") or [])}
    if lang == "ja" or "JP" in countries:
        return True
    return False


def is_safe_for_kids(details: dict[str, Any], kids_cfg: dict[str, Any], block_anime: bool = True) -> bool:
    """Hard post-verification gate for Kids (9 lat) catalogs."""
    if details.get("adult"):
        return False
    if block_anime and is_anime(details):
        return False

    gids = {int(g) for g in (details.get("genre_ids") or [])}
    blocked_gids = {int(g) for g in (kids_cfg.get("blocked_genre_ids") or [27, 53, 80, 10749, 10763, 10764, 10766, 10767, 10768])}
    if gids.intersection(blocked_gids):
        return False

    # Require at least one family/kids/animation genre so adult dramas or comedies never sneak in
    req_key = "required_any_genre_ids_movie" if details["type"] == "movie" else "required_any_genre_ids_series"
    req_gids = {int(g) for g in (kids_cfg.get(req_key) or ([10751, 16] if details["type"] == "movie" else [10762, 10751, 16]))}
    if req_gids and not gids.intersection(req_gids):
        return False

    certs = {c.upper() for c in (details.get("certifications") or [])}
    if details["type"] == "movie":
        blocked = {c.upper() for c in (kids_cfg.get("blocked_movie_certs") or ["PG-13", "R", "NC-17", "15", "16", "18", "MA15+"])}
        if certs.intersection(blocked):
            return False
    else:
        blocked = {c.upper() for c in (kids_cfg.get("blocked_tv_ratings") or ["TV-14", "TV-MA", "15", "16", "18", "R", "MA15+"])}
        if certs.intersection(blocked):
            return False
    return True


# ---------------------------------------------------------------------------
# SIMKL AUTH V2 Client (Complete Exclusion of Watched + Dropped + Not Interesting + Low-Rated)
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
        q = {"client_id": self.client_id, "app-name": "nuvio-ai-catalogs", "app-version": "5.0"}
        if params:
            q.update(params)
        resp = self.session.get(f"{SIMKL_API}{path}", params=q, timeout=30)
        if resp.status_code in {204, 404}:
            return {}
        resp.raise_for_status()
        return resp.json()

    def fetch_library(self, block_anime: bool = True) -> dict[str, Any]:
        """Fetch movies, shows, ratings, and 'not interesting' / dropped items from SIMKL."""
        all_items: dict[str, list[dict[str, Any]]] = {"movie": [], "series": []}
        exclusion_imdb: set[str] = set()
        exclusion_tmdb: dict[str, set[int]] = {"movie": set(), "series": set()}

        endpoints = [
            ("movie", "movies", "movie"),
            ("series", "shows", "show"),
        ]
        # Also read anime exclusions so nothing previously logged there leaks, without seeding anime
        excl_endpoints = endpoints + [("series", "anime", "show")]

        # 1. Fetch ratings — also exclude ANY item rated <= 5 ("not for me") even if uncategorized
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

        # 2. Fetch all library items + explicitly check 'notinteresting' status if supported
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
                except Exception as exc:
                    log.debug("Optional SIMKL path %s skipped: %s", path, exc)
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

                    # Hard exclusion: EVERYTHING except unrated plantowatch
                    if status != "plantowatch" or (rating is not None and rating <= 5):
                        if imdb_id:
                            exclusion_imdb.add(imdb_id)
                        if tmdb_id:
                            exclusion_tmdb[media_type].add(tmdb_id)

                    if block_anime and is_anime_bucket:
                        continue

                    if simkl_id and (media_type, simkl_id) in seen_simkl:
                        continue
                    if simkl_id:
                        seen_simkl.add((media_type, simkl_id))

                    all_items[media_type].append({
                        "type": media_type,
                        "title": media.get("title") or "Unknown",
                        "year": safe_int(media.get("year")),
                        "simkl_id": simkl_id,
                        "imdb_id": imdb_id,
                        "tmdb_id": tmdb_id,
                        "status": status,
                        "rating": rating,
                        "last_watched_at": entry.get("last_watched_at") or entry.get("added_to_watchlist_at") or "",
                        "memo": (entry.get("memo") or "").strip(),
                    })

        return {
            "items": all_items,
            "exclusion_imdb": exclusion_imdb,
            "exclusion_tmdb": exclusion_tmdb,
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

    @staticmethod
    def _extract_certs(media_type: Literal["movie", "series"], data: dict[str, Any]) -> list[str]:
        certs: list[str] = []
        if media_type == "movie":
            for country_block in (data.get("release_dates") or {}).get("results") or []:
                if country_block.get("iso_3166_1") in {"US", "PL", "GB"}:
                    for rd in country_block.get("release_dates") or []:
                        c = (rd.get("certification") or "").strip().upper()
                        if c:
                            certs.append(c)
        else:
            for cr in (data.get("content_ratings") or {}).get("results") or []:
                if cr.get("iso_3166_1") in {"US", "PL", "GB"}:
                    r = (cr.get("rating") or "").strip().upper()
                    if r:
                        certs.append(r)
        return sorted(set(certs))

    def _is_cache_fresh(self, entry: dict[str, Any]) -> bool:
        ts = entry.get("cached_at")
        if not ts:
            return False
        # Require origin_country field added in v4 for accurate anime check
        if "origin_country" not in entry:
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
        append = "external_ids,release_dates" if media_type == "movie" else "external_ids,content_ratings"
        data = self._get(f"/{ep}/{tmdb_id}", {"language": self.language, "append_to_response": append})
        if not data or not data.get("id"):
            return None

        overview = (data.get("overview") or "").strip()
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
        origin_country = list(data.get("origin_country") or [])
        if not origin_country and data.get("production_countries"):
            origin_country = [c.get("iso_3166_1", "") for c in data["production_countries"] if c.get("iso_3166_1")]

        now_str = iso_now()
        parsed = {
            "tmdb_id": int(data["id"]),
            "imdb_id": imdb_id,
            "type": media_type,
            "title": title or "Unknown",
            "year": year,
            "release_date": release_date,
            "overview": overview[:360],
            "genres": genres,
            "genre_ids": genre_ids,
            "origin_country": origin_country,
            "adult": bool(data.get("adult", False)),
            "certifications": self._extract_certs(media_type, data),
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
        """Run arbitrary (path, base_params, pages, priority_boost) TMDB list queries concurrently."""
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

    def pruned_cache(self, max_entries: int = 4000) -> dict[str, Any]:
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
            "origin_country": list(item.get("origin_country") or []),
            "vote_average": round(float(item.get("vote_average") or 0.0), 1),
            "vote_count": int(item.get("vote_count") or 0),
            "popularity": round(float(item.get("popularity") or 0.0), 1),
            "original_language": (item.get("original_language") or "").lower(),
            "overview": (item.get("overview") or "")[:190],
            "boost": boost,
        }


# ---------------------------------------------------------------------------
# Candidate Pool Builders (18 Distinct Pools: New, Top5, Popular-in-PL x Intl/PL/Kids)
# ---------------------------------------------------------------------------

def build_adult_pool(
    tmdb: TmdbClient,
    media_type: Literal["movie", "series"],
    mode: Literal["new", "top5", "pop_pl"],
    polish_only: bool,
    cfg: dict[str, Any],
    seed_recs: list[dict[str, Any]],
    exclusion_tmdb: set[int],
    cooldown_tmdb: set[int],
    block_anime: bool = True,
    max_pool: int = 200,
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
        # Popular right now in Poland: watch_region=PL streaming/VOD + regional popular/trending
        pl_stream_base = {
            **base,
            "watch_region": "PL",
            "with_watch_monetization_types": "flatrate|free|ads|rent|buy",
            "sort_by": "popularity.desc",
        }
        specs: list[tuple[dict[str, Any], int, int]] = [
            (pl_stream_base, 8, 6),
        ]
        if polish_only:
            specs.append(({**base, "sort_by": "popularity.desc"}, 6, 3))
        raw_rows.extend(tmdb.parallel_discover(media_type, specs, block_anime=block_anime))

        if not polish_only:
            ep = tmdb._ep(media_type)
            extra_eps: list[tuple[str, dict[str, Any], int, int]] = [
                (f"/trending/{ep}/week", {}, 4, 8),
            ]
            if media_type == "movie":
                extra_eps.append(("/movie/popular", {"region": "PL"}, 4, 7))
                extra_eps.append(("/movie/now_playing", {"region": "PL"}, 2, 7))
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
        raw_rows.extend(tmdb.parallel_discover(media_type, specs, block_anime=block_anime))
        for s_item in seed_recs:
            raw_rows.append((s_item, 5))
    else:  # top5
        specs = [
            ({**base, "sort_by": "vote_average.desc"}, 7, 4),
            ({**base, "sort_by": "popularity.desc"}, 5, 2),
        ]
        raw_rows.extend(tmdb.parallel_discover(media_type, specs, block_anime=block_anime))
        for s_item in seed_recs:
            raw_rows.append((s_item, 5))

    pool: dict[int, dict[str, Any]] = {}
    for item, boost in raw_rows:
        cid = safe_int(item.get("id"))
        if not cid or cid in exclusion_tmdb or cid in cooldown_tmdb or not item.get("poster_path"):
            continue
        if item.get("adult"):
            continue
        if block_anime and is_anime(item):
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
        # Keep pure kids animated family movies in the dedicated Kids catalogs
        if media_type == "movie" and 10751 in gids and 16 in gids and not polish_only:
            continue

        if cid in pool:
            pool[cid]["boost"] += boost
        else:
            pool[cid] = tmdb.compact_raw(media_type, item, boost)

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
            key=lambda x: (x["vote_average"] * 1.4 + min(x["boost"], 10) * 0.25, x["vote_count"]),
            reverse=True,
        )
    return ranked[:max_pool]


def build_kids_pool(
    tmdb: TmdbClient,
    media_type: Literal["movie", "series"],
    mode: Literal["new", "top", "pop_pl"],
    kids_cfg: dict[str, Any],
    studio_ids: list[int],
    exclusion_tmdb: set[int],
    cooldown_tmdb: set[int],
    block_anime: bool = True,
    max_pool: int = 220,
) -> list[dict[str, Any]]:
    """Build strictly age-9-safe kids pool (calm/educational + Polish + timeless classics like Home Alone when popular)."""
    today_str = utc_now().strftime("%Y-%m-%d")
    min_date = ""
    if mode == "new":
        min_date = months_ago_str(int(kids_cfg.get("new_lookback_months", 6)))
    elif mode == "top":
        min_date = f"{int(kids_cfg.get('top_min_year', 1980))}-01-01"
    # For mode == "pop_pl": NO min_date cut-off so seasonal classics (e.g. Home Alone 1990/1992) appear naturally!

    min_rating_key = {"new": "min_tmdb_rating_new", "top": "min_tmdb_rating_top", "pop_pl": "min_tmdb_rating_pop"}[mode]
    min_rating = float(kids_cfg.get(min_rating_key, 6.0))
    votes_suffix = {"new": "new", "top": "top", "pop_pl": "pop"}[mode]
    min_votes = int(
        kids_cfg.get(
            f"min_tmdb_votes_{'movies' if media_type == 'movie' else 'series'}_{votes_suffix}",
            25,
        )
    )
    pl_min_votes = int(kids_cfg.get("polish_min_votes", 4))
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

    specs: list[tuple[dict[str, Any], int, int]] = []
    raw_rows: list[tuple[dict[str, Any], int]] = []

    if mode == "pop_pl":
        # Popular right now in Poland for 9-year-olds (Family live-action classics like Home Alone + Animation + Polish)
        pl_watch = {"watch_region": "PL", "with_watch_monetization_types": "flatrate|free|ads|rent|buy"}
        gen_genres = ["10751", "16"] if media_type == "movie" else ["10762", "10751", "16"]
        for gq in gen_genres:
            q = {**base_common, **pl_watch, "with_genres": gq, "vote_count.gte": min_votes, "sort_by": "popularity.desc"}
            if media_type == "movie":
                q["certification_country"] = "US"
                q["certification.lte"] = kids_cfg.get("max_us_movie_cert", "PG")
            specs.append((q, 6, 6))
            # Also add global popularity fallback for Family/Kids so seasonal spikes are always captured
            q2 = {**base_common, "with_genres": gq, "vote_count.gte": min_votes, "sort_by": "popularity.desc"}
            if media_type == "movie":
                q2["certification_country"] = "US"
                q2["certification.lte"] = kids_cfg.get("max_us_movie_cert", "PG")
            specs.append((q2, 3, 4))

        # Polish kids/family popular in Poland right now
        pl_genres = "10751|16" if media_type == "movie" else "10762|10751|16"
        specs.append((
            {**base_common, **pl_watch, "with_original_language": "pl", "with_genres": pl_genres,
             "vote_average.gte": max(5.4, min_rating - 0.6), "vote_count.gte": pl_min_votes, "sort_by": "popularity.desc"},
            3, 7
        ))
        raw_rows.extend(tmdb.parallel_discover(media_type, specs, block_anime=block_anime))

        # Also pull weekly trending & regional popular to catch huge seasonal spikes (e.g. Home Alone in December)
        ep = tmdb._ep(media_type)
        extra_eps: list[tuple[str, dict[str, Any], int, int]] = [(f"/trending/{ep}/week", {}, 4, 8)]
        if media_type == "movie":
            extra_eps.append(("/movie/popular", {"region": "PL"}, 4, 7))
        raw_rows.extend(tmdb.parallel_endpoints(extra_eps))
    else:
        # 1. Prestige calm/educational studios (Pixar, Disney, DreamWorks, Cartoon Saloon, Aardman, Laika)
        if studio_ids:
            studio_param = "|".join(str(s) for s in studio_ids)
            st_base = {**base_common, "with_companies": studio_param, "vote_count.gte": max(10, min_votes // 3)}
            if media_type == "movie":
                st_base["certification_country"] = "US"
                st_base["certification.lte"] = kids_cfg.get("max_us_movie_cert", "PG")
            specs.append(({**st_base, "sort_by": "vote_average.desc"}, 4, 8))
            specs.append(({**st_base, "sort_by": "popularity.desc"}, 3, 6))

        # 2. Polish Kids & Family productions
        pl_genres = "10751|16" if media_type == "movie" else "10762|10751|16"
        pl_base = {
            **base_common,
            "with_original_language": "pl",
            "with_genres": pl_genres,
            "vote_average.gte": max(5.4, min_rating - 0.8),
            "vote_count.gte": pl_min_votes,
        }
        specs.append(({**pl_base, "sort_by": "popularity.desc"}, 3, 7))
        specs.append(({**pl_base, "sort_by": "vote_average.desc"}, 3, 7))

        # 3. General Family / Animation / Kids Discover
        gen_genres = ["10751", "16"] if media_type == "movie" else ["10762", "10751", "16"]
        for gq in gen_genres:
            g_base = {**base_common, "with_genres": gq, "vote_count.gte": min_votes}
            if media_type == "movie":
                g_base["certification_country"] = "US"
                g_base["certification.lte"] = kids_cfg.get("max_us_movie_cert", "PG")
            specs.append(({**g_base, "sort_by": "vote_average.desc"}, 4, 3))
            specs.append(({**g_base, "sort_by": "popularity.desc"}, 4, 2))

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
            if v_avg < max(5.4, min_rating - 0.8) or v_cnt < pl_min_votes:
                continue
        else:
            if v_avg < min_rating or v_cnt < max(10, min_votes // 3):
                continue

        if cid in pool:
            pool[cid]["boost"] += boost
        else:
            pool[cid] = tmdb.compact_raw(media_type, item, boost)

    if mode == "pop_pl":
        ranked = sorted(
            pool.values(),
            key=lambda x: (x["popularity"] * (1.0 + min(x["boost"], 15) * 0.05), x["vote_average"]),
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
            key=lambda x: (x["vote_average"] * 1.3 + min(x["boost"], 14) * 0.15, x["vote_count"]),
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
# Sticky High-Speed Gemini Curator (with smart 429 pacing for 18 catalogs)
# ---------------------------------------------------------------------------

class GeminiCurator:
    def __init__(self, api_key: str, models: list[str], reason_language: str = "Polish", hero_count: int = 20):
        self.client = genai.Client(api_key=api_key)
        self.reason_language = reason_language
        self.hero_count = hero_count
        env_model = os.getenv("GEMINI_MODEL", "").strip()
        self.models = ([env_model] if env_model else []) + [m for m in models if m != env_model]
        self._model_lock = threading.Lock()

    def _promote_model(self, model_name: str) -> None:
        with self._model_lock:
            if model_name in self.models and self.models[0] != model_name:
                self.models.remove(model_name)
                self.models.insert(0, model_name)
                log.info("Sticky Gemini model promoted to primary: %s", model_name)

    def _generate_structured(self, prompt: str, schema: type[BaseModel], temperature: float = 0.55) -> Any:
        with self._model_lock:
            ordered_models = list(self.models)

        last_err: Exception | None = None
        for model_name in ordered_models:
            for attempt in range(3):
                try:
                    log.info("Calling Gemini model: %s", model_name)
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
                    self._promote_model(model_name)
                    return parsed
                except Exception as exc:
                    err_str = str(exc)
                    last_err = exc
                    if "429" in err_str and attempt < 2:
                        wait_s = 12 * (attempt + 1)
                        log.warning("Rate limit (429) on %s; waiting %ds before retry...", model_name, wait_s)
                        time.sleep(wait_s)
                        continue
                    log.warning("Model %s failed (%s); switching to next fallback...", model_name, err_str[:160])
                    time.sleep(1.5)
                    break
        raise RuntimeError(f"All Gemini models failed. Last error: {last_err}")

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
Note: The viewer explicitly dislikes ALL Anime (Japanese animation).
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
        return self._generate_structured(prompt, TasteProfileResponse, temperature=0.4)

    def curate_adult_fast(
        self,
        catalog_label: str,
        media_type: Literal["movie", "series"],
        is_polish: bool,
        mode: Literal["new", "top5", "pop_pl"],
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
                "p": c["popularity"],
                "o": c["overview"][:125],
            }
            for c in candidates[:155]
        ]
        hero_n = min(self.hero_count, len(compact))
        tail_n = max(0, min(target_size - hero_n, len(compact) - hero_n))
        mode_desc = {
            "new": "NEW RELEASES",
            "top5": "TOP RATED (LAST 5 YEARS)",
            "pop_pl": "TRENDING & POPULAR RIGHT NOW IN POLAND (preserve strong current buzz while matching viewer taste)",
        }[mode]

        prompt = f"""Curate the catalog "{catalog_label}" ({'Polish' if is_polish else 'International'} {mode_desc} {'MOVIES' if media_type == 'movie' else 'TV SERIES'}).

TASTE PROFILE:
{taste_profile.summary}
Preferred: {", ".join(taste_profile.preferred_traits)}
Avoid: {", ".join(taste_profile.avoid_traits)}
HARD RULE: NEVER include Anime (Japanese animation) — put any Anime into `reject_ids`.

CANDIDATE POOL (use exact `id` values):
{json.dumps(compact, ensure_ascii=False)}

TASK:
1. `hero_picks`: Select and rank the TOP {hero_n} best-fitting titles with a sharp 1-sentence reason in {self.reason_language} (<=140 chars).
2. `ranked_ids`: Return up to {tail_n} additional good-fitting `id` integers from the pool, ordered best to worst (no duplicates with hero_picks).
3. `reject_ids`: List `id` integers from the pool that are Anime, clash with dealbreakers, or are low-quality filler.
"""
        return self._generate_structured(prompt, FastCatalogCuration, temperature=0.55)

    def curate_kids_fast(
        self,
        catalog_label: str,
        media_type: Literal["movie", "series"],
        mode: Literal["new", "top", "pop_pl"],
        kids_cfg: dict[str, Any],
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
                "p": c["popularity"],
                "o": c["overview"][:125],
            }
            for c in candidates[:165]
        ]
        age = int(kids_cfg.get("target_age", 9))
        guidance = kids_cfg.get("kids_style_guidance") or "Calm, wise, educational productions for 9-year-olds. NO Anime."
        hero_n = min(self.hero_count, len(compact))
        tail_n = max(0, min(target_size - hero_n, len(compact) - hero_n))
        mode_hint = {
            "new": "NEW RELEASES",
            "top": "ALL-TIME TOP RATED",
            "pop_pl": (
                "POPULAR RIGHT NOW IN POLAND — enthusiastically KEEP & highlight beloved seasonal/timeless family classics "
                "such as Home Alone (Kevin sam w domu), Home Alone 2 (Kevin sam w Nowym Jorku), Paddington, Matilda, "
                "Grinch, Polar Express, etc. whenever they are in the candidate pool!"
            ),
        }[mode]

        prompt = f"""Curate the kid-safe catalog "{catalog_label}" ({mode_hint} {'MOVIES' if media_type == 'movie' else 'TV SERIES'} for {age}-year-olds in Poland).

GUIDELINES (STRICT):
- {guidance}
- Prioritize calm, meaningful, educational, heartwarming titles (Disney, Pixar, DreamWorks, Cartoon Saloon, Laika, Aardman, beloved live-action family classics, AND strong Polish productions `l == "pl"`).
- Put ALL Anime (Japanese animation), toddler/preschool shows (ages 2-5), hyperactive brainrot cartoons, and scary/violent/teen-mature titles into `reject_ids`!

CANDIDATE POOL (use exact `id` values):
{json.dumps(compact, ensure_ascii=False)}

TASK:
1. `hero_picks`: Select and rank the TOP {hero_n} safe, engaging picks for 9-year-olds (include popular family classics & strong Polish titles when present) with a warm 1-sentence reason in {self.reason_language} (<=140 chars).
2. `ranked_ids`: Return up to {tail_n} additional strong, safe `id` integers from the pool ordered best to worst (no duplicates with hero_picks).
3. `reject_ids`: List all `id` integers from the pool that are Anime, toddler/preschool (2-5yo), hyperactive/low-value, or too scary/mature for age {age}.
"""
        return self._generate_structured(prompt, FastCatalogCuration, temperature=0.5)


# ---------------------------------------------------------------------------
# Fast Assembly & Multi-Manifest Publisher
# ---------------------------------------------------------------------------

def build_stremio_meta(details: dict[str, Any], reason: str = "") -> dict[str, Any]:
    overview = details.get("overview") or ""
    clean_reason = reason.strip()
    desc = f"✨ AI Pick: {clean_reason}\n\n{overview}".strip() if clean_reason else overview
    meta: dict[str, Any] = {
        "id": details["imdb_id"],
        "type": details["type"],
        "name": details["title"],
        "posterShape": "poster",
        "description": desc,
    }
    if details.get("poster"):
        meta["poster"] = details["poster"]
    if details.get("background"):
        meta["background"] = details["background"]
    if details.get("year"):
        meta["releaseInfo"] = str(details["year"])
    if details.get("vote_average"):
        meta["imdbRating"] = str(details["vote_average"])
    if details.get("genres"):
        meta["genres"] = details["genres"]
    return meta


def assemble_catalog(
    media_type: Literal["movie", "series"],
    candidates: list[dict[str, Any]],
    curation: FastCatalogCuration,
    details_map: dict[int, dict[str, Any]],
    exclusion_imdb: set[str],
    exclusion_tmdb: set[int],
    cooldown_imdb: set[str],
    target_size: int,
    block_anime: bool = True,
    require_polish_orig: bool = False,
    kids_cfg: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    reject_set = set(curation.reject_ids or [])
    reason_by_tid: dict[int, str] = {}
    ordered_tids: list[int] = []
    seen_tids: set[int] = set()

    for hp in curation.hero_picks:
        if hp.tmdb_id in reject_set or hp.tmdb_id in seen_tids:
            continue
        seen_tids.add(hp.tmdb_id)
        reason_by_tid[hp.tmdb_id] = hp.reason
        ordered_tids.append(hp.tmdb_id)

    for tid in curation.ranked_ids:
        if tid in reject_set or tid in seen_tids:
            continue
        seen_tids.add(tid)
        ordered_tids.append(tid)

    for cand in candidates:
        tid = cand["tmdb_id"]
        if tid in reject_set or tid in seen_tids:
            continue
        seen_tids.add(tid)
        ordered_tids.append(tid)

    metas: list[dict[str, Any]] = []
    used_imdb: set[str] = set()

    for tid in ordered_tids:
        det = details_map.get(tid)
        if not det or not det.get("imdb_id") or not det.get("poster"):
            continue
        iid = det["imdb_id"]
        if iid in exclusion_imdb or tid in exclusion_tmdb or iid in cooldown_imdb or iid in used_imdb:
            continue
        if block_anime and is_anime(det):
            continue
        if require_polish_orig and det.get("original_language") != "pl":
            continue
        if kids_cfg is not None and not is_safe_for_kids(det, kids_cfg, block_anime=block_anime):
            continue
        used_imdb.add(iid)
        metas.append(build_stremio_meta(det, reason_by_tid.get(tid, "")))
        if len(metas) >= target_size:
            break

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
        "version": "5.0.0",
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
<title>{html.escape(addon_name)} — Nuvio ARC (v5)</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0d1117; color: #e6edf3; max-width: 840px; margin: 2rem auto; padding: 0 1.25rem; line-height: 1.55; }}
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
  <h1>{html.escape(addon_name)} (v5 · Nowości 6 mies. · 2 manifesty)</h1>
  <div class="muted">Aktualizacja: {html.escape(memory.get("last_run_utc") or "Nigdy")} · Czas: {elapsed_sec:.0f}s · Trafienia: {hits_n} · Pudła: {misses_n} · Cooldown: {cooldown_n}</div>

  <div class="card">
    <strong>Podłącz do Nuvio ARC (2 osobne pliki manifest.json)</strong>
    <div class="url-row">
      <div class="url-label">1. Dorośli — wszystkie 12 list (Świat + Polskie: Nowości 6 mies., Top 5 lat, Popularne w Polsce):</div>
      <div class="url-box"><input id="urlAdult" readonly><button onclick="copyField('urlAdult', this)">Kopiuj</button></div>
    </div>
    <div class="url-row">
      <div class="url-label">2. Dzieci (9 lat) — wszystkie 6 list (Nowe 6 mies., Top, Popularne + klasyki, bez Anime):</div>
      <div class="url-box"><input id="urlKids" readonly><button onclick="copyField('urlKids', this)">Kopiuj</button></div>
    </div>
  </div>

  <div class="card">
    <strong>Aktywne katalogi (18 osobnych list: Filmy i Seriale oddzielnie)</strong>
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
    })

    block_anime = bool(config.get("block_anime", True))
    perf = config.get("performance") or {}
    tmdb_workers = int(perf.get("tmdb_workers", 12))
    gemini_workers = int(perf.get("gemini_workers", 2))
    hero_count = int(perf.get("hero_picks_with_reason", 20))
    cache_ttl_days = int(perf.get("cache_ttl_days", 30))
    max_cache_entries = int(perf.get("max_cache_entries", 4000))

    simkl_client_id = os.environ["SIMKL_CLIENT_ID"].strip()
    simkl_refresh = os.getenv("SIMKL_REFRESH_TOKEN", "").strip() or None
    simkl_access = os.getenv("SIMKL_ACCESS_TOKEN", "").strip() or None
    tmdb_api_key = os.environ["TMDB_API_KEY"].strip()
    gemini_api_key = os.environ["GEMINI_API_KEY"].strip()

    # 1. Authenticate & fetch SIMKL library (all watched, dropped, not-interesting & <=5/10 excluded)
    simkl = SimklClient(simkl_client_id, simkl_refresh, simkl_access)
    simkl.authenticate()
    library = simkl.fetch_library(block_anime=block_anime)
    log.info(
        "Loaded SIMKL: %d movies, %d series, %d hard-excluded IMDb IDs.",
        len(library["items"]["movie"]),
        len(library["items"]["series"]),
        len(library["exclusion_imdb"]),
    )

    # 2. Reconcile learning feedback loop
    fb_cfg = config.get("feedback_loop") or {}
    memory = reconcile_feedback(
        memory=memory,
        library=library,
        stale_after_days=int(fb_cfg.get("stale_after_days", 21)),
        cooldown_days=int(fb_cfg.get("cooldown_days", 90)),
    )
    cooldown_imdb = set((memory.get("cooldown") or {}).keys())

    # 3. Initialize cached parallel TMDB + sticky Gemini curator
    tmdb = TmdbClient(
        api_key=tmdb_api_key,
        language=config.get("catalog_language", "pl-PL"),
        disk_cache=memory.get("tmdb_cache") or {},
        company_cache=memory.get("company_cache") or {},
        cache_ttl_days=cache_ttl_days,
        max_workers=tmdb_workers,
    )
    curator = GeminiCurator(
        api_key=gemini_api_key,
        models=config.get("gemini_models") or ["gemini-3.6-flash", "gemini-3.5-flash-lite"],
        reason_language=config.get("reason_language", "Polish"),
        hero_count=hero_count,
    )

    # 4. Update adult taste profile (first call also locks sticky model)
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

    # 5. Resolve cooldown IDs, SIMKL seeds & prestige kids studio IDs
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
    movie_seed_recs = tmdb.parallel_seed_recs("movie", movie_seeds)
    series_seed_recs = tmdb.parallel_seed_recs("series", series_seeds)
    log.info("Resolved %d kids studios; %d movie & %d series seed recs.", len(studio_ids), len(movie_seed_recs), len(series_seed_recs))

    # 6. Build all 18 candidate pools
    names = config.get("catalog_names") or {}
    sizes = config.get("catalog_sizes") or {}
    gen_new_cfg = filters.get("general_new") or {}
    gen_top5_cfg = filters.get("general_top5") or {}
    gen_pop_cfg = filters.get("general_popular_pl") or {}
    pl_new_cfg = filters.get("polish_new") or {}
    pl_top5_cfg = filters.get("polish_top5") or {}
    pl_pop_cfg = filters.get("polish_popular_pl") or {}

    ex_m = library["exclusion_tmdb"]["movie"]
    ex_s = library["exclusion_tmdb"]["series"]
    cd_m = cooldown_tmdb["movie"]
    cd_s = cooldown_tmdb["series"]

    catalog_jobs: list[dict[str, Any]] = [
        # --- Adult International (6) ---
        {"key": "new_movies", "id": "ai-nowosci-filmy", "type": "movie", "group": "adult_intl", "is_polish": False, "mode": "new", "is_kids": False,
         "pool": build_adult_pool(tmdb, "movie", "new", False, gen_new_cfg, movie_seed_recs, ex_m, cd_m, block_anime)},
        {"key": "new_series", "id": "ai-nowosci-seriale", "type": "series", "group": "adult_intl", "is_polish": False, "mode": "new", "is_kids": False,
         "pool": build_adult_pool(tmdb, "series", "new", False, gen_new_cfg, series_seed_recs, ex_s, cd_s, block_anime)},
        {"key": "top5_movies", "id": "ai-top5-filmy", "type": "movie", "group": "adult_intl", "is_polish": False, "mode": "top5", "is_kids": False,
         "pool": build_adult_pool(tmdb, "movie", "top5", False, gen_top5_cfg, movie_seed_recs, ex_m, cd_m, block_anime)},
        {"key": "top5_series", "id": "ai-top5-seriale", "type": "series", "group": "adult_intl", "is_polish": False, "mode": "top5", "is_kids": False,
         "pool": build_adult_pool(tmdb, "series", "top5", False, gen_top5_cfg, series_seed_recs, ex_s, cd_s, block_anime)},
        {"key": "pop_pl_movies", "id": "ai-pop-pl-filmy", "type": "movie", "group": "adult_intl", "is_polish": False, "mode": "pop_pl", "is_kids": False,
         "pool": build_adult_pool(tmdb, "movie", "pop_pl", False, gen_pop_cfg, [], ex_m, cd_m, block_anime)},
        {"key": "pop_pl_series", "id": "ai-pop-pl-seriale", "type": "series", "group": "adult_intl", "is_polish": False, "mode": "pop_pl", "is_kids": False,
         "pool": build_adult_pool(tmdb, "series", "pop_pl", False, gen_pop_cfg, [], ex_s, cd_s, block_anime)},

        # --- Adult Polish (6) ---
        {"key": "pl_new_movies", "id": "ai-pl-nowosci-filmy", "type": "movie", "group": "adult_pl", "is_polish": True, "mode": "new", "is_kids": False,
         "pool": build_adult_pool(tmdb, "movie", "new", True, pl_new_cfg, movie_seed_recs, ex_m, cd_m, block_anime)},
        {"key": "pl_new_series", "id": "ai-pl-nowosci-seriale", "type": "series", "group": "adult_pl", "is_polish": True, "mode": "new", "is_kids": False,
         "pool": build_adult_pool(tmdb, "series", "new", True, pl_new_cfg, series_seed_recs, ex_s, cd_s, block_anime)},
        {"key": "pl_top5_movies", "id": "ai-pl-top5-filmy", "type": "movie", "group": "adult_pl", "is_polish": True, "mode": "top5", "is_kids": False,
         "pool": build_adult_pool(tmdb, "movie", "top5", True, pl_top5_cfg, movie_seed_recs, ex_m, cd_m, block_anime)},
        {"key": "pl_top5_series", "id": "ai-pl-top5-seriale", "type": "series", "group": "adult_pl", "is_polish": True, "mode": "top5", "is_kids": False,
         "pool": build_adult_pool(tmdb, "series", "top5", True, pl_top5_cfg, series_seed_recs, ex_s, cd_s, block_anime)},
        {"key": "pl_pop_movies", "id": "ai-polskie-pop-filmy", "type": "movie", "group": "adult_pl", "is_polish": True, "mode": "pop_pl", "is_kids": False,
         "pool": build_adult_pool(tmdb, "movie", "pop_pl", True, pl_pop_cfg, [], ex_m, cd_m, block_anime)},
        {"key": "pl_pop_series", "id": "ai-polskie-pop-seriale", "type": "series", "group": "adult_pl", "is_polish": True, "mode": "pop_pl", "is_kids": False,
         "pool": build_adult_pool(tmdb, "series", "pop_pl", True, pl_pop_cfg, [], ex_s, cd_s, block_anime)},

        # --- Kids 9 lat (6) ---
        {"key": "kids_new_movies", "id": "ai-kids-nowe-filmy", "type": "movie", "group": "kids", "is_polish": False, "mode": "new", "is_kids": True,
         "pool": build_kids_pool(tmdb, "movie", "new", kids_cfg, studio_ids, ex_m, cd_m, block_anime)},
        {"key": "kids_new_series", "id": "ai-kids-nowe-seriale", "type": "series", "group": "kids", "is_polish": False, "mode": "new", "is_kids": True,
         "pool": build_kids_pool(tmdb, "series", "new", kids_cfg, studio_ids, ex_s, cd_s, block_anime)},
        {"key": "kids_top_movies", "id": "ai-kids-top-filmy", "type": "movie", "group": "kids", "is_polish": False, "mode": "top", "is_kids": True,
         "pool": build_kids_pool(tmdb, "movie", "top", kids_cfg, studio_ids, ex_m, cd_m, block_anime)},
        {"key": "kids_top_series", "id": "ai-kids-top-seriale", "type": "series", "group": "kids", "is_polish": False, "mode": "top", "is_kids": True,
         "pool": build_kids_pool(tmdb, "series", "top", kids_cfg, studio_ids, ex_s, cd_s, block_anime)},
        {"key": "kids_pop_movies", "id": "ai-kids-pop-filmy", "type": "movie", "group": "kids", "is_polish": False, "mode": "pop_pl", "is_kids": True,
         "pool": build_kids_pool(tmdb, "movie", "pop_pl", kids_cfg, studio_ids, ex_m, cd_m, block_anime)},
        {"key": "kids_pop_series", "id": "ai-kids-pop-seriale", "type": "series", "group": "kids", "is_polish": False, "mode": "pop_pl", "is_kids": True,
         "pool": build_kids_pool(tmdb, "series", "pop_pl", kids_cfg, studio_ids, ex_s, cd_s, block_anime)},
    ]

    for job in catalog_jobs:
        job["name"] = names.get(job["key"], job["key"])
        job["target_size"] = int(sizes.get(job["key"], 100))
        log.info("Pool ready [%s]: %d candidates", job["name"], len(job["pool"]))

    # 7. Run all 18 Gemini curations concurrently
    def _curate_one(job: dict[str, Any]) -> tuple[str, FastCatalogCuration]:
        if job["is_kids"]:
            res = curator.curate_kids_fast(
                job["name"], job["type"], job["mode"], kids_cfg, job["pool"], job["target_size"]
            )
        else:
            res = curator.curate_adult_fast(
                job["name"], job["type"], job["is_polish"], job["mode"], taste_profile, job["pool"], job["target_size"]
            )
        return job["key"], res

    curations: dict[str, FastCatalogCuration] = {}
    with ThreadPoolExecutor(max_workers=gemini_workers) as ex:
        futs = [ex.submit(_curate_one, j) for j in catalog_jobs]
        for fut in as_completed(futs):
            key, cur = fut.result()
            curations[key] = cur

    # 8. Deduplicate all needed TMDB IDs across all 18 catalogs and batch-enrich in parallel
    needed_ids: dict[str, list[int]] = {"movie": [], "series": []}
    for job in catalog_jobs:
        cur = curations[job["key"]]
        rej = set(cur.reject_ids or [])
        mtype = job["type"]
        cand_ids = [hp.tmdb_id for hp in cur.hero_picks] + list(cur.ranked_ids) + [c["tmdb_id"] for c in job["pool"]]
        picked_for_job = []
        seen_local = set()
        for tid in cand_ids:
            if tid in rej or tid in seen_local:
                continue
            seen_local.add(tid)
            picked_for_job.append(tid)
            if len(picked_for_job) >= job["target_size"] + 45:
                break
        needed_ids[mtype].extend(picked_for_job)

    log.info(
        "Batch-enriching %d unique movies and %d unique series on TMDB (workers=%d)...",
        len(set(needed_ids["movie"])),
        len(set(needed_ids["series"])),
        tmdb_workers,
    )
    details_movies = tmdb.batch_get_details("movie", needed_ids["movie"])
    details_series = tmdb.batch_get_details("series", needed_ids["series"])
    details_by_type = {"movie": details_movies, "series": details_series}
    log.info("TMDB cache stats: %d hits, %d fresh API fetches.", tmdb._cache_hits, tmdb._cache_misses)

    # 9. Assemble all 18 final catalogs
    built_by_group: dict[str, list[tuple[str, str, str, list[dict[str, Any]]]]] = {
        "adult_intl": [],
        "adult_pl": [],
        "kids": [],
    }
    catalog_counts: list[tuple[str, str, int]] = []
    now_iso = iso_now()
    shown_history = dict(memory.get("shown_history") or {})

    for job in catalog_jobs:
        mtype = job["type"]
        metas = assemble_catalog(
            media_type=mtype,
            candidates=job["pool"],
            curation=curations[job["key"]],
            details_map=details_by_type[mtype],
            exclusion_imdb=library["exclusion_imdb"],
            exclusion_tmdb=library["exclusion_tmdb"][mtype],
            cooldown_imdb=cooldown_imdb,
            target_size=job["target_size"],
            block_anime=block_anime,
            require_polish_orig=job["is_polish"],
            kids_cfg=kids_cfg if job["is_kids"] else None,
        )
        built_by_group[job["group"]].append((mtype, job["id"], job["name"], metas))
        catalog_counts.append(("Filmy" if mtype == "movie" else "Seriale", job["name"], len(metas)))
        log.info("Finalized [%s]: %d titles", job["name"], len(metas))

        # Only track stale-decay on non-popular catalogs so popular/trending charts follow real-time PL trends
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

    # 10. Clean docs/ so no stale manifests remain, then publish STRICTLY 2 manifests: adult & kids
    if DOCS_DIR.exists():
        shutil.rmtree(DOCS_DIR)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    base_id = config.get("addon_id", "community.nuvio.ai.simkl.pl.v5")
    base_name = config.get("addon_name", "AI Polecane (SIMKL)")

    adult_all = built_by_group["adult_intl"] + built_by_group["adult_pl"]
    kids_only = built_by_group["kids"]

    write_addon_bundle(
        DOCS_DIR / "adult",
        f"{base_id}.adult",
        f"{base_name} — Dorośli",
        "12 osobnych katalogów: Nowości (6 mies.), Top 5 lat i Popularne teraz w Polsce (Świat + Polskie, bez Anime).",
        adult_all,
    )
    write_addon_bundle(
        DOCS_DIR / "kids",
        f"{base_id}.kids",
        "AI Dla Dzieci (9 lat)",
        "6 osobnych katalogów: Spokojne, pouczające (Nowe 6 mies., Top, Popularne w Polsce + klasyki, bez Anime).",
        kids_only,
    )

    # 11. Persist memory + cache + dashboard
    elapsed = time.monotonic() - t0
    memory["shown_history"] = shown_history
    memory["last_run_utc"] = now_iso
    memory["tmdb_cache"] = tmdb.pruned_cache(max_cache_entries)
    memory["company_cache"] = tmdb.company_cache
    save_json(MEMORY_PATH, memory)

    index_html = build_status_page(base_name, taste_profile, catalog_counts, memory, elapsed)
    (DOCS_DIR / "index.html").write_text(index_html, encoding="utf-8")
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")
    log.info("ALL DONE in %.1f seconds! Published 18 catalogs across 2 manifests (adult & kids).", elapsed)


if __name__ == "__main__":
    main()
