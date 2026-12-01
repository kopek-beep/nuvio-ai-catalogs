#!/usr/bin/env python3
"""
Nuvio ARC + SIMKL Self-Improving AI Recommendation Engine (v2).

Generates 6 specialized, auto-refreshing catalogs:
1. Filmy                     (General movies matched to your SIMKL taste profile)
2. Seriale                   (General series matched to your SIMKL taste profile)
3. Polskie Filmy             (Polish movies matched to your SIMKL taste profile)
4. Polskie Seriale           (Polish series matched to your SIMKL taste profile)
5. Filmy dla Dzieci (9 lat)  (Strictly age-verified movies for 9-year-olds, isolated from adult taste)
6. Seriale dla Dzieci (9 lat)(Strictly age-verified series for 9-year-olds, isolated from adult taste)

Publishes 3 Nuvio/Stremio addon manifest URLs to GitHub Pages:
- /manifest.json         -> All 6 catalogs combined
- /adult/manifest.json   -> Only the 4 adult catalogs (Filmy, Seriale, Polskie Filmy, Polskie Seriale)
- /kids/manifest.json    -> Only the 2 kids catalogs (for a separate kid-safe Nuvio profile)
"""

from __future__ import annotations

import datetime as dt
import html
import json
import logging
import os
import subprocess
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
log = logging.getLogger("nuvio-ai")

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "config.json"
MEMORY_PATH = ROOT_DIR / "state" / "memory.json"
DOCS_DIR = ROOT_DIR / "docs"

SIMKL_API = "https://api.simkl.com"
TMDB_API = "https://api.themoviedb.org/3"
TMDB_IMG_POSTER = "https://image.tmdb.org/t/p/w500"
TMDB_IMG_BACKDROP = "https://image.tmdb.org/t/p/w1280"
USER_AGENT = "nuvio-ai-catalogs/2.0"

TMDB_GENRE_MAP: dict[int, str] = {
    28: "Action", 12: "Adventure", 16: "Animation", 35: "Comedy", 80: "Crime",
    99: "Documentary", 18: "Drama", 10751: "Family", 14: "Fantasy", 36: "History",
    27: "Horror", 10402: "Music", 9648: "Mystery", 10749: "Romance",
    878: "Science Fiction", 10770: "TV Movie", 53: "Thriller", 10752: "War",
    37: "Western", 10759: "Action & Adventure", 10762: "Kids", 10763: "News",
    10764: "Reality", 10765: "Sci-Fi & Fantasy", 10766: "Soap", 10767: "Talk",
    10768: "War & Politics",
}


# ---------------------------------------------------------------------------
# Pydantic Schemas for Guaranteed Structured Gemini Outputs
# ---------------------------------------------------------------------------

class TasteProfileResponse(BaseModel):
    summary: str = Field(
        description="Concise 180-300 word evolving profile of the adult viewer's taste: themes, "
                    "pacing, atmosphere, storytelling styles, Polish & international preferences, and dealbreakers."
    )
    preferred_traits: list[str] = Field(description="6 to 10 concrete positive taste signals.")
    avoid_traits: list[str] = Field(description="4 to 8 concrete negative signals / dealbreakers.")


class CandidatePick(BaseModel):
    tmdb_id: int = Field(description="Exact TMDB ID from the provided candidate list.")
    reason: str = Field(description="Crisp 1-sentence personalized explanation (max 150 chars).")


class WildcardPick(BaseModel):
    title: str = Field(description="Exact official title of a real released movie or TV series.")
    year: int = Field(description="Release or first-air year.")
    reason: str = Field(description="Crisp 1-sentence personalized explanation (max 150 chars).")


class CatalogCurationResponse(BaseModel):
    picks: list[CandidatePick] = Field(
        description="Best-fitting titles ranked #1 to N from the provided candidate pool."
    )
    wildcards: list[WildcardPick] = Field(
        description="Up to 5 non-obvious, high-fit real titles NOT in the candidate pool or exclusion list."
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def iso_now() -> str:
    return utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")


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
                log.info("SIMKL returned a rotated refresh_token; attempting secret sync...")
                self._maybe_update_github_secret("SIMKL_REFRESH_TOKEN", new_refresh)
            log.info("SIMKL access token refreshed successfully.")
        elif self.access_token:
            log.warning("Using static SIMKL_ACCESS_TOKEN without refresh_token (expires after 7 days in AUTH V2).")
        else:
            raise RuntimeError("Missing SIMKL_REFRESH_TOKEN (or SIMKL_ACCESS_TOKEN) environment variable.")

        self.session.headers.update({
            "Authorization": f"Bearer {self.access_token}",
            "simkl-api-key": self.client_id,
        })

    @staticmethod
    def _maybe_update_github_secret(secret_name: str, secret_value: str) -> None:
        gh_pat = os.getenv("GH_SECRETS_PAT")
        repo = os.getenv("GITHUB_REPOSITORY")
        if not gh_pat or not repo:
            log.warning("Rotated SIMKL refresh token detected, but GH_SECRETS_PAT is not set.")
            return
        env = os.environ.copy()
        env["GH_TOKEN"] = gh_pat
        res = subprocess.run(
            ["gh", "secret", "set", secret_name, "--repo", repo, "--body", secret_value],
            env=env,
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            log.info("Updated GitHub secret %s automatically.", secret_name)
        else:
            log.warning("Could not auto-update secret %s: %s", secret_name, res.stderr.strip())

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        q = {
            "client_id": self.client_id,
            "app-name": "nuvio-ai-catalogs",
            "app-version": "2.0",
        }
        if params:
            q.update(params)
        resp = self.session.get(f"{SIMKL_API}{path}", params=q, timeout=30)
        if resp.status_code == 204:
            return {}
        resp.raise_for_status()
        return resp.json()

    def fetch_library(self) -> dict[str, Any]:
        """Fetch movies, shows, anime, and ratings from SIMKL."""
        all_items: dict[str, list[dict[str, Any]]] = {"movie": [], "series": []}
        exclusion_imdb: set[str] = set()
        exclusion_tmdb: dict[str, set[int]] = {"movie": set(), "series": set()}

        endpoints = [
            ("movie", "movies", "movie"),
            ("series", "shows", "show"),
            ("series", "anime", "show"),
        ]

        ratings_by_simkl: dict[int, int] = {}
        for _, simkl_type, item_key in endpoints:
            try:
                r_data = self._get(f"/sync/ratings/{simkl_type}")
                for entry in r_data.get(simkl_type, []) or []:
                    media = entry.get(item_key) or {}
                    sid = safe_int((media.get("ids") or {}).get("simkl"))
                    rating = safe_int(entry.get("user_rating"))
                    if sid and rating is not None:
                        ratings_by_simkl[sid] = rating
            except Exception as exc:
                log.warning("Skipping SIMKL ratings/%s: %s", simkl_type, exc)

        seen_simkl: set[tuple[str, int]] = set()
        for media_type, simkl_type, item_key in endpoints:
            try:
                data = self._get(f"/sync/all-items/{simkl_type}", params={"memos": "yes"})
            except Exception as exc:
                log.warning("Skipping SIMKL all-items/%s: %s", simkl_type, exc)
                continue

            for entry in data.get(simkl_type, []) or []:
                media = entry.get(item_key) or {}
                ids = media.get("ids") or {}
                simkl_id = safe_int(ids.get("simkl"))
                if simkl_id and (media_type, simkl_id) in seen_simkl:
                    continue
                if simkl_id:
                    seen_simkl.add((media_type, simkl_id))

                imdb_id = normalize_imdb(ids.get("imdb"))
                tmdb_id = safe_int(ids.get("tmdb"))
                status = (entry.get("status") or "").lower()
                rating = safe_int(entry.get("user_rating"))
                if rating is None and simkl_id in ratings_by_simkl:
                    rating = ratings_by_simkl[simkl_id]

                record = {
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
                }
                all_items[media_type].append(record)

                if status in {"completed", "watching", "dropped", "hold"}:
                    if imdb_id:
                        exclusion_imdb.add(imdb_id)
                    if tmdb_id:
                        exclusion_tmdb[media_type].add(tmdb_id)

        return {
            "items": all_items,
            "exclusion_imdb": exclusion_imdb,
            "exclusion_tmdb": exclusion_tmdb,
        }


# ---------------------------------------------------------------------------
# TMDB Client (General, Polish, and Age-Verified Kids Pools + Metadata)
# ---------------------------------------------------------------------------

class TmdbClient:
    def __init__(self, api_key: str, language: str = "pl-PL"):
        self.api_key = api_key
        self.language = language
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})
        if len(api_key) > 60:
            self.session.headers["Authorization"] = f"Bearer {api_key}"
            self.use_query_key = False
        else:
            self.use_query_key = True
        self._details_cache: dict[tuple[str, int, str], dict[str, Any] | None] = {}

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        q = dict(params or {})
        if self.use_query_key:
            q["api_key"] = self.api_key
        for attempt in range(3):
            resp = self.session.get(f"{TMDB_API}{path}", params=q, timeout=20)
            if resp.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            if resp.status_code == 404:
                return {}
            resp.raise_for_status()
            return resp.json()
        return {}

    @staticmethod
    def _ep(media_type: Literal["movie", "series"]) -> str:
        return "movie" if media_type == "movie" else "tv"

    def find_tmdb_id_by_imdb(self, imdb_id: str, media_type: Literal["movie", "series"]) -> int | None:
        data = self._get(f"/find/{imdb_id}", {"external_source": "imdb_id"})
        key = "movie_results" if media_type == "movie" else "tv_results"
        results = data.get(key) or []
        return safe_int(results[0].get("id")) if results else None

    @staticmethod
    def _extract_certs(media_type: Literal["movie", "series"], data: dict[str, Any]) -> list[str]:
        certs: list[str] = []
        if media_type == "movie":
            for country_block in (data.get("release_dates") or {}).get("results") or []:
                iso = country_block.get("iso_3166_1")
                if iso in {"US", "PL", "GB"}:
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

    def get_details(
        self,
        media_type: Literal["movie", "series"],
        tmdb_id: int,
        language: str | None = None,
    ) -> dict[str, Any] | None:
        lang = language or self.language
        cache_key = (media_type, tmdb_id, lang)
        if cache_key in self._details_cache:
            return self._details_cache[cache_key]

        ep = self._ep(media_type)
        append = "external_ids,release_dates" if media_type == "movie" else "external_ids,content_ratings"
        data = self._get(f"/{ep}/{tmdb_id}", {"language": lang, "append_to_response": append})
        if not data or not data.get("id"):
            self._details_cache[cache_key] = None
            return None

        overview = (data.get("overview") or "").strip()
        # Fallback to en-US overview if Polish translation is missing on TMDB
        if not overview and lang != "en-US":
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

        parsed = {
            "tmdb_id": int(data["id"]),
            "imdb_id": imdb_id,
            "type": media_type,
            "title": title or "Unknown",
            "year": year,
            "release_date": release_date,
            "overview": overview,
            "genres": genres,
            "genre_ids": genre_ids,
            "adult": bool(data.get("adult", False)),
            "certifications": self._extract_certs(media_type, data),
            "vote_average": round(float(data.get("vote_average") or 0.0), 1),
            "vote_count": int(data.get("vote_count") or 0),
            "popularity": round(float(data.get("popularity") or 0.0), 1),
            "original_language": (data.get("original_language") or "").lower(),
            "poster": f"{TMDB_IMG_POSTER}{data['poster_path']}" if data.get("poster_path") else None,
            "background": f"{TMDB_IMG_BACKDROP}{data['backdrop_path']}" if data.get("backdrop_path") else None,
        }
        self._details_cache[cache_key] = parsed
        return parsed

    def search_title(
        self,
        media_type: Literal["movie", "series"],
        title: str,
        year: int | None = None,
    ) -> dict[str, Any] | None:
        ep = self._ep(media_type)
        params: dict[str, Any] = {"query": title, "include_adult": "false", "language": self.language}
        if year:
            params["year" if media_type == "movie" else "first_air_date_year"] = year
        results = (self._get(f"/search/{ep}", params)).get("results") or []
        if not results and year:
            params.pop("year", None)
            params.pop("first_air_date_year", None)
            results = (self._get(f"/search/{ep}", params)).get("results") or []
        if not results:
            return None
        top_id = safe_int(results[0].get("id"))
        return self.get_details(media_type, top_id) if top_id else None

    @staticmethod
    def _compact_item(media_type: Literal["movie", "series"], item: dict[str, Any]) -> dict[str, Any]:
        rdate = (item.get("release_date") if media_type == "movie" else item.get("first_air_date")) or ""
        title = item.get("title") if media_type == "movie" else item.get("name")
        genres = [TMDB_GENRE_MAP[g] for g in (item.get("genre_ids") or []) if g in TMDB_GENRE_MAP]
        return {
            "tmdb_id": int(item["id"]),
            "title": title or "Unknown",
            "year": rdate[:4],
            "genres": genres,
            "genre_ids": list(item.get("genre_ids") or []),
            "vote_average": round(float(item.get("vote_average") or 0.0), 1),
            "vote_count": int(item.get("vote_count") or 0),
            "popularity": round(float(item.get("popularity") or 0.0), 1),
            "original_language": (item.get("original_language") or "").lower(),
            "overview": (item.get("overview") or "")[:260],
        }

    def expand_general_candidates(
        self,
        media_type: Literal["movie", "series"],
        seed_items: list[dict[str, Any]],
        exclusion_tmdb: set[int],
        cooldown_tmdb: set[int],
        cfg: dict[str, Any],
        max_candidates: int = 110,
    ) -> list[dict[str, Any]]:
        """Expand international/general candidates from SIMKL top favorites."""
        ep = self._ep(media_type)
        min_rating = float(cfg.get("min_tmdb_rating", 6.4))
        min_votes = int(cfg.get("min_tmdb_votes_movies" if media_type == "movie" else "min_tmdb_votes_series", 50))
        excl_langs = {l.lower() for l in (cfg.get("exclude_original_languages") or [])}
        excl_genres = {g.lower() for g in (cfg.get("exclude_genres") or [])}
        today_str = utc_now().strftime("%Y-%m-%d")

        pool: dict[int, dict[str, Any]] = {}
        freq: dict[int, int] = {}

        for seed in seed_items:
            tmdb_id = seed.get("tmdb_id") or (
                self.find_tmdb_id_by_imdb(seed["imdb_id"], media_type) if seed.get("imdb_id") else None
            )
            if not tmdb_id:
                continue
            for sub in ("recommendations", "similar"):
                data = self._get(f"/{ep}/{tmdb_id}/{sub}", {"page": 1, "language": self.language})
                for item in (data.get("results") or [])[:14]:
                    cid = safe_int(item.get("id"))
                    if not cid or cid in exclusion_tmdb or cid in cooldown_tmdb or not item.get("poster_path"):
                        continue
                    if float(item.get("vote_average") or 0) < min_rating or int(item.get("vote_count") or 0) < min_votes:
                        continue
                    rdate = (item.get("release_date") if media_type == "movie" else item.get("first_air_date")) or ""
                    if not rdate or rdate > today_str:
                        continue
                    if (item.get("original_language") or "").lower() in excl_langs:
                        continue
                    c = self._compact_item(media_type, item)
                    if excl_genres and any(g.lower() in excl_genres for g in c["genres"]):
                        continue
                    freq[cid] = freq.get(cid, 0) + (2 if sub == "recommendations" else 1)
                    pool.setdefault(cid, c)

        if len(pool) < 35:
            for sort_by in ("vote_average.desc", "popularity.desc"):
                data = self._get(f"/discover/{ep}", {
                    "language": self.language,
                    "include_adult": "false",
                    "sort_by": sort_by,
                    "vote_count.gte": min_votes * 3,
                    "vote_average.gte": min_rating,
                    "page": 1,
                })
                for item in (data.get("results") or []):
                    cid = safe_int(item.get("id"))
                    if not cid or cid in exclusion_tmdb or cid in cooldown_tmdb or cid in pool or not item.get("poster_path"):
                        continue
                    if (item.get("original_language") or "").lower() in excl_langs:
                        continue
                    pool[cid] = self._compact_item(media_type, item)
                    freq[cid] = 1

        ranked = sorted(pool.values(), key=lambda x: (freq.get(x["tmdb_id"], 0), x["vote_average"]), reverse=True)
        return ranked[:max_candidates]

    def expand_polish_candidates(
        self,
        media_type: Literal["movie", "series"],
        seed_items: list[dict[str, Any]],
        exclusion_tmdb: set[int],
        cooldown_tmdb: set[int],
        cfg: dict[str, Any],
        max_candidates: int = 100,
    ) -> list[dict[str, Any]]:
        """Expand Polish-language (original_language=pl) candidates via TMDB Discover + Polish seed recs."""
        ep = self._ep(media_type)
        min_rating = float(cfg.get("min_tmdb_rating", 6.0))
        min_votes = int(cfg.get("min_tmdb_votes_movies" if media_type == "movie" else "min_tmdb_votes_series", 15))
        min_year = int(cfg.get("min_year", 1995))
        date_param = "primary_release_date.gte" if media_type == "movie" else "first_air_date.gte"
        max_date_param = "primary_release_date.lte" if media_type == "movie" else "first_air_date.lte"
        today_str = utc_now().strftime("%Y-%m-%d")

        pool: dict[int, dict[str, Any]] = {}
        boost: dict[int, int] = {}

        # 1. TMDB Discover for Polish originals (both popular & highest-rated)
        for sort_by in ("vote_average.desc", "popularity.desc"):
            for page in (1, 2, 3):
                data = self._get(f"/discover/{ep}", {
                    "language": self.language,
                    "with_original_language": "pl",
                    "include_adult": "false",
                    "sort_by": sort_by,
                    "vote_count.gte": min_votes,
                    "vote_average.gte": min_rating,
                    date_param: f"{min_year}-01-01",
                    max_date_param: today_str,
                    "page": page,
                })
                for item in (data.get("results") or []):
                    cid = safe_int(item.get("id"))
                    if not cid or cid in exclusion_tmdb or cid in cooldown_tmdb or not item.get("poster_path"):
                        continue
                    # Exclude kids-only cartoons from adult Polish catalog unless dramatic/general
                    gids = set(item.get("genre_ids") or [])
                    if 10762 in gids:
                        continue
                    pool.setdefault(cid, self._compact_item(media_type, item))
                    boost[cid] = boost.get(cid, 0) + 1

        # 2. Also expand from any Polish titles in user's favorites
        for seed in seed_items[:8]:
            tmdb_id = seed.get("tmdb_id")
            if not tmdb_id:
                continue
            data = self._get(f"/{ep}/{tmdb_id}/recommendations", {"page": 1, "language": self.language})
            for item in (data.get("results") or []):
                if (item.get("original_language") or "").lower() != "pl":
                    continue
                cid = safe_int(item.get("id"))
                if not cid or cid in exclusion_tmdb or cid in cooldown_tmdb or not item.get("poster_path"):
                    continue
                if float(item.get("vote_average") or 0) < min_rating:
                    continue
                pool.setdefault(cid, self._compact_item(media_type, item))
                boost[cid] = boost.get(cid, 0) + 3

        ranked = sorted(pool.values(), key=lambda x: (boost.get(x["tmdb_id"], 0), x["vote_average"], x["popularity"]), reverse=True)
        return ranked[:max_candidates]

    def expand_kids_candidates(
        self,
        media_type: Literal["movie", "series"],
        exclusion_tmdb: set[int],
        cooldown_tmdb: set[int],
        cfg: dict[str, Any],
        max_candidates: int = 100,
    ) -> list[dict[str, Any]]:
        """Expand strictly safe, age-appropriate candidates for 9-year-olds (completely isolated from adult history)."""
        ep = self._ep(media_type)
        min_rating = float(cfg.get("min_tmdb_rating", 6.4))
        min_votes = int(cfg.get("min_tmdb_votes_movies" if media_type == "movie" else "min_tmdb_votes_series", 40))
        min_year = int(cfg.get("min_year", 1995))
        blocked_gids = [int(g) for g in (cfg.get("blocked_genre_ids") or [27, 53, 80, 10749, 10768])]
        blocked_gids_str = ",".join(str(g) for g in blocked_gids)
        today_str = utc_now().strftime("%Y-%m-%d")

        # For movies: Family (10751) or Animation (16) with US certification <= PG
        # For series: Kids (10762) or Family (10751) or Animation (16)
        genre_queries = ["10751", "16"] if media_type == "movie" else ["10762", "10751,16"]
        date_param = "primary_release_date.gte" if media_type == "movie" else "first_air_date.gte"
        max_date_param = "primary_release_date.lte" if media_type == "movie" else "first_air_date.lte"

        pool: dict[int, dict[str, Any]] = {}
        for gq in genre_queries:
            for sort_by in ("popularity.desc", "vote_average.desc"):
                for page in (1, 2):
                    params: dict[str, Any] = {
                        "language": self.language,
                        "include_adult": "false",
                        "with_genres": gq,
                        "without_genres": blocked_gids_str,
                        "sort_by": sort_by,
                        "vote_count.gte": min_votes,
                        "vote_average.gte": min_rating,
                        date_param: f"{min_year}-01-01",
                        max_date_param: today_str,
                        "page": page,
                    }
                    if media_type == "movie":
                        params["certification_country"] = "US"
                        params["certification.lte"] = cfg.get("max_us_movie_cert", "PG")

                    data = self._get(f"/discover/{ep}", params)
                    for item in (data.get("results") or []):
                        cid = safe_int(item.get("id"))
                        if not cid or cid in exclusion_tmdb or cid in cooldown_tmdb or not item.get("poster_path"):
                            continue
                        if item.get("adult"):
                            continue
                        gids = set(item.get("genre_ids") or [])
                        if gids.intersection(blocked_gids):
                            continue
                        pool.setdefault(cid, self._compact_item(media_type, item))

        ranked = sorted(pool.values(), key=lambda x: (x["vote_average"], x["popularity"]), reverse=True)
        return ranked[:max_candidates]


# ---------------------------------------------------------------------------
# Strict Kids Age-Safety Verification
# ---------------------------------------------------------------------------

def is_safe_for_kids(details: dict[str, Any], kids_cfg: dict[str, Any]) -> bool:
    """Hard post-verification gate so adult/teen titles can NEVER slip into Kids (9 lat) catalogs."""
    if details.get("adult"):
        return False

    blocked_gids = {int(g) for g in (kids_cfg.get("blocked_genre_ids") or [27, 53, 80, 10749, 10768])}
    if set(details.get("genre_ids") or []).intersection(blocked_gids):
        return False

    certs = {c.upper() for c in (details.get("certifications") or [])}
    if details["type"] == "movie":
        blocked_certs = {c.upper() for c in (kids_cfg.get("blocked_movie_certs") or ["PG-13", "R", "NC-17", "16", "18"])}
        if certs.intersection(blocked_certs):
            return False
    else:
        blocked_tv = {c.upper() for c in (kids_cfg.get("blocked_tv_ratings") or ["TV-14", "TV-MA", "16", "18", "R"])}
        if certs.intersection(blocked_tv):
            return False

    return True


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
            if st == "dropped" or (rating is not None and rating <= 5):
                if not is_kids_cat and imdb_id not in miss_ids:
                    misses.append({
                        "imdb_id": imdb_id,
                        "title": simkl_item["title"],
                        "type": simkl_item["type"],
                        "rating": rating,
                        "status": st,
                        "recorded_at": iso_now(),
                    })
                    miss_ids.add(imdb_id)
                to_remove.append(imdb_id)
                continue
            elif st in {"completed", "watching"} and (rating is None or rating >= 7):
                if not is_kids_cat and imdb_id not in hit_ids:
                    hits.append({
                        "imdb_id": imdb_id,
                        "title": simkl_item["title"],
                        "type": simkl_item["type"],
                        "rating": rating,
                        "status": st,
                        "recorded_at": iso_now(),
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
        "Feedback reconciled: %d hits, %d misses, %d active cooldown items.",
        len(memory["feedback_log"]["hits"]),
        len(memory["feedback_log"]["misses"]),
        len(cooldown),
    )
    return memory


# ---------------------------------------------------------------------------
# Gemini LLM Engine (Free Tier with Automatic Model Fallback)
# ---------------------------------------------------------------------------

class GeminiCurator:
    def __init__(self, api_key: str, models: list[str], reason_language: str = "Polish"):
        self.client = genai.Client(api_key=api_key)
        self.reason_language = reason_language
        env_model = os.getenv("GEMINI_MODEL", "").strip()
        self.models = ([env_model] if env_model else []) + [m for m in models if m != env_model]

    def _generate_structured(self, prompt: str, schema: type[BaseModel], temperature: float = 0.6) -> Any:
        last_err: Exception | None = None
        for model_name in self.models:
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
                return schema.model_validate_json(resp.text)
            except Exception as exc:
                log.warning("Model %s failed (%s); trying next fallback...", model_name, exc)
                last_err = exc
                time.sleep(2)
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
            + (f" rated {x['rating']}/10" if x.get("rating") else f" ({x['status']})")
            + (f" | memo: {x['memo']}" if x.get("memo") else "")
            for x in positives[:60]
        ]
        neg_lines = [
            f"- {x['title']} ({x.get('year') or '?'}) [{x['type']}]"
            + (f" rated {x['rating']}/10" if x.get("rating") else "")
            + f" [{x['status']}]"
            for x in negatives[:40]
        ]
        hit_lines = [
            f"- {h['title']} ({h['type']}) -> {h['status']} rating={h.get('rating')}"
            for h in (feedback_log.get("hits") or [])[-20:]
        ]
        miss_lines = [
            f"- {m['title']} ({m['type']}) -> {m['status']} rating={m.get('rating')}"
            for m in (feedback_log.get("misses") or [])[-20:]
        ]

        prompt = f"""You are a film & TV taste analyst calibrating an adult viewer's personal recommendation profile.
Analyze watch history, negative signals (dropped/low-rated), and feedback from past recommendations.
Write the summary and traits in {self.reason_language}. Be concrete and analytical (pacing, narrative, atmosphere, sub-genres, realism, dealbreakers).

PREVIOUS TASTE PROFILE:
{previous_profile or "(None yet - build initial profile)"}

STRONG POSITIVES:
{chr(10).join(pos_lines) or "(None)"}

STRONG NEGATIVES (Dropped & 1-5/10):
{chr(10).join(neg_lines) or "(None)"}

CONFIRMED HITS:
{chr(10).join(hit_lines) or "(None yet)"}

CONFIRMED MISSES:
{chr(10).join(miss_lines) or "(None yet)"}
"""
        return self._generate_structured(prompt, TasteProfileResponse, temperature=0.4)

    def curate_adult_catalog(
        self,
        catalog_label: str,
        media_type: Literal["movie", "series"],
        is_polish: bool,
        taste_profile: TasteProfileResponse,
        candidates: list[dict[str, Any]],
        watched_titles: list[str],
        target_size: int,
    ) -> CatalogCurationResponse:
        scope = (
            "POLISH-LANGUAGE (original Polish productions ONLY)"
            if is_polish
            else "INTERNATIONAL / GENERAL (non-Polish)"
        )
        type_label = "MOVIES" if media_type == "movie" else "TV SERIES"

        cand_compact = [
            {
                "tmdb_id": c["tmdb_id"],
                "title": c["title"],
                "year": c["year"],
                "genres": c["genres"],
                "rating": c["vote_average"],
                "lang": c["original_language"],
                "overview": c["overview"],
            }
            for c in candidates
        ]

        prompt = f"""Curate the catalog "{catalog_label}" ({scope} {type_label}) for this adult viewer.

VIEWER TASTE PROFILE:
{taste_profile.summary}
Preferred traits: {", ".join(taste_profile.preferred_traits)}
Avoid / Dealbreakers: {", ".join(taste_profile.avoid_traits)}

ALREADY WATCHED / EXCLUDED TITLES (NEVER recommend as wildcards):
{", ".join(watched_titles[:120])}

CANDIDATE POOL (use exact `tmdb_id` from this JSON for `picks`):
{json.dumps(cand_compact, ensure_ascii=False)}

INSTRUCTIONS:
1. `picks`: Select and rank up to {max(target_size - 4, 12)} best-fitting titles from the CANDIDATE POOL.
2. `wildcards`: Suggest up to 5 real, released {scope} {type_label} NOT in the candidate pool or watched list that strongly match the viewer's taste.
3. Write every `reason` in {self.reason_language} — one crisp, specific sentence (max 150 chars) explaining WHY it fits this viewer. No generic filler.
"""
        return self._generate_structured(prompt, CatalogCurationResponse, temperature=0.6)

    def curate_kids_catalog(
        self,
        catalog_label: str,
        media_type: Literal["movie", "series"],
        kids_cfg: dict[str, Any],
        candidates: list[dict[str, Any]],
        watched_titles: list[str],
        target_size: int,
    ) -> CatalogCurationResponse:
        """Isolated kids curator: NEVER receives adult taste profile."""
        age = int(kids_cfg.get("target_age", 9))
        hints = kids_cfg.get("kids_interests_hint") or "adventure, fantasy, humor, teamwork, mystery-lite"
        type_label = "MOVIES" if media_type == "movie" else "TV SERIES"

        cand_compact = [
            {
                "tmdb_id": c["tmdb_id"],
                "title": c["title"],
                "year": c["year"],
                "genres": c["genres"],
                "rating": c["vote_average"],
                "lang": c["original_language"],
                "overview": c["overview"],
            }
            for c in candidates
        ]

        prompt = f"""Curate the kid-safe catalog "{catalog_label}" ({type_label}) specifically for {age}-year-old kids in Poland.

STRICT AGE-APPROPRIATENESS RULES (TARGET AGE: {age} YEARS OLD):
- MUST be completely safe and appropriate for a {age}-year-old (G / PG for movies; TV-Y7 / TV-G / TV-PG for series).
- NEVER include horror, intense violence, gore, profanity, adult themes, or PG-13 / TV-14 / TV-MA content.
- ALSO AVOID toddler/preschool shows meant for ages 2-5 (e.g., Peppa Pig, Cocomelon, Paw Patrol, Teletubbies, Mickey Mouse Clubhouse).
- Prioritize engaging storytelling for 9-year-olds: {hints}.
- Prefer well-known quality titles likely to have Polish dubbing/voiceover.

ALREADY WATCHED TITLES (avoid repeating as wildcards):
{", ".join(watched_titles[:100])}

CANDIDATE POOL (use exact `tmdb_id` from this JSON for `picks`):
{json.dumps(cand_compact, ensure_ascii=False)}

INSTRUCTIONS:
1. `picks`: Select and rank up to {max(target_size - 4, 12)} best {type_label} for {age}-year-olds from the CANDIDATE POOL. Mix great animation and age-appropriate live-action adventure/family hits.
2. `wildcards`: Suggest up to 5 brilliant, 100% age-appropriate {type_label} for {age}-year-olds NOT in the candidate pool or watched list.
3. Write every `reason` in {self.reason_language} — one fun, clear sentence (max 150 chars) describing why a 9-year-old will love it.
"""
        return self._generate_structured(prompt, CatalogCurationResponse, temperature=0.55)


# ---------------------------------------------------------------------------
# Catalog Assembly & Multi-Manifest Static Addon Publisher
# ---------------------------------------------------------------------------

def build_stremio_meta(details: dict[str, Any], reason: str) -> dict[str, Any]:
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


def resolve_entries(
    media_type: Literal["movie", "series"],
    tmdb: TmdbClient,
    curation: CatalogCurationResponse,
    exclusion_imdb: set[str],
    exclusion_tmdb: set[int],
    cooldown_imdb: set[str],
    global_used_imdb: set[str],
    deduplicate_globally: bool,
    limit: int,
    require_polish_orig: bool = False,
    kids_cfg: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    used_local: set[str] = set()

    def is_valid(det: dict[str, Any] | None) -> bool:
        if not det or not det.get("imdb_id") or not det.get("poster"):
            return False
        iid = det["imdb_id"]
        if iid in exclusion_imdb or det["tmdb_id"] in exclusion_tmdb:
            return False
        if iid in cooldown_imdb or iid in used_local:
            return False
        if deduplicate_globally and iid in global_used_imdb:
            return False
        if require_polish_orig and det.get("original_language") != "pl":
            return False
        if kids_cfg is not None and not is_safe_for_kids(det, kids_cfg):
            return False
        return True

    resolved_wc: list[tuple[dict[str, Any], str]] = []
    for wc in curation.wildcards:
        det = tmdb.search_title(media_type, wc.title, wc.year)
        if not is_valid(det):
            continue
        assert det is not None
        used_local.add(det["imdb_id"])
        resolved_wc.append((det, wc.reason))

    resolved_cands: list[tuple[dict[str, Any], str]] = []
    for pick in curation.picks:
        det = tmdb.get_details(media_type, pick.tmdb_id)
        if not is_valid(det):
            continue
        assert det is not None
        used_local.add(det["imdb_id"])
        resolved_cands.append((det, pick.reason))

    merged: list[tuple[dict[str, Any], str]] = []
    wc_idx = 0
    for idx, item in enumerate(resolved_cands):
        merged.append(item)
        if (idx + 1) % 3 == 0 and wc_idx < len(resolved_wc):
            merged.append(resolved_wc[wc_idx])
            wc_idx += 1
    while wc_idx < len(resolved_wc):
        merged.append(resolved_wc[wc_idx])
        wc_idx += 1

    metas: list[dict[str, Any]] = []
    for det, reason in merged[:limit]:
        metas.append(build_stremio_meta(det, reason))
        global_used_imdb.add(det["imdb_id"])
    return metas


def write_addon_bundle(
    base_dir: Path,
    addon_id: str,
    addon_name: str,
    addon_desc: str,
    catalogs: list[tuple[str, str, str, list[dict[str, Any]]]],
) -> None:
    """Write manifest.json + matching /catalog/{type}/{id}.json files under base_dir."""
    manifest_catalogs = []
    for media_type, cat_id, cat_name, metas in catalogs:
        save_json(base_dir / "catalog" / media_type / f"{cat_id}.json", {"metas": metas})
        manifest_catalogs.append({
            "type": media_type,
            "id": cat_id,
            "name": cat_name,
        })

    manifest = {
        "id": addon_id,
        "version": "2.0.0",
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
    catalog_counts: dict[str, int],
    memory: dict[str, Any],
) -> str:
    hits_n = len((memory.get("feedback_log") or {}).get("hits") or [])
    misses_n = len((memory.get("feedback_log") or {}).get("misses") or [])
    cooldown_n = len(memory.get("cooldown") or {})
    rows_html = "".join(
        f"<li><strong>{html.escape(k)}</strong>: {v} tytułów</li>"
        for k, v in catalog_counts.items()
    )
    traits_html = "".join(
        f"<span class='tag pos'>{html.escape(t)}</span>" for t in taste_profile.preferred_traits
    )
    avoid_html = "".join(
        f"<span class='tag neg'>{html.escape(t)}</span>" for t in taste_profile.avoid_traits
    )
    return f"""<!DOCTYPE html>
<html lang="pl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(addon_name)} — Nuvio ARC</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0d1117; color: #e6edf3; max-width: 780px; margin: 2rem auto; padding: 0 1.25rem; line-height: 1.55; }}
  h1 {{ font-size: 1.7rem; margin-bottom: 0.25rem; }}
  .muted {{ color: #8b949e; font-size: 0.9rem; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 1.25rem; margin: 1.25rem 0; }}
  .url-row {{ margin-top: 0.9rem; }}
  .url-label {{ font-size: 0.85rem; color: #c9d1d9; margin-bottom: 0.25rem; font-weight: 600; }}
  .url-box {{ display: flex; gap: 0.5rem; }}
  input {{ flex: 1; background: #0d1117; color: #58a6ff; border: 1px solid #30363d; border-radius: 8px; padding: 0.55rem 0.75rem; font-family: monospace; font-size: 0.85rem; }}
  button {{ background: #238636; color: #fff; border: none; border-radius: 8px; padding: 0.55rem 0.9rem; font-weight: 600; cursor: pointer; white-space: nowrap; }}
  button:hover {{ background: #2ea043; }}
  .tag {{ display: inline-block; padding: 0.2rem 0.6rem; border-radius: 999px; font-size: 0.8rem; margin: 0.2rem 0.25rem 0.2rem 0; }}
  .pos {{ background: #1b3a2b; color: #7ee787; border: 1px solid #2ea043; }}
  .neg {{ background: #3b1c20; color: #ffa198; border: 1px solid #f85149; }}
  ul {{ padding-left: 1.2rem; }}
</style>
</head>
<body>
  <h1>{html.escape(addon_name)}</h1>
  <div class="muted">Ostatnia aktualizacja: {html.escape(memory.get("last_run_utc") or "Nigdy")} · Trafienia: {hits_n} · Pudła: {misses_n} · Cooldown: {cooldown_n}</div>

  <div class="card">
    <strong>Podłącz do Nuvio ARC (wybierz wariant)</strong>
    <div class="url-row">
      <div class="url-label">1. Wszystkie 6 katalogów razem (Filmy, Seriale, Polskie, Dla Dzieci 9 lat):</div>
      <div class="url-box">
        <input id="urlAll" readonly>
        <button onclick="copyField('urlAll', this)">Kopiuj</button>
      </div>
    </div>
    <div class="url-row">
      <div class="url-label">2. Tylko dla dorosłych (Filmy, Seriale, Polskie Filmy, Polskie Seriale):</div>
      <div class="url-box">
        <input id="urlAdult" readonly>
        <button onclick="copyField('urlAdult', this)">Kopiuj</button>
      </div>
    </div>
    <div class="url-row">
      <div class="url-label">3. Tylko profil dziecięcy (Filmy i Seriale dla Dzieci 9 lat):</div>
      <div class="url-box">
        <input id="urlKids" readonly>
        <button onclick="copyField('urlKids', this)">Kopiuj</button>
      </div>
    </div>
  </div>

  <div class="card">
    <strong>Aktywne katalogi</strong>
    <ul>{rows_html}</ul>
  </div>

  <div class="card">
    <strong>Profil gustu AI (katalogi dla dorosłych)</strong>
    <p>{html.escape(taste_profile.summary)}</p>
    <div>{traits_html}</div>
    <div style="margin-top:0.5rem;">{avoid_html}</div>
  </div>

<script>
  document.getElementById('urlAll').value = new URL('manifest.json', window.location.href).href;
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
    config = load_json(CONFIG_PATH, {})
    memory = load_json(MEMORY_PATH, {
        "last_run_utc": None,
        "taste_profile": "",
        "shown_history": {},
        "cooldown": {},
        "feedback_log": {"hits": [], "misses": []},
    })

    simkl_client_id = os.environ["SIMKL_CLIENT_ID"].strip()
    simkl_refresh = os.getenv("SIMKL_REFRESH_TOKEN", "").strip() or None
    simkl_access = os.getenv("SIMKL_ACCESS_TOKEN", "").strip() or None
    tmdb_api_key = os.environ["TMDB_API_KEY"].strip()
    gemini_api_key = os.environ["GEMINI_API_KEY"].strip()

    # 1. Authenticate & fetch SIMKL library
    simkl = SimklClient(simkl_client_id, simkl_refresh, simkl_access)
    simkl.authenticate()
    library = simkl.fetch_library()
    log.info(
        "Loaded SIMKL: %d movies, %d series/anime, %d excluded IMDb IDs.",
        len(library["items"]["movie"]),
        len(library["items"]["series"]),
        len(library["exclusion_imdb"]),
    )

    # 2. Reconcile stateful feedback loop
    fb_cfg = config.get("feedback_loop") or {}
    memory = reconcile_feedback(
        memory=memory,
        library=library,
        stale_after_days=int(fb_cfg.get("stale_after_days", 21)),
        cooldown_days=int(fb_cfg.get("cooldown_days", 90)),
    )
    cooldown_imdb = set((memory.get("cooldown") or {}).keys())

    # 3. Update adult Taste Profile
    all_items_flat = library["items"]["movie"] + library["items"]["series"]
    positives = [
        x for x in all_items_flat
        if (x["rating"] is not None and x["rating"] >= 8)
        or (x["status"] == "completed" and x["rating"] is None)
    ]
    positives.sort(key=lambda x: (x.get("rating") or 6.5, x.get("last_watched_at") or ""), reverse=True)

    negatives = [
        x for x in all_items_flat
        if x["status"] == "dropped" or (x["rating"] is not None and x["rating"] <= 5)
    ]
    negatives.sort(key=lambda x: x.get("last_watched_at") or "", reverse=True)

    curator = GeminiCurator(
        api_key=gemini_api_key,
        models=config.get("gemini_models") or ["gemini-4-hydrogen", "gemini-3.8-flash"],
        reason_language=config.get("reason_language", "Polish"),
    )
    taste_profile = curator.update_taste_profile(
        previous_profile=memory.get("taste_profile") or "",
        positives=positives,
        negatives=negatives,
        feedback_log=memory.get("feedback_log") or {},
    )
    memory["taste_profile"] = taste_profile.summary

    # 4. Prepare TMDB client & cooldown TMDB sets
    tmdb = TmdbClient(tmdb_api_key, language=config.get("catalog_language", "pl-PL"))
    cooldown_tmdb: dict[str, set[int]] = {"movie": set(), "series": set()}
    for imdb_id in list(cooldown_imdb)[:60]:
        for mtype in ("movie", "series"):
            tid = tmdb.find_tmdb_id_by_imdb(imdb_id, mtype)
            if tid:
                cooldown_tmdb[mtype].add(tid)

    names = config.get("catalog_names") or {}
    sizes = config.get("catalog_sizes") or {}
    filters = config.get("filters") or {}
    gen_cfg = filters.get("general") or {}
    pl_cfg = filters.get("polish") or {}
    kids_cfg = filters.get("kids") or {}
    dedup_global = bool(config.get("deduplicate_across_catalogs", True))
    seed_count = int(fb_cfg.get("seed_count_per_type", 12))

    movie_seeds = select_seeds(library["items"]["movie"], seed_count)
    series_seeds = select_seeds(library["items"]["series"], seed_count)
    watched_movies = [
        f"{x['title']} ({x.get('year') or '?'})"
        for x in library["items"]["movie"]
        if x["status"] in {"completed", "watching", "dropped", "hold"}
    ]
    watched_series = [
        f"{x['title']} ({x.get('year') or '?'})"
        for x in library["items"]["series"]
        if x["status"] in {"completed", "watching", "dropped", "hold"}
    ]

    global_used_imdb: set[str] = set()

    # --- Catalog 1: Filmy ---
    cands_movies = tmdb.expand_general_candidates(
        "movie", movie_seeds, library["exclusion_tmdb"]["movie"], cooldown_tmdb["movie"], gen_cfg
    )
    cur_movies = curator.curate_adult_catalog(
        names.get("movies", "Filmy"), "movie", False, taste_profile,
        cands_movies, watched_movies, int(sizes.get("movies", 25))
    )
    metas_movies = resolve_entries(
        "movie", tmdb, cur_movies, library["exclusion_imdb"], library["exclusion_tmdb"]["movie"],
        cooldown_imdb, global_used_imdb, dedup_global, int(sizes.get("movies", 25))
    )

    # --- Catalog 2: Seriale ---
    cands_series = tmdb.expand_general_candidates(
        "series", series_seeds, library["exclusion_tmdb"]["series"], cooldown_tmdb["series"], gen_cfg
    )
    cur_series = curator.curate_adult_catalog(
        names.get("series", "Seriale"), "series", False, taste_profile,
        cands_series, watched_series, int(sizes.get("series", 25))
    )
    metas_series = resolve_entries(
        "series", tmdb, cur_series, library["exclusion_imdb"], library["exclusion_tmdb"]["series"],
        cooldown_imdb, global_used_imdb, dedup_global, int(sizes.get("series", 25))
    )

    # --- Catalog 3: Polskie Filmy ---
    cands_pl_movies = tmdb.expand_polish_candidates(
        "movie", movie_seeds, library["exclusion_tmdb"]["movie"], cooldown_tmdb["movie"], pl_cfg
    )
    cur_pl_movies = curator.curate_adult_catalog(
        names.get("polish_movies", "Polskie Filmy"), "movie", True, taste_profile,
        cands_pl_movies, watched_movies, int(sizes.get("polish_movies", 20))
    )
    metas_pl_movies = resolve_entries(
        "movie", tmdb, cur_pl_movies, library["exclusion_imdb"], library["exclusion_tmdb"]["movie"],
        cooldown_imdb, global_used_imdb, dedup_global, int(sizes.get("polish_movies", 20)),
        require_polish_orig=True,
    )

    # --- Catalog 4: Polskie Seriale ---
    cands_pl_series = tmdb.expand_polish_candidates(
        "series", series_seeds, library["exclusion_tmdb"]["series"], cooldown_tmdb["series"], pl_cfg
    )
    cur_pl_series = curator.curate_adult_catalog(
        names.get("polish_series", "Polskie Seriale"), "series", True, taste_profile,
        cands_pl_series, watched_series, int(sizes.get("polish_series", 20))
    )
    metas_pl_series = resolve_entries(
        "series", tmdb, cur_pl_series, library["exclusion_imdb"], library["exclusion_tmdb"]["series"],
        cooldown_imdb, global_used_imdb, dedup_global, int(sizes.get("polish_series", 20)),
        require_polish_orig=True,
    )

    # --- Catalog 5: Filmy dla Dzieci (9 lat) ---
    cands_kids_movies = tmdb.expand_kids_candidates(
        "movie", library["exclusion_tmdb"]["movie"], cooldown_tmdb["movie"], kids_cfg
    )
    cur_kids_movies = curator.curate_kids_catalog(
        names.get("kids_movies", "Filmy dla Dzieci (9 lat)"), "movie", kids_cfg,
        cands_kids_movies, watched_movies, int(sizes.get("kids_movies", 20))
    )
    metas_kids_movies = resolve_entries(
        "movie", tmdb, cur_kids_movies, library["exclusion_imdb"], library["exclusion_tmdb"]["movie"],
        cooldown_imdb, global_used_imdb, dedup_global, int(sizes.get("kids_movies", 20)),
        kids_cfg=kids_cfg,
    )

    # --- Catalog 6: Seriale dla Dzieci (9 lat) ---
    cands_kids_series = tmdb.expand_kids_candidates(
        "series", library["exclusion_tmdb"]["series"], cooldown_tmdb["series"], kids_cfg
    )
    cur_kids_series = curator.curate_kids_catalog(
        names.get("kids_series", "Seriale dla Dzieci (9 lat)"), "series", kids_cfg,
        cands_kids_series, watched_series, int(sizes.get("kids_series", 20))
    )
    metas_kids_series = resolve_entries(
        "series", tmdb, cur_kids_series, library["exclusion_imdb"], library["exclusion_tmdb"]["series"],
        cooldown_imdb, global_used_imdb, dedup_global, int(sizes.get("kids_series", 20)),
        kids_cfg=kids_cfg,
    )

    adult_catalogs = [
        ("movie", "ai-filmy", names.get("movies", "Filmy"), metas_movies),
        ("series", "ai-seriale", names.get("series", "Seriale"), metas_series),
        ("movie", "ai-polskie-filmy", names.get("polish_movies", "Polskie Filmy"), metas_pl_movies),
        ("series", "ai-polskie-seriale", names.get("polish_series", "Polskie Seriale"), metas_pl_series),
    ]
    kids_catalogs = [
        ("movie", "ai-kids-filmy", names.get("kids_movies", "Filmy dla Dzieci (9 lat)"), metas_kids_movies),
        ("series", "ai-kids-seriale", names.get("kids_series", "Seriale dla Dzieci (9 lat)"), metas_kids_series),
    ]
    all_catalogs = adult_catalogs + kids_catalogs

    # 5. Publish all 3 manifest bundles so user can install All, Adult-only, or Kids-only in Nuvio ARC
    base_id = config.get("addon_id", "community.nuvio.ai.simkl.pl")
    base_name = config.get("addon_name", "AI Polecane (SIMKL)")
    base_desc = config.get("addon_description", "AI recommendations for Nuvio ARC.")

    write_addon_bundle(DOCS_DIR, base_id, base_name, base_desc, all_catalogs)
    write_addon_bundle(DOCS_DIR / "adult", f"{base_id}.adult", f"{base_name}", "Filmy, Seriale, Polskie Filmy i Seriale.", adult_catalogs)
    write_addon_bundle(DOCS_DIR / "kids", f"{base_id}.kids", "AI Dla Dzieci (9 lat)", "Bezpieczne Filmy i Seriale AI dla 9-latków.", kids_catalogs)

    # 6. Update learning state & status page
    now_iso = iso_now()
    shown_history = dict(memory.get("shown_history") or {})
    catalog_counts: dict[str, int] = {}
    for _, cat_id, cat_name, metas in all_catalogs:
        catalog_counts[cat_name] = len(metas)
        for m in metas:
            iid = m["id"]
            if iid not in shown_history:
                shown_history[iid] = {
                    "first_seen": now_iso,
                    "last_seen": now_iso,
                    "title": m["name"],
                    "catalog": cat_id,
                }
            else:
                shown_history[iid]["last_seen"] = now_iso

    memory["shown_history"] = shown_history
    memory["last_run_utc"] = now_iso
    save_json(MEMORY_PATH, memory)

    index_html = build_status_page(base_name, taste_profile, catalog_counts, memory)
    (DOCS_DIR / "index.html").write_text(index_html, encoding="utf-8")
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")
    log.info("Done! Published 6 catalogs across 3 manifest endpoints (/, /adult/, /kids/).")


if __name__ == "__main__":
    main()
