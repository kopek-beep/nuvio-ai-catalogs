# Nuvio ARC + SIMKL AI Polecane (v2)

Serverless, $0 automated AI recommendation engine for **Nuvio ARC** powered by **SIMKL (AUTH V2)**, **TMDB**, **Gemini API Free Tier**, and **GitHub Actions + GitHub Pages**.

## 6 Automated Catalogs (Refreshed Daily)
1. **Filmy** — International movies matched to your evolving SIMKL taste profile.
2. **Seriale** — International TV series matched to your SIMKL taste profile.
3. **Polskie Filmy** — Polish productions (`original_language=pl`) matched to your taste profile.
4. **Polskie Seriale** — Polish TV series (`original_language=pl`) matched to your taste profile.
5. **Filmy dla Dzieci (9 lat)** — Strictly age-verified movies for 9-year-olds (completely isolated from your adult taste profile; blocks PG-13/R/Horror/Thriller/Crime AND toddler cartoons).
6. **Seriale dla Dzieci (9 lat)** — Strictly age-verified series for 9-year-olds (blocks TV-14/TV-MA/mature genres AND preschool shows).

## 3 Ready-to-Install Nuvio ARC Manifest URLs
After your first workflow run, open `https://<your-username>.github.io/<repo-name>/` to copy whichever URL fits your Nuvio profile setup:
- **All 6 catalogs in one addon:** `https://<your-username>.github.io/<repo-name>/manifest.json`
- **Adult profile only (4 catalogs):** `https://<your-username>.github.io/<repo-name>/adult/manifest.json`
- **Kid-safe profile only (2 catalogs):** `https://<your-username>.github.io/<repo-name>/kids/manifest.json`

---

## Setup Steps (Browser-Only, ~10 min)
1. **API Keys (all free):**
   - `SIMKL_CLIENT_ID`: Create an **AUTH V2** app (`TV, devices & command line`) at [simkl.com/settings/developer/new](https://simkl.com/settings/developer/new).
   - `TMDB_API_KEY`: Copy v3 API Key or v4 Read Access Token from [themoviedb.org/settings/api](https://www.themoviedb.org/settings/api).
   - `GEMINI_API_KEY`: Create free API key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey) (uses free `gemini-4-hydrogen` / `gemini-3.8-flash` / `gemini-3.6-flash` / `gemini-3.5-flash-lite`).
2. **Generate `SIMKL_REFRESH_TOKEN` privately:** Run `scripts/get_simkl_token.py` in [colab.research.google.com](https://colab.research.google.com), approve on SIMKL, copy the returned refresh token.
3. **Create a public GitHub repo**, upload all files, and add the 4 Secrets under **Settings → Secrets and variables → Actions**.
4. **Enable GitHub Pages:** **Settings → Pages → Deploy from a branch → `main` / `/docs`**.
5. **Trigger first run:** **Actions → Refresh AI Catalogs → Run workflow**.
6. **Install the manifest URL** in Nuvio ARC.
