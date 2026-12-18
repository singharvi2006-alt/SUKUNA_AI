# Deployment Guide — Streamlit Community Cloud

This document explains how to deploy SUKUNA AI on Streamlit Community Cloud,
including dataset provisioning, secrets configuration, and limitations.

## 1. Prerequisites

- A GitHub account with the SUKUNA AI repository pushed (see `[S] 3` below).
- A Streamlit Community Cloud account at https://share.streamlit.io/ (free).
- The local `.env` file is **gitignored** — never commit it. Secret values must
  be supplied through Streamlit Cloud dashboard Secrets (not via `.env`).

## 2. Repository contents

Commit the repository as-is on this branch. Key deployment-relevant files:

| File | Role |
|---|---|
| `app.py` | Entry point for Streamlit |
| `config.py` | All configuration (reads env vars only) |
| `requirements.txt` | Python dependencies (incl. `pypdf`, `PyMuPDF`, `python-dotenv`) |
| `src/pdf_processor.py` | PDF validation + text extraction |
| `src/dataset_loader.py` | Dataset loading (`processed` parquet + raw CSV) |
| `data/processed/doaj_journals_processed.parquet` | Bundled processed DOAJ dataset (~9.7 MB, 23,749 journals) |
| `.gitignore` | Excludes `.env`, `data/*.db`, caches, venv, `.claude/` |
| `.env.example` | Placeholder-only example (no real secrets) |

## 3. Streamlit Cloud setup steps

1. Push the repository to GitHub (main branch). Do **not** commit `.env`.
2. Go to https://share.streamlit.io/ and click **"New app"**.
3. Select your repository and branch.
4. Set **Main file path** to `app.py`.
5. Under **Advanced settings** → **Secrets**, add (paste the contents of your
   local `.env`, but do **not** paste into `.env` in the repo):

   ```
   OPENALEX_API_KEY=your_actual_openalex_key
   CROSSREF_EMAIL=your_actual_email@example.com
   ```

   Both are optional — the app degrades gracefully without them (see Section 5).

6. Click **Deploy**.

Streamlit injects Secrets as environment variables, which `config.py` reads via
`os.environ.get`. The local `load_dotenv()` call does **not** override existing
environment variables, so Cloud Secrets always win over local `.env`.

## 4. Dataset handling

The processed DOAJ dataset (23,749 journals) is bundled in the repository at
`data/processed/doaj_journals_processed.parquet` (~9.7 MB) and is tracked by
Git (an exception was added to `.gitignore`). `load_journal_data()` in
`app.py` loads this parquet first, falling back to a raw CSV found via
`find_datasets()`.

**Why a bundled parquet instead of a startup downloader:**

- `https://doaj.org/csv` returns an **HTTP 307 redirect** to an S3-signed CSV
  URL — not a raw CSV. A startup downloader must follow redirects and handle
  signed URLs that expire, which is fragile on Cloud.
- Cloud filesystems are **ephemeral**: any downloaded dataset is lost when the
  instance sleeps or redeploys, forcing a re-download on every cold start.
- A ~9.7 MB parquet is well under GitHub's 100 MB per-file limit and loads
  instantly at cold start.

DOAJ journal metadata is open/public data, so bundling it is safe and legal.

If you prefer to refresh the dataset later, re-run the processing step locally
and re-commit `data/processed/doaj_journals_processed.parquet`:

```bash
python3 - <<'EOF'
from pathlib import Path
from src.dataset_loader import load_csv_dataset, save_processed_dataset
csv_path = Path("data/raw/doaj_journalcsv_20261117_2320_utf8.csv")
df, err = load_csv_dataset(csv_path)
assert df is not None, err
ok, err = save_processed_dataset(df, Path("data/processed/doaj_journals_processed.parquet"))
print("reprocessed:", ok, err)
EOF
```

## 5. Secrets configuration (OpenAlex / Crossref)

Both services are optional:

| Secret | Used by | Fallback when missing |
|---|---|---|
| `OPENALEX_API_KEY` | OpenAlex API `Authorization: Bearer` header | Requests made without auth (OpenAlex still allows limited unauthenticated access) |
| `CROSSREF_EMAIL` | Crossref `mailto` parameter + User-Agent | Requests made without email |

**Never print or expose secret values.** The code does not log or print either
value. Do not add them to `.env` or commit `.env.example` with real values.

**Crossref live connectivity:** not claimed as tested here. Test connectivity
separately if you rely on Crossref lookups.

## 6. SQLite persistence limitations (Streamlit Cloud)

Two SQLite databases are used:

| Database | Path | Purpose |
|---|---|---|
| Search history | `data/search_history.db` | User search/history entries |
| Analytics | `data/analytics.db` | Consent-gated, privacy-conscious analytics |

**Important:** Streamlit Cloud's filesystem is ephemeral. Both databases are
reset whenever the app instance sleeps, redeploys, or is rebuilt. Therefore:

- Search history and analytics are **local-only** and do **not** persist across
  Cloud deployments/sleeps.
- Treat them as in-session caches, not durable storage.
- If you need durable history/analytics, replace SQLite with a hosted database
  (e.g. Supabase/Postgres) before going to production on Cloud.

## 7. Known limitations on Streamlit Cloud

- **PDF upload:** works locally with `pypdf` + `PyMuPDF`. On Cloud it works as
  long as `requirements.txt` includes both (it does). Scanned/image-based PDFs
  yield no extractable text (expected).
- **Mobile layout:** Streamlit is responsive by default; not browser-tested.
- **SEO:** single-page Streamlit app; per-page titles/meta descriptions and
  sitemap/robots.txt have limited effect. See `documentation/SEO_LIMITATIONS.md`.
- **History/analytics persistence:** see Section 6 above.

## [S] Safe-to-push checklist

- [ ] `.env` is NOT tracked (gitignored)
- [ ] `.env.example` contains placeholders only
- [ ] No secret values in git history
- [ ] `requirements.txt` includes `pypdf` and `PyMuPDF`
- [ ] `data/processed/doaj_journals_processed.parquet` is tracked (~9.7 MB)
- [ ] `.claude/` is gitignored
- [ ] `e2e_smoke_test.py` passes (dataset load, recommendations, PDF flow, CSV export, history)
