# SUKUNA AI — Academic Journal Recommendation System

A smart academic journal recommendation system that helps researchers find the most suitable journals for their manuscripts using **TF-IDF vectorization** and **cosine similarity** matching on the Directory of Open Access Journals (DOAJ) corpus.

No black-box AI — just transparent, text-based relevance scoring built on open-source tools.

## Live Demo / Deployment

Ready for [Streamlit Community Cloud](https://streamlit.io/cloud). See **[Deployment](#streamlit-community-cloud-deployment)** below for exact steps.

---

## Features

- **Intelligent Journal Matching** — TF-IDF vectorization + cosine similarity matches your research title, abstract, and keywords against the DOAJ journal corpus.
- **DOAJ Dataset Support** — Loads and processes the official DOAJ CSV export (~26,000+ journals). Column mapping, cleaning, deduplication, and Parquet caching included.
- **Research Paper Upload** — Upload a PDF research paper (validated: `.pdf` extension, `%PDF-` magic bytes, 25 MB size limit, page cap), automatically extract title, abstract, keywords, and ISSNs, review and edit the extracted metadata, and feed it straight into the recommendation engine.
- **OpenAlex & Crossref Augmentation** — Optional external journal discovery via the OpenAlex and Crossref APIs (graceful fallback to DOAJ-only if unavailable), with rate limiting, timeouts, TTL caching, ISSN normalization/deduplication, and per-result source attribution. No metrics are fabricated — external results display only what the APIs return.
- **Flexible Query Input** — Accepts paper title, abstract, keywords, and optional subject filters.
- **Transparent Scoring** — Every recommendation carries a similarity score (textual relevance only — not acceptance probability or journal quality).
- **Rich Visualizations** — Similarity distributions, histograms, and subject-area charts (Plotly, light theme compatible).
- **Search History** — SQLite-backed persistent history with statistics, per-entry details, delete, and re-run.
- **Export Options** — Download recommendations as CSV or JSON.
- **Privacy & Consent** — Legal pages (Privacy Policy, Terms of Service, Cookie Policy) with a consent banner. Search history and analytics stay **local** (SQLite on your machine); nothing personal is sent to a server.
- **Privacy-Conscious Analytics** — Aggregate, PII-free page-view and feature-usage counters stored in local SQLite, active only after you opt in via the consent banner.
- **Accessible UI** — Skip-to-content link, keyboard-navigable controls, visible `:focus-visible` focus indicators, ARIA labels, and text labels (never color-only) for all status indicators.
- **Premium UI** — Deep Ocean & Gold academic theme, responsive layout, stat cards, feature grid, attractive empty states and loading indicators.
- **Eight Pages** — Home/Dashboard, Journal Finder, Research Paper Upload, Search History, About, Privacy, Terms, Cookies.

---

## Quick Start

### Prerequisites

- Python 3.11+
- pip

### Installation (macOS / Linux)

```bash
# Clone the repository
git clone <repository-url>
cd SUKUNA_AI

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download NLTK data
python3 -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

### Installation (Windows)

```powershell
# Clone the repository
git clone <repository-url>
cd SUKUNA_AI

# Create virtual environment
python -m venv venv
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

### Configure

Copy the example environment file and customize:

```bash
cp .env.example .env
# Edit .env with your settings
```

### Run the Application

```bash
streamlit run app.py
```

The app will be available at `http://localhost:8501` (or the next available port if 8501 is in use).

---

## Dataset Setup (DOAJ)

SUKUNA AI includes a pre-processed DOAJ journal dataset (23,749 journals) as `data/processed/doaj_journals_processed.parquet`, so the app works out of the box with no download required. The Parquet file is committed to the repository (it is open public data and is ~9.7 MB, under GitHub's file limit).

### Option A — Use the bundled dataset (recommended)

The processed Parquet is already in the repository. Just run:

```bash
streamlit run app.py
```

### Option B — Refresh from the official DOAJ CSV

To rebuild the dataset from the latest DOAJ export, download the official CSV from **https://doaj.org/csv**, save it to `data/doaj_journals.csv`, and run the app — it will clean, normalize, and re-cache the Parquet automatically.

The file name is configurable via `DOAJ_CSV_FILENAME` in `.env` / `.env.example`.

### Missing Dataset Handling

If no dataset (Parquet or CSV) is found, the app displays an attractive empty state on the Home page and Journal Finder page with a direct link to doaj.org/csv and setup instructions. It will **not** silently pretend a dataset exists or fabricate recommendations.

---

## Project Structure

```
SUKUNA_AI/
├── app.py                      # Main Streamlit application entry point
├── config.py                   # Configuration constants, paths, and theme
├── requirements.txt            # Python dependencies
├── .env.example               # Environment variables template
├── .gitignore                 # Git ignore rules
├── LICENSE                    # MIT License
├── README.md                  # This file
├── src/
│   ├── __init__.py
│   ├── dataset_loader.py      # DOAJ CSV loading, cleaning, Parquet caching
│   ├── preprocessing.py       # Text preprocessing (NLTK pipeline) + ISSN validation
│   ├── recommender.py         # TF-IDF + Cosine Similarity engine
│   ├── pdf_processor.py       # PDF validation, text & metadata extraction
│   ├── seo.py                 # Per-page SEO bootstrap (title/meta, escaped)
│   ├── evaluation.py          # Evaluation metrics (Precision@K, Recall@K, MAP)
│   ├── utils.py               # Shared utilities (theming, formatting, export, XSS-safe helpers)
│   ├── services/
│   │   ├── __init__.py
│   │   ├── journal_service.py # Journal business logic & filtering
│   │   ├── history_service.py # SQLite history management (safe deserialization)
│   │   ├── openalex_service.py # OpenAlex API client (rate limit, cache, dedup)
│   │   ├── crossref_service.py # Crossref API client (mailto, cache, dedup)
│   │   └── analytics_service.py # Privacy-conscious local analytics (consent-gated)
├── pages/
│   ├── __init__.py
│   ├── privacy.py             # Privacy Policy page
│   ├── terms.py               # Terms of Service page
│   └── cookie.py              # Cookie Policy page
├── public/
│   ├── robots.txt             # Reference for host-based deployment (Streamlit SPA limitation)
│   └── sitemap.xml            # Reference for host-based deployment (Streamlit SPA limitation)
├── tests/
│   ├── __init__.py
│   ├── unit/test_core.py      # Core unit tests (dataset, preprocessing, recommender, utils)
│   ├── unit/test_pdf_processor.py # PDF validation & metadata extraction tests
│   ├── unit/test_openalex_service.py # OpenAlex client tests (mocked HTTP)
│   ├── unit/test_crossref_service.py  # Crossref client tests (mocked HTTP)
│   ├── unit/test_analytics.py # Consent-gated local analytics tests
│   ├── unit/test_accessibility.py     # Static accessibility & SEO-safety checks
│   ├── unit/test_security.py  # Secrets, SQL/XSS hardening, PDF validation tests
│   └── integration/test_pipeline.py # Integration tests (end-to-end pipelines)
├── data/                      # Data directory (gitignored)
│   ├── processed/             # Processed Parquet cache (gitignored)
│   └── history.db             # SQLite history database (gitignored)
├── documentation/
│   ├── PROJECT_REPORT.md      # Technical project report
│   └── VIVA_QUESTIONS.md      # Viva voce questions
└── presentation/
    └── slides.md              # Presentation slides
```

---

## Usage

### Basic Search

1. Go to the **Journal Finder** page.
2. Enter your paper's **title** (required — at least one of title/abstract/keywords is needed).
3. Optionally add **abstract**, **keywords**, and **subject filter**.
4. Optionally enable **external sources** (OpenAlex / Crossref) to supplement the local DOAJ corpus — results are labeled with their source and deduplicated by ISSN.
5. Adjust **number of recommendations** and click **Find Journals**.
6. Review recommendations with similarity scores, then **Download CSV** or **Download JSON**.

### Research Paper Upload
1. Go to the **Research Paper Upload** page.
2. Upload a PDF research paper (max 25 MB, valid PDF header required).
3. Review and edit the auto-extracted **title, abstract, keywords, and ISSNs** (extraction confidence is displayed).
4. Click **Get Recommendations** — the extracted text is fed into the TF-IDF recommender against the DOAJ corpus.
5. Download results as CSV or JSON, or re-run with adjusted metadata.

### Similarity Scores

Scores range from 0 to 1 and represent **textual relevance only** — not acceptance probability, journal quality, impact factor, or ranking.

| Label | Score Range |
|-------|-------------|
| Very High | 0.7 – 1.0 |
| High | 0.5 – 0.7 |
| Moderate | 0.3 – 0.5 |
| Low | 0.1 – 0.3 |
| Very Low | 0.0 – 0.1 |

### Search History

View past searches on the **Search History** page. Each entry stores your query and the resulting recommendations. You can re-run a query or delete an entry.

---

## Testing

```bash
# Run all tests
pytest

# Run unit tests only
pytest tests/unit/

# Run integration tests only
pytest tests/integration/

# Run with coverage
pytest --cov=src tests/
```

Expected result: all tests pass (115 tests across unit and integration suites; external-API tests use mocked HTTP responses — no network calls).

---

## Configuration Options

| Variable | Description | Default |
|----------|-------------|---------|
| `TFIDF_MAX_FEATURES` | Maximum TF-IDF vocabulary size | 10000 |
| `TFIDF_NGRAM_RANGE` | N-gram range for TF-IDF | 1,2 |
| `TFIDF_MIN_DF` | Minimum document frequency | 2 |
| `TFIDF_MAX_DF` | Maximum document frequency | 0.95 |
| `SIMILARITY_THRESHOLD` | Minimum similarity for results | 0.1 |
| `DEFAULT_RECOMMENDATIONS` | Default number of recommendations | 5 |
| `MAX_HISTORY_ENTRIES` | Maximum history entries to keep | 100 |
| `EVALUATION_K_VALUES` | K values for evaluation metrics | 1,3,5,10 |
| `OPENALEX_API_KEY` | Optional OpenAlex API key (improves rate limits; works without it) | *(empty)* |
| `OPENALEX_EMAIL` | Optional OpenAlex contact email (polite pool) | *(empty)* |
| `CROSSREF_EMAIL` | Crossref `mailto` param (Polite Pool etiquette; recommended) | *(empty)* |

External API behavior (configured in `config.py`): 20-second request timeout, OpenAlex 0.2 s / Crossref 1.0 s inter-request politeness delay, 1-hour in-memory result cache, 2 automatic retries on 429/5xx, and cross-source ISSN deduplication.

See `.env.example` for the full list including Streamlit server settings and log configuration.

---

## Streamlit Community Cloud Deployment

SUKUNA AI is compatible with [Streamlit Community Cloud](https://streamlit.io/cloud) for free public hosting.

### Prerequisites

- A GitHub account
- The repository pushed to GitHub (see [GitHub Readiness](#github-readiness) below)
- The DOAJ CSV available to the deployed app (see Dataset Provisioning below)

### Deployment Steps

1. **Push to GitHub**
   ```bash
   git init
   git add .
   git commit -m "Initial commit: SUKUNA AI journal recommendation system"
   git remote add origin https://github.com/<your-username>/SUKUNA_AI.git
   git branch -M main
   git push -u origin main
   ```

2. **Log in to Streamlit Community Cloud**
   - Go to https://share.streamlit.io and sign in with your GitHub account.

3. **Connect the Repository**
   - Click "New app" or "Deploy an app".
   - Select your `SUKUNA_AI` repository.
   - Branch: `main`
   - Main file path: `app.py`

4. **Deploy**
   - Click "Deploy".
   - Wait for the build to complete (requirements.txt will be installed).

5. **Verify**
   - Open the public URL provided by Streamlit Cloud.
   - Confirm the Home page loads.
   - Note: without the DOAJ CSV, the app shows an empty-state message with setup instructions (expected behavior).

### Dataset Provisioning for Cloud Deployment

Streamlit Community Cloud does **not** persist uploaded files across redeploys, and the ~25 MB DOAJ CSV is not committed to the repo. Options:

- **Add the CSV to the repo** (if within GitHub limits and you have the right to distribute it): place it in `data/` and commit. GitHub has a 100 MB soft file limit and repos should stay lean — consider Git LFS for larger files.
- **Document the download step** for users who self-host: they place the CSV in `data/` themselves.
- **External storage**: host the CSV at a public URL and download it at startup (not implemented by default; requires code changes).

Do **not** rely on local SQLite persistence for permanent cloud history — Streamlit Community Cloud's filesystem is ephemeral. Search history persists only within a running session's container lifetime.

### Streamlit Cloud Filesystem Limitations

- The container filesystem is **ephemeral**: files written at runtime (processed Parquet, SQLite history, logs) do not survive redeploys or container restarts.
- History is stored in SQLite (`data/search_history.db`) — fine for local development, not for permanent cloud storage.
- For permanent cloud history, an external database (e.g., PostgreSQL) would be required — not included by default.

---

## GitHub Readiness

### Files to Commit

- `app.py`, `config.py`, `requirements.txt`, `.env.example`, `LICENSE`, `README.md`
- `src/` (all modules including `pdf_processor.py`, `seo.py`, and all `services/`)
- `tests/` (unit + integration tests)
- `documentation/` (PROJECT_REPORT.md, VIVA_QUESTIONS.md, DEPLOYMENT.md, SECURITY_REPORT.md, SEO_LIMITATIONS.md, TEST_REPORT.md)
- `presentation/slides.md`
- `pages/` (privacy, terms, cookie)
- `public/` (robots.txt, sitemap.xml — reference files for host-based deployment)
- `assets/images/` (favicon PNGs)
- `e2e_smoke_test.py`
- `.gitignore`
- `data/processed/doaj_journals_processed.parquet` — pre-processed DOAJ dataset (23,749 journals, ~9.7 MB, open public data, under GitHub's file limit) so the app works out of the box

### Files NOT to Commit (already in `.gitignore`)

- `venv/`, `.venv/`, `env/` — virtual environments
- `.env` — contains local secrets/config (never commit)
- `__pycache__/`, `*.pyc`, `.pytest_cache/`, `*.egg-info/` — Python caches
- `data/*.csv` — raw DOAJ CSV (~25 MB, gitignored; download from doaj.org/csv if you want to refresh)
- `data/processed/doaj_journals_processed.csv` — intermediate processed CSV (gitignored)
- `data/*.db`, `data/*.db-journal` — SQLite history/analytics (private user data, ephemeral on cloud)
- `logs/`, `*.log` — log files
- `.streamlit/secrets.toml` — Streamlit secrets
- `.claude/` — internal Claude session artifacts
- `.DS_Store`, `Thumbs.db` — OS files

---

## Technical Details

### Recommendation Algorithm

1. **Text Preprocessing** — Normalize, remove stopwords, apply stemming/lemmatization (NLTK).
2. **TF-IDF Vectorization** — Convert journal metadata and query text to sparse vectors (scikit-learn).
3. **Cosine Similarity** — Compute similarity between query vector and each journal vector.
4. **Ranking** — Return top-N journals sorted by similarity score.

The similarity score represents **textual relevance only**. No impact factors, acceptance rates, fees, or rankings are fabricated or inferred.

### Data Pipeline

```
DOAJ CSV → Column Normalization → Data Cleaning → Parquet Cache → TF-IDF Fit → Recommendation
```

### Database Schema

SQLite (`search_history` table) stores query text, results JSON, top score, result count, filters, and timestamp. Stored query data is deserialized with JSON/`ast.literal_eval` (never `eval`) so malicious payloads are inert.

### Known Limitations

- **Streamlit single-page-app SEO** — Streamlit serves one HTML document; per-page server-rendered `<head>` tags, static files, and custom 404 pages are not possible. `public/robots.txt` and `public/sitemap.xml` are reference files for hosting behind a real web server (see [SEO Limitations](documentation/SEO_LIMITATIONS.md)).
- **External results in exports** — OpenAlex/Crossref results are displayed with source attribution in the UI but are not yet included in CSV/JSON exports or persisted to search history (the local DOAJ recommendation list is what gets exported/stored).
- **No journal-metrics claims** — Similarity scores measure textual relevance only; the system does not compute, estimate, or display impact factors, acceptance rates, or fees.
- **Ephemeral cloud storage** — On Streamlit Community Cloud the SQLite history/analytics databases do not survive redeploys (see Deployment section above).

---

## Documentation

- [Project Report](documentation/PROJECT_REPORT.md) — Technical implementation details
- [Viva Questions](documentation/VIVA_QUESTIONS.md) — Expected viva voce questions
- [SEO Limitations](documentation/SEO_LIMITATIONS.md) — What Streamlit can and cannot do for SEO
- [Security Report](documentation/SECURITY_REPORT.md) — Security audit findings and fixes
- [Test Report](documentation/TEST_REPORT.md) — Test coverage summary and how to run the suite
- [Presentation Slides](presentation/slides.md) — Project presentation

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests (`pytest`)
5. Submit a pull request

---

## Acknowledgments

- DOAJ (Directory of Open Access Journals) for the journal metadata
- scikit-learn for TF-IDF and similarity computation
- Streamlit for the web framework
- NLTK for text preprocessing
- Plotly for visualizations
