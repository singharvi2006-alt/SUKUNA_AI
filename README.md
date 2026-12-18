# SUKUNA AI — Academic Journal Recommendation System

A smart academic journal recommendation system that helps researchers find the most suitable journals for their manuscripts using **TF-IDF vectorization** and **cosine similarity** matching on the Directory of Open Access Journals (DOAJ) corpus.

No black-box AI — just transparent, text-based relevance scoring built on open-source tools.

## Live Demo / Deployment

Ready for [Streamlit Community Cloud](https://streamlit.io/cloud). See **[Deployment](#streamlit-community-cloud-deployment)** below for exact steps.

---

## Features

- **Intelligent Journal Matching** — TF-IDF vectorization + cosine similarity matches your research title, abstract, and keywords against the DOAJ journal corpus.
- **DOAJ Dataset Support** — Loads and processes the official DOAJ CSV export (~26,000+ journals). Column mapping, cleaning, deduplication, and Parquet caching included.
- **Flexible Query Input** — Accepts paper title, abstract, keywords, and optional subject filters.
- **Transparent Scoring** — Every recommendation carries a similarity score (textual relevance only — not acceptance probability or journal quality).
- **Rich Visualizations** — Similarity distributions, histograms, and subject-area charts (Plotly, light theme compatible).
- **Search History** — SQLite-backed persistent history with statistics, per-entry details, delete, and re-run.
- **Export Options** — Download recommendations as CSV or JSON.
- **Premium UI** — Forest green / antique gold / warm cream academic theme, responsive layout, stat cards, feature grid, attractive empty states and loading indicators.
- **Four Pages** — Home/Dashboard, Journal Finder, Search History, About (with methodology tabs).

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

## Dataset Setup (DOAJ CSV)

SUKUNA AI needs the official DOAJ journal metadata CSV to generate recommendations. The ~25 MB CSV is **not** committed to this repository (GitHub file-size limits, data licensing, and repo size considerations).

### Step 1 — Download

Download the official DOAJ CSV from: **https://doaj.org/csv**

Save it to the project's `data/` directory:

```
SUKUNA_AI/data/doaj_journals.csv
```

The file name is configurable via `DOAJ_CSV_FILENAME` in `.env` / `.env.example`.

### Step 2 — Run the App

```bash
streamlit run app.py
```

On first run, the app will:
1. Load the raw CSV from `data/`
2. Clean, validate, deduplicate, and normalize columns to the internal schema
3. Save a processed Parquet cache to `data/processed/` for fast subsequent loads
4. Report processing stats (raw records, cleaned records, duplicates removed, missing values)

### Missing Dataset Handling

If no CSV is found, the app displays an attractive empty state on the Home page and Journal Finder page with a direct link to doaj.org/csv and setup instructions. It will **not** silently pretend a dataset exists or fabricate recommendations.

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
│   ├── preprocessing.py       # Text preprocessing (NLTK pipeline)
│   ├── recommender.py         # TF-IDF + Cosine Similarity engine
│   ├── evaluation.py          # Evaluation metrics (Precision@K, Recall@K, MAP)
│   ├── utils.py               # Shared utilities (theming, formatting, export)
│   ├── services/
│   │   ├── __init__.py
│   │   ├── journal_service.py # Journal business logic & filtering
│   │   └── history_service.py # SQLite history management
│   └── components/
│       ├── __init__.py
│       ├── sidebar.py         # Sidebar UI components
│       └── results.py         # Results display components & visualizations
├── tests/
│   ├── __init__.py
│   ├── unit/test_core.py      # Unit tests (dataset loading, preprocessing, recommender, utils)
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
4. Adjust **number of recommendations** and click **Find Journals**.
5. Review recommendations with similarity scores, then **Download CSV** or **Download JSON**.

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

Expected result: all tests pass (40 tests).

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
- `src/` (all modules)
- `tests/` (unit + integration tests)
- `documentation/` (PROJECT_REPORT.md, VIVA_QUESTIONS.md)
- `presentation/slides.md`
- `.gitignore`

### Files NOT to Commit (already in `.gitignore`)

- `venv/`, `.venv/`, `env/` — virtual environments
- `.env` — contains local secrets/config
- `__pycache__/`, `*.pyc`, `.pytest_cache/`, `*.egg-info/` — Python caches
- `data/*.csv`, `data/*.parquet`, `data/processed/*` — DOAJ dataset and processed cache
- `data/history.db`, `data/history.db-journal` — SQLite history (private user data)
- `logs/`, `*.log` — log files (may contain private info)
- `.streamlit/secrets.toml` — Streamlit secrets
- `.DS_Store`, `Thumbs.db` — OS files

### DOAJ CSV

The ~25 MB DOAJ CSV (`data/raw/doaj_journalcsv_20261117_2320_utf8.csv`) is **excluded** from version control via `.gitignore` (`data/*.csv`). Document where to download it instead (see [Dataset Setup](#dataset-setup-doaj-csv)).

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

SQLite (`search_history` table) stores query text, results JSON, top score, result count, filters, and timestamp.

---

## Documentation

- [Project Report](documentation/PROJECT_REPORT.md) — Technical implementation details
- [Viva Questions](documentation/VIVA_QUESTIONS.md) — Expected viva voce questions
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
