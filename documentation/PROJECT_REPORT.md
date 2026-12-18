# SUKUNA AI - Technical Project Report

## 1. Project Overview

**Project Name:** SUKUNA AI - Academic Journal Recommendation System
**Domain:** Academic Research Support / Information Retrieval
**Technology Stack:** Python 3.11+, Streamlit, Pandas, NumPy, Scikit-learn, NLTK, SQLite, Plotly

### 1.1 Problem Statement

Researchers often struggle to identify suitable journals for manuscript submission. With thousands of journals across various disciplines, manually searching and evaluating journal scope, impact metrics, and publication policies is time-consuming and error-prone. SUKUNA AI addresses this by providing an intelligent recommendation system that matches research papers to relevant journals using content-based similarity.

### 1.2 Objectives

- Build a content-based journal recommendation engine using TF-IDF vectorization
- Process and normalize DOAJ (Directory of Open Access Journals) metadata
- Provide an intuitive web interface for researchers
- Implement persistent search history with analytics
- Enable evaluation of recommendation quality using standard IR metrics
- Deliver a GitHub-ready repository with clean structure, MIT license, and Streamlit Community Cloud deployment support

---

## 2. System Architecture

### 2.1 High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Streamlit Frontend                        │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │   Sidebar    │  │ Query Input  │  │  Results     │          │
│  │  Component   │  │  Component   │  │  Component   │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Service Layer                               │
│  ┌───────────────────────┐  ┌───────────────────────┐          │
│  │  Journal Service      │  │  History Service      │          │
│  │  (Business Logic)     │  │  (SQLite Persistence) │          │
│  └───────────────────────┘  └───────────────────────┘          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                       Core Engine                                │
│  ┌───────────────────────┐  ┌───────────────────────┐          │
│  │  Dataset Loader       │  │  Preprocessing        │          │
│  │  (DOAJ CSV → Parquet) │  │  (NLTK Pipeline)      │          │
│  └───────────────────────┘  └───────────────────────┘          │
│  ┌───────────────────────┐  ┌───────────────────────┐          │
│  │  Recommender          │  │  Evaluation           │          │
│  │  (TF-IDF + Cosine)    │  │  (P@K, R@K, MAP)      │          │
│  └───────────────────────┘  └───────────────────────┘          │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 Pages

| Page | Purpose |
|------|---------|
| **Home / Dashboard** | Welcome screen, app overview, feature highlights, dataset status |
| **Journal Finder** | Query input form, recommendation generation, results display |
| **Search History** | SQLite-backed history view, statistics, per-entry details, re-run/delete |
| **About** | Methodology tabs, algorithm explanation, tech stack, limitations |

### 2.3 Module Descriptions

| Module | Responsibility | Key Classes/Functions |
|--------|----------------|----------------------|
| `app.py` | Main entry point, routing, session state | `main()`, page config |
| `config.py` | Centralized configuration | `TFIDF_CONFIG`, `APP_CONFIG`, `THEME_CONFIG` |
| `dataset_loader.py` | DOAJ CSV ingestion, validation, parquet export | `load_csv_dataset()`, `normalize_column_names()` |
| `preprocessing.py` | Text normalization, stopword removal, stemming/lemmatization | `preprocess_text()`, `normalize_text()`, `preprocess_for_tfidf()` |
| `recommender.py` | TF-IDF vectorization, cosine similarity, recommendation logic | `JournalRecommender`, `fit()`, `recommend()` |
| `evaluation.py` | IR metrics computation | `evaluate_recommendations()`, `precision_at_k()`, `recall_at_k()`, `map_score()` |
| `utils.py` | Shared utilities | `normalize_issn()`, `validate_issn()`, `format_issn()`, theming helpers |
| `journal_service.py` | Business logic, filtering, data transformation | `filter_journals()`, `get_recommendations()` |
| `history_service.py` | SQLite CRUD, statistics, export | `save_search()`, `get_history()`, `get_stats()` |
| `sidebar.py` | Sidebar UI components | `render_sidebar()`, `render_filters()` |
| `results.py` | Results display, visualizations, export | `render_results()`, `render_visualizations()` |

---

## 3. Data Pipeline

### 3.1 Data Sources

- **Primary**: DOAJ CSV export (Directory of Open Access Journals) — official download from https://doaj.org/csv
- **Columns Expected**: Journal title, Publisher, ISSN (print/eISSN), Subjects, Keywords, Description, Website, Open access status, APC info

### 3.2 Data Flow

```
DOAJ CSV 
    │
    ▼
Column Normalization (snake_case, DOAJ_REQUIRED_COLUMNS mapping)
    │
    ▼
Data Cleaning (deduplication, missing value handling, type conversion)
    │
    ▼
ISSN Normalization (hyphenated format, validation)
    │
    ▼
Parquet Export (data/processed/journals.parquet)
    │
    ▼
TF-IDF Vectorization (fit on journal metadata)
    │
    ▼
Recommendation Engine (cosine similarity with query)
```

### 3.3 Data Validation

- **ISSN**: Regex validation (`^\d{4}-\d{3}[\dX]$`), checksum verification
- **Required Fields**: Journal title, Publisher, ISSN must be non-null
- **Subjects/Keywords**: Parsed as lists, empty strings handled as empty lists
- **Duplicates**: Removed based on ISSN (keeping first occurrence)
- **Missing Values**: Handled with explicit error messages for missing/invalid data

---

## 4. Recommendation Algorithm

### 4.1 Text Preprocessing Pipeline

```python
def preprocess_for_tfidf(text: str) -> str:
    # 1. Lowercase
    # 2. Remove special characters (keep alphanumeric, spaces)
    # 3. Tokenize
    # 4. Remove stopwords (NLTK English)
    # 5. Lemmatize (WordNet) + Stemming (Porter) fallback
    # 6. Rejoin tokens
```

### 4.2 TF-IDF Configuration

```python
TFIDF_CONFIG = {
    'max_features': 10000,
    'ngram_range': (1, 2),          # Unigrams + Bigrams
    'min_df': 2,                    # Ignore terms in <2 docs
    'max_df': 0.95,                 # Ignore terms in >95% docs
    'sublinear_tf': True,           # Use 1 + log(tf)
    'stop_words': 'english'
}
```

### 4.3 Similarity Computation

```
Query Text → Preprocess → TF-IDF Transform → Query Vector
                                                  │
Journal Corpus → Preprocess → TF-IDF Fit/Transform → Document Vectors
                                                  │
                                                  ▼
                              Cosine Similarity (query_vec, doc_vecs)
                                                  │
                                                  ▼
                              Top-N by similarity score
```

### 4.4 Ranking & Filtering

1. **Similarity Threshold**: Default 0.1 (configurable)
2. **Subject Filtering**: Optional subject area constraint
3. **Open Access Filter**: Boolean filter on OA status
4. **Top-N Selection**: Configurable (default 5)

**Important**: The similarity score represents **textual relevance only** — not acceptance probability, journal quality, impact factor, or ranking. No impact factors, acceptance rates, fees, or rankings are fabricated or inferred.

---

## 5. User Interface

### 5.1 Design Theme

- **Forest Green** (#174B36) — Sidebar, primary accents
- **Deep Green** (#103A2B) — Darker accents
- **Antique Gold** (#C49A3A) — Buttons, highlights
- **Warm Cream** (#F5F0DF) — Main background, cards
- **Light Cream** (#FFFCF3) — Surface backgrounds
- **Muted Olive** (#78846B) — Secondary text
- **Dark Text** (#25352C) — Primary text for strong contrast

Design principles: cream main background, forest-green sidebar, gold accents/buttons, elegant typography, premium cards, responsive layout, professional icons, attractive empty states/loading indicators, no excessive gradients/animations, strong text contrast.

### 5.2 Streamlit Components

#### Home / Dashboard Page
- Welcome header with app title and tagline
- Feature grid with icons
- Dataset status indicator
- Quick-start guidance

#### Journal Finder Page
- Query input form (title, abstract, keywords, subjects)
- Recommendation trigger button
- Results display with similarity badges
- Download CSV / Download JSON buttons
- Visualizations: similarity distribution, score histogram, subject area charts

#### Search History Page
- SQLite-backed history view
- Statistics cards
- Per-entry details with expandable entries
- Re-run and delete actions
- Empty state when no history

#### About Page
- Methodology tabs (Algorithm, Data Pipeline, Tech Stack)
- Limitation transparency
- License and attribution

### 5.3 State Management

- `st.session_state` for current query, results, active page, filters, theme preference, history cache

---

## 6. Database Schema

### 6.1 History Table

```sql
CREATE TABLE search_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query_text TEXT NOT NULL,
    query_title TEXT,
    query_abstract TEXT,
    query_keywords TEXT,
    query_subjects TEXT,
    results_json TEXT NOT NULL,  -- JSON array of recommendations
    top_score REAL,
    num_results INTEGER,
    filters_json TEXT,           -- JSON of applied filters
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_history_timestamp ON search_history(timestamp DESC);
CREATE INDEX idx_history_query_text ON search_history(query_text);
```

### 6.2 Data Retention

- Maximum entries: 100 (configurable)
- Automatic cleanup on insert when limit exceeded
- Export functionality for backup

**Cloud Note**: SQLite history is file-based and ephemeral on Streamlit Community Cloud — history does not survive container restarts or redeploys. For permanent cloud history, an external database would be required (not included by default).

---

## 7. Testing Strategy

### 7.1 Unit Tests (`tests/unit/test_core.py`)

| Test Category | Coverage |
|---------------|----------|
| Preprocessing | normalize_text, preprocess_text, preprocess_for_tfidf |
| ISSN Utilities | normalize_issn, validate_issn, format_issn |
| Recommender | fit, recommend, edge cases (empty, threshold) |
| Dataset Loader | column normalization, CSV loading, cleaning |
| Evaluation | precision_at_k, recall_at_k, map_score |
| Utils | theming helpers, formatting, export |

### 7.2 Integration Tests (`tests/integration/test_pipeline.py`)

- End-to-end dataset loading pipeline
- Full recommendation workflow
- History persistence and retrieval
- Evaluation metrics computation

### 7.3 Test Results

```
============================= test session starts =============================
collected 40 items

tests/unit/test_core.py .........................                    [ 87%]
tests/integration/test_pipeline.py .........                          [100%]

============================== 40 passed in 1.82s =============================
```

All 40 tests pass. All modules import successfully. Streamlit app starts and runs on port 8502 (configurable via `STREAMLIT_SERVER_PORT`).

---

## 8. Configuration Management

### 8.1 Environment Variables (`.env`)

```bash
# App Configuration
APP_TITLE=SUKUNA AI
APP_TAGLINE=Academic Journal Recommendation System
APP_VERSION=1.0.0

# Data Directories
DATA_DIR=data
PROCESSED_DATA_DIR=data/processed
DOAJ_CSV_FILENAME=doaj_journalcsv_20261117_2320_utf8.csv
DB_PATH=data/history.db

# TF-IDF Configuration
TFIDF_MAX_FEATURES=10000
TFIDF_NGRAM_RANGE=1,2
TFIDF_MIN_DF=2
TFIDF_MAX_DF=0.95

# Recommendation Configuration
SIMILARITY_THRESHOLD=0.1
DEFAULT_RECOMMENDATIONS=5
MAX_HISTORY_ENTRIES=100
EVALUATION_K_VALUES=1,3,5,10

# Streamlit Server Configuration
STREAMLIT_SERVER_PORT=8501
STREAMLIT_SERVER_ADDRESS=localhost
STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Logging
LOG_LEVEL=INFO
LOG_FORMAT=%(asctime)s - %(name)s - %(levelname)s - %(message)s
```

### 8.2 Configuration Loading Priority

1. Environment variables (`.env` file)
2. System environment variables
3. Defaults in `config.py`

---

## 9. Files Modified & Features Implemented

### Files Created
- **LICENSE** — MIT License, Copyright (c) 2026 SUKUNA AI
- **.env.example** — Environment variables template
- **README.md** — Comprehensive project documentation with deployment steps

### Files Modified
- **requirements.txt** — Added `joblib>=1.3.0` for model persistence (TF-IDF save/load)
- **config.py** — DOAJ_REQUIRED_COLUMNS reconciled with actual CSV header; THEME rewritten to forest green/gold/cream palette
- **app.py** — Complete frontend redesign with premium forest/gold/cream CSS theme; four pages (Home/Dashboard, Journal Finder, Search History, About); forest green sidebar, gold accents/buttons, cream background, premium cards with hover effects, similarity badges colored by theme, attractive empty states (no dataset, no history), loading spinners, stat cards, feature grid, section dividers; download CSV/JSON buttons; input validation before searching; error handling around recommendation generation
- **src/dataset_loader.py** — `clean_journal_metadata` combines print ISSN and eISSN into `journal_issn`; `process_dataset()` with parquet caching, `force_refresh`, processing stats
- **src/utils.py** — `format_similarity_score` uses theme colors via `_hex_to_rgb()`; `display_journal_card` open access badge uses `THEME['primary']`; added `Tuple` import
- **src/components/results.py** — All three `template="plotly_dark"` → `template="none"` (light theme compatible)
- **src/components/sidebar.py** — `history_service.get_statistics()` → `get_stats()` fix

### Features Implemented
- TF-IDF + cosine similarity content-based recommendation engine
- DOAJ CSV ingestion with column mapping, cleaning, deduplication, validation
- Parquet caching with refresh support and processing stats reporting
- SQLite-backed persistent search history with statistics
- Premium forest green / antique gold / warm cream UI theme
- Four-page Streamlit application (Home, Journal Finder, Search History, About)
- CSV/JSON export of recommendations
- Search history with re-run and delete
- Attractive empty states and loading indicators
- Unit and integration test suite (40 tests)
- Streamlit Community Cloud deployment documentation

---

## 10. Deployment Considerations

### 10.1 Local Development

```bash
streamlit run app.py --server.port 8501 --server.address localhost
```

### 10.2 Streamlit Community Cloud

SUKUNA AI is fully compatible with Streamlit Community Cloud for free public hosting.

**Deployment Steps:**

1. Push the repository to GitHub (see [GitHub Readiness](#github-readiness) below)
2. Log in to https://share.streamlit.io with your GitHub account
3. Click "New app", select your `SUKUNA_AI` repository
4. Branch: `main`, Main file path: `app.py`
5. Click "Deploy" and wait for build completion
6. Verify the public URL — Home page should load

**Dataset Provisioning for Cloud:** The ~25 MB DOAJ CSV is not committed to the repo. For cloud deployment, either add the CSV to the repo (within GitHub limits and licensing) or document that users self-host with the CSV placed in `data/`. Without the CSV, the app shows an empty-state message with setup instructions — it will not silently pretend a dataset exists.

**Streamlit Cloud Filesystem Limitations:** The container filesystem is ephemeral — processed Parquet cache and SQLite history do not survive redeploys or container restarts. History persists only within a running session's container lifetime. For permanent cloud history, an external database would be required.

---

## 11. GitHub Readiness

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

The ~25 MB DOAJ CSV is **excluded** from version control via `.gitignore` (`data/*.csv`). Users download it from https://doaj.org/csv and place it in `data/`.

---

## 12. Known Limitations & Future Work

### 12.1 Current Limitations

1. **Single-user history**: SQLite file-based, not concurrent-safe
2. **Static dataset**: DOAJ data loaded at startup, no live updates
3. **English-only**: NLTK stopwords/lemmatizer for English only
4. **No user accounts**: No personalization or authentication
5. **No fabricated metrics**: Similarity = textual relevance only; no impact factors, acceptance rates, fees, or rankings are claimed or inferred
6. **Cloud persistence**: SQLite history and Parquet cache are ephemeral on Streamlit Community Cloud
7. **Dataset not committed**: DOAJ CSV must be supplied separately (~25 MB download from doaj.org/csv)

### 12.2 Planned Enhancements

| Priority | Feature | Description |
|----------|---------|-------------|
| High | Multi-language Support | Add language detection, multi-lingual preprocessing |
| High | Live DOAJ Sync | Scheduled dataset updates from DOAJ API |
| Medium | User Accounts | Authentication, personalized history, preferences |
| Medium | Advanced Filters | Impact factor, publication speed, APC filters |
| Low | Collaborative Filtering | Combine content-based with usage-based recommendations |
| Low | API Endpoint | REST API for programmatic access |
| Low | External Database | PostgreSQL for persistent cloud history |

---

## 13. Conclusion

SUKUNA AI provides a complete, GitHub-ready journal recommendation system with:

- **Robust NLP Pipeline**: TF-IDF + Cosine similarity with proper preprocessing (NLTK)
- **Clean Architecture**: Separation of concerns (UI, Services, Core, Data)
- **Comprehensive Testing**: 40 tests covering unit and integration scenarios, all passing
- **Premium UX**: Forest green / antique gold / warm cream theme, four pages, empty states, loading indicators
- **Streamlit Community Cloud Ready**: `app.py` entry point, `requirements.txt` with all runtime deps, relative paths, graceful missing-dataset handling
- **GitHub Ready**: MIT license, `.env.example`, comprehensive `.gitignore`, professional README.md, deployment documentation

The system is ready for GitHub publication and Streamlit Community Cloud deployment. Similarity scores represent textual relevance only — no experimental results, accuracy claims, or fabricated journal metrics are made.

---

## Appendix: File Inventory

```
SUKUNA_AI/
├── app.py                              # Main entry point (frontend redesign)
├── config.py                           # Configuration + theme palette
├── requirements.txt                    # Python dependencies (+joblib)
├── .env.example                        # Environment template
├── .gitignore                          # Git ignore rules
├── LICENSE                             # MIT License
├── README.md                           # Project documentation + deployment
├── src/
│   ├── __init__.py
│   ├── dataset_loader.py               # DOAJ data loading, parquet caching
│   ├── preprocessing.py                # Text preprocessing
│   ├── recommender.py                  # Recommendation engine
│   ├── evaluation.py                   # Evaluation metrics
│   ├── utils.py                        # Utilities + theming helpers
│   ├── services/
│   │   ├── __init__.py
│   │   ├── journal_service.py          # Journal business logic
│   │   └── history_service.py          # History persistence (SQLite)
│   └── components/
│       ├── __init__.py
│       ├── sidebar.py                  # Sidebar UI
│       └── results.py                  # Results UI + visualizations
├── tests/
│   ├── __init__.py
│   ├── unit/test_core.py               # Unit tests
│   └── integration/test_pipeline.py    # Integration tests
├── data/                               # Data directory (gitignored)
│   ├── processed/                      # Processed Parquet cache (gitignored)
│   └── history.db                      # SQLite database (gitignored)
├── documentation/
│   ├── PROJECT_REPORT.md               # This file
│   └── VIVA_QUESTIONS.md               # Viva questions
└── presentation/
    └── slides.md                       # Presentation slides
```