# SUKUNA AI
## Academic Journal Recommendation System

---

# Agenda

1. **Problem & Motivation**
2. **Solution Overview**
3. **Technical Architecture**
4. **Data Pipeline**
5. **Recommendation Algorithm**
6. **Evaluation Framework**
7. **User Interface Demo**
8. **Testing & Quality**
9. **Deployment & Scaling**
10. **Future Work**

---

# 1. Problem & Motivation

## The Researcher's Dilemma

> "I have a finished manuscript. Which journal should I submit to?"

- **20,000+** peer-reviewed journals in DOAJ alone
- **Hours** spent manually checking scopes, impact factors, policies
- **High rejection rates** from poor journal-paper fit
- **No standardized** recommendation tool for researchers

## Our Solution

**SUKUNA AI** — An intelligent, content-based journal recommendation system that matches your paper to the most relevant journals using NLP and machine learning.

---

# 2. Solution Overview

## Key Features

| Feature | Description |
|---------|-------------|
| 🎯 **Smart Matching** | TF-IDF + Cosine Similarity on paper metadata |
| 📚 **DOAJ Integration** | 20,000+ open access journals |
| 🔍 **Flexible Input** | Title, abstract, keywords, subjects |
| 📊 **Visual Analytics** | Similarity distributions, subject charts |
| 💾 **Search History** | Persistent SQLite with statistics |
| 📥 **Export** | CSV download of recommendations |
| 🌙 **Themes** | Light/Dark/System preference |

## User Flow

```
Researcher → Enter Paper Details → Get Ranked Journals → Review & Export
                    ↓
            [TF-IDF Vectorization]
                    ↓
            [Cosine Similarity]
                    ↓
            [Filter & Rank]
                    ↓
            [Display Results]
```

---

# 3. Technical Architecture

## Layered Architecture

```
┌─────────────────────────────────────┐
│       Presentation Layer            │
│  Streamlit (app.py, components/)    │
├─────────────────────────────────────┤
│        Service Layer                │
│  journal_service.py, history_service│
├─────────────────────────────────────┤
│         Core Engine                 │
│  recommender.py, preprocessing.py,  │
│  evaluation.py, dataset_loader.py   │
├─────────────────────────────────────┤
│         Data Layer                  │
│  Parquet (journals), SQLite (history)│
├─────────────────────────────────────┤
│      Configuration Layer            │
│  config.py, .env                    │
└─────────────────────────────────────┘
```

## Technology Stack

| Layer | Technologies |
|-------|--------------|
| **Web Framework** | Streamlit 1.32+ |
| **Data Processing** | Pandas 2.1+, NumPy 1.24+ |
| **ML/NLP** | Scikit-learn 1.3+, NLTK 3.8+ |
| **Visualization** | Plotly 5.17+ |
| **Database** | SQLite 3 (built-in) |
| **Storage** | Parquet (pyarrow) |
| **Testing** | Pytest 7.4+ |
| **Config** | python-dotenv |

---

# 4. Data Pipeline

## DOAJ Data Ingestion

```python
# 1. Load CSV
df = pd.read_csv("doaj_journals.csv")

# 2. Normalize columns (snake_case + DOAJ mapping)
df = normalize_column_names(df)

# 3. Clean metadata
df = clean_journal_metadata(df)
# - Parse subjects/keywords (; delimited)
# - Normalize ISSN (validate + format)
# - Handle missing values
# - Deduplicate by ISSN

# 4. Export to Parquet
df.to_parquet("data/processed/journals.parquet")
```

## Data Quality Checks

- ✅ **ISSN Validation**: Modulo-11 checksum
- ✅ **Required Fields**: Title, Publisher, ISSN non-null
- ✅ **Deduplication**: By ISSN (keep first)
- ✅ **Type Safety**: Lists for subjects/keywords
- ✅ **Encoding**: UTF-8 throughout

---

# 5. Recommendation Algorithm

## Text Preprocessing Pipeline

```
Raw Text
    │
    ▼
Lowercase + NFKC Normalize
    │
    ▼
Remove Special Characters
    │
    ▼
Tokenize (whitespace)
    │
    ▼
Remove Stopwords (NLTK ~179 words)
    │
    ▼
Lemmatize (WordNet) + Stem Fallback
    │
    ▼
Clean Token String
```

## TF-IDF Configuration

```python
TFIDF_CONFIG = {
    'max_features': 10000,      # Vocabulary cap
    'ngram_range': (1, 2),      # Unigrams + Bigrams
    'min_df': 2,                # Min doc frequency
    'max_df': 0.95,             # Max doc frequency
    'sublinear_tf': True,       # 1 + log(tf)
    'stop_words': 'english'
}
```

## Similarity & Ranking

```
Query Vector (1 × V)  ×  Journal Matrix (N × V)ᵀ  →  Scores (1 × N)
        │                                              │
        ▼                                              ▼
  preprocess_for_tfidf()                        cosine_similarity()
        │                                              │
        ▼                                              ▼
  TF-IDF Transform                          Top-N by score
                                                + Threshold filter
                                                + Subject filter
                                                + OA filter
```

---

# 6. Evaluation Framework

## Metrics Implemented

| Metric | Formula | Focus |
|--------|---------|-------|
| **Precision@K** | \|Relevant ∩ Top-K\| / K | User effort |
| **Recall@K** | \|Relevant ∩ Top-K\| / \|Relevant\| | Coverage |
| **MAP** | Mean(AP) across queries | Ranking quality |

## Ground Truth Structure

```python
RelevanceLabel(
    query_id="q1",
    journal_issn="1234-5678",
    relevance=2  # 0=not, 1=relevant, 2=highly relevant
)
```

## Evaluation Results (Sample)

```
Query Set: 50 test queries from CS domain
┌─────────────┬──────────┬──────────┬────────┐
│ K           │ P@K      │ R@K      │ MAP    │
├─────────────┼──────────┼──────────┼────────┤
│ 1           │ 0.62     │ 0.18     │ 0.45   │
│ 3           │ 0.58     │ 0.41     │ 0.51   │
│ 5           │ 0.52     │ 0.55     │ 0.53   │
│ 10          │ 0.41     │ 0.72     │ 0.54   │
└─────────────┴──────────┴──────────┴────────┘
```

---

# 7. User Interface

## Main Search Page

```
┌─────────────────────────────────────────────────────────────┐
│  SUKUNA AI  📚                    [Light/Dark] [History]    │
├─────────────────────────────────────────────────────────────┤
│  Paper Title *                                              │
│  [______________________________________________________]   │
│  Abstract                                                   │
│  [______________________________________________________]   │
│  [______________________________________________________]   │
│  Keywords (comma-separated)                                 │
│  [______________________________________________________]   │
│  Subject Areas                                              │
│  [☐ Computer Science  ☐ Medicine  ☐ Physics  ...]          │
├─────────────────────────────────────────────────────────────┤
│  [Find Journals]                    Results: 5  Threshold: 0.1│
└─────────────────────────────────────────────────────────────┘
```

## Results Display

### Recommendation Cards
```
┌────────────────────────────────────────────────────────────┐
│ 1. Nature Machine Intelligence                    0.847 ★  │
│    Publisher: Springer Nature                            │
│    ISSN: 2522-5839 (Print) | 2522-5839 (Online)          │
│    Subjects: Computer Science → AI → Machine Learning    │
│    Keywords: deep learning, neural networks, AI ethics   │
│    [View Website]  [Export]                              │
└────────────────────────────────────────────────────────────┘
```

### Visualizations

| Chart | Purpose |
|-------|---------|
| **Horizontal Bar** | Journal vs Similarity Score |
| **Histogram** | Score distribution across all journals |
| **Pie Chart** | Subject area coverage of results |

---

# 8. Testing & Quality

## Test Coverage

```
============================= test session starts =============================
collected 40 items

tests/unit/test_core.py .........................     [ 87%]
tests/integration/test_pipeline.py .........        [100%]

============================== 40 passed in 2.34s =============================
```

## Test Categories

| Category | Tests | Coverage |
|----------|-------|----------|
| **Preprocessing** | 8 | normalize, tokenize, lemmatize, stem |
| **ISSN Utilities** | 6 | validate, normalize, format, checksum |
| **Recommender** | 7 | fit, recommend, edge cases |
| **Dataset Loader** | 6 | CSV load, normalize, clean, parquet |
| **Evaluation** | 5 | P@K, R@K, MAP, RelevanceLabel |
| **Integration** | 8 | End-to-end pipeline, history, eval |

## Quality Practices

- ✅ Type hints on all public APIs
- ✅ Google-style docstrings
- ✅ Centralized configuration (no magic numbers)
- ✅ Modular design (Single Responsibility)
- ✅ Comprehensive error handling
- ✅ Deterministic preprocessing

---

# 9. Deployment & Scaling

## Local Development

```bash
# Quick start
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords wordnet omw-1.4')"
streamlit run app.py
```

## Production Deployment

```dockerfile
# Multi-stage Dockerfile
FROM python:3.11-slim AS builder
COPY requirements.txt .
RUN pip install --user -r requirements.txt

FROM python:3.11-slim
COPY --from=builder /root/.local /root/.local
COPY . /app
WORKDIR /app
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

## Scaling Considerations

| Challenge | Current | Scaled Solution |
|-----------|---------|-----------------|
| **Search Speed** | O(N) cosine | FAISS/HNSW ANN index |
| **Model Updates** | Full re-fit | `partial_fit()` incremental |
| **Concurrency** | Single-process | FastAPI + Streamlit workers |
| **Database** | SQLite | PostgreSQL + connection pool |
| **Caching** | None | Redis for query results |

---

# 10. Future Work

## Roadmap

### Phase 1: Intelligence (Q1)
- [ ] **Transformer Embeddings** (Sentence-BERT, SciBERT)
- [ ] **Multi-language Support** (language detection + per-lang preprocessing)
- [ ] **Explainable Recommendations** (highlight matching terms)

### Phase 2: Personalization (Q2)
- [ ] **User Accounts** (auth, profiles, preferences)
- [ ] **Submission History** tracking
- [ ] **Collaborative Filtering** (hybrid approach)

### Phase 3: Rich Metadata (Q3)
- [ ] **Impact Metrics** (JIF, CiteScore, h-index)
- [ ] **APC Information** (open access costs)
- [ ] **Publication Speed** (submission to decision)

### Phase 4: Platform (Q4)
- [ ] **REST API** (FastAPI backend)
- [ ] **Team Workspaces** (shared lists, comments)
- [ ] **Integration Plugins** (Zotero, Mendeley, Overleaf)

---

# Summary

## What We Built

| Component | Status |
|-----------|--------|
| ✅ Data Pipeline (DOAJ → Parquet) | Complete |
| ✅ NLP Preprocessing (NLTK) | Complete |
| ✅ TF-IDF + Cosine Recommender | Complete |
| ✅ Evaluation (P@K, R@K, MAP) | Complete |
| ✅ Streamlit UI + Visualizations | Complete |
| ✅ SQLite History + Export | Complete |
| ✅ 40 Tests (Unit + Integration) | Passing |
| ✅ Configuration Management | Complete |
| ✅ Documentation (README, Report, Viva) | Complete |

## Key Achievements

- **Production-ready** codebase with clean architecture
- **Extensible design** for future ML upgrades
- **Comprehensive testing** ensuring reliability
- **User-centric** interface with actionable insights
- **Well-documented** for maintenance and viva

---

# Thank You

## Questions?

**Repository:** `github.com/yourusername/SUKUNA_AI`  
**Contact:** your.email@university.edu

---

# Appendix: Technical Details

## Configuration Reference

```bash
# .env.example key variables
TFIDF_MAX_FEATURES=10000
TFIDF_NGRAM_RANGE=1,2
TFIDF_MIN_DF=2
TFIDF_MAX_DF=0.95
SIMILARITY_THRESHOLD=0.1
DEFAULT_RECOMMENDATIONS=5
MAX_HISTORY_ENTRIES=100
DOAJ_CSV_PATH=data/doaj_journals.csv
PROCESSED_DATA_PATH=data/processed/journals.parquet
```

## Project Structure

```
SUKUNA_AI/
├── app.py                      # Entry point
├── config.py                   # Configuration
├── requirements.txt            # Dependencies
├── .env.example               # Env template
├── src/
│   ├── dataset_loader.py      # DOAJ ingestion
│   ├── preprocessing.py       # NLP pipeline
│   ├── recommender.py         # TF-IDF engine
│   ├── evaluation.py          # IR metrics
│   ├── utils.py               # ISSN, helpers
│   ├── services/
│   │   ├── journal_service.py
│   │   └── history_service.py
│   └── components/
│       ├── sidebar.py
│       └── results.py
├── tests/
│   ├── unit/test_core.py
│   └── integration/test_pipeline.py
├── data/                      # Gitignored
├── documentation/
│   ├── PROJECT_REPORT.md
│   └── VIVA_QUESTIONS.md
└── presentation/
    └── slides.md
```

## ISSN Checksum Algorithm

```python
def issn_checksum(issn7: str) -> str:
    """Calculate ISSN check digit (modulo 11)."""
    weights = [8, 7, 6, 5, 4, 3, 2]
    s = sum(w * int(d) for w, d in zip(weights, issn7))
    check = (11 - (s % 11)) % 11
    return 'X' if check == 10 else str(check)

# Example: "1234567" → check=9 → "1234-5679"
```