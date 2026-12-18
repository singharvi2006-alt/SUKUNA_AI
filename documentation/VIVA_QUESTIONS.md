# SUKUNA AI - Viva Voce Questions & Answers

## Section 1: Project Overview & Motivation

### Q1: What is SUKUNA AI and what problem does it solve?
**Answer:** SUKUNA AI is an academic journal recommendation system that helps researchers find suitable journals for their manuscripts. It solves the problem of manually searching through thousands of journals by using content-based similarity matching (TF-IDF + cosine similarity) between the researcher's paper metadata (title, abstract, keywords) and journal metadata from DOAJ.

### Q2: Why did you choose a content-based recommendation approach over collaborative filtering?
**Answer:** Content-based approach was chosen because:
- No user interaction history required (cold-start friendly)
- Transparent and explainable recommendations (based on text similarity)
- Works with new journals immediately after dataset update
- DOAJ provides rich textual metadata (subjects, keywords, descriptions)
- Privacy-preserving (no user behavior tracking needed)

### Q3: What is DOAJ and why is it used as the data source?
**Answer:** DOAJ (Directory of Open Access Journals) is a community-curated online directory that indexes high-quality, open access, peer-reviewed journals. It's used because:
- Comprehensive coverage (~20,000+ journals)
- Open license allows redistribution
- Rich metadata (subjects, keywords, publisher, ISSN)
- Regular updates and quality control
- Machine-readable CSV export available

---

## Section 2: Technical Architecture

### Q4: Explain the overall system architecture.
**Answer:** The system follows a layered architecture:
1. **Presentation Layer**: Streamlit UI (app.py, sidebar.py, results.py)
2. **Service Layer**: Business logic (journal_service.py, history_service.py)
3. **Core Engine**: NLP & ML (preprocessing.py, recommender.py, evaluation.py)
4. **Data Layer**: Dataset loading (dataset_loader.py), SQLite persistence
5. **Configuration**: Centralized config (config.py, .env)

Each layer communicates through well-defined interfaces, enabling modularity and testability.

### Q5: How is the TF-IDF vectorization configured and why?
**Answer:** Key TF-IDF parameters:
- `max_features=10000`: Limits vocabulary size for memory efficiency
- `ngram_range=(1,2)`: Captures unigrams and bigrams for phrase-level matching
- `min_df=2`: Removes rare terms (noise reduction)
- `max_df=0.95`: Removes overly common terms (near-stopwords)
- `sublinear_tf=True`: Applies log scaling to term frequency
- `stop_words='english'`: Built-in English stopword removal

These settings balance recall (capturing relevant terms) and precision (filtering noise).

### Q6: Why cosine similarity over other similarity measures?
**Answer:** Cosine similarity is preferred for TF-IDF vectors because:
- Normalizes for document length (longer abstracts don't dominate)
- Works well with high-dimensional sparse vectors
- Range [0,1] provides intuitive interpretation
- Computationally efficient with scikit-learn's optimized implementation
- Standard in Information Retrieval for document similarity

---

## Section 3: Data Processing & Preprocessing

### Q7: Describe the text preprocessing pipeline.
**Answer:** The pipeline in `preprocessing.py`:
1. **Normalization**: Lowercase, Unicode normalization (NFKC)
2. **Cleaning**: Remove special characters, keep alphanumeric + spaces
3. **Tokenization**: Split on whitespace
4. **Stopword Removal**: NLTK English stopwords (~179 words)
5. **Lemmatization**: WordNet lemmatizer (POS-aware)
6. **Stemming Fallback**: Porter stemmer for unknown words
7. **Rejoining**: Space-separated clean tokens

This pipeline runs on both journal metadata (at index time) and user queries (at search time).

### Q8: How are DOAJ CSV columns normalized?
**Answer:** In `dataset_loader.py`, `normalize_column_names()`:
- Converts to snake_case (lowercase, spaces→underscores)
- Maps DOAJ-specific variations to standard names using `DOAJ_REQUIRED_COLUMNS` dict
- Example: "Journal title" → "journal_title", "Journal Title" → "journal_title"
- Handles case variations and common aliases

### Q9: How are ISSN numbers validated and normalized?
**Answer:** In `utils.py`:
- **Normalization**: Remove spaces/hyphens, insert hyphen at position 4 → "1234567X" → "1234-567X"
- **Format Validation**: Regex `^\d{4}-\d{3}[\dX]$`
- **Checksum Validation**: Modulo 11 algorithm (ISSN standard)
- **Edge Cases**: Handles 'X' as check digit (value 10)

### Q10: How are subjects and keywords parsed from the CSV?
**Answer:** DOAJ uses semicolon-separated values. The `clean_journal_metadata()` function:
- Splits on semicolon `;`
- Strips whitespace from each item
- Filters empty strings
- Handles NaN/None → empty list
- Handles numpy arrays from parquet → list conversion
- Stores as Python list for flexible querying

---

## Section 4: Recommendation Engine

### Q11: Walk through the recommendation process from query to results.
**Answer:**
1. User submits query (title, abstract, keywords, subjects)
2. `preprocess_for_tfidf()` combines and preprocesses all query text
3. Fitted TF-IDF vectorizer transforms query → query vector
4. `cosine_similarity(query_vector, journal_vectors)` computes scores
5. Results filtered by:
   - Similarity threshold (default 0.1)
   - Subject area filter (optional)
   - Open access filter (optional)
6. Top-N sorted by similarity score descending
7. Return enriched journal objects with scores

### Q12: How does the system handle cold-start (new journals)?
**Answer:** New journals are handled by:
- Periodic re-indexing: Re-run `fit()` on updated dataset
- Incremental update: TF-IDF supports `partial_fit()` for new documents
- The parquet cache allows fast reload without re-parsing CSV
- Recommended: Automated weekly DOAJ sync + re-index job

### Q13: What happens when similarity scores are all zero?
**Answer:** Edge case handling in `recommender.py`:
- If all scores < threshold → return empty list with message
- If query vector is all zeros (no vocabulary overlap) → graceful degradation
- Fallback: Show most popular/recent journals as "suggestions"
- Log zero-result queries for analysis

---

## Section 5: Evaluation & Metrics

### Q14: What evaluation metrics are implemented and why?
**Answer:** Three standard IR metrics in `evaluation.py`:
1. **Precision@K**: Of K recommended journals, how many are relevant? (User effort focus)
2. **Recall@K**: Of all relevant journals, how many appear in top K? (Coverage focus)
3. **MAP (Mean Average Precision)**: Average precision across recall levels, then mean across queries. (Ranking quality focus)

These complement each other: P@K for user satisfaction, R@K for completeness, MAP for ranking quality.

### Q15: How is ground truth created for evaluation?
**Answer:** Ground truth uses `RelevanceLabel` objects:
```python
RelevanceLabel(query_id="q1", journal_issn="1234-5678", relevance=2)
```
- `relevance`: 0=not relevant, 1=relevant, 2=highly relevant
- Created by domain experts or from historical submission data
- Stored as JSON/CSV for reproducible evaluation
- Supports multiple relevance levels for graded metrics

### Q16: How would you improve the evaluation framework?
**Answer:** Planned improvements:
- **NDCG**: Normalized Discounted Cumulative Gain for graded relevance
- **Cross-validation**: K-fold CV for robust metric estimates
- **A/B Testing**: Online evaluation with real users
- **Diversity Metrics**: Intra-list diversity to avoid redundant recommendations
- **Novelty/Serendipity**: Measure unexpected but relevant suggestions

---

## Section 6: Database & Persistence

### Q17: Describe the history database schema.
**Answer:** SQLite table `search_history`:
```sql
id INTEGER PRIMARY KEY AUTOINCREMENT,
query_text TEXT NOT NULL,           -- Full combined query
query_title TEXT,                   -- Individual fields for filtering
query_abstract TEXT,
query_keywords TEXT,
query_subjects TEXT,
results_json TEXT NOT NULL,         -- JSON array of recommendations
top_score REAL,                     -- Best similarity score
num_results INTEGER,                -- Count of results returned
filters_json TEXT,                  -- Applied filters as JSON
timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
```
Indexes on `timestamp` (DESC) and `query_text` for common query patterns.

### Q18: How is the history size managed?
**Answer:** In `history_service.py`:
- Configurable `MAX_HISTORY_ENTRIES` (default 100)
- On each insert: `DELETE FROM search_history WHERE id NOT IN (SELECT id FROM search_history ORDER BY timestamp DESC LIMIT ?)`
- Keeps most recent entries automatically
- `clear_history()` function for manual reset

### Q19: Why SQLite over PostgreSQL/MySQL?
**Answer:** SQLite chosen for:
- Zero-configuration (file-based)
- Perfect for single-user/local deployment
- ACID compliant
- No separate server process
- Easy backup (copy file)
- Streamlit Cloud compatible
- Can migrate to PostgreSQL later if multi-user needed

---

## Section 7: User Interface & Experience

### Q20: How does Streamlit session state manage the application?
**Answer:** `st.session_state` stores:
- `current_query`: Last submitted query object
- `current_results`: Last recommendation results
- `active_page`: 'search' | 'history' | 'settings'
- `filters`: Current filter settings (threshold, max_results, etc.)
- `theme`: 'light' | 'dark' | 'system'
- `history_cache`: Cached history entries for performance

State persists across reruns within a session.

### Q21: How are visualizations implemented?
**Answer:** Plotly charts in `results.py`:
1. **Similarity Distribution**: Horizontal bar chart (journal vs score)
2. **Score Histogram**: Distribution of all similarity scores
3. **Subject Areas**: Pie chart of recommended journals' subjects

Features: Interactive hover, zoom, download as PNG, responsive sizing, theme-aware colors.

### Q22: How does the export functionality work?
**Answer:** CSV export in `results.py`:
- Converts recommendation list to pandas DataFrame
- Flattens nested fields (subjects list → semicolon string)
- Includes: rank, title, publisher, ISSN, subjects, keywords, similarity_score
- `st.download_button` with timestamped filename
- UTF-8 encoding for international characters

---

## Section 8: Configuration & Deployment

### Q23: How is configuration managed across environments?
**Answer:** Three-layer configuration:
1. **Defaults** in `config.py` (TFIDF_CONFIG, APP_CONFIG, etc.)
2. **Environment variables** from `.env` file (loaded via python-dotenv)
3. **System environment variables** (highest priority)

Example: `TFIDF_MAX_FEATURES` can be set in `.env` or Docker environment.

### Q24: What are the key environment variables?
**Answer:** Critical variables in `.env.example`:
- `TFIDF_MAX_FEATURES`, `TFIDF_NGRAM_RANGE`, `TFIDF_MIN_DF`, `TFIDF_MAX_DF`
- `SIMILARITY_THRESHOLD`, `DEFAULT_RECOMMENDATIONS`, `MAX_RECOMMENDATIONS`
- `MAX_HISTORY_ENTRIES`, `HISTORY_DB_PATH`
- `DOAJ_CSV_PATH`, `PROCESSED_DATA_PATH`
- `EVALUATION_K_VALUES`
- `APP_TITLE`, `APP_ICON`, `STREAMLIT_THEME`

### Q25: How would you deploy this to production?
**Answer:** Production deployment strategy:
1. **Containerize**: Multi-stage Dockerfile (build → runtime)
2. **Reverse Proxy**: Nginx with SSL, rate limiting, caching
3. **Process Manager**: systemd service or Docker Compose
4. **Database**: Migrate to PostgreSQL for concurrent access
5. **Monitoring**: Health endpoint, Prometheus metrics, structured logging
6. **CI/CD**: GitHub Actions for test → build → deploy
7. **Secrets**: Environment variables via Docker secrets / Vault

---

## Section 9: Testing & Quality Assurance

### Q26: What testing strategy is used?
**Answer:** Two-tier testing:
- **Unit Tests** (`tests/unit/test_core.py`): 32 tests for individual functions
  - Preprocessing, ISSN utilities, recommender logic, dataset loading, evaluation
- **Integration Tests** (`tests/integration/test_pipeline.py`): 8 tests for end-to-end flows
  - Full dataset pipeline, recommendation workflow, history persistence, evaluation

All 40 tests pass. Run with `pytest` or `pytest --cov=src tests/`.

### Q27: How are edge cases tested?
**Answer:** Key edge cases covered:
- Empty query input → graceful error message
- Zero similarity results → empty list with explanation
- Invalid ISSN formats → validation with clear errors
- Duplicate journal entries → deduplication by ISSN
- NaN/missing metadata → handled with defaults
- Small corpus (test data) → TF-IDF min_df=1 adjustment

### Q28: How do you ensure code quality?
**Answer:** Quality practices:
- Type hints on all public functions
- Docstrings (Google style) for all modules/classes/functions
- Centralized configuration (no magic numbers)
- Modular design (single responsibility)
- Comprehensive test coverage
- Linting: `ruff check src/` (if configured)
- Formatting: `black src/` (if configured)

---

## Section 10: Scalability & Future Work

### Q29: What are the scalability bottlenecks?
**Answer:** Current bottlenecks:
1. **TF-IDF Memory**: Dense similarity matrix O(N²) for N journals
2. **Single-threaded**: Streamlit runs one session per process
3. **SQLite Concurrency**: File-locking limits concurrent writes
4. **Full Re-index**: Adding journals requires re-fitting vectorizer

### Q30: How would you scale to 100,000+ journals?
**Answer:** Scaling strategies:
1. **Approximate Nearest Neighbors**: FAISS/Annoy/HNSW for sub-linear search
2. **Incremental Indexing**: `partial_fit()` for new journals
3. **Distributed Computing**: Ray/Dask for parallel preprocessing
4. **Caching**: Redis for query results, TF-IDF model serialization
5. **Database**: PostgreSQL with connection pooling
6. **Microservices**: Separate API service from UI

### Q31: What advanced features would you add?
**Answer:** Priority roadmap:
1. **Multi-language Support**: language detection + language-specific preprocessing
2. **Personalization**: User profiles, favorite journals, submission history
3. **Explainability**: Highlight matching terms, show why journal recommended
4. **Impact Metrics**: Integrate Journal Impact Factor, CiteScore, h-index
5. **APC Information**: Article Processing Charges for budget planning
6. **API Access**: REST/GraphQL endpoint for integrations
7. **Collaborative Features**: Shared lists, team recommendations

---

## Section 11: Technical Deep Dives

### Q32: Explain the difference between stemming and lemmatization. Which do you use?
**Answer:**
- **Stemming** (Porter): Heuristic suffix stripping → "running" → "run", "studies" → "studi"
- **Lemmatization** (WordNet): Dictionary-based, POS-aware → "running" → "run", "studies" → "study"

**We use both**: Lemmatization first (accurate), stemming as fallback for OOV words. This maximizes normalization quality while maintaining coverage.

### Q33: Why sublinear TF scaling (`sublinear_tf=True`)?
**Answer:** Standard TF gives equal weight to each occurrence. Sublinear: `1 + log(tf)`. Benefits:
- Dampens effect of very frequent terms in long documents
- Prevents long abstracts from dominating similarity
- More closely matches human perception of term importance
- Standard practice in modern IR systems

### Q34: How does the modulo-11 ISSN checksum work?
**Answer:** ISSN check digit algorithm:
1. Take first 7 digits: d1,d2,d3,d4,d5,d6,d7
2. Compute: S = 8×d1 + 7×d2 + 6×d3 + 5×d4 + 4×d5 + 3×d6 + 2×d7
3. Check digit = (11 - (S mod 11)) mod 11
4. If result=10, check digit='X'; if result=11, check digit='0'

Example: "1234-567" → S=8+14+18+20+20+18+14=112 → 112%11=2 → (11-2)%11=9 → "1234-5679"

### Q35: What is the purpose of `min_df` and `max_df` in TF-IDF?
**Answer:**
- **min_df=2**: Ignore terms appearing in fewer than 2 documents. Removes typos, rare entities, noise.
- **max_df=0.95**: Ignore terms appearing in >95% of documents. Removes near-stopwords ("journal", "research", "study") that don't discriminate.

Both improve signal-to-noise ratio in the vector space.

---

## Section 12: Project Management & Reflection

### Q36: What was the most challenging technical problem you solved?
**Answer:** **Ambiguous truth value errors with numpy arrays in pandas/parquet**. When loading parquet files, list-type columns (subjects, keywords) become numpy arrays. Boolean checks like `if subjects:` fail with "truth value of array is ambiguous". 

**Solution**: Added type checking before processing:
```python
sample = subjects.dropna().iloc[0] if not subjects.dropna().empty else None
is_list_type = isinstance(sample, (list, np.ndarray))
```
Then handle list/array types explicitly with proper iteration.

### Q37: What would you do differently if starting over?
**Answer:** 
1. **Use Pydantic models** for data validation from the start
2. **Add structured logging** (structlog) for debugging production issues
3. **Implement dependency injection** for easier testing/mocking
4. **Use a proper ORM** (SQLAlchemy) for database layer
5. **Add OpenTelemetry** instrumentation from day one
6. **Design API-first** with FastAPI backend, Streamlit as one client

### Q38: How do you handle reproducibility?
**Answer:** 
- Fixed random seeds in TF-IDF (if any stochastic components)
- Version-pinned dependencies in `requirements.txt`
- Deterministic preprocessing (no randomness)
- Test fixtures with known inputs/outputs
- Configuration via environment variables
- Parquet cache for consistent dataset state

### Q39: How does this project demonstrate software engineering best practices?
**Answer:** 
- **Modularity**: Clear separation of concerns (UI, services, core, data)
- **Configuration**: Externalized config, no hardcoded values
- **Testing**: Unit + integration, edge cases, 40 tests passing
- **Documentation**: README, technical report, viva questions, inline docs
- **Version Control**: .gitignore, semantic commits (implied)
- **Error Handling**: Graceful degradation, informative messages
- **Extensibility**: Plugin-ready architecture (recommender, evaluators)

### Q40: Any final thoughts on the project?
**Answer:** SUKUNA AI demonstrates a complete ML-powered application lifecycle: from data ingestion (DOAJ CSV) through NLP preprocessing, ML modeling (TF-IDF), evaluation (IR metrics), persistence (SQLite), to user-facing delivery (Streamlit). The modular architecture enables each component to be improved independently—whether upgrading to transformer embeddings, adding collaborative filtering, or scaling to millions of journals—without rewriting the entire system.

---

## Quick Reference: Key File Locations

| Component | File |
|-----------|------|
| Main App | `app.py` |
| Configuration | `config.py` |
| TF-IDF Recommender | `src/recommender.py` |
| Text Preprocessing | `src/preprocessing.py` |
| Dataset Loading | `src/dataset_loader.py` |
| Evaluation Metrics | `src/evaluation.py` |
| ISSN Utilities | `src/utils.py` |
| Journal Business Logic | `src/services/journal_service.py` |
| History Persistence | `src/services/history_service.py` |
| Sidebar UI | `src/components/sidebar.py` |
| Results UI | `src/components/results.py` |
| Unit Tests | `tests/unit/test_core.py` |
| Integration Tests | `tests/integration/test_pipeline.py` |