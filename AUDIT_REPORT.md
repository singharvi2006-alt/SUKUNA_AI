# SUKUNA AI — Full Project Audit Report (Stage 1)

**Project:** SUKUNA AI — Smart Academic Journal Recommendation System  
**Location:** /Users/aryansingh/SUKUNA_AI  
**Audit date:** 2026-12-18  
**Git state:** clean, commit `1975ad0` on `main`, no remote configured  
**Status:** Findings documented — ready for review before Stage 2 begins  

> **Rule reminder:** Per the project rules, audit findings must be shared with the user *before* any risky or destructive changes (Stage 2+). No modifications have been made beyond this report. No push to GitHub has been performed and none will be without explicit user approval.

---

## Executive Summary

The SUKUNA AI codebase is functional and well-structured: all 40 pytest tests pass, all modules import successfully, and the Streamlit app starts and runs. However, Stage 1 inspection uncovered **one confirmed bug**, **three code-quality issues**, **two configuration inconsistencies**, and **several unverifiable/deployment-conditional items** that must be addressed before proceeding to the frontend redesign (Stage 2).

Most critically: **search history entries created in Journal Finder never appear on the Search History page** because they are written to `st.session_state` but read back from a SQLite database that nothing writes to.

---

## How This Audit Was Performed

Every source file, config file, test file, documentation file, and the data/assets directory layout were read in full. Key files inspected:

- `app.py`, `config.py`, `requirements.txt`, `.env.example`, `.gitignore`, `LICENSE`, `README.md`
- `src/dataset_loader.py`, `src/recommender.py`, `src/utils.py`, `src/preprocessing.py`, `src/evaluation.py`
- `src/services/journal_service.py`, `src/services/history_service.py`
- `src/components/sidebar.py`, `src/components/results.py`
- `tests/unit/test_core.py`, `tests/integration/test_pipeline.py`
- `documentation/PROJECT_REPORT.md`, `documentation/VIVA_QUESTIONS.md`, `presentation/slides.md`
- `data/raw/`, `data/processed/`, `assets/`

No changes were made to any source file during this audit.

---

## Confirmed Findings

### Finding #1 — Search history never persists (BUG — P0 / Critical)

**What happens:** `app.py` `show_journal_finder()` calls `add_to_history(query_dict, results)` after generating recommendations. `add_to_history()` in `src/utils.py` appends only to `st.session_state.search_history` (in-memory, lost on rerun/reload).

Meanwhile, `app.py` `show_search_history()` calls `history_service.get_history(limit=20)`, which reads from the SQLite `HistoryService` (`data/search_history.db`). **Nothing in the codebase writes to SQLite**, so the Search History page always shows "No Search History" even after many searches.

**Severity:** P0 — Core feature broken (History page is effectively empty).

**Files affected:**
- `src/utils.py` — `add_to_history()` writes only to `st.session_state`
- `app.py` — `show_search_history()` reads from SQLite; `show_journal_finder()` calls the session-state-only `add_to_history()`
- `src/services/history_service.py` — SQLite service exists but is never written to

**Recommended fix:** Make `add_to_history()` (or the call site in `app.py`) also write to `HistoryService.add_entry()` so history is persistent and consistent across pages. Alternatively, route the Search History page through `get_history_entries()` (session state) — but SQLite persistence is preferable and already implemented.

**Verification needed after fix:** Run a search in Journal Finder, then open Search History and confirm the entry appears; confirm it survives a page reload.

---

### Finding #2 — Unused/dead UI component code (P2 / Code quality)

`src/components/sidebar.py` and `src/components/results.py` exist but are **never imported or called** by `app.py`:

- `app.py` renders navigation inline with `st.sidebar.radio(...)` instead of `render_sidebar_navigation()`.
- `app.py` renders journal cards via `utils.display_journal_card()` instead of `results.display_results_cards()` / `display_recommendation_results()`.

These components duplicate UI logic already in `app.py` and `src/utils.py`. They are not broken, but they are dead code that adds maintenance surface and can drift out of sync with the active UI.

**Severity:** P2 — Dead code, maintenance burden, inconsistency risk.

**Files affected:** `src/components/sidebar.py`, `src/components/results.py`, `app.py`, `src/utils.py`

**Recommended fix:** Either (a) wire the components into `app.py` and remove the duplicated inline rendering, or (b) remove the dead component files. Option (a) better preserves the intended component architecture; option (b) is simpler. Decision to be made in Stage 2 (Frontend Redesign).

---

### Finding #3 — Duplicated dataset-loading logic (P2 / Code quality)

`app.py` defines its own `load_journal_data()` (lines 458–486) that duplicates `src/dataset_loader.py`'s `process_dataset()` logic: it checks for a processed parquet, falls back to raw CSV via `load_csv_dataset()`, and calls `save_processed_dataset()` to cache parquet.

**Severity:** P2 — Duplication, two code paths to keep in sync.

**Files affected:** `app.py` (`load_journal_data`), `src/dataset_loader.py` (`process_dataset`, `load_csv_dataset`, `load_processed_dataset`, `save_processed_dataset`)

**Recommended fix:** Have `app.py` call `dataset_loader.process_dataset()` (or `load_processed_dataset`/`load_csv_dataset`) directly instead of re-implementing the flow.

---

### Finding #4 — Similarity threshold inconsistency (P1 / Configuration)

Two different values for the minimum similarity threshold:

- `config.py`: `MIN_SIMILARITY_THRESHOLD = 0.01` (used by `app.py` in `show_journal_finder()`)
- `.env.example`: `SIMILARITY_THRESHOLD=0.1` (documented but not wired into code)

`app.py` imports and uses `MIN_SIMILARITY_THRESHOLD` from `config.py`; it does not read `SIMILARITY_THRESHOLD` from environment. Users following `.env.example` may expect 0.1 to control the threshold, but it has no effect.

**Severity:** P1 — Config/docs inconsistency; users may be confused why the env var does nothing.

**Files affected:** `config.py`, `.env.example`, `app.py`

**Recommended fix:** Align the two. Either wire `SIMILARITY_THRESHOLD` from `.env` into the recommender config, or update `.env.example` to document `MIN_SIMILARITY_THRESHOLD=0.01` and remove the misleading `SIMILARITY_THRESHOLD=0.1`.

---

### Finding #5 — Fragile `sys.path.insert` hacks (P3 / Code quality)

Multiple modules insert parent directories into `sys.path` at import time:

- `src/dataset_loader.py` lines 17–19
- `src/recommender.py` lines 18–20
- `src/utils.py` line 16
- `src/components/sidebar.py` lines 12–13
- `src/components/results.py` lines 16–17
- `src/services/history_service.py` line 15

This works when run from the project root but is fragile (breaks under different working directories, test runners, or deployment layouts) and is not idiomatic Python packaging.

**Severity:** P3 — Import fragility, non-standard.

**Files affected:** six files listed above

**Recommended fix:** Convert `src/` into a proper importable package (add `src/__init__.py`, install in editable mode, or adjust `PYTHONPATH`) and remove the `sys.path.insert` calls.

---

### Finding #6 — Empty assets directory (P3 / Content gap)

`assets/images/` and `assets/styles/` exist but are empty (only `.gitkeep`-style placeholders). No logo, favicon, or custom stylesheets are present. `app.py` references no asset files currently, but the visual redesign in Stage 2 will likely want branding assets here.

**Severity:** P3 — Missing assets for visual polish.

**Files affected:** `assets/images/`, `assets/styles/`

**Recommended fix:** Add logo/favicon and any custom CSS during Stage 2 frontend redesign. Document where assets are expected.

---

## Verified-Positive Items (No Action Needed)

These were inspected and found to be in good working order:

| Item | Status |
|------|--------|
| All 40 pytest tests (32 unit + 8 integration) | ✅ Pass (40 passed in 2.34s) |
| All module imports | ✅ Successful |
| Streamlit app startup on port 8502 | ✅ Runs |
| Git history clean at `1975ad0`, working tree clean | ✅ |
| `.gitignore` excludes `.env`, `data/*.csv`, `data/*.db`, `data/*.parquet`, `logs/`, `__pycache__`, `.pytest_cache`, `venv/`, `.streamlit/secrets.toml` | ✅ |
| `LICENSE` (MIT, 2026 SUKUNA AI) present | ✅ |
| `README.md` with full documentation | ✅ |
| `requirements.txt` complete (streamlit, pandas, numpy, scikit-learn, nltk, plotly, python-dotenv, pytest, joblib, watchdog) | ✅ |
| `data/search_history.db` exists but is gitignored (not committed) | ✅ |
| `data/raw/` DOAJ CSV (~25 MB) present locally but gitignored | ✅ |
| `data/processed/` empty (parquet cache not yet built) | ✅ Expected |
| Parameterized SQL queries in `history_service.py` (no injection vector) | ✅ |
| No hardcoded API keys, secrets, or fake journal data in source | ✅ |
| No fake authentication implemented | ✅ |

---

## Unverifiable / Deployment-Conditional Items

These could not be verified from the local repository alone and require either the DOAJ CSV to be processed, an actual deployment, or user decisions:

| Item | Why unverifiable | Action |
|------|------------------|--------|
| DOAJ CSV processing end-to-end | ~25 MB CSV present locally but parquet cache not yet built; processing not run in this session | Run `process_dataset()` once CSV placement is confirmed; verify parquet output |
| Streamlit Community Cloud deployment | Requires GitHub push + Streamlit Cloud login (external, not performed) | Follow `streamlit-cloud-deployment.md` after user approves push |
| Search history persistence across cloud redeploys | Streamlit Cloud filesystem is ephemeral; SQLite DB does not survive restarts | External DB required for permanent cloud history (not in scope) |
| Custom domain requirement | No custom domain owned/configured; Streamlit Cloud gives a `*.streamlit.app` subdomain | User decision: subdomain vs custom domain |
| Environment variables actually loaded at runtime | `.env` is gitignored and not present; `.env.example` is a template | User must create `.env` from `.env.example` locally |

---

## Severity Summary

| Severity | Count | Findings |
|----------|-------|----------|
| P0 — Critical | 1 | #1 Search history never persists |
| P1 — High | 1 | #4 Similarity threshold inconsistency |
| P2 — Medium | 2 | #2 Dead component code, #3 Duplicated dataset loading |
| P3 — Low | 2 | #5 `sys.path.insert` hacks, #6 Empty assets |

---

## Recommended Next Steps (Stage 2+)

1. **Review this audit report** and confirm the findings before any modifications.
2. **Fix Finding #1 (history persistence)** first — it is the only actual bug and blocks a core feature.
3. **Address Findings #2–#5** during Stage 2 (Frontend Redesign) and Stage 7 (Security Audit) as appropriate.
4. **Create `.env` from `.env.example`** for local development (do not commit it).
5. **Do not push to GitHub or deploy** without explicit user approval.

---

## Questions for the User

Before proceeding to Stage 2:

1. Should I fix the history-persistence bug (Finding #1) now, or bundle it into the Stage 2 redesign work?
2. For Finding #2 (dead components): wire `sidebar.py`/`results.py` into `app.py`, or remove them as dead code?
3. For Finding #4: align `.env.example` to `MIN_SIMILARITY_THRESHOLD=0.01`, or wire `SIMILARITY_THRESHOLD` from env into the code?
4. Are you ready to proceed to Stage 2 (Frontend Redesign), or do you want the above fixes first?

Once you confirm, I'll begin implementing. No GitHub push will occur without your explicit approval.
