# SUKUNA AI — Test Report

Final test-suite summary as of the project completion pass (2026-12-18 / 2026-12-19).

## Result

```
$ python3 -m pytest tests/ -q
115 passed in ~3s
```

**115 / 115 tests passing.** All external-API tests use mocked `requests` responses — no network calls are made during the test run.

## Test inventory

| File | Focus | Tests |
|------|-------|-------:|
| `tests/unit/test_core.py` | Pre-existing: dataset loading, preprocessing, recommender, utils, history, journal service | 34 |
| `tests/integration/test_pipeline.py` | Pre-existing: end-to-end pipeline tests | 6 |
| `tests/unit/test_pdf_processor.py` | New: PDF validation (extension, magic bytes, size, empty, pages), metadata/ISSN extraction, query-dict shape | 11 |
| `tests/unit/test_openalex_service.py` | New (mocked HTTP): response parsing, source attribution, ISSN dedup, subject extraction, empty-query short-circuit, HTTP 5xx → `[]`, `RequestException` → `[]`, ISSN lookup normalization, TTL cache hits, cache clear | 11 |
| `tests/unit/test_crossref_service.py` | New (mocked HTTP): same coverage for Crossref incl. `mailto` parameter presence/absence | 10 |
| `tests/unit/test_analytics.py` | New: consent gating (None/absent/granted/opt-out), page-view & event tracking, unknown-page handling, 40-char truncation, PII-free schema, aggregate reporting, `clear()` (isolated `tmp_path` SQLite DBs — the real `data/analytics.db` is untouched) | 12 |
| `tests/unit/test_security.py` | New: `.gitignore` secrets hygiene, no secret-printing code, `.env.example` placeholders, parameterized SQL only, no raw `eval()`, malicious stored query data stays inert, XSS helpers (`html_escape` / `safe_href`), PDF upload validation | 18 |
| `tests/unit/test_accessibility.py` | New (static analysis of `app.py`/`seo.py`): skip-to-content link + ARIA, `:focus-visible` coverage for all form controls, no outline suppression, text (not color-only) status labels, source-attribution text on external cards, native consent buttons, keyboard-navigable radio navigation, escaped external-card interpolation | 13 |

Pre-existing baseline: 40 tests (34 + 6). Added in this completion pass: 75.

## Mocking strategy

- OpenAlex / Crossref: `unittest.mock.patch("...service.requests.get")` with `MagicMock` responses (`status_code` + `.json.return_value`); services constructed with `rate_limit_delay=0` so no `time.sleep` on success paths.
- Analytics / history: per-test SQLite databases in pytest `tmp_path` (history malicious-payload test writes directly to a `tmp_path` DB).
- Static checks (security / accessibility): read the source files and assert on structure — no app execution required, fast and deterministic.

## How to run

```bash
python3 -m pytest tests/ -q            # full suite
python3 -m pytest tests/unit/ -q       # unit only
python3 -m pytest tests/integration/ -q
```

## Honest limitations of the test suite

- The 13 accessibility + many security tests are **static source analysis**, not rendered-DOM or runtime checks — they prove the required code exists, not pixel-level behavior.
- No end-to-end browser automation (e.g., Streamlit AppTest) covers the UI flows; the PDF-upload page and consent banner are exercised at the unit level (services/processors) and by static checks.
- The DOAJ dataset is required for the integration pipeline tests; they skip/cover accordingly on machines without `data/doaj_journals.csv` (present in this environment).
- `public/robots.txt` and `public/sitemap.xml` are reference files for host-based deployment (Streamlit cannot serve them) — see `documentation/SEO_LIMITATIONS.md`.

## Bug fixed during final verification

**Missing `recommender.fit()` call** — Both recommendation flows (`show_journal_finder` in `app.py` and the Research Paper Upload page) created a `TFIDFRecommender` and immediately called `recommend()` without first calling `fit()`. `recommend()` caught the resulting "Recommender not fitted" error and returned a single "No Match" result, so both flows always showed empty/no-match results regardless of input.

Fix: inserted `recommender.fit(normalized_df)` after normalization/subject-filtering, fitting on the exact dataframe passed to `recommend()` (so TF-IDF indices stay aligned). Fits on the subject-filtered subset at the Journal Finder site and on the full dataset at the Paper Upload site. Verified end-to-end: Journal Finder returns ranked real matches, subject-filtered flow works, Paper Upload flow returns top matches, CSV/JSON export and history persistence all confirmed working. See `e2e_smoke_test.py` (steps 1–6 pass).
