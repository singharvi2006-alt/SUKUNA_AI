# SUKUNA AI — Security Report

Security audit and hardening summary for the SUKUNA AI journal recommendation system.
Companion to `TEST_REPORT.md` (the security checks are automated in `tests/unit/test_security.py` and `tests/unit/test_accessibility.py`).

## Scope

Audited: secrets management, input handling, deserialization, SQL usage, rendered HTML, PDF upload pipeline, and external API usage (OpenAlex / Crossref).

## Findings and Fixes

### 1. Secrets handling

| Item | Status |
|------|--------|
| `.env` containing `OPENALEX_API_KEY` / `CROSSREF_EMAIL` | Present in `.gitignore` (with `.env.local`, `.env.production`) — never committed |
| `.env.example` | Placeholders only (`your_openalex_api_key_here`, `your_email@example.com`) — no real values |
| Secret values printed to console or UI | None. `config.py` reads env vars silently; no code path prints them (verified by a regex scan in `test_security.py`) |
| API key usage | `OPENALEX_API_KEY` is sent to OpenAlex as an `Authorization: Bearer` header only; `CROSSREF_EMAIL` is sent as the `mailto` parameter to Crossref (polite pool). No third-party transmission |

### 2. Deserialization (code injection)

- **Before:** `history_service.get_history()` used `eval()` on stored `query_data` text — a maliciously crafted SQLite row could have executed arbitrary Python on read.
- **After:** `_safe_literal_eval()` — tries `json.loads` first, then `ast.literal_eval`; unparseable payloads are returned inertly as `{"raw": ...}` and are never executed.
- **Verified:** `test_malicious_stored_query_data_rejected` inserts a row containing a Python `__import__` payload directly into the DB and confirms it comes back as inert string data.

### 3. SQL injection

- `history_service.py` and `analytics_service.py` use **parameterized queries only** (`?` placeholders); no f-string or `%`-formatted SQL anywhere in either module (verified by test scan).
- The analytics schema stores no user input in a way that alters queries — event types are truncated to 40 characters and pages are mapped against an allow-list (`ALLOWED_PAGES`).

### 4. XSS / HTML injection

- All user-controlled strings rendered via `st.markdown(unsafe_allow_html=True)` are escaped through `html_escape()` (`html.escape` with `quote=True`) in `src/utils.py`.
- All user-derived URLs pass through `safe_href()`, which **rejects** `javascript:` and `data:` URL schemes entirely (case-insensitive) and escapes everything else. External journal-card links (OpenAlex/Crossref `homepage_url`, `URL`, ISSNs) go through this path.
- SEO bootstrap HTML (`src/seo.py`) interpolates values through the same `html_escape` helper.
- PDF-extracted metadata (title/abstract/keywords) is user-supplied content: it is shown in plain Streamlit inputs (safe by default) and only reaches HTML rendering via escaped helpers.
- **Verified:** `TestXssHardening` in `test_security.py` + `TestSanitizedExternalRendering` in `test_accessibility.py`.

### 5. PDF upload validation

`src/pdf_processor.validate_pdf()` enforces, in order:

1. File extension must be `.pdf`
2. File must be non-empty
3. Size ≤ 25 MB (`MAX_FILE_SIZE_BYTES`)
4. Must start with the `%PDF-` magic bytes
5. Page count ≤ 200 (warning only, extraction continues)

Text extraction uses pypdf with a PyMuPDF fallback; malformed content produces warnings, not crashes. Verified in `TestPdfUploadValidation` (non-PDF bytes, wrong extension, oversized file all rejected; minimal valid PDF accepted).

### 6. External API behavior

- Timeouts on every request (20 s), bounded retry (2 attempts, with backoff, only on 429/502/503/504/`Timeout`), politeness delay between requests (OpenAlex 0.2 s, Crossref 1.0 s).
- In-memory TTL cache (1 h) keyed on full URL + sorted params.
- Errors degrade gracefully: failed/empty responses return `[]` (or `None` for lookups) with a log line — no fabricated data, no retry loops, no exception propagation into the UI.
- All external results are labeled with their source and displayed read-only; nothing from the APIs is executed or written to a shell.

### 7. Privacy / data flow

- **No data leaves the machine except:** OpenAlex requests (query text) and Crossref requests (query text + `mailto` email), both optional and only when the user enables external sources.
- Search history: local SQLite (`data/history.db`).
- Analytics: local SQLite, consent-gated, **schema is PII-free by construction** (columns: `id, page, created_at, event_type` only) — verified by a `PRAGMA table_info` test. No PII is sent anywhere.
- The consent banner explains this in plain language; declining keeps the app fully functional in local-only mode.

### 8. Streamlit platform limitations (documented, not fixable in-app)

- Streamlit cannot set arbitrary HTTP response headers (e.g., CSP, HSTS) — that requires a hosting reverse proxy; acceptable for the current self-hosted/Cloud deployment targets, and the app compensates client-side with the XSS hardening above.
- There is no per-user authentication (single-user desktop/local app); on public deploys the app is read-only toward its data — all state is local SQLite in the container.

## Standing test coverage

`python3 -m pytest tests/unit/test_security.py tests/unit/test_accessibility.py -q`

Re-run these after any change to `src/utils.py`, `src/services/*`, `src/pdf_processor.py`, or `app.py` rendered-HTML sections.
