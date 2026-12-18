# SUKUNA AI — SEO Limitations in Streamlit

SUKUNA AI is built with Streamlit, a single-page application (SPA). This has
direct, unavoidable consequences for search-engine optimization. This document
states what is implemented and what is not possible in Streamlit, so the
limitations are explicit rather than accidental.

## What is implemented

- **Favicon** — `assets/images/favicon.png` (Deep Ocean & Gold open-book icon),
  referenced by `st.set_page_config(page_icon="assets/images/favicon.png")`.
  A 32px variant is at `assets/images/favicon-32.png`.
- **Document title** — set via `st.set_page_config(page_title=...)`
  ("SUKUNA AI"). A client-side script in `src/seo.py:seo_bootstrap_html`
  additionally rewrites `document.title` per logical page (Home, Journal
  Finder, Privacy, etc.), so the browser tab title reflects the active view.
- **Meta description & social tags** — `src/seo.py` injects a hidden HTML
  block containing `<meta name="description">`, Open Graph
  (`og:title`, `og:description`, `og:type`, `og:url`, `og:site_name`,
  `og:image`) and Twitter Card tags, plus a canonical link. A small script
  clones these tags into the live document `<head>` so crawlers and social
  preview scrapers can read them.
- **robots.txt / sitemap.xml** — provided as reference files in `public/`.
  See the limitation below: Streamlit does not serve them automatically.

## What Streamlit cannot do (honest limitations)

| Concern | Limitation | Mitigation in this app |
| --- | --- | --- |
| Multi-page URLs | Streamlit renders one HTML document; logical pages (sidebar radio) are not separate crawlable URLs. | Per-page `document.title` updates via client script; single canonical URL in `robots.txt`/`sitemap.xml`. |
| Server-rendered `<head>` | Meta tags set by the app only exist in the client DOM after JS runs; crawlers that fetch raw HTML see Streamlit's static head. | Inject tags into the live `<head>` via script; keep the content static (no user data) so it is safe and stable. |
| `robots.txt` / `sitemap.xml` serving | Streamlit Community Cloud does not serve arbitrary static files from the repo. `public/` files are **reference only**. | Deploy behind a host that serves `public/` (or add them to a static layer) if crawl indexing is required. |
| Custom 404 | No custom 404 responses in a single-page app; unknown paths return the same app. | N/A — documented; not user-facing data loss. |
| Structured data (JSON-LD) | Not rendered server-side. | Not implemented; would require a static host layer. |

## If you need real crawl indexing

Host the app behind a reverse proxy / static host that:

1. Serves `public/robots.txt` at `/robots.txt` and `public/sitemap.xml` at
   `/sitemap.xml`.
2. Renders (or rewrites) the `public/`-level HTML `<head>` with the same meta
   tags found in `src/seo.py`.
3. Optionally adds a 404 route for unknown paths.

The app itself needs no change — the canonical URL and tag content live in
`src/seo.py` (module-level `META_DESCRIPTION`, `CANONICAL_URL`, `SITE_NAME`).
