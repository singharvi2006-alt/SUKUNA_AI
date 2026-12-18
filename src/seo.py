"""SEO helpers for the Streamlit single-page app.

Streamlit serves a single HTML document; it does not support true multi-page
URLs, server-rendered meta tags or custom 404 responses. This module provides
the best-effort SEO available in that environment:

- A one-time hidden HTML block with meta description, Open Graph / Twitter
  Card tags, and a canonical link (injected at the top of the app via
  ``st.markdown(unsafe_allow_html=True)``).
- A small browser-side script that updates ``document.title`` per logical page,
  giving each sidebar "page" its own title tag at the client level.

Limitations are documented in ``documentation/SEO_LIMITATIONS.md``.
"""

from __future__ import annotations

from src.utils import html_escape

# Static SEO copy (no user content — safe to interpolate).
META_DESCRIPTION = (
    "SUKUNA AI recommends open-access academic journals for your research "
    "paper using a TF-IDF similarity engine over the DOAJ dataset, with "
    "optional OpenAlex and Crossref lookups, PDF metadata extraction, "
    "search history and CSV/JSON export."
)
CANONICAL_URL = "https://sukuna-ai.streamlit.app/"
SITE_NAME = "SUKUNA AI"

# Per-page titles shown in the browser tab. Page keys mirror the sidebar
# radio options in app.py.
PAGE_TITLES = {
    "Home": "SUKUNA AI — Smart Academic Journal Recommendation",
    "Journal Finder": "Journal Finder — SUKUNA AI",
    "Research Paper Upload": "Research Paper Upload — SUKUNA AI",
    "Search History": "Search History — SUKUNA AI",
    "About": "About — SUKUNA AI",
    "Privacy": "Privacy Policy — SUKUNA AI",
    "Terms": "Terms of Service — SUKUNA AI",
    "Cookies": "Cookie Policy — SUKUNA AI",
}


def seo_bootstrap_html(active_page: str = "Home") -> str:
    """Return a hidden HTML block with meta/OG tags and a title-update script.

    Call once near the top of ``main()``. Re-rendering on each rerun keeps
    the active-page title current without breaking Streamlit's rerun model.
    """
    active_title = PAGE_TITLES.get(active_page, PAGE_TITLES["Home"])
    esc = html_escape
    title = esc(active_title)
    desc = esc(META_DESCRIPTION)
    url = esc(CANONICAL_URL)
    site = esc(SITE_NAME)

    return f"""
    <div style="display:none;" aria-hidden="true">
        <meta name="description" content="{desc}">
        <meta name="robots" content="index, follow">
        <meta name="author" content="SUKUNA AI">
        <meta name="theme-color" content="#092D3B">
        <link rel="canonical" href="{url}">
        <!-- Open Graph -->
        <meta property="og:type" content="website">
        <meta property="og:site_name" content="{site}">
        <meta property="og:title" content="{title}">
        <meta property="og:description" content="{desc}">
        <meta property="og:url" content="{url}">
        <meta property="og:image" content="{url}assets/images/favicon.png">
        <!-- Twitter Card -->
        <meta name="twitter:card" content="summary">
        <meta name="twitter:title" content="{title}">
        <meta name="twitter:description" content="{desc}">
        <meta name="twitter:image" content="{url}assets/images/favicon.png">
        <script>
        (function () {{
            // Update the browser tab title for the active logical page.
            document.title = "{title}";
            // Keep injected meta tags in the live document head so crawlers /
            // social previews see them. Streamlit's own <head> is static, so
            // we append a clone of the tags above into the real head once.
            if (document.getElementById("sukuna-seo-injected")) return;
            var block = document.currentScript ? document.currentScript.closest("div[aria-hidden]") : null;
            if (!block) return;
            block.id = "sukuna-seo-injected";
            Array.prototype.forEach.call(block.children, function (el) {{
                if (el.tagName === "SCRIPT") return;
                document.head.appendChild(el.cloneNode(true));
            }});
        }})();
        </script>
    </div>
    """


def page_title(page: str) -> str:
    """Return the browser-tab title for a logical page name."""
    return PAGE_TITLES.get(page, PAGE_TITLES["Home"])
