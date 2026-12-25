"""
Utility module for SUKUNA AI Journal Recommendation System.

Provides shared helper functions used across the application.
"""

import logging
import os
import sys
import re
import html
import textwrap
import streamlit as st
from pathlib import Path
import base64
from typing import Tuple, Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(Path(__file__).parent))

from config import BASE_DIR, DATA_DIR, PROCESSED_DATA_DIR, app_config
from src.dataset_loader import (
    load_csv_dataset,
    load_processed_dataset,
    save_processed_dataset,
    find_datasets,
    get_dataset_info,
    validate_journal_record,
)
from src.preprocessing import (
    create_search_text,
    get_default_preprocessor,
    PreprocessingConfig,
    is_valid_issn,
    normalize_issn,
)
from src.recommender import TFIDFRecommender, RecommendationResult, RecommendationConfig
from src.evaluation import evaluate_recommendations, EvaluationMetrics, RelevanceLabel

logger = logging.getLogger(__name__)


def display_welcome_message():
    """Display welcome message on the home/dashboard page."""
    from config import THEME as THEME_COLORS, APP_TAGLINE
    st.markdown(f"""
    <div style="
        background: linear-gradient(135, {THEME_COLORS['background']}, {THEME_COLORS['surface']});
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
    ">
        <h1 style="color: {THEME_COLORS['primary']}; margin: 0;">SUKUNA AI</h1>
        <p style="color: {THEME_COLORS['text_secondary']}; margin: 0.5rem 0 0 0;">
            {APP_TAGLINE}
        </p>
    </div>
    """, unsafe_allow_html=True)


def display_dataset_stats(df: Any) -> None:
    """Display dataset statistics in a nice format."""
    if df is None or df.empty:
        st.info("No dataset loaded.")
        return

    info = get_dataset_info(df)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Journals", info.get("total_records", 0))

    with col2:
        st.metric("Available Columns", len(info.get("columns", [])))

    with col3:
        oa_pct = info.get("open_access_percentage", 0)
        st.metric("Open Access Journals", f"{oa_pct}%" if oa_pct else "N/A")

    with col4:
        st.metric("Dataset Source", info.get("source", "").split("/")[-1] if info.get("source") else "Unknown")


def format_issn(issn: Optional[str]) -> str:
    """Format ISSN for display."""
    if not issn:
        return "N/A"
    clean = re.sub(r"[^0-9X]", "", issn.upper())
    if len(clean) >= 8:
        return f"{clean[:4]}-{clean[4:8]}"
    return clean


def format_subjects(subjects: Any) -> str:
    """Format subjects list for display."""
    if not subjects:
        return "N/A"
    if isinstance(subjects, str):
        subjects = [s.strip() for s in subjects.split(",") if s.strip()]
    if isinstance(subjects, list):
        return ", ".join(str(s).strip() for s in subjects[:5])
    return str(subjects)


def format_similarity_score(score: float, labels: Dict = None) -> str:
    """
    Format similarity score with label.

    Args:
        score: Similarity score (0-1)
        labels: Dictionary mapping score ranges to labels

    Returns:
        Formatted score string with label
    """
    if labels is None:
        from config import SIMILARITY_LABELS
        labels = SIMILARITY_LABELS

    for (low, high), label in labels.items():
        if low <= score <= high:
            from config import THEME as THEME_COLORS
            # Color code based on label using theme palette (hex -> rgba)
            def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
                h = hex_color.lstrip("#")
                return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)

            if label == "Very High":
                r, g, b = _hex_to_rgb(THEME_COLORS["primary"])
            elif label == "High":
                r, g, b = _hex_to_rgb(THEME_COLORS["primary_light"])
            elif label == "Moderate":
                r, g, b = _hex_to_rgb(THEME_COLORS["accent"])
            else:
                r, g, b = _hex_to_rgb(THEME_COLORS["secondary"])
            color = f"rgba({r}, {g}, {b}, 0.2)"

            return f"<span style='color: {THEME_COLORS['primary']}; background: {color}; padding: 2px 6px; border-radius: 3px; font-weight: bold;' " \
                   f"title='Similarity {score:.2f} ({label})'>{label}</span> " \
                   f"{score:.2f}"

    return f"{score:.2f}"


def get_theme_colors() -> Dict[str, str]:
    """Return the current theme colors, respecting the user's theme choice.

    Defaults to the dark Obsidian Emerald + Gold theme for new sessions. The
    choice is persisted in st.session_state["theme"] ("dark" or "light") and
    applied across reruns and page navigation.
    """
    from config import THEME, LIGHT_THEME
    theme_name = st.session_state.get("theme", "dark")
    return LIGHT_THEME if theme_name == "light" else THEME


def safe_query_params() -> Dict[str, str]:
    """Get safe query parameters for navigation."""
    try:
        return dict(st.query_params)
    except Exception:
        return {}


def set_query_params(**params):
    """Set query parameters for navigation."""
    st.query_params = params


def clear_query_params():
    """Clear all query parameters."""
    st.query_params = {}


def load_logo(logo_path: Path) -> Optional[str]:
    """
    Load logo image as base64 data URL.

    Args:
        logo_path: Path to logo image file

    Returns:
        Base64 data URL or None if file not found
    """
    try:
        if logo_path.exists():
            with open(logo_path, "rb") as f:
                data = f.read()
            b64 = base64.b64encode(data).decode()
            return f"data:image/png;base64,{b64}"
    except Exception:
        pass
    return None


def truncate_text(text: str, max_chars: int = 200) -> str:
    """Truncate text to maximum characters with ellipsis."""
    if not text or len(text) <= max_chars:
        return text
    return text[:max_chars] + "..."


def strip_html(value: Any) -> str:
    """Strip HTML tags from a value so markup renders as plain text instead
    of visible raw source. Returns empty string for None or empty input.
    Only real tag-like constructs (<tag ...>) are removed; literal '<' or '>'
    characters that are not part of a tag are preserved and later escaped by
    html_escape(), so no information is lost and no unsafe HTML is injected.
    """
    if value is None:
        return ""
    text = str(value)
    # Remove HTML tags (including comments and CDATA-like constructs)
    text = re.sub(r"<[^>]*>", "", text)
    # Collapse whitespace left behind by removed tags
    text = re.sub(r"\s+", " ", text).strip()
    return text


def html_escape(value: Any) -> str:
    """Escape a value for safe interpolation into HTML rendered with
    unsafe_allow_html=True. Returns empty string for None.
    HTML tags are stripped first so any markup already present in the data
    does not display as raw visible text.
    """
    if value is None:
        return ""
    return html.escape(strip_html(str(value)), quote=True)


def normalize_url(value: Any) -> str:
    """Normalize a URL: strip, add https:// scheme if missing, validate.

    Returns empty string for missing/invalid URLs. Only http(s) URLs allowed.
    """
    if not value:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    lowered = text.lower()
    if lowered.startswith("javascript:") or lowered.startswith("data:") or lowered.startswith("vbscript:"):
        return ""
    # Add scheme if missing
    if not lowered.startswith("http://") and not lowered.startswith("https://"):
        if "://" in text or text.startswith("//"):
            return ""
        text = "https://" + text.lstrip("/")
        lowered = text.lower()
    try:
        from urllib.parse import urlparse
        parsed = urlparse(text)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return ""
    except Exception:
        return ""
    return text


def safe_href(value: Any) -> str:
    """Return a URL safe to place in an href attribute.
    Normalizes missing scheme, blocks dangerous schemes, escapes for HTML.
    """
    normalized = normalize_url(value)
    if not normalized:
        return ""
    return html.escape(normalized, quote=True)


def display_journal_card(
    result: RecommendationResult,
    show_similarity: bool = True,
    show_website: bool = True,
) -> None:
    """
    Display a single journal recommendation card.

    Args:
        result: RecommendationResult to display
        show_similarity: Whether to show similarity score
        show_website: Whether to show website link
    """
    from config import THEME

    # Determine similarity label and color
    similarity_text = format_similarity_score(result.similarity_score)

    # Truncate description
    desc_truncated = truncate_text(result.description, 150)
    # Sanitize user/external-controlled fields before HTML interpolation
    s_title = html_escape(result.journal_title)
    s_desc = html_escape(desc_truncated)
    s_publisher = html_escape(result.publisher) if result.publisher else "N/A"
    s_issn = html_escape(result.issn) if result.issn else "N/A"
    s_subjects = html_escape(format_subjects(result.subjects))
    s_website = safe_href(result.website)

    # Build optional fragments independently so they are fully dedented
    website_url = normalize_url(result.website) if show_website else ""
    website_fragment = ""  # rendered via native st.link_button below for reliable navigation

    access_fragment = ""
    if result.website or result.open_access is not None:
        access_label = "Open Access" if result.open_access else "Subscription"
        if result.open_access:
            # Polished emerald badge for Open Access
            access_color = THEME['secondary']
            access_fragment = textwrap.dedent(f"""
                <div style="
                    margin-top: 0.5rem;
                    font-size: 0.875rem;
                    font-weight: 600;
                    display: inline-block;
                    padding: 0.25rem 0.6rem;
                    border-radius: 6px;
                    background: rgba(47, 118, 85, 0.15);
                    border: 1px solid rgba(47, 118, 85, 0.35);
                    color: {access_color};
                ">
                    {access_label}
                </div>
            """).strip()
        else:
            # Readable, visually polished Subscription text
            access_color = THEME['text_secondary']
            access_fragment = textwrap.dedent(f"""
                <div style="
                    margin-top: 0.5rem;
                    font-size: 0.875rem;
                    font-weight: 500;
                    color: {access_color};
                ">
                    {access_label}
                </div>
            """).strip()

    card_html = textwrap.dedent(f"""
        <div style="
            background: {THEME['surface']};
            border: 1px solid {THEME['border']};
            border-radius: 8px;
            padding: 1rem;
            margin: 0.5rem 0;
            height: 100%;
            transition: all 0.2s ease;
        ">
            <div style="display: flex; justify-content: space-between; align-items: start;">
                <div>
                    <h4 style="
                        color: {THEME['text_primary']};
                        font-size: 1rem;
                        font-weight: 600;
                        margin: 0 0 0.5rem 0;
                        min-height: 2.5rem;
                    ">
                        {s_title}
                    </h4>
                    <p style="
                        color: {THEME['text_muted']};
                        font-size: 0.85rem;
                        margin: 0;
                        line-height: 1.4;
                    ">
                        {s_desc}
                    </p>
                </div>
                <div style="
                    text-align: right;
                    width: 60px;
                    min-height: 2.5rem;
                    display: flex;
                    flex-direction: column;
                    justify-content: center;
                ">
                    {similarity_text}
                </div>
            </div>

            <div style="
                margin-top: 0.5rem;
                padding-top: 0.5rem;
                border-top: 1px solid {THEME['border']};
                font-size: 0.8rem;
            ">
                <span style="color: {THEME['text_secondary']};">Publisher:</span>
                <span style="color: {THEME['text_primary']}; font-weight: 500;">{s_publisher}</span><br>
                <span style="color: {THEME['text_secondary']};">ISSN:</span>
                <span style="color: {THEME['text_primary']};">{s_issn}</span><br>
                <span style="color: {THEME['text_secondary']};">Subjects:</span>
                <span style="color: {THEME['text_primary']};">{s_subjects}</span>
            </div>

            {website_fragment}

            {access_fragment}
        </div>
    """)
    st.html(card_html)
    if website_url:
        st.link_button("Website", website_url, type="tertiary")


def init_session_state():
    """Initialize Streamlit session state variables."""
    if "search_history" not in st.session_state:
        st.session_state.search_history = []

    if "current_results" not in st.session_state:
        st.session_state.current_results = []

    if "recommender_fitted" not in st.session_state:
        st.session_state.recommender_fitted = False

    if "current_query" not in st.session_state:
        st.session_state.current_query = {}

    if "show_about" not in st.session_state:
        st.session_state.show_about = False

    if "theme" not in st.session_state:
        st.session_state.theme = "dark"


def add_to_history(query_dict: Dict[str, Any], results: List[RecommendationResult]):
    """
    Add a query and its results to the search history.

    Writes to both the in-memory session state (for immediate UI feedback)
    and the persistent SQLite HistoryService (so the Search History page
    and page reloads see the same data).

    Args:
        query_dict: Dictionary of query parameters
        results: List of recommendation results
    """
    from src.dataset_loader import compute_hash
    from src.services.history_service import get_history_service

    # Create history entry
    entry = {
        "timestamp": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ).isoformat(),
        "query": query_dict,
        "results_count": len(results),
        "query_hash": compute_hash(
            str(sorted(query_dict.items()))
        ),
    }

    # Add results summary
    result_summaries = []
    for r in results:
        if r.journal_title != "No Match":
            result_summaries.append({
                "title": r.journal_title,
                "similarity": r.similarity_score,
            })

    entry["result_summaries"] = result_summaries

    # Add to session state history (immediate UI feedback)
    st.session_state.search_history.append(entry)

    # Keep session-state history manageable
    max_history = app_config.MAX_HISTORY_ENTRIES if hasattr(
        app_config, "MAX_HISTORY_ENTRIES") else 100
    if len(st.session_state.search_history) > max_history:
        st.session_state.search_history = st.session_state.search_history[-max_history:]

    # Persist to SQLite so history survives reruns and page reloads
    try:
        history_service = get_history_service()
        history_service.add_entry(query_dict, results)
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning(
            "Failed to persist history to SQLite: %s", str(e)
        )


def clear_history():
    """Clear the search history."""
    st.session_state.search_history = []
    st.session_state.current_results = []


def get_history_entries(limit: int = 50) -> List[Dict[str, Any]]:
    """
    Get history entries, most recent first.

    Args:
        limit: Maximum number of entries to return

    Returns:
        List of history entry dictionaries
    """
    history = st.session_state.get("search_history", [])
    return list(reversed(history[-limit:]))


def export_results_csv(results: List[RecommendationResult]) -> str:
    """
    Export recommendations to CSV format.

    Args:
        results: List of RecommendationResult

    Returns:
        CSV string
    """
    import csv
    import io

    output = io.StringIO()
    writer = csv.writer(output)

    # Write header
    writer.writerow([
        "Rank", "Journal Title", "ISSN", "Publisher", "Subjects",
        "Similarity Score", "Open Access", "Description", "Website"
    ])

    # Write results
    for result in results:
        writer.writerow([
            result.rank,
            result.journal_title,
            result.issn,
            result.publisher,
            "; ".join(result.subjects) if result.subjects else "",
            result.similarity_score,
            result.open_access,
            result.description,
            result.website,
        ])

    return output.getvalue()


def validate_input_title(title: str) -> bool:
    """Validate that the research title input is appropriate."""
    if not title or not title.strip():
        return False
    if len(title.strip()) < 3:
        return False
    # Check that it contains some meaningful content
    title_lower = title.strip().lower()
    if len(title_lower) < 3:
        return False
    return True


def format_time_ago(timestamp_str: str) -> str:
    """Format a timestamp into 'time ago' string."""
    try:
        from datetime import datetime, timezone
        ts = datetime.fromisoformat(timestamp_str)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)

        now = datetime.now(timezone.utc)
        diff = now - ts

        days = diff.days
        hours = diff.seconds // 3600
        minutes = (diff.seconds // 60) % 60

        if days > 0:
            if days == 1:
                return "1 day ago"
            return f"{days} days ago"
        elif hours > 0:
            if hours == 1:
                return "1 hour ago"
            return f"{hours} hours ago"
        elif minutes > 0:
            if minutes == 1:
                return "1 minute ago"
            return f"{minutes} minutes ago"
        else:
            return "Just now"
    except Exception:
        return "Unknown time"


def is_valid_issn_check(issn: str) -> bool:
    """Validate ISSN using check digit algorithm."""
    return is_valid_issn(issn)


def get_available_datasets() -> List[Dict[str, Any]]:
    """Get list of available dataset files."""
    return find_datasets()


def export_evaluation_report(metrics: EvaluationMetrics) -> str:
    """
    Export evaluation metrics to formatted string.

    Args:
        metrics: EvaluationMetrics instance

    Returns:
        Formatted report string
    """
    return print_metrics(metrics)
