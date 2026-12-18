"""
Sidebar components for SUKUNA AI Journal Recommendation System.

Provides sidebar navigation, filters, and settings.
"""

import streamlit as st
from typing import Optional, List, Dict, Any
from pathlib import Path

# Import config
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import (
    APP_TITLE, APP_TAGLINE, APP_ICON, THEME,
    DEFAULT_RECOMMENDATION_COUNT, MAX_RECOMMENDATION_COUNT,
    MIN_SIMILARITY_THRESHOLD, DB_PATH
)
from src.dataset_loader import get_dataset_info, find_datasets
from src.services.history_service import get_history_service
from src.utils import (
    format_time_ago, truncate_text, get_theme_colors, safe_query_params
)


def render_sidebar_navigation() -> str:
    """
    Render the main sidebar navigation.

    Returns:
        Selected page name
    """
    st.sidebar.title(APP_TITLE)
    st.sidebar.caption(APP_TAGLINE)

    page = st.sidebar.radio(
        "Navigation",
        ["Home", "Journal Finder", "Search History", "About"],
        label_visibility="collapsed",
    )

    return page


def render_sidebar_filters(
    journal_df: Optional["pd.DataFrame"],
    max_recommendations: int = MAX_RECOMMENDATION_COUNT
) -> Dict[str, Any]:
    """
    Render sidebar filters for the journal finder.

    Args:
        journal_df: Journal DataFrame for reference
        max_recommendations: Maximum number of recommendations allowed

    Returns:
        Dictionary of filter values
    """
    st.sidebar.markdown("---")
    st.sidebar.subheader("Filters")

    # Subject filter
    subject_filter = st.sidebar.text_input(
        "Subject Filter (optional)",
        placeholder="e.g., Computer Science, AI",
        help="Filter journals by subject area",
        key="sidebar_subject_filter",
    )

    # Number of recommendations
    if journal_df is not None and not journal_df.empty:
        max_rec = min(max_recommendations, len(journal_df))
    else:
        max_rec = max_recommendations

    n_recommendations = st.sidebar.slider(
        "Number of Recommendations",
        min_value=3,
        max_value=max_rec,
        value=DEFAULT_RECOMMENDATION_COUNT,
        help="How many journal recommendations to display",
        key="sidebar_n_recommendations",
    )

    # Similarity threshold
    similarity_threshold = st.sidebar.slider(
        "Minimum Similarity Threshold",
        min_value=0.0,
        max_value=1.0,
        value=MIN_SIMILARITY_THRESHOLD,
        step=0.01,
        help="Minimum similarity score for recommendations",
        key="sidebar_similarity_threshold",
    )

    # Open access only filter
    open_access_only = st.sidebar.checkbox(
        "Open Access Only",
        value=False,
        help="Show only open access journals",
        key="sidebar_open_access_only",
    )

    # Dataset info
    st.sidebar.markdown("---")
    if journal_df is not None and not journal_df.empty:
        info = get_dataset_info(journal_df)
        st.sidebar.caption(f"Dataset: ~{info.get('total_records', 0)} journals")
        if info.get("open_access_percentage"):
            st.sidebar.caption(f"Open Access: {info['open_access_percentage']}%")
    else:
        st.sidebar.caption("No dataset loaded")

    return {
        "subject_filter": subject_filter,
        "n_recommendations": n_recommendations,
        "similarity_threshold": similarity_threshold,
        "open_access_only": open_access_only,
    }


def render_sidebar_stats() -> None:
    """Render sidebar statistics and quick info."""
    st.sidebar.markdown("---")
    st.sidebar.subheader("Statistics")

    # Search history stats
    history_service = get_history_service()
    try:
        stats = history_service.get_stats()
        if stats.get("total_entries", 0) > 0:
            st.sidebar.metric("Total Searches", stats["total_entries"])
            st.sidebar.metric("Total Results", stats["total_results"])
            if stats.get("avg_results"):
                st.sidebar.metric("Avg Results/Search", f"{stats['avg_results']:.1f}")
    except Exception:
        pass

    # Quick links
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Quick Links**")
    st.sidebar.markdown("[DOAJ CSV Download](https://doaj.org/csv)")
    st.sidebar.markdown("[Documentation](/documentation)")
    st.sidebar.markdown("[GitHub Repository](https://github.com)")


def render_sidebar_settings() -> Dict[str, Any]:
    """
    Render sidebar settings.

    Returns:
        Dictionary of settings
    """
    st.sidebar.markdown("---")
    st.sidebar.subheader("Settings")

    # Theme selection
    theme_option = st.sidebar.selectbox(
        "Theme",
        ["Dark (Default)", "Light", "System"],
        index=0,
        help="Select application theme",
        key="sidebar_theme",
    )

    # Clear history button
    if st.sidebar.button("Clear Search History", use_container_width=True):
        from src.utils import clear_history
        clear_history()
        st.sidebar.success("History cleared!")
        st.rerun()

    # Export history
    if st.sidebar.button("Export History (CSV)", use_container_width=True):
        st.sidebar.info("Export functionality coming soon")

    return {
        "theme": theme_option,
    }


def render_sidebar() -> tuple:
    """
    Render complete sidebar with all components.

    Returns:
        Tuple of (selected_page, filters_dict, settings_dict)
    """
    page = render_sidebar_navigation()
    filters = {}
    settings = {}

    if page == "Journal Finder":
        # Filters will be rendered in the main page for better UX
        pass

    render_sidebar_stats()
    settings = render_sidebar_settings()

    return page, filters, settings


# Legacy function for backward compatibility
def show_sidebar(journal_df: Optional["pd.DataFrame"] = None) -> Dict[str, Any]:
    """
    Legacy sidebar function that returns filters.

    Args:
        journal_df: Optional journal DataFrame

    Returns:
        Dictionary of filter values
    """
    page = render_sidebar_navigation()
    filters = {}

    if page == "Journal Finder":
        filters = render_sidebar_filters(journal_df)

    render_sidebar_stats()
    settings = render_sidebar_settings()

    # Store page in session state
    st.session_state.current_page = page

    return filters