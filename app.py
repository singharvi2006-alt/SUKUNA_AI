"""
SUKUNA AI - Smart Academic Journal Recommendation System
Main Streamlit Application Entry Point.

This is the primary interface for the SUKUNA AI application,
providing journal recommendations based on research paper content.
"""

import streamlit as st
import pandas as pd
from pathlib import Path
from typing import Optional, List, Dict, Any

# Import project modules
from config import (
    APP_TITLE, APP_TAGLINE, APP_ICON, THEME, BASE_DIR,
    DATA_DIR, PROCESSED_DATA_DIR, DB_PATH, app_config,
    DEFAULT_RECOMMENDATION_COUNT, MAX_RECOMMENDATION_COUNT,
    MIN_SIMILARITY_THRESHOLD
)
from src.dataset_loader import (
    load_csv_dataset,
    load_processed_dataset,
    save_processed_dataset,
    find_datasets,
    get_dataset_info,
    process_dataset,
)
from src.recommender import TFIDFRecommender, RecommendationConfig
from src.services.journal_service import JournalService, get_journal_service
from src.services.history_service import HistoryService, get_history_service
from src.utils import (
    init_session_state, add_to_history, clear_history,
    get_history_entries, display_dataset_stats, display_journal_card,
    format_issn, format_subjects, get_available_datasets,
    export_results_csv, get_theme_colors, truncate_text,
    format_time_ago,
)

# Page configuration
st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# Theme colors
THEME_COLORS = get_theme_colors()

# Custom CSS for premium Deep Ocean & Gold theme
st.markdown(f"""
    <style>
    /* Theme CSS variables */
    :root {{
        --bg-primary: {THEME_COLORS['background']};
        --bg-secondary: {THEME_COLORS['surface']};
        --bg-tertiary: {THEME_COLORS['surface_light']};
        --text-primary: {THEME_COLORS['text_primary']};
        --text-secondary: {THEME_COLORS['text_secondary']};
        --text-muted: {THEME_COLORS['text_muted']};
        --primary: {THEME_COLORS['primary']};
        --primary-light: {THEME_COLORS['primary_light']};
        --secondary: {THEME_COLORS['secondary']};
        --accent: {THEME_COLORS['accent']};
        --border: {THEME_COLORS['border']};
        --success: {THEME_COLORS['success']};
        --warning: {THEME_COLORS['warning']};
        --error: {THEME_COLORS['error']};
    }}

    /* Hide Streamlit menu and default footer */
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}

    /* Main background */
    .stApp {{
        background: var(--bg-primary);
    }}

    /* ===== Sidebar Navigation ===== */
    section[data-testid="stSidebar"] {{
        background: var(--primary);
        border-right: 1px solid rgba(255, 255, 255, 0.06);
    }}
    section[data-testid="stSidebar"] * {{
        color: var(--bg-tertiary) !important;
    }}
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4 {{
        color: var(--bg-tertiary) !important;
    }}
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stMarkdown caption,
    section[data-testid="stSidebar"] .stCaption {{
        color: var(--surface) !important;
        opacity: 0.9;
    }}
    section[data-testid="stSidebar"] input,
    section[data-testid="stSidebar"] textarea {{
        background: var(--bg-tertiary) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--border);
    }}
    section[data-testid="stSidebar"] .stButton > button {{
        background: var(--secondary);
        color: var(--text-primary);
        border: none;
    }}
    section[data-testid="stSidebar"] .stButton > button:hover {{
        background: var(--primary-light);
        color: var(--bg-tertiary);
    }}

    /* Sidebar brand header */
    .sidebar-brand {{
        padding: 1.5rem 1rem 1rem 1rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        margin-bottom: 1rem;
    }}
    .sidebar-brand .brand-link {{
        display: flex;
        align-items: center;
        gap: 0.5rem;
        text-decoration: none;
        font-weight: 800;
        font-size: 1.25rem;
        color: var(--bg-tertiary) !important;
    }}
    .sidebar-brand .brand-mark {{
        color: var(--secondary);
    }}
    .sidebar-brand .brand-desc {{
        font-size: 0.75rem;
        color: var(--surface);
        margin-top: 0.25rem;
        display: block;
    }}

    /* ===== Header / Hero ===== */
    .header-container {{
        background: linear-gradient(135, var(--primary), var(--primary-light));
        padding: 3rem 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        border: 1px solid var(--border);
        color: var(--bg-tertiary);
    }}
    .header-title {{
        color: var(--bg-tertiary);
        font-size: 3rem;
        font-weight: 800;
        margin: 0 0 0.75rem 0;
        letter-spacing: -0.5px;
        line-height: 1.1;
    }}
    .header-title .brand-gold {{
        color: var(--secondary);
    }}
    .header-tagline {{
        color: var(--surface);
        font-size: 1.5rem;
        margin: 0 0 1rem 0;
        font-weight: 600;
        line-height: 1.4;
    }}
    .header-desc {{
        color: var(--surface);
        font-size: 1.1rem;
        margin: 0;
        line-height: 1.7;
        opacity: 0.95;
        max-width: 640px;
    }}

    /* ===== Journal card ===== */
    .journal-card {{
        background: var(--bg-tertiary);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1.25rem;
        margin: 0.75rem 0;
        transition: all 0.2s ease;
        height: 100%;
    }}
    .journal-card:hover {{
        border-color: var(--primary-light);
        box-shadow: 0 4px 16px rgba(9, 45, 59, 0.06);
    }}

    /* Similarity badge */
    .similarity-badge {{
        display: inline-block;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }}

    .very-high {{ background: var(--success); color: white; }}
    .high {{ background: var(--primary-light); color: white; }}
    .moderate {{ background: var(--secondary); color: var(--text-primary); }}
    .low {{ background: var(--secondary); color: white; }}
    .verylow {{ background: var(--secondary); color: white; }}

    /* Input styling */
    .stTextInput > div > div > input {{
        border-radius: 8px;
        border: 1px solid var(--border);
        color: var(--text-primary);
        background: var(--bg-tertiary);
    }}

    .stTextArea > div > div > textarea {{
        border-radius: 8px;
        border: 1px solid var(--border);
        color: var(--text-primary);
        background: var(--bg-tertiary);
    }}

    .stSelectbox > div > div {{
        background: var(--bg-tertiary);
        border: 1px solid var(--border);
        border-radius: 8px;
    }}

    /* Button styling */
    .stButton > button {{
        border-radius: 8px;
        border: none;
        background: var(--primary);
        color: white;
        font-weight: 600;
        transition: background 0.2s;
        padding: 0.6rem 1.5rem;
    }}

    .stButton > button:hover {{
        background: var(--primary-light);
        color: white;
    }}

    .stButton > button[kind="primary"] {{
        background: var(--secondary);
        color: var(--text-primary);
    }}

    .stButton > button[kind="primary"]:hover {{
        background: var(--primary-light);
        color: white;
    }}

    /* Metric styling */
    .stMetric {{
        background: var(--bg-secondary);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1rem;
    }}

    .stMetric > label {{
        color: var(--text-secondary) !important;
        font-weight: 600;
    }}

    .stMetric > div > div > div {{
        color: var(--primary) !important;
        font-weight: 700;
    }}

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 8px;
    }}

    .stTabs [data-baseweb="tab-list"] button {{
        background: var(--bg-secondary);
        border: 1px solid var(--border);
        border-radius: 8px 8px 0 0;
        color: var(--text-secondary);
        font-weight: 500;
    }}

    .stTabs [data-baseweb="tab-list"] button:hover {{
        background: var(--bg-tertiary);
        color: var(--text-primary);
    }}

    .stTabs [data-baseweb="tab-list"] button[data-baseweb="tab"][aria-selected="true"] {{
        background: var(--bg-tertiary);
        color: var(--primary);
        border-bottom: 2px solid var(--primary);
    }}

    /* Success/error/warning messages */
    .stSuccess {{
        background: rgba(20, 80, 100, 0.08);
        border: 1px solid var(--success);
        color: var(--primary);
    }}
    .stError {{
        background: rgba(196, 69, 42, 0.08);
        border: 1px solid var(--error);
        color: var(--error);
    }}
    .stWarning {{
        background: rgba(209, 166, 74, 0.08);
        border: 1px solid var(--warning);
        color: var(--text-secondary);
    }}
    .stInfo {{
        background: rgba(9, 45, 59, 0.05);
        border: 1px solid var(--border);
        color: var(--text-primary);
    }}

    /* Empty state */
    .empty-state {{
        text-align: center;
        padding: 4rem 2rem;
        background: var(--bg-secondary);
        border: 1px solid var(--border);
        border-radius: 16px;
        margin: 2rem 0;
    }}

    .empty-state-title {{
        color: var(--text-primary);
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0.5rem 0;
    }}

    .empty-state-desc {{
        color: var(--text-muted);
        font-size: 1rem;
        margin: 0.5rem 0 1.5rem 0;
        line-height: 1.6;
    }}

    /* Loading indicator */
    .loading-container {{
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        padding: 3rem;
        text-align: center;
    }}

    .loading-spinner {{
        width: 48px;
        height: 48px;
        border: 4px solid var(--border);
        border-top: 4px solid var(--primary);
        border-radius: 50%;
        animation: spin 1s linear infinite;
        margin-bottom: 1rem;
    }}

    @keyframes spin {{
        0% {{ transform: rotate(0deg); }}
        100% {{ transform: rotate(360deg); }}
    }}

    .loading-text {{
        color: var(--text-secondary);
        font-weight: 500;
    }}

    /* Premium stat card */
    .stat-card {{
        background: var(--bg-secondary);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
    }}

    .stat-value {{
        color: var(--primary);
        font-size: 2rem;
        font-weight: 800;
        margin: 0.5rem 0;
    }}

    .stat-label {{
        color: var(--text-muted);
        font-size: 0.9rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }}

    /* Feature grid */
    .feature-item {{
        background: var(--bg-secondary);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        height: 100%;
    }}

    .feature-title {{
        color: var(--primary);
        font-size: 1.1rem;
        font-weight: 700;
        margin: 0.5rem 0;
    }}

    .feature-desc {{
        color: var(--text-muted);
        font-size: 0.9rem;
        line-height: 1.5;
        margin: 0;
    }}

    /* Divider */
    .section-divider {{
        border: none;
        height: 1px;
        background: var(--border);
        margin: 2rem 0;
    }}

    /* Download button accent */
    .stDownloadButton > button {{
        background: var(--secondary);
        color: var(--text-primary);
        border: none;
        border-radius: 8px;
        font-weight: 600;
    }}

    .stDownloadButton > button:hover {{
        background: var(--primary-light);
        color: white;
    }}

    /* ===== Footer ===== */
    .footer {{
        border-top: 1px solid var(--border);
        margin-top: 3rem;
        padding: 2rem 0;
        color: var(--text-muted);
        font-size: 0.85rem;
        text-align: center;
    }}
    .footer a {{
        color: var(--primary);
        text-decoration: none;
    }}
    .footer a:hover {{
        text-decoration: underline;
    }}
    .footer .footer-links {{
        display: flex;
        justify-content: center;
        gap: 2rem;
        margin-bottom: 0.75rem;
        flex-wrap: wrap;
    }}

    /* ===== Mobile responsiveness ===== */
    @media (max-width: 768px) {{
        .header-container {{
            padding: 2rem 1rem;
            margin-bottom: 1.5rem;
        }}
        .header-title {{
            font-size: 2rem;
        }}
        .header-tagline {{
            font-size: 1.25rem;
        }}
        .header-desc {{
            font-size: 1rem;
        }}
        .feature-item {{
            margin-bottom: 1rem;
        }}
        .stat-card {{
            padding: 1rem;
        }}
        .stat-value {{
            font-size: 1.5rem;
        }}
        section[data-testid="stSidebar"] {{
            width: 260px !important;
        }}
    }}
    </style>
""", unsafe_allow_html=True)


def main():
    """Main application entry point."""
    init_session_state()

    # Sidebar navigation
    st.sidebar.markdown(
        f"""
        <div class="sidebar-brand">
            <a href="#" class="brand-link" onclick="window.location.reload(); return false;">
                <span class="brand-mark">{APP_ICON}</span>
                {APP_TITLE}
                <span class="brand-desc">{APP_TAGLINE}</span>
            </a>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.sidebar.radio(
        "Navigation",
        ["Home", "Journal Finder", "Search History", "About"],
        label_visibility="collapsed",
        key="main_navigation",
    )

    st.sidebar.markdown("---")

    # Quick stats in sidebar
    history_service = get_history_service()
    try:
        stats = history_service.get_stats()
        if stats.get("total_entries", 0) > 0:
            st.sidebar.caption(f"**Total searches:** {stats['total_entries']}")
            st.sidebar.caption(f"**Results returned:** {stats['total_results']}")
    except Exception:
        pass

    st.sidebar.markdown("---")
    st.sidebar.caption("Built with Streamlit")
    st.sidebar.caption("DOAJ journal metadata source")

    # Load dataset
    journal_df = load_journal_data()

    # Route to appropriate page
    if page == "Home":
        show_home_page(journal_df)
    elif page == "Journal Finder":
        show_journal_finder(journal_df)
    elif page == "Search History":
        show_search_history()
    elif page == "About":
        show_about_page()

    # Footer
    st.markdown("---")
    st.markdown(
        f"""
        <div class="footer">
            <div class="footer-links">
                <a href="#" onclick="window.location.reload(); return false;">Home</a>
                <a href="#" onclick="window.location.reload(); return false;">Journal Finder</a>
                <a href="#" onclick="window.location.reload(); return false;">Search History</a>
                <a href="#" onclick="window.location.reload(); return false;">About</a>
            </div>
            <div>
                &copy; 2026 SUKUNA AI. Smart Academic Journal Recommendation System.
                <br>
                Journal metadata sourced from the <a href="https://doaj.org/csv" target="_blank" rel="noopener">Directory of Open Access Journals (DOAJ)</a>.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def load_journal_data() -> Optional[pd.DataFrame]:
    """Load journal dataset, trying processed first then raw CSV."""
    # Try loading processed dataset first
    processed_path = PROCESSED_DATA_DIR / "doaj_journals_processed.parquet"

    if processed_path.exists():
        df, error = load_processed_dataset(processed_path)
        if df is not None and not df.empty:
            st.session_state.journal_data_loaded = True
            return df

    # Try loading from raw CSV
    datasets = find_datasets(DATA_DIR)
    csv_files = [d for d in datasets if d["type"] == "csv"]

    if csv_files:
        # Try the first CSV file
        csv_path = Path(csv_files[0]["path"])
        df, error = load_csv_dataset(csv_path)

        if df is not None and not df.empty:
            # Save as processed for future use
            save_processed_dataset(df, processed_path)
            st.session_state.journal_data_loaded = True
            return df

    # No dataset available
    st.session_state.journal_data_loaded = False
    return None


def show_home_page(journal_df: Optional[pd.DataFrame]):
    """Display the premium home/dashboard page."""
    # Hero section
    col1, col2 = st.columns([2, 1], gap="large")
    with col1:
        st.markdown(f"""
        <div class="header-container">
            <h1 class="header-title">
                {APP_TITLE} <span class="brand-gold">AI</span>
            </h1>
            <p class="header-tagline">Find the Right Journal for Your Research</p>
            <p class="header-desc">
                Discover the most relevant academic journals for your research using
                TF-IDF vectorization and cosine similarity on the DOAJ journal corpus.
                No black-box AI — just transparent, text-based relevance scoring you can trust.
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Feature highlights
        st.markdown("### What SUKUNA AI does")
        feat_col1, feat_col2, feat_col3 = st.columns(3)
        with feat_col1:
            st.markdown("""
            <div class="feature-item">
                <div class="feature-title">Content-Based Matching</div>
                <p class="feature-desc">Match your research title, abstract, and keywords against thousands of DOAJ journals.</p>
            </div>
            """, unsafe_allow_html=True)
        with feat_col2:
            st.markdown("""
            <div class="feature-item">
                <div class="feature-title">Transparent Scoring</div>
                <p class="feature-desc">TF-IDF + cosine similarity gives you a clear relevance score for every recommendation.</p>
            </div>
            """, unsafe_allow_html=True)
        with feat_col3:
            st.markdown("""
            <div class="feature-item">
                <div class="feature-title">Export Results</div>
                <p class="feature-desc">Download your journal recommendations as CSV or JSON for your records.</p>
            </div>
            """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="empty-state" style="padding: 2.5rem 1.5rem;">
            <div style="font-size: 3rem; margin-bottom: 1rem; display: block;">📄</div>
            <h2 class="empty-state-title">SUKUNA AI</h2>
            <p class="empty-state-desc">Smart Academic Journal Recommendation</p>
        </div>
        """, unsafe_allow_html=True)

    # Dataset statistics
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    st.subheader("Dataset Overview")

    if journal_df is not None and not journal_df.empty:
        display_dataset_stats(journal_df)

        # Quick stats cards
        st.subheader("Quick Stats")
        info = get_dataset_info(journal_df)
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-value">{info.get('total_records', 0):,}</div>
                <div class="stat-label">Total Journals</div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            oa_pct = info.get("open_access_percentage", 0)
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-value">{oa_pct}%</div>
                <div class="stat-label">Open Access</div>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            title_col = info.get("journal_title_non_null", 0)
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-value">{title_col:,}</div>
                <div class="stat-label">With Titles</div>
            </div>
            """, unsafe_allow_html=True)

        with col4:
            issn_col = info.get("journal_issn_non_null", 0)
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-value">{issn_col:,}</div>
                <div class="stat-label">With ISSN</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        # Attractive empty state when no dataset
        st.markdown("""
        <div class="empty-state">
            <h2 class="empty-state-title">No Dataset Loaded</h2>
            <p class="empty-state-desc">
                The DOAJ journal metadata CSV was not found. Download it from
                <a href="https://doaj.org/csv" style="color: var(--primary); text-decoration: underline;">
                doaj.org/csv</a> and place it in the <code>data/</code> directory.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        ### Dataset Setup
        1. **Download** the official DOAJ CSV from https://doaj.org/csv
        2. **Place** it in the `data/` directory (e.g., `data/doaj_journals.csv`)
        3. **Restart** the app — it will automatically process and cache the data
        4. Processed data is saved as Parquet for fast subsequent loads
        """)

    # How it works
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    st.subheader("How It Works")
    steps = [
        ("1", "Input", "Enter your research paper title, abstract, and keywords."),
        ("2", "Preprocess", "Text is normalized — lowercased, stopwords removed, stemmed/lemmatized."),
        ("3", "Vectorize", "Journal text and your query are converted to TF-IDF vectors."),
        ("4", "Compare", "Cosine similarity measures textual relevance between query and each journal."),
        ("5", "Rank", "Journals are sorted by similarity; top N recommendations are displayed."),
    ]
    cols = st.columns(5)
    for i, (num, title, desc) in enumerate(steps):
        with cols[i]:
            st.markdown(f"""
            <div class="feature-item" style="text-align: center; min-height: 180px;">
                <span style="font-size: 1.75rem; display: block; margin-bottom: 0.75rem;">{num}</span>
                <div class="feature-title">{title}</div>
                <p class="feature-desc">{desc}</p>
            </div>
            """, unsafe_allow_html=True)


def show_journal_finder(journal_df: Optional[pd.DataFrame]):
    """Display the journal finder interface."""
    st.title("Journal Finder")
    st.caption("Discover relevant academic journals for your research")

    # Check if dataset is loaded
    if journal_df is None or journal_df.empty:
        st.error("No journal dataset available.")
        st.markdown("""
        ### To get started:
        1. Download the DOAJ journal CSV from: https://doaj.org/csv
        2. Place it in the `data/` directory
        3. The application will process and index the journals automatically
        """)
        return

    # Input section
    st.subheader("Research Input")

    col1, col2 = st.columns([2, 1])

    with col1:
        research_title = st.text_input(
            "Research Paper Title",
            placeholder="e.g., 'Attention Is All You Need'",
            help="Enter the title of your research paper",
            key="title_input",
        )

        research_abstract = st.text_area(
            "Research Abstract",
            placeholder="Enter the abstract or summary of your research...",
            height=120,
            help="Enter the abstract or summary of your research paper",
            key="abstract_input",
        )

        research_keywords = st.text_input(
            "Research Keywords (comma-separated)",
            placeholder="e.g., machine learning, NLP, deep learning",
            help="Enter relevant keywords separated by commas",
            key="keywords_input",
        )

    with col2:
        st.markdown("**Filters**")

        subject_filter = st.text_input(
            "Subject Filter (optional)",
            placeholder="e.g., Computer Science, AI",
            help="Filter journals by subject area",
            key="subject_filter",
        )

        n_recommendations = st.slider(
            "Number of Recommendations",
            min_value=3,
            max_value=min(20, len(journal_df)),
            value=min(DEFAULT_RECOMMENDATION_COUNT, len(journal_df)),
            help="How many journal recommendations to display",
        )

        st.markdown("---")
        st.caption(f"Dataset: {len(journal_df):,} journals available")

    # Find journals button
    find_clicked = st.button("Find Journals", type="primary", use_container_width=True)

    # Process query (either from button click or from stored results)
    if find_clicked:
        # Validate input
        has_title = bool(research_title and research_title.strip())
        has_abstract = bool(research_abstract and research_abstract.strip())
        has_keywords = bool(research_keywords and research_keywords.strip())

        if not has_title and not has_abstract and not has_keywords:
            st.warning("Please enter at least a title, abstract, or keywords to search.")
            return

        # Prepare query parameters
        query_dict = {
            "title": research_title.strip() if research_title else None,
            "abstract": research_abstract.strip() if research_abstract else None,
            "keywords": [
                k.strip() for k in research_keywords.split(",")
                if k.strip()
            ] if research_keywords else None,
            "subjects": [s.strip() for s in subject_filter.split(",") if s.strip()]
            if subject_filter else None,
        }

        # Generate recommendations with loading indicator
        with st.spinner("Analyzing your research and finding relevant journals..."):
            try:
                # Create recommender and fit on dataset
                recommender = TFIDFRecommender()

                # Normalize the journal data
                service = get_journal_service()
                normalized_df = service.normalize_for_recommendation(journal_df)

                # Filter by subjects if specified
                if query_dict["subjects"]:
                    normalized_df = service.filter_by_subjects(
                        normalized_df, query_dict["subjects"]
                    )

                # Generate recommendations
                results = recommender.recommend(
                    normalized_df,
                    title=query_dict["title"],
                    abstract=query_dict["abstract"],
                    keywords=query_dict["keywords"],
                    subjects=query_dict["subjects"],
                    config=RecommendationConfig(
                        n_recommendations=n_recommendations,
                        similarity_threshold=MIN_SIMILARITY_THRESHOLD,
                    ),
                )

                # Add to history
                add_to_history(query_dict, results)

                # Store results in session state
                st.session_state.current_results = results
                st.session_state.current_query = query_dict
                st.session_state.recommender_fitted = True

            except Exception as e:
                st.error(f"Error generating recommendations: {str(e)}")
                return

        # Rerun to display results
        st.rerun()

    # Display results
    if st.session_state.get("current_results"):
        results = st.session_state.current_results

        # Check if we have meaningful results
        meaningful_results = [r for r in results if r.journal_title != "No Match"]

        if meaningful_results:
            st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
            st.subheader(f"Top {len(meaningful_results)} Journal Recommendations")

            # Display each result as a card
            for result in meaningful_results:
                display_journal_card(result)

            # Display no-match padding results
            padding_results = [r for r in results if r.journal_title == "No Match"]
            if padding_results:
                st.info(padding_results[0].description)

            # Export section
            st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
            col_exp1, col_exp2 = st.columns(2)
            with col_exp1:
                csv_data = export_results_csv(meaningful_results)
                st.download_button(
                    label="Download CSV",
                    data=csv_data,
                    file_name="sukuna_ai_recommendations.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with col_exp2:
                import json
                json_data = json.dumps([
                    {
                        "rank": r.rank,
                        "journal_title": r.journal_title,
                        "issn": r.issn,
                        "publisher": r.publisher,
                        "subjects": r.subjects,
                        "similarity_score": r.similarity_score,
                        "open_access": r.open_access,
                        "description": r.description,
                        "website": r.website,
                    }
                    for r in meaningful_results
                ], indent=2)
                st.download_button(
                    label="Download JSON",
                    data=json_data,
                    file_name="sukuna_ai_recommendations.json",
                    mime="application/json",
                    use_container_width=True,
                )
        else:
            st.warning("No meaningful matches found. Try adjusting your input or filters.")
            if st.session_state.get("current_query"):
                st.caption(
                    "Previous query: " + " | ".join(
                        f"{k}: {v}" for k, v in st.session_state.current_query.items()
                        if v
                    )
                )


def show_search_history():
    """Display the search history page."""
    st.title("Search History")
    st.caption("Previous journal searches")

    history_service = get_history_service()

    # Get history entries
    entries = history_service.get_history(limit=20)

    if not entries:
        st.markdown("""
        <div class="empty-state">
            <h2 class="empty-state-title">No Search History</h2>
            <p class="empty-state-desc">
                Your search history will appear here after you perform journal recommendations.
                Each entry stores your research query and the resulting journal recommendations.
            </p>
        </div>
        """, unsafe_allow_html=True)
        return

    st.markdown(f"**{len(entries)} previous searches**")
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # Display each entry
    for entry in entries:
        with st.expander(
            f"#{entry['id']} - {format_time_ago(entry['timestamp'])}",
            expanded=False,
        ):
            # Query info
            col1, col2 = st.columns([2, 1])

            with col1:
                query = entry.get("query", {})
                if query:
                    query_parts = []
                    if query.get("title"):
                        query_parts.append(f"Title: {query['title'][:60]}...")
                    if query.get("abstract"):
                        abstract_preview = query['abstract'][:80] + "..." if len(query['abstract']) > 80 else query['abstract']
                        query_parts.append(f"Abstract: {abstract_preview}")
                    if query.get("keywords"):
                        query_parts.append(f"Keywords: {', '.join(query['keywords'][:5])}")

                    if query_parts:
                        st.markdown("**Query:**")
                        st.caption(" | ".join(query_parts))

            with col2:
                st.markdown(f"**Results:** {entry.get('actual_results_count', 0)} journals")
                st.markdown(f"**Time:** {entry.get('formatted_time', 'Unknown')}")

            # Result summaries
            results = entry.get("results", [])
            if results:
                st.markdown("**Recommended Journals:**")
                for r in results[:5]:  # Show top 5
                    st.caption(f"{r['rank']}. {r['journal_title']} "
                              f"(Similarity: {r.get('similarity_score', 0):.2f})")
            else:
                st.caption("No results stored for this entry")

            # Action buttons
            col_a, col_b = st.columns(2)
            with col_a:
                if st.button("Re-run Query", key=f"re-run-{entry['id']}", use_container_width=True):
                    query = entry.get("query", {})
                    st.session_state.current_query = query
                    st.rerun()

            with col_b:
                if st.button("Delete", key=f"del-{entry['id']}", use_container_width=True):
                    history_service.delete_entry(entry['id'])
                    st.rerun()


def show_about_page():
    """Display the about/methodology page."""
    st.title("About SUKUNA AI")
    st.caption("Methodology and System Overview")

    # Tabs for different sections
    tab1, tab2, tab3, tab4 = st.tabs([
        "Recommendation Pipeline",
        "TF-IDF Explanation",
        "Cosine Similarity",
        "Dataset Source"
    ])

    with tab1:
        st.subheader("Recommendation Pipeline")
        st.markdown("""
        1. **Text Combination**: Journal name, subjects, keywords, description, and aims/scope
           are combined into a single searchable text field
        2. **Preprocessing**: Text is lowercased, punctuation removed, stopwords filtered,
           and stemming/lemmatization applied
        3. **TF-IDF Vectorization**: The combined text is converted to TF-IDF vectors,
           representing term importance across the journal corpus
        4. **Query Transformation**: User research input (title, abstract, keywords) is
           transformed using the same TF-IDF vectorizer
        5. **Cosine Similarity**: Cosine similarity is calculated between the query vector
           and each journal vector, measuring textual relevance
        6. **Ranking**: Journals are sorted by similarity score, top N are returned
        """)

    with tab2:
        st.subheader("TF-IDF (Term Frequency-Inverse Document Frequency)")
        st.markdown("""
        TF-IDF represents each document (journal) as a vector where:
        - **Term Frequency (TF)**: How often a word appears in a journal's text
        - **Inverse Document Frequency (IDF)**: How rare a word is across all journals

        Words that are common in one journal but rare across the entire corpus
        receive high TF-IDF scores, making them highly discriminative for
        distinguishing between different subject areas.

        SUKUNA AI uses TF-IDF with unigrams and bigrams to capture both
        individual terms and meaningful phrases.
        """)

    with tab3:
        st.subheader("Cosine Similarity")
        st.markdown("""
        Cosine similarity measures the cosine of the angle between two vectors,
        ranging from 0 (completely dissimilar) to 1 (identical direction).

        In SUKUNA AI:
        - The research query vector is compared against each journal vector
        - A score of 1 means the research content matches the journal's
          textual content almost exactly
        - A score near 0 means little to no textual overlap

        **Important**: The similarity score represents textual relevance,
        NOT probability of paper acceptance or journal quality.
        """)

    with tab4:
        st.subheader("Dataset Source")
        st.markdown("""
        SUKUNA AI uses the **Directory of Open Access Journals (DOAJ)** as
        its primary journal metadata source.

        - **Official CSV**: https://doaj.org/csv
        - **Documentation**: https://doaj.org/docs/journal-csv

        The dataset contains journal metadata including:
        - Journal title and ISSN
        - Publisher information
        - Subject categories and keywords
        - Description/aims and scope
        - Website URLs
        - Open access status

        **Data Processing**:
        - Raw CSV is loaded and cleaned
        - Missing values are handled appropriately
        - Duplicate records are removed
        - Text fields are normalized
        - Processed data is saved as Parquet for fast loading
        """)


if __name__ == "__main__":
    main()