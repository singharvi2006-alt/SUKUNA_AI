"""
SUKUNA AI - Smart Academic Journal Recommendation System
Main Streamlit Application Entry Point.

This is the primary interface for the SUKUNA AI application,
providing journal recommendations based on research paper content.
"""

import dataclasses
import textwrap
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
from src.recommender import TFIDFRecommender, RecommendationConfig, RecommendationResult
from src.services.journal_service import JournalService, get_journal_service
from src.services.history_service import HistoryService, get_history_service
from src.services.api_integration_service import (
    APIIntegrationService,
    ExternalJournalResult,
)
from src.services.groq_service import GroqService, get_groq_service, is_groq_available
from src.pdf_processor import (
    process_uploaded_pdf,
    build_recommendation_query,
    validate_pdf,
    extract_text_from_pdf,
    extract_metadata,
    PDFValidationResult,
    PaperMetadata,
)
from src.utils import (
    init_session_state, add_to_history, clear_history,
    get_history_entries, display_dataset_stats, display_journal_card,
    format_issn, format_subjects, get_available_datasets,
    export_results_csv, get_theme_colors, truncate_text,
    format_time_ago,
)
from src.seo import seo_bootstrap_html
from src.services.analytics_service import track_page_view, track_event

# Page configuration
# Note: page_icon points to a real favicon file; the emoji APP_ICON is still
# used in the sidebar brand mark for visual continuity.
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="assets/images/favicon.png",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Theme colors
THEME_COLORS = get_theme_colors()

# Custom CSS for premium Deep Ocean & Gold theme
st.markdown(f"""
    <style>
    /* ===== Theme CSS variables (Deep Ocean & Gold) ===== */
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
        --secondary-light: rgba(209, 166, 74, 0.10);
        --border: {THEME_COLORS['border']};
        --border-soft: rgba(107, 128, 144, 0.25);
        --success: {THEME_COLORS['success']};
        --warning: {THEME_COLORS['warning']};
        --error: {THEME_COLORS['error']};
        --radius: 16px;
        --radius-sm: 10px;
        --shadow: 0 4px 20px rgba(9, 45, 59, 0.06);
        --shadow-hover: 0 12px 36px rgba(9, 45, 59, 0.10);
        --transition: 200ms cubic-bezier(0.16, 1, 0.3, 1);
        --hero-bg: {THEME_COLORS['hero_bg']};
    }}

    /* ===== Streamlit chrome: keep header visible for sidebar toggle ===== */
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}

    /* ===== Base layout ===== */
    .stApp {{
        background: var(--bg-primary);
    }}
    .block-container {{
        padding-top: 2rem;
        padding-bottom: 4rem;
        max-width: 1200px;
    }}

    /* ===== Typography ===== */
    h1, h2, h3, h4, h5, h6 {{
        color: var(--text-primary);
        font-weight: 700;
        letter-spacing: -0.25px;
        line-height: 1.3;
        margin-top: 0;
    }}
    h1 {{ font-size: clamp(2rem, 5vw, 3rem); margin-bottom: 0.75rem; }}
    h2 {{ font-size: clamp(1.5rem, 3vw, 2rem); margin-bottom: 0.75rem; }}
    h3 {{ font-size: clamp(1.25rem, 2.5vw, 1.5rem); margin-bottom: 0.5rem; }}
    p {{
        color: var(--text-secondary);
        line-height: 1.6;
        margin: 0 0 1rem 0;
    }}
    .lead {{
        font-size: 1.25rem;
        color: var(--text-secondary);
        line-height: 1.7;
        max-width: 640px;
    }}
    .text-muted {{
        color: var(--text-muted);
        font-size: 0.875rem;
    }}
    .small-label {{
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--text-muted);
        margin-bottom: 0.25rem;
        display: block;
    }}

    /* ===== Skip to content link (accessibility) ===== */
    a#skip-to-content-link {{
        position: fixed;
        left: -9999px;
        top: auto;
        width: 1px;
        height: 1px;
        overflow: hidden;
        z-index: -1;
    }}
    #skip-to-content-link:focus {{
        position: fixed;
        left: 50%;
        top: 20px;
        transform: translateX(-50%);
        padding: 0.5rem 1rem;
        background: var(--primary);
        color: var(--bg-tertiary);
        z-index: 1000;
        border-radius: var(--radius-sm);
        font-size: 1rem;
        text-decoration: none;
    }}
    #skip-to-content-link:focus-visible {{
        left: 20px;
        top: 20px;
        width: auto;
    }}

    /* ===== Focus indicators (keyboard navigation) ===== */
    a:focus-visible,
    button:focus-visible,
    input:focus-visible,
    textarea:focus-visible,
    select:focus-visible {{
        outline: 2px solid var(--primary-light);
        outline-offset: 2px;
    }}
    .stTextInput > div > div > input:focus-visible,
    .stTextArea > div > div > textarea:focus-visible {{
        border-color: var(--primary-light);
        box-shadow: 0 0 0 3px rgba(9, 45, 59, 0.15);
    }}
    .stSelectbox > div > div:focus-visible {{
        border-color: var(--primary-light);
        box-shadow: 0 0 0 3px rgba(9, 45, 59, 0.15);
    }}
    .stButton > button:focus-visible {{
        outline: 2px solid var(--primary-light);
        outline-offset: 2px;
    }}
    .stCheckbox > label:focus-visible,
    .stRadio > label:focus-visible {{
        outline: 2px solid var(--primary-light);
        outline-offset: 2px;
    }}
    .stTabs [data-baseweb="tab-list"] button:focus-visible {{
        background: var(--bg-tertiary);
        color: var(--primary);
        border-bottom: 2px solid var(--primary);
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
    section[data-testid="stSidebar"] .stCaption {{
        color: var(--surface) !important;
        opacity: 0.9;
    }}
    section[data-testid="stSidebar"] input,
    section[data-testid="stSidebar"] textarea {{
        background: rgba(255, 255, 255, 0.04) !important;
        color: var(--text-primary) !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
    }}
    section[data-testid="stSidebar"] .stButton > button {{
        background: rgba(255, 255, 255, 0.06);
        color: var(--bg-tertiary);
        border: 1px solid rgba(255, 255, 255, 0.12);
    }}
    section[data-testid="stSidebar"] .stButton > button:hover {{
        background: var(--primary-light);
        border-color: var(--secondary);
        color: var(--secondary);
    }}

    /* ===== Website link buttons (gold, larger, bold, hover underline) ===== */
    button[data-testid="stLinkButton"] {{
        font-size: 1rem !important;
        font-weight: 700 !important;
        color: var(--primary) !important;
        text-decoration: none !important;
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 0 !important;
        margin: 0 !important;
    }}
    button[data-testid="stLinkButton"]:hover {{
        color: var(--primary-light) !important;
        text-decoration: underline !important;
    }}
    button[data-testid="stLinkButton"] a {{
        font-size: 1rem !important;
        font-weight: 700 !important;
        color: var(--primary) !important;
        text-decoration: none !important;
    }}
    button[data-testid="stLinkButton"] a:hover {{
        color: var(--primary-light) !important;
        text-decoration: underline !important;
    }}

    .sidebar-brand {{
        padding: 1.75rem 1.25rem 1.25rem 1.25rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        margin-bottom: 0;
    }}
    .sidebar-brand .brand-link {{
        display: flex;
        align-items: center;
        gap: 0.625rem;
        text-decoration: none;
        font-weight: 800;
        font-size: 1.375rem;
        color: var(--bg-tertiary) !important;
    }}
    .sidebar-brand .brand-mark {{
        color: var(--secondary);
    }}
    .sidebar-brand .brand-desc {{
        font-size: 0.7rem;
        color: var(--surface);
        margin-top: 0.375rem;
        display: block;
        letter-spacing: 0.05em;
    }}

    /* ===== Hero Section ===== */
    .hero {{
        position: relative;
        background: var(--hero-bg, #171A18);
        border: 1px solid var(--border);
        border-radius: var(--radius);
        padding: 4rem 3rem;
        margin-bottom: 2.5rem;
        overflow: hidden;
        color: var(--bg-tertiary);
    }}
    .hero::before {{
        content: "";
        position: absolute;
        top: -50%;
        right: -10%;
        width: 600px;
        height: 600px;
        background: radial-gradient(circle, rgba(209, 166, 74, 0.10) 0%, transparent 70%);
        border-radius: 50%;
        pointer-events: none;
    }}
    .hero-content {{
        position: relative;
        z-index: 1;
        max-width: 1040px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 3rem;
    }}
    .hero-title {{
        font-size: clamp(2.25rem, 6vw, 4rem);
        font-weight: 800;
        color: var(--bg-tertiary);
        margin: 0 0 1rem 0;
        line-height: 1.1;
        letter-spacing: -1px;
    }}
    .hero-title .brand-gold {{
        color: var(--secondary);
    }}
    .hero-tagline {{
        font-size: clamp(1.25rem, 3vw, 1.75rem);
        font-weight: 700;
        color: var(--surface);
        margin: 0 0 1rem 0;
        line-height: 1.4;
    }}
    .hero-desc {{
        font-size: clamp(1rem, 2vw, 1.25rem);
        color: rgba(255, 255, 255, 0.9);
        margin: 0 0 1.75rem 0;
        line-height: 1.7;
        max-width: 560px;
    }}

    /* ===== Section headers ===== */
    .section-header {{
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin: 3rem 0 1.5rem 0;
    }}
    .section-header::before {{
        content: "";
        flex: 1;
        height: 1px;
        background: var(--border-soft);
    }}
    .section-header h2,
    .section-header h3 {{
        margin: 0;
        font-size: 1.375rem;
        white-space: nowrap;
    }}
    .section-header::after {{
        content: "";
        flex: 1;
        height: 1px;
        background: var(--border-soft);
    }}


    /* ===== Hero 3D illustration: one vertical journal panel ===== */
    @keyframes hero-float {{
        0%, 100% {{ transform: translateY(0) rotateZ(0deg); }}
        50% {{ transform: translateY(-8px) rotateZ(0.4deg); }}
    }}
    .journal-illustration {{
        animation: hero-float 7s ease-in-out infinite;
        will-change: transform;
    }}
    .hero-journal-3d {{
        perspective: 1200px;
        width: 100%;
    }}
    .journal-portrait {{
        position: relative;
        width: 100%;
        min-height: 460px;
        display: flex;
        flex-direction: column;
        padding: 1.5rem 1.35rem 1.25rem;
        border-radius: 22px;
        overflow: hidden;
        transform: rotateY(-8deg) rotateX(4deg) rotateZ(-0.6deg);
        transform-style: preserve-3d;
        background: linear-gradient(160deg, rgba(47,118,85,0.96) 0%, rgba(23,26,24,0.98) 55%, rgba(34,42,35,0.99) 100%);
        border: 1px solid rgba(201,168,106,0.55);
        box-shadow:
            0 0 0 1px rgba(201,168,106,0.14),
            inset 0 1px 0 rgba(255,255,255,0.14),
            inset 0 0 46px rgba(201,168,106,0.10),
            0 30px 60px rgba(0,0,0,0.45),
            0 12px 26px rgba(0,0,0,0.35);
        backdrop-filter: blur(14px) saturate(120%);
        transition: transform 350ms cubic-bezier(0.16,1,0.3,1), box-shadow 350ms cubic-bezier(0.16,1,0.3,1);
    }}
    .journal-portrait::before {{
        content: "";
        position: absolute;
        inset: 0;
        background: linear-gradient(115deg, transparent 28%, rgba(201,168,106,0.16) 44%, transparent 60%);
        pointer-events: none;
    }}
    .journal-portrait::after {{
        content: "";
        position: absolute;
        top: 0;
        left: 12%;
        right: 12%;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(217,185,138,0.75), transparent);
        pointer-events: none;
    }}
    .journal-portrait:hover {{
        transform: rotateY(-12deg) rotateX(6deg) rotateZ(-1deg) translateZ(24px);
        box-shadow:
            0 0 0 1px rgba(201,168,106,0.22),
            inset 0 1px 0 rgba(255,255,255,0.18),
            inset 0 0 56px rgba(201,168,106,0.14),
            0 36px 72px rgba(0,0,0,0.5),
            0 16px 32px rgba(0,0,0,0.4);
    }}
    .journal-portrait-header {{
        position: relative;
        z-index: 1;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
        margin-bottom: 0.65rem;
    }}
    .journal-portrait-kicker {{
        font-size: 0.62rem;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        font-weight: 700;
        color: var(--primary-light);
    }}
    .journal-portrait-badge {{
        font-size: 0.6rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        font-weight: 700;
        color: var(--primary);
        border: 1px solid rgba(201,168,106,0.55);
        border-radius: 999px;
        padding: 0.2rem 0.55rem;
        background: rgba(201,168,106,0.10);
        white-space: nowrap;
    }}
    .journal-portrait-title {{
        position: relative;
        z-index: 1;
        font-size: 1.15rem;
        line-height: 1.3;
        font-weight: 800;
        color: var(--text-primary);
        margin: 0 0 0.85rem 0;
    }}
    .journal-feature-list {{
        position: relative;
        z-index: 1;
        list-style: none;
        margin: 0;
        padding: 0;
        display: flex;
        flex-direction: column;
        gap: 0.55rem;
    }}
    .journal-feature {{
        display: flex;
        align-items: flex-start;
        gap: 0.6rem;
        padding: 0.55rem 0.6rem;
        border-radius: 12px;
        background: rgba(255,255,255,0.035);
        border: 1px solid rgba(201,168,106,0.16);
        transition: background 200ms ease, border-color 200ms ease, transform 200ms ease;
    }}
    .journal-feature:hover {{
        background: rgba(201,168,106,0.10);
        border-color: rgba(201,168,106,0.42);
        transform: translateY(-1px);
    }}
    .journal-feature-index {{
        flex: 0 0 auto;
        font-size: 0.62rem;
        font-weight: 800;
        letter-spacing: 0.06em;
        color: var(--primary);
        background: rgba(201,168,106,0.12);
        border: 1px solid rgba(201,168,106,0.35);
        border-radius: 8px;
        padding: 0.22rem 0.35rem;
        line-height: 1;
        margin-top: 0.1rem;
    }}
    .journal-feature-icon {{
        flex: 0 0 auto;
        width: 26px;
        height: 26px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 8px;
        color: var(--primary-light);
        background: rgba(201,168,106,0.10);
        border: 1px solid rgba(201,168,106,0.25);
    }}
    .journal-feature-icon svg {{
        width: 15px;
        height: 15px;
        display: block;
    }}
    .journal-feature-body {{
        min-width: 0;
    }}
    .journal-feature-title {{
        display: block;
        font-size: 0.8rem;
        font-weight: 700;
        color: var(--text-primary);
        line-height: 1.3;
        margin: 0 0 0.15rem 0;
    }}
    .journal-feature-desc {{
        display: block;
        font-size: 0.7rem;
        line-height: 1.4;
        color: var(--text-secondary);
        margin: 0;
    }}
    .journal-portrait-footer {{
        position: relative;
        z-index: 1;
        margin-top: auto;
        padding-top: 0.85rem;
        border-top: 1px solid rgba(201,168,106,0.22);
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        font-size: 0.58rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        font-weight: 700;
        color: var(--text-muted);
    }}
    .journal-portrait-footer .gold-dot {{
        color: var(--primary);
    }}
    @media (prefers-reduced-motion: reduce) {{
        .journal-illustration {{
            animation: none;
        }}
        .journal-portrait {{
            transform: none;
        }}
    }}
    /* ===== Hero layout: text left, illustration right ===== */
    .hero-left {{
        flex: 1 1 auto;
        min-width: 0;
    }}
    .hero-right {{
        flex: 0 0 340px;
        width: 340px;
        display: flex;
        justify-content: flex-end;
    }}
    @media (max-width: 1100px) {{
        .hero-content {{
            gap: 2rem;
        }}
        .hero-right {{
            flex-basis: 310px;
            width: 310px;
        }}
    }}
    @media (max-width: 900px) {{
        .hero-content {{
            flex-direction: column;
            align-items: stretch;
            gap: 2rem;
        }}
        .hero-right {{
            width: 100%;
            max-width: 340px;
            margin: 0 auto;
        }}
        .journal-portrait {{
            min-height: 0;
        }}
    }}    /* ===== Journal card (premium) ===== */
    .journal-card {{
        background: var(--bg-tertiary);
        border: 1px solid var(--border-soft);
        border-radius: var(--radius);
        padding: 1.5rem;
        margin: 1rem 0;
        transition: transform var(--transition), border-color var(--transition), box-shadow var(--transition);
        height: 100%;
        display: flex;
        flex-direction: column;
    }}
    .journal-card:hover {{
        transform: translateY(-2px);
        border-color: var(--primary-light);
        box-shadow: var(--shadow-hover);
    }}
    .journal-card .card-head {{
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 1rem;
        margin-bottom: 0.75rem;
    }}
    .journal-card h4 {{
        color: var(--text-primary);
        font-size: 1.125rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
        line-height: 1.35;
        min-height: 2.7rem;
    }}
    .journal-card .card-desc {{
        color: var(--text-secondary);
        font-size: 0.9375rem;
        line-height: 1.55;
        margin: 0 0 1rem 0;
        flex: 1;
    }}
    .journal-card .card-meta {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: auto;
        padding-top: 0.75rem;
        border-top: 1px solid var(--border-soft);
        font-size: 0.8125rem;
        color: var(--text-muted);
    }}
    .journal-card .meta-item {{
        display: flex;
        align-items: center;
        gap: 0.375rem;
    }}

    /* ===== Similarity badge ===== */
    .similarity-badge {{
        display: inline-flex;
        align-items: center;
        padding: 0.375rem 0.875rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.75rem;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        white-space: nowrap;
    }}
    .badge-very-high {{ background: var(--success); color: var(--bg-tertiary); }}
    .badge-high {{ background: var(--primary-light); color: var(--bg-tertiary); }}
    .badge-moderate {{ background: var(--secondary-light); color: var(--text-primary); border: 1px solid var(--secondary); }}
    .badge-low {{ background: rgba(107, 128, 144, 0.12); color: var(--text-muted); }}
    .badge-verylow {{ background: rgba(107, 128, 144, 0.08); color: var(--text-muted); }}

    /* ===== Buttons ===== */
    .stButton > button {{
        border-radius: var(--radius-sm);
        border: 1px solid transparent;
        background: var(--primary);
        color: var(--bg-tertiary);
        font-weight: 600;
        font-size: 0.9375rem;
        transition: background var(--transition), border-color var(--transition), transform var(--transition);
        padding: 0.6875rem 1.5rem;
        min-height: 44px;
    }}
    .stButton > button:hover {{
        background: var(--primary-light);
        border-color: var(--primary-light);
    }}
    .stButton > button:active {{
        transform: translateY(0);
    }}
    .stButton > button[kind="primary"] {{
        background: var(--secondary);
        color: var(--text-primary);
        border-color: transparent;
    }}
    .stButton > button[kind="primary"]:hover {{
        background: #e2b963;
        border-color: #e2b963;
        color: var(--text-primary);
    }}
    .btn-ghost {{
        background: transparent;
        border: 1px solid var(--border-soft);
        color: var(--text-primary);
    }}
    .btn-ghost:hover {{
        background: var(--bg-secondary);
        border-color: var(--border);
    }}

    /* ===== Inputs ===== */
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea,
    .stSelectbox > div > div {{
        background: var(--bg-tertiary);
        border: 1px solid var(--border-soft);
        border-radius: var(--radius-sm);
        color: var(--text-primary);
        transition: border-color var(--transition), box-shadow var(--transition);
    }}
    .stTextInput > div > div > input:hover,
    .stTextArea > div > div > textarea:hover,
    .stSelectbox > div > div:hover {{
        border-color: var(--border);
    }}
    .stTextInput > div > div > input::placeholder,
    .stTextArea > div > div > textarea::placeholder {{
        color: var(--text-muted);
        opacity: 0.7;
    }}

    .stSlider > div[data-baseweb="slider"] {{
        padding-top: 1rem;
    }}

    /* ===== Metrics / stat cards ===== */
    .stMetric {{
        background: var(--bg-secondary);
        border: 1px solid var(--border-soft);
        border-radius: var(--radius);
        padding: 1.5rem;
        transition: border-color var(--transition);
    }}
    .stMetric:hover {{
        border-color: var(--border);
    }}
    .stMetric > label {{
        color: var(--text-muted) !important;
        font-weight: 600;
        font-size: 0.8125rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }}
    .stMetric > div > div > div {{
        color: var(--primary) !important;
        font-weight: 800;
        font-size: 2rem;
    }}

    /* ===== Tabs ===== */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 0;
        border-bottom: 1px solid var(--border-soft);
        margin-bottom: 2rem;
    }}
    .stTabs [data-baseweb="tab-list"] button {{
        background: transparent;
        border: none;
        border-bottom: 2px solid transparent;
        border-radius: 0;
        color: var(--text-muted);
        font-weight: 600;
        font-size: 0.9375rem;
        padding: 0.75rem 1.5rem;
        margin-bottom: -1px;
        transition: color var(--transition), border-color var(--transition);
    }}
    .stTabs [data-baseweb="tab-list"] button:hover {{
        color: var(--primary);
        background: transparent;
    }}
    .stTabs [data-baseweb="tab-list"] button[data-baseweb="tab"][aria-selected="true"] {{
        color: var(--primary);
        border-bottom: 2px solid var(--primary);
        background: transparent;
    }}

    /* ===== Alerts ===== */
    .stSuccess,
    .stError,
    .stWarning,
    .stInfo {{
        border-radius: var(--radius-sm);
        border: 1px solid;
        padding: 1rem 1.25rem;
        font-size: 0.9375rem;
        line-height: 1.5;
        margin: 1rem 0;
    }}
    .stSuccess {{
        background: rgba(20, 80, 100, 0.06);
        border-color: var(--success);
        color: var(--text-primary);
    }}
    .stError {{
        background: rgba(196, 69, 42, 0.06);
        border-color: var(--error);
        color: var(--text-primary);
    }}
    .stWarning {{
        background: rgba(209, 166, 74, 0.06);
        border-color: var(--warning);
        color: var(--text-primary);
    }}
    .stInfo {{
        background: rgba(9, 45, 59, 0.04);
        border-color: var(--border-soft);
        color: var(--text-primary);
    }}

    /* ===== Download buttons ===== */
    .stDownloadButton > button {{
        background: var(--secondary);
        color: var(--text-primary);
        border: none;
        border-radius: var(--radius-sm);
        font-weight: 600;
        font-size: 0.9375rem;
        min-height: 44px;
        transition: background var(--transition);
    }}
    .stDownloadButton > button:hover {{
        background: #e2b963;
    }}

    /* ===== Empty state ===== */
    .empty-state {{
        text-align: center;
        padding: 5rem 2rem;
        background: var(--bg-secondary);
        border: 1px solid var(--border-soft);
        border-radius: var(--radius);
        margin: 2.5rem 0;
    }}
    .empty-state-title {{
        color: var(--text-primary);
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0.5rem 0 0.5rem 0;
    }}
    .empty-state-desc {{
        color: var(--text-muted);
        font-size: 1rem;
        margin: 0 0 1.5rem 0;
        line-height: 1.6;
        max-width: 480px;
        margin-left: auto;
        margin-right: auto;
    }}

    /* ===== Loading ===== */
    .loading-container {{
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        padding: 4rem 2rem;
        text-align: center;
    }}
    .loading-spinner {{
        width: 48px;
        height: 48px;
        border: 4px solid var(--border-soft);
        border-top: 4px solid var(--primary);
        border-radius: 50%;
        animation: spin 0.8s linear infinite;
        margin-bottom: 1rem;
    }}
    @keyframes spin {{
        to {{ transform: rotate(360deg); }}
    }}
    .loading-text {{
        color: var(--text-secondary);
        font-weight: 500;
    }}

    /* ===== Feature items ===== */
    .feature-item {{
        background: var(--bg-secondary);
        border: 1px solid var(--border-soft);
        border-radius: var(--radius);
        padding: 1.75rem;
        margin-bottom: 1rem;
        height: 100%;
        transition: border-color var(--transition);
    }}
    .feature-item:hover {{
        border-color: var(--border);
    }}
    .feature-title {{
        color: var(--primary);
        font-size: 1.125rem;
        font-weight: 700;
        margin: 0 0 0.5rem 0;
    }}
    .feature-desc {{
        color: var(--text-muted);
        font-size: 0.9375rem;
        line-height: 1.55;
        margin: 0;
    }}

    /* ===== Divider ===== */
    .section-divider {{
        border: none;
        height: 1px;
        background: var(--border-soft);
        margin: 3rem 0;
    }}

    /* ===== Tables ===== */
    .data-table {{
        width: 100%;
        border-collapse: separate;
        border-spacing: 0;
        background: var(--bg-tertiary);
        border: 1px solid var(--border-soft);
        border-radius: var(--radius);
        overflow: hidden;
        margin: 1rem 0;
    }}
    .data-table th {{
        background: var(--bg-secondary);
        color: var(--text-muted);
        font-weight: 600;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        text-align: left;
        padding: 0.875rem 1rem;
        border-bottom: 1px solid var(--border-soft);
    }}
    .data-table td {{
        color: var(--text-primary);
        font-size: 0.9375rem;
        padding: 0.875rem 1rem;
        border-bottom: 1px solid var(--border-soft);
        vertical-align: middle;
    }}
    .data-table tr:last-child td {{
        border-bottom: none;
    }}
    .data-table tr:hover td {{
        background: rgba(209, 166, 74, 0.04);
    }}

    /* ===== Footer ===== */
    .footer {{
        border-top: 1px solid var(--border-soft);
        margin-top: 4rem;
        padding: 3rem 0 2rem 0;
        color: var(--text-muted);
        font-size: 0.875rem;
        text-align: center;
    }}
    .footer a {{
        color: var(--primary);
        text-decoration: none;
    }}
    .footer a:hover {{
        color: var(--secondary);
        text-decoration: underline;
    }}
    .footer .footer-links {{
        display: flex;
        justify-content: center;
        gap: 2.5rem;
        margin-bottom: 1.5rem;
        flex-wrap: wrap;
    }}

    /* ===== Motion reduction ===== */
    @media (prefers-reduced-motion: reduce) {{
        *,
        *::before,
        *::after {{
            animation-duration: 0.01ms !important;
            animation-iteration-count: 1 !important;
            transition-duration: 0.01ms !important;
            scroll-behavior: auto !important;
        }}
    }}

    /* ===== Mobile responsiveness ===== */
    @media (max-width: 768px) {{
        .hero {{
            padding: 2.5rem 1.5rem;
            border-radius: 16px;
        }}
        .hero-title {{
            font-size: 2.25rem;
        }}
        .hero-tagline {{
            font-size: 1.375rem;
        }}
        .hero-desc {{
            font-size: 1rem;
        }}
        .journal-card {{
            padding: 1.25rem;
        }}
        .hero-content {{
            gap: 1.75rem;
        }}
        .hero-right {{
            max-width: 100%;
        }}
        .journal-portrait {{
            padding: 1.25rem 1.1rem 1.1rem;
        }}
        .journal-feature-desc {{
            font-size: 0.75rem;
        }}
        .journal-feature-title {{
            font-size: 0.85rem;
        }}
        .stMetric > div > div > div {{
            font-size: 1.5rem;
        }}
        section[data-testid="stSidebar"] {{
            width: 260px !important;
        }}
        .block-container {{
            padding-left: 1rem;
            padding-right: 1rem;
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

    # Skip to content link - visible when focused
    st.markdown("""
    <a href="javascript:void(0)" id="skip-to-content-link" style="
        position: fixed;
        left: -999px;
        top: auto;
        width: 1px;
        height: 1px;
        overflow: hidden;
        padding: 0;
        z-index: -1;
    " aria-label="Skip to main content"></a>
    <style>
    #skip-to-content-link:focus {
        position: fixed;
        left: 50%;
        top: 20px;
        transform: translateX(-50%);
        width: 280px;
        padding: 0.5rem 1rem;
        background: var(--primary);
        color: var(--bg-tertiary);
        z-index: 1000;
        border-radius: 8px;
        font-size: 1rem;
    }
    #skip-to-content-link:focus-visible {
        left: 20px;
        top: 20px;
        width: auto;
    }
    </style>
    """, unsafe_allow_html=True)

    # SEO: inject meta description, Open Graph / Twitter Card tags and a
    # per-page document.title update. Uses the persisted navigation value so
    # the tab title reflects the active logical page on every rerun.
    _seo_active_page = st.session_state.get("main_navigation", "Home")
    st.markdown(seo_bootstrap_html(_seo_active_page), unsafe_allow_html=True)

    # Consent banner
    if not st.session_state.get("consent_given"):
        show_consent_banner()

    # Sidebar navigation pages
    page = st.sidebar.radio(
        "Navigation",
        ["Home", "Journal Finder", "Research Paper Upload", "Search History", "About",
         "Privacy", "Terms", "Cookies"],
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
    elif page == "Research Paper Upload":
        show_research_paper_upload(journal_df)
    elif page == "Privacy":
        show_privacy_page()
    elif page == "Terms":
        show_terms_page()
    elif page == "Cookies":
        show_cookie_page()

    # Privacy-conscious, consent-gated analytics (no PII, local only).
    # No-op when the user has not consented or has declined analytics.
    try:
        track_page_view(page, st.session_state)
    except Exception:
        pass

    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div class="footer">
            <div class="footer-links">
                <a href="#" onclick="window.location.reload(); return false;">Home</a>
                <a href="#" onclick="window.location.reload(); return false;">Journal Finder</a>
                <a href="#" onclick="window.location.reload(); return false;">Search History</a>
                <a href="#" onclick="window.location.reload(); return false;">Research Paper Upload</a>
                <a href="#" onclick="window.location.reload(); return false;">About</a>
                <a href="#" onclick="window.location.reload(); return false;">Privacy</a>
                <a href="#" onclick="window.location.reload(); return false;">Terms</a>
                <a href="#" onclick="window.location.reload(); return false;">Cookies</a>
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


def show_consent_banner():
    """Display the privacy consent banner."""
    from pages.privacy import show_privacy_page
    from pages.terms import show_terms_page
    from pages.cookie import show_cookie_page

    st.markdown("""
    <div class="alert">
        <div style="display: flex; align-items: flex-start; gap: 0.75rem;">
            <div style="font-size: 1.25rem;">🔒</div>
            <div>
                <div style="font-weight: 600; color: var(--text-primary); margin-bottom: 0.25rem;">
                    Privacy & Consent
                </div>
                <p style="color: var(--text-secondary); font-size: 0.9rem; line-height: 1.5; margin: 0 0 0.75rem 0;">
                    SUKUNA AI stores your search history locally on your device (SQLite).
                    We do not collect personal data or use tracking cookies.
                </p>
                <p style="color: var(--text-secondary); font-size: 0.85rem; margin: 0;">
                    Learn more in our
                    <a href="#" style="color: var(--primary); text-decoration: underline;">Privacy Policy</a>,
                    <a href="#" style="color: var(--primary); text-decoration: underline;">Terms of Service</a>, and
                    <a href="#" style="color: var(--primary); text-decoration: underline;">Cookie Policy</a>.
                </p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Accept & Continue", use_container_width=True, key="consent_accept", type="primary"):
            st.session_state.consent_given = True
            st.rerun()
    with col2:
        if st.button("Decline (local mode only)", use_container_width=True, key="consent_decline"):
            st.session_state.consent_given = True
            st.session_state.analytics_consent = False
            st.info("Analytics declined. You can still use all local features.")
            st.rerun()


def show_privacy_page():
    """Show the privacy policy page."""
    from pages.privacy import show_privacy_page as _show
    _show()


def show_terms_page():
    """Show the terms of service page."""
    from pages.terms import show_terms_page as _show
    _show()


def show_cookie_page():
    """Show the cookie policy page."""
    from pages.cookie import show_cookie_page as _show
    _show()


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
    # Hero section — two-column with 3D journal visual
    st.markdown(f"""
    <div class="hero">
        <div class="hero-content">
            <div class="hero-left">
                <h1 class="hero-title">{APP_TITLE}</h1>
                <p class="hero-tagline">Find the right journal for your research.</p>
                <p class="hero-desc">
                    Discover the most relevant academic journals for your research using TF-IDF
                    vectorization and cosine similarity on the DOAJ journal corpus. No black-box AI —
                    just transparent, text-based relevance scoring you can trust.
                </p>
            </div>
            <div class="hero-right">
                <div class="hero-journal-3d">
                    <div class="journal-illustration">
                        <div class="journal-portrait" role="group" aria-label="SUKUNA AI research paper intelligence panel">
                            <div class="journal-portrait-header">
                                <span class="journal-portrait-kicker">AI Paper Analysis</span>
                                <span class="journal-portrait-badge">DOAJ</span>
                            </div>
                            <div class="journal-portrait-title">Research Paper Intelligence</div>
                            <ul class="journal-feature-list">
                                <li class="journal-feature">
                                    <span class="journal-feature-index">01</span>
                                    <span class="journal-feature-icon" aria-hidden="true">
                                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><rect x="8" y="13" width="4" height="4" rx="1"/><path d="M1 14h4a2 2 0 0 0 2-2v-4"/></svg>
                                    </span>
                                    <div class="journal-feature-body">
                                        <span class="journal-feature-title">PDF Metadata Extraction</span>
                                        <span class="journal-feature-desc">Title, authors, abstract, keywords, and identifiers pulled from your uploaded paper.</span>
                                    </div>
                                </li>
                                <li class="journal-feature">
                                    <span class="journal-feature-index">02</span>
                                    <span class="journal-feature-icon" aria-hidden="true">
                                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/></svg>
                                    </span>
                                    <div class="journal-feature-body">
                                        <span class="journal-feature-title">AI Research Analysis</span>
                                        <span class="journal-feature-desc">Research domains, objectives, methodology, and key topics identified by AI.</span>
                                    </div>
                                </li>
                                <li class="journal-feature">
                                    <span class="journal-feature-index">03</span>
                                    <span class="journal-feature-icon" aria-hidden="true">
                                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 10v10h-8V10z"/><path d="M22 14h-4l-4-4 4-4h4"/></svg>
                                    </span>
                                    <div class="journal-feature-body">
                                        <span class="journal-feature-title">DOAJ Journal Matching</span>
                                        <span class="journal-feature-desc">Your research compared against the DOAJ dataset for candidate matches.</span>
                                    </div>
                                </li>
                                <li class="journal-feature">
                                    <span class="journal-feature-index">04</span>
                                    <span class="journal-feature-icon" aria-hidden="true">
                                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="M12 14l4-4 4 4M12 14l-4-4-4 4"/></svg>
                                    </span>
                                    <div class="journal-feature-body">
                                        <span class="journal-feature-title">Research Scope Alignment</span>
                                        <span class="journal-feature-desc">Compatibility and explainable relevance between your research and candidate journals.</span>
                                    </div>
                                </li>
                            </ul>
                            <div class="journal-portrait-footer">
                                <span class="gold-dot">●</span> Research → Analysis · Match
                            </div>
                        </div>
                    </div>
                </div>
            </div>
            </div>
        </div>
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

    # Dataset statistics
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    st.subheader("Dataset Overview")

    if journal_df is not None and not journal_df.empty:
        display_dataset_stats(journal_df)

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
    # Premium page header
    st.markdown("""
    <div class="section-header">
        <h1 class="section-title">Journal Finder</h1>
        <p class="section-desc">Discover relevant academic journals for your research</p>
    </div>
    """, unsafe_allow_html=True)

    # Check if dataset is loaded
    if journal_df is None or journal_df.empty:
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
        return

    # Input section
    st.markdown("### Research Input")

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
        st.markdown("### Filters")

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

        use_external = st.checkbox(
            "Augment with external sources",
            value=False,
            help="Also search OpenAlex and Crossref for journal metadata. "
                 "Results are labelled by source and deduplicated by ISSN.",
            key="use_external_sources",
        )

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

                if normalized_df.empty:
                    st.warning(
                        "No journals available for the selected subjects."
                    )
                    results = []
                else:
                    # Fit the recommender on the exact dataframe that is
                    # being searched (indices must stay aligned)
                    recommender.fit(normalized_df)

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

                # Consent-gated analytics (no-op without consent, no PII).
                track_event("journal_search", "Journal Finder", st.session_state)

                # Store results in session state
                st.session_state.current_results = results
                st.session_state.current_query = query_dict
                st.session_state.recommender_fitted = True

                # Optional external-source augmentation (OpenAlex + Crossref)
                st.session_state.current_external_results = []
                if use_external:
                    ext_query = " ".join(
                        p for p in [
                            research_title, research_abstract,
                            ", ".join(query_dict["keywords"] or []),
                        ] if p and p.strip()
                    ).strip()
                    if ext_query:
                        try:
                            svc = APIIntegrationService()
                            external = svc.search_external(
                                ext_query, per_page=min(n_recommendations, 20),
                            )
                            st.session_state.current_external_results = external
                        except Exception as e:
                            st.session_state.external_error = str(e)
                            logger = __import__("logging").getLogger(__name__)
                            logger.warning("External source search failed: %s", e)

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
            st.markdown("""
            <div class="empty-state">
                <h2 class="empty-state-title">No Meaningful Matches</h2>
                <p class="empty-state-desc">
                    Try adjusting your research input or filters, or upload a
                    different paper to find matching journals.
                </p>
            </div>
            """, unsafe_allow_html=True)
            if st.session_state.get("current_query"):
                st.caption(
                    "Previous query: " + " | ".join(
                        f"{k}: {v}" for k, v in st.session_state.current_query.items()
                        if v
                    )
                )

    # External source augmentation (OpenAlex + Crossref)
    external_results = st.session_state.get("current_external_results") or []
    if external_results:
        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
        st.subheader(f"External Sources ({len(external_results)})")
        st.caption(
            "Journals matched from OpenAlex and Crossref, deduplicated by ISSN. "
            "Source labels indicate the data provider; similarity scores are not "
            "computed for external entries (no fabricated metrics)."
        )
        for i, ext in enumerate(external_results, start=1):
            display_external_journal_card(ext, rank=i)

    if st.session_state.get("external_error"):
        st.markdown(f"""
        <div class="alert alert-warning" style="margin-top: 1rem;">
            <strong>External sources unavailable.</strong>
            This can happen when the APIs are rate-limited or unavailable.
            <span style="margin-top: 0.5rem; display: block; font-size: 0.85rem; opacity: 0.8;">
            Detail: {st.session_state['external_error']}</span>
        </div>
        """, unsafe_allow_html=True)


def display_external_journal_card(
    result: ExternalJournalResult,
    rank: int = 0,
) -> None:
    """Render an external (OpenAlex/Crossref) journal result as a premium card.

    Sanitizes all external fields before HTML interpolation and shows the
    source attribution label. No similarity score is shown for external
    entries because no local similarity is computed (no fabricated metrics).
    """
    from src.utils import html_escape, safe_href, normalize_url

    s_title = html_escape(result.title)
    s_desc = html_escape(truncate_text(result.description, 150)) if result.description else "N/A"
    s_publisher = html_escape(result.publisher) if result.publisher else "N/A"
    s_issn = html_escape(result.issn) if result.issn else "N/A"
    s_subjects = html_escape(format_subjects(result.subjects))
    s_website = safe_href(result.website)
    s_source = html_escape(result.source)

    theme = get_theme_colors()
    import textwrap
    website_url = normalize_url(result.website) if s_website else ""
    website_block = ""  # rendered via native st.link_button below for reliable navigation

    oa_label = "Open Access" if result.open_access else "Subscription" if result.open_access is False else "Access unknown"
    oa_color = theme["primary"] if result.open_access else theme["text_secondary"]

    # Build access fragment independently so it is fully dedented
    if result.website or result.open_access is not None:
        if result.open_access:
            # Polished emerald badge for Open Access
            oa_color = theme["secondary"]
            access_inside = textwrap.dedent(f"""
                <div class="oa-badge" style="
                    font-size: 0.875rem;
                    font-weight: 600;
                    display: inline-block;
                    padding: 0.25rem 0.6rem;
                    border-radius: 6px;
                    background: rgba(47, 118, 85, 0.15);
                    border: 1px solid rgba(47, 118, 85, 0.35);
                    color: {oa_color};
                ">
                    {oa_label}
                </div>
            """).strip()
        else:
            # Readable, visually polished Subscription text
            oa_color = theme["text_secondary"]
            access_inside = textwrap.dedent(f"""
                <div class="oa-badge" style="
                    font-size: 0.875rem;
                    font-weight: 500;
                    color: {oa_color};
                ">
                    {oa_label}
                </div>
            """).strip()
    else:
        access_inside = ""

    ext_card_html = textwrap.dedent(f"""
        <div class="external-card">
            <div class="external-card-head">
                <h4 class="external-card-title">{s_title}</h4>
                <div class="source-badge">Source: {s_source}</div>
            </div>
            <p class="external-card-desc">{s_desc}</p>

            <div class="external-card-meta">
                <span class="meta-label">Publisher:</span>
                <span class="meta-value">{s_publisher}</span>
                <span class="meta-label">ISSN:</span>
                <span class="meta-value">{s_issn}</span>
                <span class="meta-label">Subjects:</span>
                <span class="meta-value">{s_subjects}</span>
            </div>

            {website_block}

            {access_inside}
        </div>
    """)
    st.html(ext_card_html)
    if website_url:
        st.link_button("Website", website_url, type="tertiary")


def show_search_history():
    """Display the search history page."""
    st.markdown("""
    <div class="section-header">
        <h1 class="section-title">Search History</h1>
        <p class="section-desc">Previous journal searches</p>
    </div>
    """, unsafe_allow_html=True)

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


def show_research_paper_upload(journal_df: Optional[pd.DataFrame]):
    """Display the research paper upload page.

    Workflow:
      1. User uploads a PDF research paper.
      2. PDF is validated (extension, magic bytes, size, page count).
      3. Text is extracted (pypdf primary, PyMuPDF fallback).
      4. Metadata (title, abstract, keywords, ISSN) is extracted heuristically.
      5. User reviews/edits the extracted metadata.
      6. User clicks "Get Recommendations" to feed the metadata into the
         TF-IDF recommendation engine and view matching DOAJ journals.
    """
    # Premium page header
    st.markdown("""
    <div class="section-header">
        <h1 class="section-title">Research Paper Upload</h1>
        <p class="section-desc">Upload a research paper PDF to extract its metadata and get journal recommendations from the DOAJ corpus.</p>
    </div>
    """, unsafe_allow_html=True)

    if journal_df is None or journal_df.empty:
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
        return

    # Initialize upload workflow state
    if "upload_step" not in st.session_state:
        st.session_state.upload_step = "idle"  # idle -> validating -> extracted -> reviewed -> recommended
    if "uploaded_file_name" not in st.session_state:
        st.session_state.uploaded_file_name = None
    if "upload_validation" not in st.session_state:
        st.session_state.upload_validation = None
    if "upload_text" not in st.session_state:
        st.session_state.upload_text = None
    if "upload_metadata" not in st.session_state:
        st.session_state.upload_metadata = None
    if "upload_recommendations" not in st.session_state:
        st.session_state.upload_recommendations = None
    if "upload_query" not in st.session_state:
        st.session_state.upload_query = None

    # ---------- Step 1: File upload ----------
    st.markdown("### 1. Upload Your Research Paper")
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Upload a research paper PDF (max 25 MB, up to 200 pages). "
             "Text-based PDFs work best; scanned/image PDFs may not extract text.",
        key="research_paper_uploader",
    )

    reset_upload = False
    if uploaded_file is None:
        if st.session_state.uploaded_file_name is not None:
            reset_upload = True
        st.session_state.upload_step = "idle"
        st.session_state.uploaded_file_name = None
        st.session_state.upload_validation = None
        st.session_state.upload_text = None
        st.session_state.upload_metadata = None
        st.session_state.upload_recommendations = None
        st.session_state.upload_query = None
    elif uploaded_file.name != st.session_state.uploaded_file_name:
        reset_upload = True
        st.session_state.upload_step = "idle"
        st.session_state.uploaded_file_name = uploaded_file.name
        st.session_state.upload_validation = None
        st.session_state.upload_text = None
        st.session_state.upload_metadata = None
        st.session_state.upload_recommendations = None
        st.session_state.upload_query = None

    if reset_upload:
        st.rerun()

    if uploaded_file is None:
        st.info("Please upload a PDF research paper to begin.")
        return

    # ---------- Step 2: Validate ----------
    if st.session_state.upload_step == "idle":
        if st.button("Validate & Extract PDF", type="primary", use_container_width=True, key="btn_validate"):
            with st.spinner("Validating and extracting text from PDF..."):
                validation = validate_pdf(uploaded_file, uploaded_file.name)
                st.session_state.upload_validation = validation

                if validation.is_valid:
                    text, notes = extract_text_from_pdf(uploaded_file, uploaded_file.name)
                    st.session_state.upload_text = text

                    if text:
                        metadata = extract_metadata(text, uploaded_file.name)
                        st.session_state.upload_metadata = metadata
                        st.session_state.upload_step = "extracted"
                    else:
                        st.session_state.upload_metadata = PaperMetadata(source="uploaded_pdf")
                        st.session_state.upload_metadata.extraction_notes = [
                            "No extractable text found. The PDF may be scanned/image-based."
                        ]
                        st.session_state.upload_step = "validated"
                else:
                    st.session_state.upload_step = "invalid"

            st.rerun()

    # Show validation errors if invalid
    if st.session_state.upload_step == "invalid":
        validation = st.session_state.upload_validation
        st.markdown("""
        <div class="alert alert-error">
            <strong>PDF validation failed.</strong> Please fix the following issues:
        </div>
        """, unsafe_allow_html=True)
        for err in validation.errors:
            st.error(f"• {err}")
        if st.button("Upload a different file", key="btn_reupload"):
            st.session_state.upload_step = "idle"
            st.session_state.uploaded_file_name = None
            st.session_state.upload_validation = None
            st.rerun()
        return

    # Show validation result
    validation = st.session_state.upload_validation
    if validation:
        with st.expander("Validation details", expanded=False):
            st.caption(f"File: {validation.file_name}")
            st.caption(f"Size: {validation.file_size_bytes / 1024:.1f} KB")
            st.caption(f"Pages: {validation.page_count}")
            for w in validation.warnings:
                st.warning(w)

    # ---------- Step 3: Metadata review ----------
    if st.session_state.upload_step in ("validated", "extracted", "reviewed"):
        st.markdown("### 2. Review & Edit Extracted Metadata")
        st.caption(
            "Metadata is extracted heuristically from the PDF text. Review and edit "
            "the fields below before generating recommendations."
        )

        metadata = st.session_state.upload_metadata or PaperMetadata(source="uploaded_pdf")

        edit_title = st.text_input(
            "Paper Title",
            value=metadata.title or "",
            help="Edit the extracted title if needed.",
            key="edit_title",
        )
        edit_abstract = st.text_area(
            "Abstract",
            value=metadata.abstract or "",
            height=150,
            help="Edit the extracted abstract if needed.",
            key="edit_abstract",
        )
        edit_keywords = st.text_input(
            "Keywords (comma-separated)",
            value=", ".join(metadata.keywords) if metadata.keywords else "",
            help="Edit or add keywords separated by commas.",
            key="edit_keywords",
        )
        edit_issns = st.text_input(
            "ISSN (comma-separated, optional)",
            value=", ".join(metadata.issns) if metadata.issns else "",
            help="ISSNs found in the paper, if any.",
            key="edit_issns",
        )

        # Extraction notes
        if metadata.extraction_notes:
            with st.expander("Extraction notes", expanded=False):
                for note in metadata.extraction_notes:
                    st.caption(f"• {note}")

        # Text preview
        if st.session_state.upload_text:
            with st.expander("Extracted text preview (first 1000 chars)", expanded=False):
                st.text(st.session_state.upload_text[:1000])

        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("Get Journal Recommendations", type="primary", use_container_width=True, key="btn_recommend"):
                # Build updated metadata from form
                keywords_list = (
                    [k.strip() for k in edit_keywords.split(",") if k.strip()]
                    if edit_keywords else None
                )
                issns_list = (
                    [i.strip() for i in edit_issns.split(",") if i.strip()]
                    if edit_issns else None
                )

                updated_metadata = PaperMetadata(
                    title=edit_title.strip() or None,
                    abstract=edit_abstract.strip() or None,
                    keywords=keywords_list,
                    issns=issns_list,
                    source="uploaded_pdf",
                    confidence=metadata.confidence,
                )
                st.session_state.upload_metadata = updated_metadata
                st.session_state.upload_step = "reviewed"

                # Generate recommendations
                with st.spinner("Finding relevant journals for your paper..."):
                    try:
                        recommender = TFIDFRecommender()
                        service = get_journal_service()
                        normalized_df = service.normalize_for_recommendation(journal_df)

                        query_dict = build_recommendation_query(updated_metadata)
                        st.session_state.upload_query = query_dict

                        if normalized_df.empty:
                            st.warning("No journals available in the dataset.")
                            results = []
                        else:
                            # Fit the recommender on the exact dataframe that is
                            # being searched (indices must stay aligned)
                            recommender.fit(normalized_df)

                            results = recommender.recommend(
                                normalized_df,
                                title=query_dict["title"],
                                abstract=query_dict["abstract"],
                                keywords=query_dict["keywords"],
                                subjects=query_dict.get("subjects"),
                                config=RecommendationConfig(
                                    n_recommendations=10,
                                    similarity_threshold=MIN_SIMILARITY_THRESHOLD,
                                ),
                            )

                        st.session_state.upload_recommendations = results

                        # Groq AI-assisted reranking of TF-IDF candidates
                        try:
                            groq = get_groq_service()
                            if groq.client:
                                with st.spinner("Applying AI-assisted journal reranking..."):
                                    text = st.session_state.upload_text or ""
                                    if text:
                                        paper_profile = groq.analyze_paper(text)
                                        candidates = [dataclasses.asdict(r) for r in results]
                                        reranked = groq.rerank_journals(
                                            paper_profile, candidates
                                        )
                                        # Re-sort results by Groq score where available,
                                        # falling back to TF-IDF similarity; sort purely
                                        # by the actual returned score descending
                                        def _sort_key(item):
                                            rec, cand = item
                                            gs = cand.get("groq_score")
                                            if gs is not None:
                                                return float(gs)
                                            return rec.similarity_score
                                        paired = list(zip(results, reranked))
                                        paired.sort(key=_sort_key, reverse=True)
                                        results = [rec for rec, _ in paired]
                                        st.session_state.upload_recommendations = results
                        except Exception:
                            # Groq reranking is best-effort; TF-IDF results stand alone
                            pass

                        # Add to history
                        add_to_history(query_dict, results)

                        st.session_state.upload_step = "recommended"
                    except Exception as e:
                        st.error(f"Error generating recommendations: {str(e)}")
                        return

                st.rerun()

        with col_btn2:
            if st.button("Start Over", key="btn_start_over"):
                st.session_state.upload_step = "idle"
                st.session_state.uploaded_file_name = None
                st.session_state.upload_validation = None
                st.session_state.upload_text = None
                st.session_state.upload_metadata = None
                st.session_state.upload_recommendations = None
                st.session_state.upload_query = None
                st.rerun()

    # ---------- Step 4: Results ----------
    if st.session_state.upload_step == "recommended":
        st.markdown("### 3. Recommended Journals")
        results = st.session_state.upload_recommendations or []
        meaningful_results = [r for r in results if r.journal_title != "No Match"]

        if meaningful_results:
            st.markdown(
                f"Based on your uploaded paper, here are the top "
                f"{len(meaningful_results)} matching journals from DOAJ:"
            )
            st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

            for result in meaningful_results:
                display_journal_card(result)

            padding_results = [r for r in results if r.journal_title == "No Match"]
            if padding_results:
                st.info(padding_results[0].description)

            # Export section
            st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
            col_exp1, col_exp2 = st.columns(2)
            with col_exp1:
                csv_data = export_results_csv(meaningful_results)
                st.download_button(
                    label="Download Recommendations CSV",
                    data=csv_data,
                    file_name="sukuna_ai_paper_recommendations.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key="dl_upload_csv",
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
                    label="Download Recommendations JSON",
                    data=json_data,
                    file_name="sukuna_ai_paper_recommendations.json",
                    mime="application/json",
                    use_container_width=True,
                    key="dl_upload_json",
                )
        else:
            st.markdown("""
            <div class="empty-state">
                <h2 class="empty-state-title">No Meaningful Matches</h2>
                <p class="empty-state-desc">
                    Try editing the metadata or uploading a different paper to find matching journals.
                </p>
            </div>
            """, unsafe_allow_html=True)
            if st.session_state.get("upload_query"):
                st.caption("Query used: " + " | ".join(
                    f"{k}: {v}" for k, v in st.session_state.upload_query.items() if v
                ))

        if st.button("Upload Another Paper", key="btn_upload_another"):
            st.session_state.upload_step = "idle"
            st.session_state.uploaded_file_name = None
            st.session_state.upload_validation = None
            st.session_state.upload_text = None
            st.session_state.upload_metadata = None
            st.session_state.upload_recommendations = None
            st.session_state.upload_query = None
            st.rerun()


def show_about_page():
    """Display the about/methodology page."""
    st.markdown("""
    <div class="section-header">
        <h1 class="section-title">About SUKUNA AI</h1>
        <p class="section-desc">Methodology and system overview of the SUKUNA AI journal recommendation engine.</p>
    </div>
    """, unsafe_allow_html=True)

    # Tabs for different sections
    tab1, tab2, tab3, tab4 = st.tabs([
        "Recommendation Pipeline",
        "TF-IDF Explanation",
        "Cosine Similarity",
        "Dataset Source"
    ])

    with tab1:
        st.markdown("""
        <div class="section-header">
            <h3 class="section-title" style="font-size: 1.1rem;">Recommendation Pipeline</h3>
        </div>
        """, unsafe_allow_html=True)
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
        st.markdown("""
        <div class="section-header">
            <h3 class="section-title" style="font-size: 1.1rem;">TF-IDF (Term Frequency-Inverse Document Frequency)</h3>
        </div>
        """, unsafe_allow_html=True)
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
        st.markdown("""
        <div class="section-header">
            <h3 class="section-title" style="font-size: 1.1rem;">Cosine Similarity</h3>
        </div>
        """, unsafe_allow_html=True)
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
        st.markdown("""
        <div class="section-header">
            <h3 class="section-title" style="font-size: 1.1rem;">Dataset Source</h3>
        </div>
        """, unsafe_allow_html=True)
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