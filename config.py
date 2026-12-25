"""
Configuration module for SUKUNA AI Journal Recommendation System.

Contains all application settings, paths, and constants.
"""

import os
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass

# Load local .env for development (never prints or exposes secret values).
# load_dotenv() does NOT override existing environment variables by default, so
# Streamlit Cloud Secrets (set as real env vars in the dashboard) take precedence
# over any local .env file. This keeps local development simple while remaining
# safe for cloud deployment.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # pragma: no cover - python-dotenv is a declared dependency
    pass


# Base paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SRC_DIR = BASE_DIR / "src"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
DOCS_DIR = BASE_DIR / "documentation"
PRESENTATION_DIR = BASE_DIR / "presentation"
ASSETS_DIR = BASE_DIR / "assets"

# Dataset configuration
DOAJ_CSV_URL = "https://doaj.org/csv"
DOAJ_CSV_FILENAME = "doaj_journals.csv"
DOAJ_PROCESSED_FILENAME = "doaj_journals_processed.parquet"
DOAJ_METADATA_FILENAME = "doaj_metadata.json"

# Required columns from DOAJ CSV (mapped to actual DOAJ CSV header)
# Actual DOAJ CSV header (from doaj_journalcsv_20261117_2320_utf8.csv):
#   Journal title | Journal URL | ... | Journal ISSN (print version) | Journal EISSN (online version)
#   ... | Keywords | ... | Publisher | Country of publisher | ... | Subjects
#   ... | Does the journal comply to DOAJ's definition of open access? | ... | APC
#   ... | Languages in which the journal accepts manuscripts
# Note: There is NO direct text description column. "URL for journal's aims & scope"
# is a URL, not text, so description is left empty/derived.
DOAJ_REQUIRED_COLUMNS = {
    "journal_title": ["Journal title", "journal_title", "Title", "title"],
    "journal_issn": ["Journal ISSN (print version)", "journal_issn_print", "ISSN", "issn"],
    "journal_eissn": ["Journal EISSN (online version)", "journal_eissn", "eissn"],
    "publisher": ["Publisher", "publisher"],
    "subjects": ["Subjects", "subjects", "Subject", "subject"],
    "keywords": ["Keywords", "keywords"],
    # No direct text description column in DOAJ CSV; aims & scope is only a URL.
    "description": [],
    "website": ["Journal URL", "journal_url", "Website", "website", "URL", "url"],
    "open_access": [
        "Does the journal comply to DOAJ's definition of open access?",
        "Open access", "open_access", "OA", "oa",
    ],
    "apc": ["APC", "apc", "Article Processing Charge", "article_processing_charge"],
    "language": ["Languages in which the journal accepts manuscripts", "Language", "language"],
    "country": ["Country of publisher", "Country", "country", "country_of_publisher"],
}

# Default columns to use for text representation
DEFAULT_TEXT_COLUMNS = [
    "journal_title", "subjects", "keywords", "description", "publisher"
]

# TF-IDF Configuration
TFIDF_MAX_FEATURES = 10000
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 2
TFIDF_MAX_DF = 0.95
TFIDF_STOP_WORDS = "english"

# Recommendation Configuration
DEFAULT_RECOMMENDATION_COUNT = 5
MAX_RECOMMENDATION_COUNT = 20
MIN_SIMILARITY_THRESHOLD = 0.01

# Similarity score labels
SIMILARITY_LABELS = {
    (0.7, 1.0): "Very High",
    (0.5, 0.7): "High",
    (0.3, 0.5): "Moderate",
    (0.1, 0.3): "Low",
    (0.0, 0.1): "Very Low",
}

# UI Configuration
APP_TITLE = "SUKUNA AI"
APP_TAGLINE = "Find Your Research. Find Your Journal."
APP_ICON = "📚"

# Color theme (Obsidian Emerald + Gold — dark premium academic palette)
# Dark Obsidian background (#171A18), deep green surfaces (#2B342D / #343D35),
# premium gold primary (#C9A86A), emerald secondary (#2F7655), copper accent (#8F492F).
# This is the default theme for new sessions.
THEME = {
    "background": "#171A18",
    "surface": "#2B342D",
    "surface_light": "#343D35",
    "primary": "#C9A86A",
    "primary_light": "#D9B98A",
    "secondary": "#2F7655",
    "text_primary": "#F3EBDD",
    "text_secondary": "#BDB5A6",
    "text_muted": "#A7B99B",
    "accent": "#8F492F",
    "accent_text": "#8F492F",
    "success": "#2F7655",
    "warning": "#C9A86A",
    "error": "#C4452A",
    "border": "#50574C",
    "sidebar": "#202622",
    "hero_bg": "#171A18",
}

# Light theme variant (Obsidian Emerald + Gold — light counterpart).
# Used when the user switches to Light Mode via the sidebar toggle.
LIGHT_THEME = {
    "background": "#FAFCF9",
    "surface": "#E9F0ED",
    "surface_light": "#FFFFFF",
    "primary": "#092D3B",
    "primary_light": "#145064",
    "secondary": "#D1A64A",
    "text_primary": "#092D3B",
    "text_secondary": "#145064",
    "text_muted": "#4E6877",
    "accent": "#D1A64A",
    "accent_text": "#765719",
    "success": "#145064",
    "warning": "#D1A64A",
    "error": "#C4452A",
    "border": "#6B8090",
    "sidebar": "#FFFFFF",
    "hero_bg": "#092D3B",
}


def get_theme(name: str = "dark") -> dict:
    """Return the theme color dict for the given name ('dark' or 'light')."""
    if name == "light":
        return LIGHT_THEME
    return THEME

# Database configuration
DB_PATH = BASE_DIR / "data" / "search_history.db"
DB_SCHEMA_VERSION = 1
# Privacy-conscious, consent-gated analytics storage (separate from history
# so analytics data can be deleted independently and is never mixed with
# personal search records). No PII is stored.
ANALYTICS_DB_PATH = BASE_DIR / "data" / "analytics.db"

# Search history configuration
MAX_HISTORY_ENTRIES = 100
HISTORY_RETENTION_DAYS = 365

# Evaluation configuration
EVALUATION_SAMPLE_SIZE = 50
EVALUATION_K_VALUES = [1, 3, 5, 10]

# Logging configuration
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_FILE = LOGS_DIR / "sukuna_ai.log"

# Environment variables
def get_env(key: str, default: Optional[str] = None) -> Optional[str]:
    """Get environment variable with optional default."""
    return os.environ.get(key, default)

# OpenAlex API configuration
# API key and email are loaded from the root .env file via os.environ.get.
# Values are never printed or logged.
OPENALEX_API_KEY = get_env("OPENALEX_API_KEY")
OPENALEX_BASE_URL = "https://api.openalex.org"
OPENALEX_REQUEST_TIMEOUT = 20  # seconds
OPENALEX_RATE_LIMIT_DELAY = 0.2  # seconds between requests (politeness pool)
OPENALEX_CACHE_TTL = 3600  # seconds (1 hour)

# Crossref API configuration
# CROSSREF_EMAIL is used as the mailto parameter for polite API usage.
# Value is never printed or logged.
CROSSREF_EMAIL = get_env("CROSSREF_EMAIL")
CROSSREF_BASE_URL = "https://api.crossref.org"
CROSSREF_REQUEST_TIMEOUT = 20  # seconds
CROSSREF_RATE_LIMIT_DELAY = 1.0  # seconds between requests (Crossref is stricter)
CROSSREF_CACHE_TTL = 3600  # seconds (1 hour)

# General API configuration
API_MAX_RETRIES = 2

# Groq API configuration (AI-assisted research paper analysis + journal reranking)
# API key loaded from environment / Streamlit Secrets (never hardcoded or logged).
GROQ_API_KEY = get_env("GROQ_API_KEY")
GROQ_MODEL = get_env("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_MODEL_FALLBACK = get_env("GROQ_MODEL_FALLBACK", "openai/gpt-oss-20b")
GROQ_REQUEST_TIMEOUT = 60  # seconds
GROQ_MAX_TOKENS = 4096
GROQ_TEMPERATURE = 0.2
API_CACHE_DIR = DATA_DIR / "api_cache"

# Ensure directories exist
for dir_path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, LOGS_DIR,
                 DOCS_DIR, PRESENTATION_DIR, ASSETS_DIR / "images", ASSETS_DIR / "styles"]:
    dir_path.mkdir(parents=True, exist_ok=True)


@dataclass
class AppConfig:
    """Application configuration dataclass."""
    debug: bool = False
    host: str = "localhost"
    port: int = 8501
    theme: dict = None

    def __post_init__(self):
        if self.theme is None:
            self.theme = THEME


# Default configuration instance
app_config = AppConfig()