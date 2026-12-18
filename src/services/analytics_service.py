"""
Privacy-conscious analytics service for SUKUNA AI.

Design goals:
- **No PII.** Only aggregate, anonymized counters are stored: which logical
  page was viewed and which feature event fired, with a timestamp. No
  identifiers, no query text, no IP, no user data of any kind.
- **Consent-gated.** Nothing is recorded unless the user has given consent via
  the Stage 6 consent banner (``st.session_state.consent_given`` and, for
  analytics specifically, the absence of ``analytics_consent == False``).
- **Local-only.** Data is written to a local SQLite database
  (``config.ANALYTICS_DB_PATH``). Nothing is sent to a remote server.

This is a deliberately lightweight, self-hosted alternative to third-party
analytics (e.g. Google Analytics), consistent with the app's "no external
tracking" privacy posture.
"""

import sqlite3
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(Path(__file__).parent.parent))

import config
from config import ANALYTICS_DB_PATH

logger = logging.getLogger(__name__)


class AnalyticsService:
    """Local, consent-gated, PII-free analytics store.

    All SQL uses parameterized ``?`` placeholders (no string interpolation).
    """

    ALLOWED_PAGES = {
        "Home", "Journal Finder", "Research Paper Upload", "Search History",
        "About", "Privacy", "Terms", "Cookies",
    }

    def __init__(self, db_path: Path = ANALYTICS_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        try:
            conn = self._get_connection()
            cur = conn.cursor()
            cur.execute(
                """CREATE TABLE IF NOT EXISTS page_views (
                       id INTEGER PRIMARY KEY AUTOINCREMENT,
                       page TEXT NOT NULL,
                       created_at TEXT DEFAULT CURRENT_TIMESTAMP
                   )"""
            )
            cur.execute(
                """CREATE TABLE IF NOT EXISTS events (
                       id INTEGER PRIMARY KEY AUTOINCREMENT,
                       event_type TEXT NOT NULL,
                       page TEXT,
                       created_at TEXT DEFAULT CURRENT_TIMESTAMP
                   )"""
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_pv_page ON page_views(page)"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type)"
            )
            conn.commit()
            conn.close()
        except Exception as e:  # pragma: no cover - init is best-effort
            logger.error("Analytics init failed: %s", e)

    # ---- Consent gating ------------------------------------------------

    @staticmethod
    def analytics_enabled(session_state: Optional[Dict[str, Any]] = None) -> bool:
        """Return True only if the user has consented to analytics.

        Reads Streamlit session state when available; safe to call with
        ``None`` (returns False) in non-UI contexts such as tests.
        """
        if session_state is None:
            return False
        if not session_state.get("consent_given"):
            return False
        # Declining analytics sets this flag explicitly to False.
        if session_state.get("analytics_consent") is False:
            return False
        return True

    # ---- Recording -----------------------------------------------------

    def track_page_view(self, page: str,
                        session_state: Optional[Dict[str, Any]] = None) -> bool:
        """Record a page view if analytics consent is present.

        Returns True if a row was written, False otherwise (no consent,
        unknown page, or error).
        """
        if not self.analytics_enabled(session_state):
            return False
        # Only record known logical pages — never free-form input.
        page = page if page in self.ALLOWED_PAGES else "Unknown"
        try:
            conn = self._get_connection()
            conn.execute("INSERT INTO page_views (page, created_at) VALUES (?, ?)",
                         (page, datetime.now(timezone.utc).isoformat()))
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            logger.debug("Analytics page view not recorded: %s", e)
            return False

    def track_event(self, event_type: str, page: Optional[str] = None,
                    session_state: Optional[Dict[str, Any]] = None) -> bool:
        """Record an anonymized feature event (e.g. 'search', 'export').

        ``event_type`` must be a short, developer-defined label — never user
        content. Returns True if written, False otherwise.
        """
        if not self.analytics_enabled(session_state):
            return False
        event_type = str(event_type)[:40]
        page = page if page in self.ALLOWED_PAGES else None
        try:
            conn = self._get_connection()
            conn.execute(
                "INSERT INTO events (event_type, page, created_at) VALUES (?, ?, ?)",
                (event_type, page, datetime.now(timezone.utc).isoformat()))
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            logger.debug("Analytics event not recorded: %s", e)
            return False

    # ---- Reporting -----------------------------------------------------

    def page_view_counts(self) -> Dict[str, int]:
        """Aggregate page-view counts by page (no individual records)."""
        try:
            conn = self._get_connection()
            rows = conn.execute(
                "SELECT page, COUNT(*) AS n FROM page_views GROUP BY page"
            ).fetchall()
            conn.close()
            return {r["page"]: r["n"] for r in rows}
        except Exception:
            return {}

    def event_counts(self) -> Dict[str, int]:
        """Aggregate event counts by event_type (no individual records)."""
        try:
            conn = self._get_connection()
            rows = conn.execute(
                "SELECT event_type, COUNT(*) AS n FROM events GROUP BY event_type"
            ).fetchall()
            conn.close()
            return {r["event_type"]: r["n"] for r in rows}
        except Exception:
            return {}

    def clear(self) -> bool:
        """Delete all stored analytics (privacy: let the user wipe the data)."""
        try:
            conn = self._get_connection()
            conn.execute("DELETE FROM page_views")
            conn.execute("DELETE FROM events")
            conn.commit()
            conn.close()
            return True
        except Exception:
            return False


# ---- Singleton + module-level convenience API --------------------------

_default_analytics_service: Optional[AnalyticsService] = None


def get_analytics_service(db_path: Path = ANALYTICS_DB_PATH) -> AnalyticsService:
    global _default_analytics_service
    if _default_analytics_service is None:
        _default_analytics_service = AnalyticsService(db_path)
    return _default_analytics_service


def track_page_view(page: str, session_state: Optional[Dict[str, Any]] = None) -> bool:
    """Record a page view via the default service (consent-gated)."""
    return get_analytics_service().track_page_view(page, session_state)


def track_event(event_type: str, page: Optional[str] = None,
                session_state: Optional[Dict[str, Any]] = None) -> bool:
    """Record an event via the default service (consent-gated)."""
    return get_analytics_service().track_event(event_type, page, session_state)
