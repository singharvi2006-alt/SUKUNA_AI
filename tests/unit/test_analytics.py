"""
Unit tests for the privacy-conscious analytics service
(src/services/analytics_service.py).

Uses a temporary SQLite database so the real data/analytics.db is never
touched. Verifies consent gating, PII-free aggregate reporting, unknown-page
handling, and clear().
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.services.analytics_service import AnalyticsService


def _svc(tmp_path: Path) -> AnalyticsService:
    return AnalyticsService(db_path=tmp_path / "analytics_test.db")


def _consented() -> dict:
    return {"consent_given": True}


class TestConsentGating:
    def test_no_session_state_means_no_recording(self, tmp_path):
        svc = _svc(tmp_path)
        assert svc.track_page_view("Home", None) is False
        assert svc.page_view_counts() == {}

    def test_missing_consent_means_no_recording(self, tmp_path):
        svc = _svc(tmp_path)
        assert svc.track_page_view("Home", {}) is False
        assert svc.track_event("journal_search", "Journal Finder", {}) is False

    def test_consent_given_records(self, tmp_path):
        svc = _svc(tmp_path)
        assert svc.track_page_view("Home", _consented()) is True
        assert svc.page_view_counts() == {"Home": 1}

    def test_explicit_analytics_opt_out_blocks_recording(self, tmp_path):
        svc = _svc(tmp_path)
        state = {"consent_given": True, "analytics_consent": False}
        assert svc.track_page_view("Home", state) is False
        assert svc.track_event("journal_search", "Journal Finder", state) is False

    def test_consent_static_method(self, tmp_path):
        assert AnalyticsService.analytics_enabled(None) is False
        assert AnalyticsService.analytics_enabled({}) is False
        assert AnalyticsService.analytics_enabled(_consented()) is True
        assert AnalyticsService.analytics_enabled(
            {"consent_given": True, "analytics_consent": False}
        ) is False


class TestRecording:
    def test_event_tracking_with_valid_page(self, tmp_path):
        svc = _svc(tmp_path)
        assert svc.track_event("journal_search", "Journal Finder",
                               _consented()) is True
        assert svc.event_counts() == {"journal_search": 1}

    def test_unknown_page_mapped_to_unknown(self, tmp_path):
        svc = _svc(tmp_path)
        # Free-form strings are never stored verbatim.
        svc.track_page_view("Some Random User Input <script>", _consented())
        counts = svc.page_view_counts()
        assert "Unknown" in counts
        assert "Some Random User Input <script>" not in counts

    def test_unknown_event_page_dropped(self, tmp_path):
        svc = _svc(tmp_path)
        assert svc.track_event("export", "NotAPage", _consented()) is True
        conn = svc._get_connection()
        row = conn.execute("SELECT page FROM events WHERE event_type = 'export'").fetchone()
        conn.close()
        assert row["page"] is None

    def test_event_type_truncated(self, tmp_path):
        svc = _svc(tmp_path)
        long_type = "x" * 100
        assert svc.track_event(long_type, "Home", _consented()) is True
        conn = svc._get_connection()
        row = conn.execute("SELECT event_type FROM events").fetchone()
        conn.close()
        assert len(row["event_type"]) == 40

    def test_no_user_content_stored_anywhere(self, tmp_path):
        """The whole point of this service: aggregate labels only, no PII."""
        svc = _svc(tmp_path)
        svc.track_page_view("Home", _consented())
        svc.track_event("journal_search", "Journal Finder", _consented())
        conn = svc._get_connection()
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        page_cols = [d[1] for d in conn.execute("PRAGMA table_info(page_views)")]
        event_cols = [d[1] for d in conn.execute("PRAGMA table_info(events)")]
        conn.close()
        assert {"page_views", "events"} <= tables
        for col in page_cols + event_cols:
            assert col in ("id", "page", "created_at", "event_type"), col


class TestReportingAndClear:
    def test_aggregate_counts(self, tmp_path):
        svc = _svc(tmp_path)
        state = _consented()
        svc.track_page_view("Home", state)
        svc.track_page_view("Home", state)
        svc.track_page_view("About", state)
        assert svc.page_view_counts() == {"Home": 2, "About": 1}

    def test_clear_removes_all_records(self, tmp_path):
        svc = _svc(tmp_path)
        svc.track_page_view("Home", _consented())
        svc.track_event("journal_search", "Journal Finder", _consented())
        assert svc.clear() is True
        assert svc.page_view_counts() == {}
        assert svc.event_counts() == {}
