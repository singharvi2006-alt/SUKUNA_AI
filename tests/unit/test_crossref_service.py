"""
Unit tests for the Crossref service (src/services/crossref_service.py).

All tests use mocked ``requests.get`` responses — no real network access.
Services are constructed with zero rate-limit delay so no sleeps occur on
the success paths.
"""

import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.services.crossref_service import CrossrefService, CrossrefRecord


def _ok(payload):
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = payload
    return resp


def _err(status):
    resp = MagicMock()
    resp.status_code = status
    resp.json.return_value = {}
    return resp


def _svc():
    return CrossrefService(
        email="test@example.com",
        base_url="https://api.crossref.org",
        timeout=5,
        rate_limit_delay=0,
        cache_ttl=3600,
        max_retries=1,
    )


SEARCH_PAYLOAD = {
    "message": {
        "items": [
            {
                "title": ["Journal A"],
                "ISSN": ["0378-5955", "1873-6683"],
                "publisher": "Publisher A",
                "URL": "https://journals.example/a",
                "DOI": "10.5555/00000001",
            },
            # Duplicate print ISSN -> deduplicated away
            {
                "title": ["Journal A (suppl.)"],
                "ISSN": ["0378-5955"],
                "publisher": "Publisher A",
                "URL": "https://journals.example/a2",
            },
            # No ISSN -> dedup key falls back to DOI
            {
                "title": ["Journal B"],
                "ISSN": [],
                "publisher": "Publisher B",
                "URL": "https://journals.example/b",
                "DOI": "10.5555/00000002",
            },
        ]
    }
}


class TestSearchJournals:
    def test_parses_records_with_source_attribution(self):
        svc = _svc()
        with patch("src.services.crossref_service.requests.get") as mock_get:
            mock_get.return_value = _ok(SEARCH_PAYLOAD)
            results = svc.search_journals("biology")
        assert len(results) == 2  # duplicate ISSN removed
        assert all(r.source == "crossref" for r in results)
        assert all(isinstance(r, CrossrefRecord) for r in results)
        first = results[0]
        assert first.title == "Journal A"
        assert first.issn == "0378-5955"
        assert first.eissn == "1873-6683"
        assert first.publisher == "Publisher A"
        assert first.website == "https://journals.example/a"
        assert first.doi == "10.5555/00000001"
        assert first.subjects == []  # Crossref has no subject categories

    def test_mailto_param_included_when_email_set(self):
        svc = _svc()
        with patch("src.services.crossref_service.requests.get") as mock_get:
            mock_get.return_value = _ok(SEARCH_PAYLOAD)
            svc.search_journals("biology")
            _, kwargs = mock_get.call_args
            assert kwargs["params"]["mailto"] == "test@example.com"

    def test_no_mailto_when_email_unset(self):
        svc = CrossrefService(email=None, base_url="https://api.crossref.org",
                              timeout=5, rate_limit_delay=0, cache_ttl=3600,
                              max_retries=1, )
        # Force email attribute to None regardless of env default
        svc.email = None
        with patch("src.services.crossref_service.requests.get") as mock_get:
            mock_get.return_value = _ok(SEARCH_PAYLOAD)
            svc.search_journals("biology")
            _, kwargs = mock_get.call_args
            assert "mailto" not in kwargs["params"]

    def test_empty_query_returns_no_request(self):
        svc = _svc()
        with patch("src.services.crossref_service.requests.get") as mock_get:
            assert svc.search_journals("") == []
            mock_get.assert_not_called()

    def test_graceful_fallback_on_http_error(self):
        svc = _svc()
        with patch("src.services.crossref_service.requests.get") as mock_get:
            mock_get.return_value = _err(500)
            assert svc.search_journals("biology") == []

    def test_graceful_fallback_on_network_error(self):
        import requests as _requests
        svc = _svc()
        with patch("src.services.crossref_service.requests.get") as mock_get:
            mock_get.side_effect = _requests.RequestException("boom")
            assert svc.search_journals("biology") == []


class TestJournalByIssn:
    def test_lookup_by_valid_issn(self):
        svc = _svc()
        payload = {"message": {
            "title": ["Journal X"],
            "ISSN": ["0378-5955"],
            "publisher": "Pub X",
            "URL": "https://jx.example",
            "DOI": "10.5555/99999999",
        }}
        with patch("src.services.crossref_service.requests.get") as mock_get:
            mock_get.return_value = _ok(payload)
            record = svc.get_journal_by_issn("0378-5955")
        assert record is not None
        assert record.issn == "0378-5955"
        assert record.title == "Journal X"
        assert record.source == "crossref"

    def test_invalid_issn_returns_none_without_request(self):
        svc = _svc()
        with patch("src.services.crossref_service.requests.get") as mock_get:
            assert svc.get_journal_by_issn("1234") is None
            mock_get.assert_not_called()


class TestCaching:
    def test_second_identical_call_hits_cache(self):
        svc = _svc()
        with patch("src.services.crossref_service.requests.get") as mock_get:
            mock_get.return_value = _ok(SEARCH_PAYLOAD)
            svc.search_journals("biology")
            svc.search_journals("biology")
            assert mock_get.call_count == 1

    def test_clear_cache_forces_refetch(self):
        svc = _svc()
        with patch("src.services.crossref_service.requests.get") as mock_get:
            mock_get.return_value = _ok(SEARCH_PAYLOAD)
            svc.search_journals("biology")
            svc.clear_cache()
            svc.search_journals("biology")
            assert mock_get.call_count == 2
