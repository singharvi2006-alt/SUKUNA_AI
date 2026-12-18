"""
Unit tests for the OpenAlex service (src/services/openalex_service.py).

All tests use mocked ``requests.get`` responses — no real network access.
Services are constructed with zero rate-limit delay so no sleeps occur on
the success paths.
"""

import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.services.openalex_service import OpenAlexService, OpenAlexRecord


def _ok(payload):
    """Mock a successful (200) requests response."""
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = payload
    return resp


def _err(status):
    """Mock a non-200 requests response."""
    resp = MagicMock()
    resp.status_code = status
    resp.json.return_value = {}
    return resp


def _svc():
    return OpenAlexService(
        api_key=None,
        base_url="https://api.openalex.org",
        timeout=5,
        rate_limit_delay=0,
        cache_ttl=3600,
        max_retries=1,
    )


SEARCH_PAYLOAD = {
    "results": [
        {
            "id": "https://openalex.org/S1",
            "display_name": "Journal A",
            "ids": {"issn_l": "0378-5955"},
            "homepage_url": "https://journal-a.example",
            "topics": [{"display_name": "Physics"}],
        },
        # Duplicate ISSN -> must be deduplicated away
        {
            "id": "https://openalex.org/S2",
            "display_name": "Journal A (alt)",
            "ids": {"issn_l": "0378-5955"},
            "homepage_url": "https://journal-a-alt.example",
        },
        # No ISSN -> dedup key falls back to record id
        {
            "id": "https://openalex.org/S3",
            "display_name": "Journal B",
            "ids": {},
            "homepage_url": "https://journal-b.example",
            "topics": ["Mathematics", {"name": "Statistics"}],
        },
    ]
}


class TestSearchJournals:
    def test_parses_records_with_source_attribution(self):
        svc = _svc()
        with patch("src.services.openalex_service.requests.get") as mock_get:
            mock_get.return_value = _ok(SEARCH_PAYLOAD)
            results = svc.search_journals("physics")
        assert len(results) == 2  # duplicate ISSN removed
        assert all(r.source == "openalex" for r in results)
        assert all(isinstance(r, OpenAlexRecord) for r in results)
        first = results[0]
        assert first.title == "Journal A"
        assert first.issn == "0378-5955"
        assert first.website == "https://journal-a.example"
        assert "Physics" in first.subjects
        assert first.openalex_id == "https://openalex.org/S1"

    def test_issn_deduplication(self):
        svc = _svc()
        with patch("src.services.openalex_service.requests.get") as mock_get:
            mock_get.return_value = _ok(SEARCH_PAYLOAD)
            results = svc.search_journals("any")
        issns = [r.issn for r in results]
        assert issns.count("0378-5955") == 1

    def test_subjects_extracted_from_list_and_dicts(self):
        svc = _svc()
        with patch("src.services.openalex_service.requests.get") as mock_get:
            mock_get.return_value = _ok(SEARCH_PAYLOAD)
            results = svc.search_journals("any")
        third = [r for r in results if r.title == "Journal B"][0]
        assert "Mathematics" in third.subjects
        assert "Statistics" in third.subjects

    def test_empty_query_returns_no_request(self):
        svc = _svc()
        with patch("src.services.openalex_service.requests.get") as mock_get:
            assert svc.search_journals("   ") == []
            mock_get.assert_not_called()

    def test_graceful_fallback_on_http_error(self):
        svc = _svc()
        with patch("src.services.openalex_service.requests.get") as mock_get:
            mock_get.return_value = _err(500)
            assert svc.search_journals("physics") == []

    def test_graceful_fallback_on_network_error(self):
        import requests as _requests
        svc = _svc()
        with patch("src.services.openalex_service.requests.get") as mock_get:
            mock_get.side_effect = _requests.RequestException("boom")
            assert svc.search_journals("physics") == []


class TestJournalByIssn:
    def test_lookup_by_valid_issn(self):
        svc = _svc()
        payload = {"results": [{
            "id": "https://openalex.org/S9",
            "display_name": "Journal X",
            "ids": {"issn_l": "0378-5955"},
            "homepage_url": "https://jx.example",
        }]}
        with patch("src.services.openalex_service.requests.get") as mock_get:
            mock_get.return_value = _ok(payload)
            record = svc.get_journal_by_issn("03785955")  # unhyphenated input
        assert record is not None
        assert record.issn == "0378-5955"
        assert record.title == "Journal X"
        assert record.source == "openalex"

    def test_invalid_issn_returns_none_without_request(self):
        svc = _svc()
        with patch("src.services.openalex_service.requests.get") as mock_get:
            assert svc.get_journal_by_issn("1234") is None
            mock_get.assert_not_called()

    def test_empty_results_returns_none(self):
        svc = _svc()
        with patch("src.services.openalex_service.requests.get") as mock_get:
            mock_get.return_value = _ok({"results": []})
            assert svc.get_journal_by_issn("0378-5955") is None


class TestCaching:
    def test_second_identical_call_hits_cache(self):
        svc = _svc()
        with patch("src.services.openalex_service.requests.get") as mock_get:
            mock_get.return_value = _ok(SEARCH_PAYLOAD)
            svc.search_journals("physics")
            svc.search_journals("physics")
            assert mock_get.call_count == 1

    def test_clear_cache_forces_refetch(self):
        svc = _svc()
        with patch("src.services.openalex_service.requests.get") as mock_get:
            mock_get.return_value = _ok(SEARCH_PAYLOAD)
            svc.search_journals("physics")
            svc.clear_cache()
            svc.search_journals("physics")
            assert mock_get.call_count == 2
