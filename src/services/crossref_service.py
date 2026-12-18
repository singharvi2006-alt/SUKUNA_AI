"""
Crossref API service for SUKUNA AI Journal Recommendation System.

Provides a backend client for the Crossref API (https://api.crossref.org)
with:
- Rate limiting (politeness delay between requests)
- Request timeouts
- In-memory TTL caching
- ISSN normalization and deduplication
- Source attribution ("crossref") on all returned records
- mailto parameter using CROSSREF_EMAIL for polite API usage
- Graceful fallback on API errors (returns empty results, never fabricates metrics)

Environment variables (loaded via config.get_env, never printed):
- CROSSREF_EMAIL: used as the mailto parameter for polite API usage
"""

import logging
import re
import time
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from urllib.parse import urlencode

import requests

from config import (
    CROSSREF_EMAIL,
    CROSSREF_BASE_URL,
    CROSSREF_REQUEST_TIMEOUT,
    CROSSREF_RATE_LIMIT_DELAY,
    CROSSREF_CACHE_TTL,
    API_MAX_RETRIES,
)
from src.preprocessing import normalize_issn, is_valid_issn

logger = logging.getLogger(__name__)

SOURCE_ATTRIBUTION = "crossref"

ISSN_PATTERN = re.compile(r"\b\d{4}[- ]?\d{3}[\dXx]\b")


@dataclass
class CrossrefRecord:
    """Normalized record returned by Crossref, ready for UI display."""
    title: str
    issn: Optional[str]
    eissn: Optional[str]
    publisher: Optional[str]
    subjects: List[str]
    description: Optional[str]
    website: Optional[str]
    open_access: bool
    similarity_score: Optional[float] = None
    source: str = SOURCE_ATTRIBUTION
    doi: Optional[str] = None
    crossref_id: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "issn": self.issn,
            "eissn": self.eissn,
            "publisher": self.publisher,
            "subjects": self.subjects,
            "description": self.description,
            "website": self.website,
            "open_access": self.open_access,
            "similarity_score": self.similarity_score,
            "source": self.source,
            "doi": self.doi,
            "crossref_id": self.crossref_id,
        }


class CrossrefService:
    """
    Client for the Crossref API.

    Features:
    - Minimum inter-request delay for politeness (Crossref is stricter).
    - Per-request timeout.
    - TTL in-memory cache keyed by request URL.
    - Automatic retries with backoff on transient failures.
    - mailto parameter using CROSSREF_EMAIL (never printed).
    - ISSN normalization/deduplication on search results.
    - Source attribution tag on every record.
    - Graceful degradation: any API failure returns an empty list and logs
      the error; no metrics are ever fabricated.
    """

    def __init__(
        self,
        email: Optional[str] = None,
        base_url: str = CROSSREF_BASE_URL,
        timeout: int = CROSSREF_REQUEST_TIMEOUT,
        rate_limit_delay: float = CROSSREF_RATE_LIMIT_DELAY,
        cache_ttl: int = CROSSREF_CACHE_TTL,
        max_retries: int = API_MAX_RETRIES,
    ):
        self.email = email or CROSSREF_EMAIL
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.rate_limit_delay = rate_limit_delay
        self.cache_ttl = cache_ttl
        self.max_retries = max_retries

        self._last_request_time: float = 0.0
        self._cache: Dict[str, tuple] = {}  # url -> (timestamp, payload)

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _params(self, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        params: Dict[str, Any] = {}
        if self.email:
            params["mailto"] = self.email
        if extra:
            params.update(extra)
        return params

    def _headers(self) -> Dict[str, str]:
        return {
            "User-Agent": "SUKUNA-AI-Journal-Recommender/1.0 "
                          f"(mailto:{self.email})" if self.email else
                          "SUKUNA-AI-Journal-Recommender/1.0 (educational research tool)",
            "Accept": "application/json",
        }

    def _cache_get(self, url: str) -> Optional[Any]:
        if url not in self._cache:
            return None
        timestamp, payload = self._cache[url]
        if time.time() - timestamp > self.cache_ttl:
            del self._cache[url]
            return None
        return payload

    def _cache_set(self, url: str, payload: Any) -> None:
        self._cache[url] = (time.time(), payload)

    def _rate_limit(self) -> None:
        elapsed = time.time() - self._last_request_time
        if elapsed < self.rate_limit_delay:
            time.sleep(self.rate_limit_delay - elapsed)

    def _get(self, url: str, params: Optional[Dict[str, Any]] = None) -> Optional[Any]:
        """
        Perform a GET request with caching, rate limiting, retries, and timeout.
        Returns the parsed JSON payload or None on failure.
        """
        cache_key = url + "?" + urlencode(sorted((params or {}).items())) if params else url

        cached = self._cache_get(cache_key)
        if cached is not None:
            return cached

        self._rate_limit()
        self._last_request_time = time.time()

        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                response = requests.get(
                    url,
                    params=self._params(params),
                    headers=self._headers(),
                    timeout=self.timeout,
                )
                if response.status_code == 200:
                    payload = response.json()
                    self._cache_set(cache_key, payload)
                    return payload
                elif response.status_code in (429, 502, 503, 504):
                    last_error = Exception(
                        f"HTTP {response.status_code} from Crossref (attempt {attempt + 1})"
                    )
                    logger.warning(str(last_error))
                    time.sleep(1 + attempt)
                    continue
                else:
                    logger.error(
                        "Crossref API error: HTTP %s for %s",
                        response.status_code, url,
                    )
                    return None
            except requests.Timeout as exc:
                last_error = exc
                logger.warning("Crossref request timed out (attempt %d): %s", attempt + 1, exc)
                time.sleep(1 + attempt)
            except requests.RequestException as exc:
                last_error = exc
                logger.error("Crossref request failed: %s", exc)
                return None

        logger.error("Crossref request failed after %d retries: %s", self.max_retries + 1, last_error)
        return None

    # ------------------------------------------------------------------ #
    # ISSN extraction & normalization
    # ------------------------------------------------------------------ #
    @staticmethod
    def _normalize_issn(value: Optional[str]) -> Optional[str]:
        if not value:
            return None
        normalized = normalize_issn(value)
        if normalized and is_valid_issn(normalized):
            return normalized
        return None

    @staticmethod
    def _extract_issns(record: Dict[str, Any]) -> tuple:
        """
        Return (print_issn, eissn) from a Crossref journal record.

        Crossref provides ISSN as a list under "ISSN" and sometimes
        "link" entries. We pick the first valid print and electronic ISSN.
        """
        issn_list = record.get("ISSN") or []
        print_issn = None
        eissn = None
        for issn in issn_list:
            norm = CrossrefService._normalize_issn(issn)
            if not norm:
                continue
            # Crossref ISSN list order: print ISSN usually first, but not guaranteed.
            # We accept the first valid as print and second as eISSN heuristically.
            if print_issn is None:
                print_issn = norm
            elif eissn is None:
                eissn = norm
        return print_issn, eissn

    @staticmethod
    def _extract_subjects(record: Dict[str, Any]) -> List[str]:
        """Crossref does not provide subject categories directly; return empty."""
        return []

    # ------------------------------------------------------------------ #
    # Public API methods
    # ------------------------------------------------------------------ #
    def search_journals(self, query: str, per_page: int = 10) -> List[CrossrefRecord]:
        """
        Search Crossref journals (serials) by query string.

        Uses the /journals endpoint with a bibliographic query.

        Args:
            query: Free-text search query.
            per_page: Maximum number of results to return.

        Returns:
            List of CrossrefRecord objects (source attributed "crossref").
        """
        if not query or not query.strip():
            return []

        url = f"{self.base_url}/journals"
        params: Dict[str, Any] = {
            "query.bibliographic": query.strip(),
            "rows": min(max(per_page, 1), 25),
            "select": "title,ISSN,publisher,URL,DOI,link,open-access",
        }

        payload = self._get(url, params=params)
        if payload is None:
            return []

        results: List[CrossrefRecord] = []
        seen_issns: set = set()

        items = (payload.get("message") or {}).get("items") or []
        for item in items:
            print_issn, eissn = self._extract_issns(item)

            issn_key = print_issn or eissn or item.get("DOI")
            if issn_key in seen_issns:
                continue
            seen_issns.add(issn_key)

            title_list = item.get("title") or []
            title = title_list[0] if title_list else "Untitled"
            publisher = item.get("publisher") or None
            website = item.get("URL") or None
            doi = item.get("DOI") or None

            # Crossref does not provide textual descriptions or subject categories.
            description = None
            subjects = []

            open_access = None  # Crossref journal records don't carry a reliable OA flag

            record = CrossrefRecord(
                title=title,
                issn=print_issn,
                eissn=eissn,
                publisher=publisher,
                subjects=subjects,
                description=description,
                website=website,
                open_access=bool(open_access) if open_access is not None else None,
                source=SOURCE_ATTRIBUTION,
                doi=doi,
                crossref_id=item.get("id"),
                raw=item,
            )
            results.append(record)

        return results

    def get_journal_by_issn(self, issn: str) -> Optional[CrossrefRecord]:
        """
        Look up a single journal (serial) by ISSN.

        Args:
            issn: Print or electronic ISSN (hyphenated or not).

        Returns:
            CrossrefRecord or None if not found / on error.
        """
        normalized = self._normalize_issn(issn)
        if not normalized:
            return None

        url = f"{self.base_url}/journals/{normalized}"
        payload = self._get(url)
        if payload is None:
            return None

        message = payload.get("message") or {}
        if not message:
            return None

        print_issn, eissn = self._extract_issns(message)
        title_list = message.get("title") or []
        title = title_list[0] if title_list else "Untitled"
        publisher = message.get("publisher") or None
        website = message.get("URL") or None
        doi = message.get("DOI") or None

        return CrossrefRecord(
            title=title,
            issn=print_issn,
            eissn=eissn,
            publisher=publisher,
            subjects=[],
            description=None,
            website=website,
            open_access=None,
            source=SOURCE_ATTRIBUTION,
            doi=doi,
            crossref_id=message.get("id"),
            raw=message,
        )

    def get_work_metadata(self, doi: Optional[str] = None, title: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Fetch metadata for a specific work from Crossref.

        Args:
            doi: DOI of the work (preferred).
            title: Title of the work (fallback if no DOI).

        Returns:
            Raw Crossref work dict or None.
        """
        if doi:
            url = f"{self.base_url}/works/{doi}"
            payload = self._get(url)
            if payload:
                return payload.get("message")

        if title:
            url = f"{self.base_url}/works"
            params: Dict[str, Any] = {
                "query.bibliographic": title,
                "rows": 1,
                "select": "DOI,title,abstract,author,published,URL,open-access",
            }
            payload = self._get(url, params=params)
            if payload:
                items = (payload.get("message") or {}).get("items") or []
                if items:
                    return items[0]

        return None

    def clear_cache(self) -> None:
        """Clear the in-memory request cache."""
        self._cache.clear()
