"""
OpenAlex API service for SUKUNA AI Journal Recommendation System.

Provides a backend client for the OpenAlex API (https://api.openalex.org)
with:
- Rate limiting (politeness delay between requests)
- Request timeouts
- In-memory TTL caching
- ISSN normalization and deduplication
- Source attribution ("openalex") on all returned records
- Graceful fallback on API errors (returns empty results, never fabricates metrics)

Environment variables (loaded via config.get_env, never printed):
- OPENALEX_API_KEY: optional OpenAlex API key for higher rate limits
"""

import logging
import time
import re
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from urllib.parse import urlencode

import requests

from config import (
    OPENALEX_API_KEY,
    OPENALEX_BASE_URL,
    OPENALEX_REQUEST_TIMEOUT,
    OPENALEX_RATE_LIMIT_DELAY,
    OPENALEX_CACHE_TTL,
    API_MAX_RETRIES,
)
from src.preprocessing import normalize_issn, is_valid_issn

logger = logging.getLogger(__name__)

SOURCE_ATTRIBUTION = "openalex"

ISSN_PATTERN = re.compile(r"\b\d{4}[- ]?\d{3}[\dXx]\b")


@dataclass
class OpenAlexRecord:
    """Normalized record returned by OpenAlex, ready for UI display."""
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
    openalex_id: Optional[str] = None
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
            "openalex_id": self.openalex_id,
        }


class OpenAlexService:
    """
    Client for the OpenAlex API.

    Features:
    - Token-bucket-style rate limiting via a minimum inter-request delay.
    - Per-request timeout.
    - TTL in-memory cache keyed by request URL.
    - Automatic retries with backoff on transient failures.
    - ISSN normalization/deduplication on search results.
    - Source attribution tag on every record.
    - Graceful degradation: any API failure returns an empty list and logs
      the error; no metrics are ever fabricated.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = OPENALEX_BASE_URL,
        timeout: int = OPENALEX_REQUEST_TIMEOUT,
        rate_limit_delay: float = OPENALEX_RATE_LIMIT_DELAY,
        cache_ttl: int = OPENALEX_CACHE_TTL,
        max_retries: int = API_MAX_RETRIES,
    ):
        self.api_key = api_key or OPENALEX_API_KEY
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
    def _headers(self) -> Dict[str, str]:
        headers = {
            "User-Agent": "SUKUNA-AI-Journal-Recommender/1.0 (educational research tool)",
            "Accept": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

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
        """Enforce a minimum delay between requests (politeness)."""
        elapsed = time.time() - self._last_request_time
        if elapsed < self.rate_limit_delay:
            time.sleep(self.rate_limit_delay - elapsed)

    def _get(self, url: str, params: Optional[Dict[str, Any]] = None) -> Optional[Any]:
        """
        Perform a GET request with caching, rate limiting, retries, and timeout.
        Returns the parsed JSON payload or None on failure.
        """
        # Build cache key from url + params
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
                    params=params,
                    headers=self._headers(),
                    timeout=self.timeout,
                )
                if response.status_code == 200:
                    payload = response.json()
                    self._cache_set(cache_key, payload)
                    return payload
                elif response.status_code in (429, 502, 503, 504):
                    last_error = Exception(
                        f"HTTP {response.status_code} from OpenAlex (attempt {attempt + 1})"
                    )
                    logger.warning(str(last_error))
                    time.sleep(1 + attempt)
                    continue
                else:
                    logger.error(
                        "OpenAlex API error: HTTP %s for %s",
                        response.status_code, url,
                    )
                    return None
            except requests.Timeout as exc:
                last_error = exc
                logger.warning("OpenAlex request timed out (attempt %d): %s", attempt + 1, exc)
                time.sleep(1 + attempt)
            except requests.RequestException as exc:
                last_error = exc
                logger.error("OpenAlex request failed: %s", exc)
                return None

        logger.error("OpenAlex request failed after %d retries: %s", self.max_retries + 1, last_error)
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
        """Return (print_issn, eissn) from an OpenAlex source record."""
        print_issn = None
        eissn = None
        ids = record.get("ids") or {}
        issn_l = ids.get("issn_l")
        if issn_l:
            norm = OpenAlexService._normalize_issn(issn_l)
            if norm:
                print_issn = norm
        # OpenAlex sometimes lists issn in ids; check both print/online fields if present.
        return print_issn, eissn

    @staticmethod
    def _extract_subjects(record: Dict[str, Any]) -> List[str]:
        subjects: List[str] = []
        for key in ("topics", "topic", "subjects", "subject"):
            val = record.get(key)
            if isinstance(val, list):
                for item in val:
                    if isinstance(item, str):
                        subjects.append(item)
                    elif isinstance(item, dict):
                        name = item.get("display_name") or item.get("name")
                        if name:
                            subjects.append(name)
            elif isinstance(val, str):
                subjects.append(val)
        # Deduplicate preserving order
        seen = set()
        deduped = []
        for s in subjects:
            if s and s not in seen:
                seen.add(s)
                deduped.append(s)
        return deduped

    # ------------------------------------------------------------------ #
    # Public API methods
    # ------------------------------------------------------------------ #
    def search_journals(self, query: str, per_page: int = 10) -> List[OpenAlexRecord]:
        """
        Search OpenAlex sources (journals) by query string.

        Args:
            query: Free-text search query.
            per_page: Maximum number of results to return.

        Returns:
            List of OpenAlexRecord objects (source attributed "openalex").
        """
        if not query or not query.strip():
            return []

        url = f"{self.base_url}/sources"
        params: Dict[str, Any] = {
            "search": query.strip(),
            "per-page": min(max(per_page, 1), 25),
            "select": "id,display_name,issn_l,ids,homepage_url,works_count,cited_by_count,topics",
        }

        payload = self._get(url, params=params)
        if payload is None:
            return []

        results: List[OpenAlexRecord] = []
        seen_issns: set = set()

        for item in (payload.get("results") or []):
            print_issn, eissn = self._extract_issns(item)

            # ISSN deduplication across results
            issn_key = print_issn or eissn or item.get("id")
            if issn_key in seen_issns:
                continue
            seen_issns.add(issn_key)

            title = item.get("display_name") or item.get("title") or "Untitled"
            website = item.get("homepage_url") or None
            subjects = self._extract_subjects(item)

            # OpenAlex does not provide a textual description/aims-scope for sources.
            description = None

            open_access = None  # OpenAlex source records don't carry an OA flag directly

            record = OpenAlexRecord(
                title=title,
                issn=print_issn,
                eissn=eissn,
                publisher=None,
                subjects=subjects,
                description=description,
                website=website,
                open_access=bool(open_access) if open_access is not None else None,
                source=SOURCE_ATTRIBUTION,
                openalex_id=item.get("id"),
                raw=item,
            )
            results.append(record)

        return results

    def get_journal_by_issn(self, issn: str) -> Optional[OpenAlexRecord]:
        """
        Look up a single journal (source) by ISSN.

        Args:
            issn: Print or electronic ISSN (hyphenated or not).

        Returns:
            OpenAlexRecord or None if not found / on error.
        """
        normalized = self._normalize_issn(issn)
        if not normalized:
            return None

        url = f"{self.base_url}/sources"
        params: Dict[str, Any] = {
            "filter": f"issn_l:{normalized}",
            "per-page": 1,
            "select": "id,display_name,issn_l,ids,homepage_url,works_count,cited_by_count,topics",
        }

        payload = self._get(url, params=params)
        if payload is None:
            return None

        results = payload.get("results") or []
        if not results:
            return None

        item = results[0]
        print_issn, eissn = self._extract_issns(item)
        title = item.get("display_name") or item.get("title") or "Untitled"
        website = item.get("homepage_url") or None
        subjects = self._extract_subjects(item)

        return OpenAlexRecord(
            title=title,
            issn=print_issn,
            eissn=eissn,
            publisher=None,
            subjects=subjects,
            description=None,
            website=website,
            open_access=None,
            source=SOURCE_ATTRIBUTION,
            openalex_id=item.get("id"),
            raw=item,
        )

    def get_work_metadata(self, doi: Optional[str] = None, title: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Fetch metadata for a specific work (paper) from OpenAlex.

        Tries DOI lookup first if a DOI is provided, otherwise falls back to
        title search over works.

        Args:
            doi: DOI of the work (optional).
            title: Title of the work (optional, used if no DOI).

        Returns:
            Raw OpenAlex work dict or None.
        """
        if doi:
            url = f"{self.base_url}/works/https://doi.org/{doi}"
            payload = self._get(url)
            if payload:
                return payload

        if title:
            url = f"{self.base_url}/works"
            params: Dict[str, Any] = {
                "search": title,
                "per-page": 1,
                "select": "id,doi,title,abstract_inverted_index,primary_location,locations,best_oa_location,open_access",
            }
            payload = self._get(url, params=params)
            if payload:
                results = payload.get("results") or []
                if results:
                    return results[0]

        return None

    def clear_cache(self) -> None:
        """Clear the in-memory request cache."""
        self._cache.clear()
