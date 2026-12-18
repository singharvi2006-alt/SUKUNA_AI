"""
API Integration Service for SUKUNA AI Journal Recommendation System.

Orchestrates calls to OpenAlex and Crossref (and the local DOAJ dataset)
with:
- ISSN deduplication across sources (a journal appearing in multiple sources
  is returned once, with the highest-priority source attribution).
- Source priority: DOAJ > OpenAlex > Crossref (DOAJ is the curated primary source).
- Source attribution on every record ("doaj", "openalex", "crossref").
- No fabricated metrics — missing fields are left as None/empty.
- Graceful fallback: if one source fails, results from other sources are still returned.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any

from src.services.openalex_service import OpenAlexService, OpenAlexRecord, SOURCE_ATTRIBUTION as OPENALEX_SOURCE
from src.services.crossref_service import CrossrefService, CrossrefRecord, SOURCE_ATTRIBUTION as CROSSREF_SOURCE

logger = logging.getLogger(__name__)

# Source priority (higher number = preferred)
SOURCE_PRIORITY = {
    "doaj": 3,
    "openalex": 2,
    "crossref": 1,
}

# Unified source tags
SOURCE_DOAJ = "doaj"


@dataclass
class ExternalJournalResult:
    """Unified external journal result for UI display."""
    title: str
    issn: Optional[str]
    eissn: Optional[str]
    publisher: Optional[str]
    subjects: List[str]
    description: Optional[str]
    website: Optional[str]
    open_access: Optional[bool]
    source: str
    source_priority: int
    doi: Optional[str] = None
    external_id: Optional[str] = None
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
            "source": self.source,
            "source_priority": self.source_priority,
            "doi": self.doi,
            "external_id": self.external_id,
        }


class APIIntegrationService:
    """
    Orchestrator for external journal metadata sources.

    Combines OpenAlex and Crossref with ISSN deduplication. DOAJ results
    (passed in from the local dataset) can be merged in for cross-source
    dedup and attribution.

    Usage:
        svc = APIIntegrationService()
        results = svc.search_external("machine learning", per_page=10)
        # results is a list of ExternalJournalResult, ISSN-deduplicated,
        # sorted by source priority then by source order.
    """

    def __init__(
        self,
        openalex_service: Optional[OpenAlexService] = None,
        crossref_service: Optional[CrossrefService] = None,
    ):
        self.openalex = openalex_service or OpenAlexService()
        self.crossref = crossref_service or CrossrefService()

    # ------------------------------------------------------------------ #
    # Conversion helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _openalex_to_external(record: OpenAlexRecord) -> ExternalJournalResult:
        return ExternalJournalResult(
            title=record.title,
            issn=record.issn,
            eissn=record.eissn,
            publisher=record.publisher,
            subjects=record.subjects,
            description=record.description,
            website=record.website,
            open_access=record.open_access,
            source=OPENALEX_SOURCE,
            source_priority=SOURCE_PRIORITY[OPENALEX_SOURCE],
            doi=record.doi,
            external_id=record.openalex_id,
            raw=record.raw,
        )

    @staticmethod
    def _crossref_to_external(record: CrossrefRecord) -> ExternalJournalResult:
        return ExternalJournalResult(
            title=record.title,
            issn=record.issn,
            eissn=record.eissn,
            publisher=record.publisher,
            subjects=record.subjects,
            description=record.description,
            website=record.website,
            open_access=record.open_access,
            source=CROSSREF_SOURCE,
            source_priority=SOURCE_PRIORITY[CROSSREF_SOURCE],
            doi=record.doi,
            external_id=record.crossref_id,
            raw=record.raw,
        )

    @staticmethod
    def _doaj_to_external(
        title: str,
        issn: Optional[str] = None,
        eissn: Optional[str] = None,
        publisher: Optional[str] = None,
        subjects: Optional[List[str]] = None,
        description: Optional[str] = None,
        website: Optional[str] = None,
        open_access: Optional[bool] = None,
        raw: Optional[Dict[str, Any]] = None,
    ) -> ExternalJournalResult:
        return ExternalJournalResult(
            title=title,
            issn=issn,
            eissn=eissn,
            publisher=publisher,
            subjects=subjects or [],
            description=description,
            website=website,
            open_access=open_access,
            source=SOURCE_DOAJ,
            source_priority=SOURCE_PRIORITY[SOURCE_DOAJ],
            raw=raw or {},
        )

    @staticmethod
    def _issn_key(record: ExternalJournalResult) -> Optional[str]:
        """Return a deduplication key: prefer print ISSN, then eISSN, then title."""
        if record.issn:
            return record.issn.lower()
        if record.eissn:
            return record.eissn.lower()
        return None

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def search_external(
        self,
        query: str,
        per_page: int = 10,
        doaj_results: Optional[List[ExternalJournalResult]] = None,
    ) -> List[ExternalJournalResult]:
        """
        Search external journal sources and merge with optional DOAJ results.

        ISSN deduplication is applied across all sources. When the same ISSN
        appears in multiple sources, the highest-priority source wins
        (DOAJ > OpenAlex > Crossref).

        Args:
            query: Free-text search query.
            per_page: Maximum results per source.
            doaj_results: Optional pre-fetched DOAJ results to merge.

        Returns:
            List of ExternalJournalResult, ISSN-deduplicated and sorted
            by source priority descending.
        """
        if not query or not query.strip():
            return []

        all_results: List[ExternalJournalResult] = list(doaj_results or [])

        # Query OpenAlex
        try:
            openalex_records = self.openalex.search_journals(query, per_page=per_page)
            for rec in openalex_records:
                all_results.append(self._openalex_to_external(rec))
        except Exception as exc:  # pragma: no cover - defensive
            logger.error("OpenAlex search failed during integration: %s", exc)

        # Query Crossref
        try:
            crossref_records = self.crossref.search_journals(query, per_page=per_page)
            for rec in crossref_records:
                all_results.append(self._crossref_to_external(rec))
        except Exception as exc:  # pragma: no cover - defensive
            logger.error("Crossref search failed during integration: %s", exc)

        # Deduplicate by ISSN (and by title when no ISSN)
        deduped = self._deduplicate(all_results)

        # Sort by source priority desc, then title
        deduped.sort(key=lambda r: (-r.source_priority, r.title.lower()))

        return deduped

    def get_by_issn(
        self,
        issn: str,
        doaj_match: Optional[ExternalJournalResult] = None,
    ) -> Optional[ExternalJournalResult]:
        """
        Look up a journal by ISSN across sources.

        Prefers an existing DOAJ match if provided, otherwise tries OpenAlex
        then Crossref.

        Args:
            issn: Print or electronic ISSN.
            doaj_match: Optional DOAJ result for the same ISSN.

        Returns:
            ExternalJournalResult or None.
        """
        if doaj_match:
            return doaj_match

        try:
            rec = self.openalex.get_journal_by_issn(issn)
            if rec:
                return self._openalex_to_external(rec)
        except Exception as exc:  # pragma: no cover - defensive
            logger.error("OpenAlex ISSN lookup failed: %s", exc)

        try:
            rec = self.crossref.get_journal_by_issn(issn)
            if rec:
                return self._crossref_to_external(rec)
        except Exception as exc:  # pragma: no cover - defensive
            logger.error("Crossref ISSN lookup failed: %s", exc)

        return None

    def _deduplicate(
        self,
        results: List[ExternalJournalResult],
    ) -> List[ExternalJournalResult]:
        """
        Deduplicate results by ISSN (primary key) or by title (fallback).

        When duplicates are found, the record with the higher source priority
        is kept. Source priority: DOAJ (3) > OpenAlex (2) > Crossref (1).
        """
        by_issn: Dict[str, ExternalJournalResult] = {}
        by_title_map: Dict[str, ExternalJournalResult] = {}

        for r in results:
            key = self._issn_key(r)
            if key:
                existing = by_issn.get(key)
                if existing is None:
                    by_issn[key] = r
                else:
                    # Keep higher-priority source
                    if r.source_priority > existing.source_priority:
                        by_issn[key] = r
            else:
                # No ISSN — dedupe by normalized title
                tkey = (r.title or "").strip().lower()
                existing = by_title_map.get(tkey)
                if existing is None:
                    by_title_map[tkey] = r
                else:
                    if r.source_priority > existing.source_priority:
                        by_title_map[tkey] = r

        merged = list(by_issn.values()) + list(by_title_map.values())
        return merged

    def clear_caches(self) -> None:
        """Clear caches on both underlying services."""
        self.openalex.clear_cache()
        self.crossref.clear_cache()
