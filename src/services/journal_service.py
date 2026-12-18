"""
Journal business logic service for SUKUNA AI Journal Recommendation System.

Provides business logic for journal operations, including metadata handling,
filtering, and recommendation preprocessing.
"""

import logging
import os
import sys
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, os.path.dirname(Path(__file__).parent.parent))

import pandas as pd
import numpy as np

from config import DEFAULT_RECOMMENDATION_COUNT, MIN_SIMILARITY_THRESHOLD
from src.preprocessing import create_search_text, PreprocessingConfig
from src.recommender import TFIDFRecommender, RecommendationResult, RecommendationConfig
from src.dataset_loader import get_dataset_info

logger = logging.getLogger(__name__)


@dataclass
class JournalServiceConfig:
    """Configuration for journal service."""
    default_n_recommendations: int = DEFAULT_RECOMMENDATION_COUNT
    min_similarity_threshold: float = MIN_SIMILARITY_THRESHOLD
    enable_subject_filtering: bool = True


class JournalService:
    """
    Service layer for journal-related business logic.

    Handles journal metadata processing, filtering, and preparation
    for the recommendation engine.
    """

    def __init__(self, config: Optional[JournalServiceConfig] = None):
        self.config = config or JournalServiceConfig()

    def prepare_journal_search_text(
        self,
        row: pd.Series,
        text_columns: Optional[List[str]] = None,
    ) -> Optional[str]:
        """
        Prepare combined search text from a journal metadata row.

        Args:
            row: DataFrame row containing journal metadata
            text_columns: List of column names to combine

        Returns:
            Combined search text, or None if nothing to combine
        """
        if text_columns is None:
            text_columns = ["journal_title", "subjects", "keywords",
                           "description", "publisher"]

        return create_search_text(
            title=row.get("journal_title"),
            abstract=row.get("description"),
            keywords=row.get("keywords") if isinstance(
                row.get("keywords"), list) else (
                [row.get("keywords")] if row.get("keywords") else None),
            subjects=row.get("subjects") if isinstance(
                row.get("subjects"), list) else (
                [row.get("subjects")] if row.get("subjects") else None),
            description=row.get("description"),
            config=PreprocessingConfig(),
        )

    def filter_by_subjects(
        self,
        journal_df: pd.DataFrame,
        subject_filters: List[str],
    ) -> pd.DataFrame:
        """
        Filter journals by subject categories.

        Args:
            journal_df: DataFrame with journal metadata
            subject_filters: List of subject categories to filter by

        Returns:
            Filtered DataFrame
        """
        if not subject_filters or not self.config.enable_subject_filtering:
            return journal_df

        filter_lower = [s.strip().lower() for s in subject_filters if s.strip()]

        if "subjects" not in journal_df.columns:
            return journal_df

        # Create mask for subject filtering
        def _subjects_match(subj_list):
            # Convert to a clean list of subject strings
            if isinstance(subj_list, (list, tuple)):
                items = [str(s).strip().lower() for s in subj_list if pd.notna(s)]
            elif isinstance(subj_list, np.ndarray):
                items = [str(s).strip().lower() for s in subj_list.tolist() if pd.notna(s)]
            elif pd.isna(subj_list):
                items = []
            else:
                items = [str(subj_list).strip().lower()] if str(subj_list).strip() else []
            return any(filter_sub in item for item in items for filter_sub in filter_lower)

        mask = journal_df["subjects"].apply(_subjects_match)

        return journal_df[mask]

    def validate_journal_for_recommendation(
        self, record: Dict[str, Any]
    ) -> Tuple[bool, Optional[str]]:
        """
        Validate a journal record is suitable for recommendation.

        Args:
            record: Journal metadata dictionary

        Returns:
            Tuple of (is_valid, error_message)
        """
        # Use the dataset loader validator
        from src.dataset_loader import validate_journal_record
        return validate_journal_record(record)

    def get_recommendation_count_options(self) -> List[int]:
        """
        Get available recommendation count options for UI.

        Returns:
            List of integers representing possible recommendation counts
        """
        return [
            3, 5, 8, 10, 15, 20
        ]

    def normalize_for_recommendation(
        self, journal_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Normalize journal DataFrame for recommendation pipeline.

        Args:
            journal_df: Raw journal DataFrame

        Returns:
            Normalized DataFrame ready for recommendation
        """
        # Make a copy
        normalized = journal_df.copy()

        # Ensure key columns exist
        key_columns = ["journal_title", "journal_issn", "publisher",
                      "subjects", "keywords", "description", "website", "open_access"]

        for col in key_columns:
            if col not in normalized.columns:
                normalized[col] = ""

        # Ensure subjects is list-like
        if "subjects" in normalized.columns:
            def _normalize_subjects(x):
                if isinstance(x, np.ndarray):
                    return [s.strip().lower() for s in x.tolist() if str(s).strip()]
                if isinstance(x, list):
                    return [s.strip().lower() for s in x if str(s).strip()]
                if pd.isna(x):
                    return []
                if str(x).strip():
                    return [s.strip().lower() for s in str(x).split(",") if s.strip()]
                return []
            normalized["subjects"] = normalized["subjects"].apply(_normalize_subjects)

        # Fill NaN in text columns
        text_cols = ["journal_title", "publisher", "description", "website"]
        for col in text_cols:
            if col in normalized.columns:
                normalized[col] = normalized[col].fillna("")

        # Ensure open_access is boolean or None
        if "open_access" in normalized.columns:
            normalized["open_access"] = normalized["open_access"].apply(
                lambda x: (
                    bool(x) if str(x).lower() in ("yes", "true", "1", "oa")
                    else None
                    if pd.notna(x)
                    else None
                )
            )

        return normalized

    def get_journal_summary_stats(self, journal_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get summary statistics about the journal dataset.

        Args:
            journal_df: Journal DataFrame

        Returns:
            Dictionary with summary statistics
        """
        if journal_df is None or journal_df.empty:
            return {"error": "No journal data available"}

        info = get_dataset_info(journal_df)

        # Additional stats
        stats = {
            "total_journals": info.get("total_records", 0),
            "columns": info.get("columns", []),
        }

        # Subject coverage
        if "subjects" in journal_df.columns:
            all_subjects = []
            for subjects in journal_df["subjects"]:
                if isinstance(subjects, list):
                    all_subjects.extend(subjects)
                elif pd.notna(subjects) and str(subjects).strip():
                    all_subjects.append(str(subjects).strip())

            if all_subjects:
                from collections import Counter
                subject_counts = Counter(all_subjects)
                stats["top_subjects"] = subject_counts.most_common(10)
                stats["unique_subjects"] = len(set(
                    s.lower() for s in all_subjects
                ))

        # Open access stats
        if "open_access" in journal_df.columns:
            oa_valid = journal_df["open_access"].dropna()
            if len(oa_valid) > 0:
                stats["open_access_count"] = int(oa_valid.sum())
                stats["open_access_percentage"] = round(
                    (oa_valid.sum() / len(oa_valid)) * 100, 2
                )

        # ISSN stats
        if "journal_issn" in journal_df.columns:
            valid_issns = journal_df[journal_df["journal_issn"].notna()]["journal_issn"]
            stats["journals_with_issn"] = len(valid_issns)
            stats["journals_without_issn"] = len(journal_df) - len(valid_issns)

        return stats

    def search_journals_by_keyword(
        self,
        journal_df: pd.DataFrame,
        keyword: str,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Search journals by keyword in title or subjects.

        Args:
            journal_df: Journal DataFrame
            keyword: Keyword to search for
            limit: Maximum results to return

        Returns:
            List of matching journal dictionaries
        """
        keyword_lower = keyword.lower().strip()

        # Search in title and subjects
        if "journal_title" in journal_df.columns and "subjects" in journal_df.columns:
            mask = journal_df["journal_title"].apply(
                lambda t: keyword_lower in str(t).lower()
            ) | journal_df["subjects"].apply(
                lambda subs: any(
                    keyword_lower in str(s).lower()
                    for s in (
                        subs if isinstance(subs, list)
                        else [str(subs)] if pd.notna(subs) else []
                    )
                )
            )

            results = journal_df[mask]
            results = results.head(limit)

            return [
                {
                    "title": row.get("journal_title", ""),
                    "issn": row.get("journal_issn", ""),
                    "publisher": row.get("publisher", ""),
                    "subjects": row.get("subjects", []),
                }
                for _, row in results.iterrows()
            ]

        return []


# Create singleton instance
_default_journal_service: Optional[JournalService] = None


def get_journal_service() -> JournalService:
    """Get or create a default JournalService instance."""
    global _default_journal_service
    if _default_journal_service is None:
        _default_journal_service = JournalService()
    return _default_journal_service
