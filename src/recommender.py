"""
Recommendation engine module for SUKUNA AI Journal Recommendation System.

Implements a content-based recommendation engine using TF-IDF vectorization
and cosine similarity ranking.
"""

from pathlib import Path
import logging
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import sys
import os
sys.path.insert(0, os.path.dirname(Path(__file__).parent))

from config import DEFAULT_RECOMMENDATION_COUNT, MIN_SIMILARITY_THRESHOLD
from src.preprocessing import (
    create_search_text,
    extract_keywords_from_text,
    get_default_preprocessor,
    PreprocessingConfig,
)

logger = logging.getLogger(__name__)


@dataclass
class RecommendationResult:
    """Result of a journal recommendation query."""
    journal_title: str
    issn: str
    publisher: str
    subjects: List[str]
    description: str
    website: str
    similarity_score: float
    rank: int
    open_access: Optional[bool] = None


@dataclass
class RecommendationConfig:
    """Configuration for recommendation engine."""
    n_recommendations: int = DEFAULT_RECOMMENDATION_COUNT
    similarity_threshold: float = MIN_SIMILARITY_THRESHOLD
    subject_filter: Optional[List[str]] = None
    allow_duplicates: bool = False


class TFIDFRecommender:
    """
    Content-based journal recommendation engine using TF-IDF and cosine similarity.

    The engine combines journal name, subjects, keywords, description, and aims/scope
    into a searchable text field, fits a TF-IDF vectorizer, and calculates cosine
    similarity between user research input and journal corpus.
    """

    def __init__(
        self,
        tfidf_max_features: int = 10000,
        tfidf_ngram_range: Tuple[int, int] = (1, 2),
        tfidf_min_df: int = 2,
        tfidf_max_df: float = 0.95,
        preprocessing_config: Optional[PreprocessingConfig] = None,
    ):
        """
        Initialize the TF-IDF recommender.

        Args:
            tfidf_max_features: Maximum number of TF-IDF features
            tfidf_ngram_range: NGRAM range for vectorizer
            tfidf_min_df: Minimum document frequency
            tfidf_max_df: Maximum document frequency threshold
            preprocessing_config: Text preprocessing configuration
        """
        self.tfidf_max_features = tfidf_max_features
        self.tfidf_ngram_range = tfidf_ngram_range
        self.tfidf_min_df = tfidf_min_df
        self.tfidf_max_df = tfidf_max_df
        self.preprocessing_config = preprocessing_config or PreprocessingConfig()

        # Model components - None until fit()
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._journal_vectors: Optional[np.ndarray] = None
        self._journal_indices: Optional[np.ndarray] = None
        self._is_fitted: bool = False
        self._fitted_journals_count: int = 0

    def fit(self, journal_df: pd.DataFrame,
            text_column: str = "search_text",
            title_column: str = "journal_title",
            subjects_column: str = "subjects",
            keywords_column: str = "keywords",
            description_column: str = "description") -> "TFIDFRecommender":
        """
        Fit the TF-IDF vectorizer on journal corpus.

        Args:
            journal_df: DataFrame with journal metadata
            text_column: Name of column containing combined search text
            title_column: Name of journal title column
            subjects_column: Name of subjects column
            keywords_column: Name of keywords column
            description_column: Name of description/aims scope column

        Returns:
            Self for method chaining
        """
        logger.info("Fitting TF-IDF recommender on %d journals", len(journal_df))

        if journal_df is None or journal_df.empty:
            raise ValueError("Journal DataFrame is None or empty")

        # Create combined search text for each journal if not already present
        if text_column not in journal_df.columns or journal_df[text_column].isna().all():
            logger.info("Creating combined search text column")
            search_texts = journal_df.apply(
                lambda row: create_search_text(
                    title=row.get(title_column),
                    abstract=row.get(description_column),
                    keywords=row.get(keywords_column) if isinstance(
                        row.get(keywords_column), list) else (
                            [row.get(keywords_column)] if row.get(keywords_column) else None),
                    subjects=row.get(subjects_column) if isinstance(
                        row.get(subjects_column), list) else (
                        [row.get(subjects_column)] if row.get(subjects_column) else None),
                    description=row.get(description_column),
                    config=self.preprocessing_config,
                ),
                axis=1
            )
            # Fallback: create from individual columns if search_text column doesn't exist
            if text_column not in journal_df.columns:
                journal_df[text_column] = search_texts
        else:
            # Ensure all texts are properly filled
            journal_df[text_column] = journal_df[text_column].apply(
                lambda x: x if x else ""
            )

        # Fill any remaining NaN values
        journal_df[text_column] = journal_df[text_column].fillna("")

        # Fit TF-IDF vectorizer
        # Adjust min_df/max_df for small datasets to satisfy sklearn's
        # max_df * n_docs >= min_df constraint
        n_docs = len(journal_df)
        min_df = min(self.tfidf_min_df, max(1, n_docs))
        max_df = self.tfidf_max_df if n_docs >= 2 else 1.0
        if max_df * n_docs < min_df:
            max_df = min(min_df / n_docs, 1.0)
            min_df = 1

        self._vectorizer = TfidfVectorizer(
            max_features=self.tfidf_max_features,
            ngram_range=self.tfidf_ngram_range,
            min_df=min_df,
            max_df=max_df,
            stop_words="english",
        )

        # Transform the journal corpus
        self._journal_vectors = self._vectorizer.fit_transform(journal_df[text_column])

        # Store indices
        self._journal_indices = np.arange(len(journal_df))

        self._is_fitted = True
        self._fitted_journals_count = len(journal_df)

        logger.info(
            "TF-IDF fitted successfully: %d journals, %d features",
            self._fitted_journals_count,
            self._vectorizer.vocabulary_.__len__() if self._vectorizer else 0
        )

        return self

    def transform_query(self,
                        title: Optional[str] = None,
                        abstract: Optional[str] = None,
                        keywords: Optional[List[str]] = None,
                        subjects: Optional[List[str]] = None,
                        description: Optional[str] = None) -> Optional[np.ndarray]:
        """
        Transform research query into TF-IDF vector.

        Args:
            title: Research paper title
            abstract: Research paper abstract
            keywords: Research paper keywords
            subjects: Research paper subjects
            description: Additional description

        Returns:
            TF-IDF vector for the query, or None if input is empty
        """
        if self._vectorizer is None:
            raise RuntimeError(
                "Recommender not fitted. Call fit() before transforming queries."
            )

        # Create search text from query components
        search_text = create_search_text(
            title=title,
            abstract=abstract,
            keywords=keywords,
            subjects=subjects,
            description=description,
            config=self.preprocessing_config,
        )

        if search_text is None or search_text == "":
            logger.warning("Empty search text from query components")
            return None

        # Transform using the fitted vectorizer
        query_vector = self._vectorizer.transform([search_text])

        return query_vector

    def calculate_similarity(
        self, query_vector: np.ndarray
    ) -> np.ndarray:
        """
        Calculate cosine similarity between query and journal vectors.

        Args:
            query_vector: TF-IDF vector of the research query

        Returns:
            Array of cosine similarity scores, one per journal
        """
        if self._journal_vectors is None:
            raise RuntimeError("Journal vectors not available. Call fit() first.")

        if query_vector is None:
            raise ValueError("Query vector is None")

        # Calculate cosine similarity
        similarities = cosine_similarity(query_vector, self._journal_vectors).flatten()

        return similarities

    def recommend(
        self,
        journal_df: pd.DataFrame,
        title: Optional[str] = None,
        abstract: Optional[str] = None,
        keywords: Optional[List[str]] = None,
        subjects: Optional[List[str]] = None,
        description: Optional[str] = None,
        config: Optional[RecommendationConfig] = None,
    ) -> List[RecommendationResult]:
        """
        Generate journal recommendations for research input.

        Args:
            journal_df: DataFrame with journal metadata
            title: Research paper title
            abstract: Research paper abstract
            keywords: Research paper keywords
            subjects: Research paper subjects/filters
            description: Additional research description
            config: Recommendation configuration

        Returns:
            List of RecommendationResult sorted by similarity score
        """
        if config is None:
            config = RecommendationConfig()

        # Validate input
        has_content = any([
            title and str(title).strip(),
            abstract and str(abstract).strip(),
            keywords and len(keywords) > 0,
        ])

        if not has_content:
            # Return empty results with meaningful message
            return self._empty_results(
                config.n_recommendations,
                "No research input provided. Please enter a title, abstract, or keywords."
            )

        # Transform query to TF-IDF vector
        try:
            query_vector = self.transform_query(
                title=title,
                abstract=abstract,
                keywords=keywords,
                subjects=subjects,
                description=description,
            )
        except Exception as e:
            logger.error("Error transforming query: %s", str(e))
            return self._empty_results(
                config.n_recommendations,
                f"Error processing research input: {str(e)}"
            )

        if query_vector is None:
            return self._empty_results(
                config.n_recommendations,
                "Could not generate search vector from provided input."
            )

        # Calculate similarities
        try:
            similarities = self.calculate_similarity(query_vector)
        except Exception as e:
            logger.error("Error calculating similarity: %s", str(e))
            return self._empty_results(
                config.n_recommendations,
                f"Error calculating similarity: {str(e)}"
            )

        # Create result series with similarity scores
        if journal_df.empty:
            return self._empty_results(config.n_recommendations, "No journals available")

        # Build results dataframe
        results_df = journal_df.copy()
        results_df["_similarity"] = similarities

        # Apply subject filter if specified
        if config.subject_filter and "subjects" in results_df.columns:
            filter_lower = [s.lower() for s in config.subject_filter]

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
                return any(filter_s in item for item in items for filter_s in filter_lower)

            mask = results_df["subjects"].apply(_subjects_match)
            results_df = results_df[mask]

        # Handle case where filtering removes all results
        if results_df.empty:
            return self._empty_results(
                config.n_recommendations,
                "No journals match the subject filter criteria."
            )

        # Sort by similarity score (descending)
        results_df = results_df.sort_values(
            by="_similarity", ascending=False
        )

        # Get top N
        top_n = min(config.n_recommendations, len(results_df))
        top_results = results_df.head(top_n)

        # Build recommendation results
        recommendations = []
        for rank_idx, (_, row) in enumerate(top_results.iterrows(), 1):
            similarity_score = float(row["_similarity"])

            # Apply similarity threshold
            if similarity_score < config.similarity_threshold:
                # Still include but mark as very low
                pass

            # Extract journal metadata
            journal_title = row.get("journal_title", "Unknown Journal")
            issn = row.get("journal_issn", "")
            publisher = row.get("publisher", "")
            subjects_val = row.get("subjects", [])
            description = row.get("description", "")
            website = row.get("website", "")
            open_access = row.get("open_access")

            # Handle subjects - ensure it's a list
            if isinstance(subjects_val, list):
                subjects_list = [str(s).strip().lower() for s in subjects_val if str(s).strip()]
            elif pd.notna(subjects_val):
                subjects_list = [str(subjects_val).strip().lower()]
            else:
                subjects_list = []

            # Handle ISSN - format it
            if isinstance(issn, str) and issn.strip():
                issn_clean = issn.strip()
            else:
                issn_clean = ""

            # Handle website - ensure it's a proper URL
            if isinstance(website, str) and website.strip():
                website_clean = website.strip()
                if not website_clean.startswith(("http://", "https://")):
                    website_clean = f"https://{website_clean}"
            else:
                website_clean = ""

            # Build recommendation result
            result = RecommendationResult(
                journal_title=str(journal_title).strip() or "Unknown Journal",
                issn=issn_clean,
                publisher=str(publisher).strip() or "",
                subjects=subjects_list,
                description=str(description).strip() or "",
                website=website_clean,
                similarity_score=similarity_score,
                rank=rank_idx,
                open_access=open_access,
            )

            recommendations.append(result)

        # If we have fewer results than requested, pad with low-similarity entries
        while len(recommendations) < config.n_recommendations:
            recommendations.append(self._create_padding_result(
                config.n_recommendations - len(recommendations)
            ))

        # Deduplicate by journal title
        if not config.allow_duplicates:
            seen_titles = set()
            deduped = []
            for rec in recommendations:
                title_lower = rec.journal_title.lower()
                if title_lower not in seen_titles:
                    seen_titles.add(title_lower)
                    deduped.append(rec)
                else:
                    logger.debug(
                        "Removing duplicate journal: %s", rec.journal_title
                    )
            recommendations = deduped

        return recommendations

    def _empty_results(
        self, n: int, message: str
    ) -> List[RecommendationResult]:
        """Create empty result list with a message."""
        return [self._create_padding_result(n, message=message)]

    def _create_padding_result(
        self, count: int, message: str = "No meaningful match found"
    ) -> RecommendationResult:
        """Create a padding result for when we need fewer results."""
        return RecommendationResult(
            journal_title="No Match",
            issn="",
            publisher="",
            subjects=[],
            description=message,
            website="",
            similarity_score=0.0,
            rank=1,
        )

    def get_similarity_distribution(
        self, journal_df: pd.DataFrame,
        title: Optional[str] = None,
        abstract: Optional[str] = None,
        keywords: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Get similarity score distribution for a set of journals.

        Args:
            journal_df: DataFrame with journal metadata
            title: Research paper title (optional)
            abstract: Research paper abstract (optional)
            keywords: Research paper keywords (optional)

        Returns:
            Dictionary with distribution statistics
        """
        try:
            query_vector = self.transform_query(
                title=title,
                abstract=abstract,
                keywords=keywords,
            )

            if query_vector is None:
                # Return distribution of existing journal similarities
                # against a generic query
                if self._journal_vectors is None:
                    return {"error": "Model not fitted"}
                # Compute average similarities across all journals
                similarities = self._journal_vectors.toarray().sum(axis=1)
            else:
                similarities = self.calculate_similarity(query_vector)

            # Categorize similarities
            categories = {
                "very_high": sum(1 for s in similarities if s >= 0.7),
                "high": sum(1 for s in similarities if 0.5 <= s < 0.7),
                "moderate": sum(1 for s in similarities if 0.3 <= s < 0.5),
                "low": sum(1 for s in similarities if 0.1 <= s < 0.3),
                "very_low": sum(1 for s in similarities if 0.0 < s < 0.1),
                "zero": sum(1 for s in similarities if s == 0.0),
            }

            total = len(similarities)

            distribution = {
                "total_journals": total,
                "similarities": {
                    "very_high": {
                        "count": categories["very_high"],
                        "percentage": round(categories["very_high"] / total * 100, 2)
                        if total > 0 else 0,
                    },
                    "high": {
                        "count": categories["high"],
                        "percentage": round(categories["high"] / total * 100, 2)
                        if total > 0 else 0,
                    },
                    "moderate": {
                        "count": categories["moderate"],
                        "percentage": round(categories["moderate"] / total * 100, 2)
                        if total > 0 else 0,
                    },
                    "low": {
                        "count": categories["low"],
                        "percentage": round(categories["low"] / total * 100, 2)
                        if total > 0 else 0,
                    },
                    "very_low": {
                        "count": categories["very_low"],
                        "percentage": round(categories["very_low"] / total * 100, 2)
                        if total > 0 else 0,
                    },
                    "zero": {
                        "count": categories["zero"],
                        "percentage": round(categories["zero"] / total * 100, 2)
                        if total > 0 else 0,
                    },
                },
                "statistics": {
                    "mean": round(float(np.mean(similarities)), 4) if total > 0 else 0,
                    "median": round(float(np.median(similarities)), 4) if total > 0 else 0,
                    "min": round(float(np.min(similarities)), 4) if total > 0 else 0,
                    "max": round(float(np.max(similarities)), 4) if total > 0 else 0,
                    "std": round(float(np.std(similarities)), 4) if total > 0 else 0,
                },
            }

            return distribution

        except Exception as e:
            logger.error("Error getting similarity distribution: %s", str(e))
            return {"error": str(e)}

    def save_model(self, save_dir: Path) -> Tuple[bool, Optional[str]]:
        """
        Save the fitted model components to disk.

        Args:
            save_dir: Directory to save model files

        Returns:
            Tuple of (success, error_message)
        """
        try:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)

            if self._vectorizer is not None:
                import joblib
                joblib.dump(self._vectorizer, save_dir / "tfidf_vectorizer.joblib")

            if self._journal_vectors is not None:
                np.save(save_dir / "journal_vectors.npy", self._journal_vectors)

            # Save metadata
            metadata = {
                "fitted_journals_count": self._fitted_journals_count,
                "is_fitted": self._is_fitted,
                "vocabulary_size": (
                    len(self._vectorizer.vocabulary_)
                    if self._vectorizer else 0
                ),
                "vectorizer_config": {
                    "max_features": self.tfidf_max_features,
                    "ngram_range": self.tfidf_ngram_range,
                    "min_df": self.tfidf_min_df,
                    "max_df": self.tfidf_max_df,
                },
                "preprocessing_config": {
                    "remove_stopwords": self.preprocessing_config.remove_stopwords,
                    "stemming": self.preprocessing_config.stemming,
                    "lemmatization": self.preprocessing_config.lemmatization,
                },
            }

            import json
            with open(save_dir / "model_metadata.json", "w") as f:
                json.dump(metadata, f, indent=2)

            logger.info("Model saved to %s", save_dir)
            return True, None

        except Exception as e:
            logger.error("Error saving model: %s", str(e))
            return False, str(e)

    @classmethod
    def load_model(cls, load_dir: Path) -> Tuple[Optional["TFIDFRecommender"], Optional[str]]:
        """
        Load a fitted model from disk.

        Args:
            load_dir: Directory containing saved model files

        Returns:
            Tuple of (recommender, error_message)
        """
        try:
            load_dir = Path(load_dir)
            recommender = cls()

            import joblib
            vectorizer_path = load_dir / "tfidf_vectorizer.joblib"
            vectors_path = load_dir / "journal_vectors.npy"
            metadata_path = load_dir / "model_metadata.json"

            if not vectorizer_path.exists():
                return None, "TF-IDF vectorizer file not found"

            if not metadata_path.exists():
                return None, "Model metadata file not found"

            # Load vectorizer
            recommender._vectorizer = joblib.load(vectorizer_path)

            # Load vectors
            recommender._journal_vectors = np.load(vectors_path)

            # Load metadata
            with open(metadata_path, "r") as f:
                metadata = json.load(f)

            recommender._is_fitted = metadata.get("is_fitted", False)
            recommender._fitted_journals_count = metadata.get(
                "fitted_journals_count", 0
            )

            # Set vocabulary size from loaded vectorizer
            if recommender._vectorizer is not None:
                recommender._vectorizer.vocabulary_ = metadata.get(
                    "vocabulary", {}
                )

            logger.info("Model loaded from %s", load_dir)
            return recommender, None

        except Exception as e:
            logger.error("Error loading model: %s", str(e))
            return None, str(e)


# Convenience function for quick recommendations
def quick_recommend(
    journal_df: pd.DataFrame,
    title: Optional[str] = None,
    abstract: Optional[str] = None,
    keywords: Optional[List[str]] = None,
    subjects: Optional[List[str]] = None,
    n_recommendations: int = DEFAULT_RECOMMENDATION_COUNT,
) -> List[RecommendationResult]:
    """
    Quick recommendation function - fits and recommends in one call.

    Args:
        journal_df: DataFrame with journal metadata
        title: Research paper title
        abstract: Research paper abstract
        keywords: Research paper keywords
        subjects: Research paper subjects/filters
        n_recommendations: Number of recommendations

    Returns:
        List of RecommendationResult
    """
    recommender = TFIDFRecommender()
    config = RecommendationConfig(n_recommendations=n_recommendations)

    # Need to fit first, then recommend
    # Create search text column if not present
    if "search_text" not in journal_df.columns:
        journal_df = journal_df.copy()
        journal_df["search_text"] = journal_df.apply(
            lambda row: create_search_text(
                title=row.get("journal_title"),
                abstract=row.get("description"),
                keywords=row.get("keywords"),
                subjects=row.get("subjects"),
                description=row.get("description"),
            ),
            axis=1
        )

    recommender.fit(journal_df)
    return recommender.recommend(
        journal_df,
        title=title,
        abstract=abstract,
        keywords=keywords,
        subjects=subjects,
        config=config,
    )
