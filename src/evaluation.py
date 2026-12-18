"""
Evaluation module for SUKUNA AI Journal Recommendation System.

Provides metrics and visualizations for evaluating recommendation quality.
"""

import logging
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass
import numpy as np
import pandas as pd

import sys
import os
from pathlib import Path
sys.path.insert(0, os.path.dirname(Path(__file__).parent))

from config import EVALUATION_K_VALUES
from src.preprocessing import extract_keywords_from_text
from src.recommender import TFIDFRecommender, RecommendationResult, RecommendationConfig

logger = logging.getLogger(__name__)


@dataclass
class RelevanceLabel:
    """Label indicating whether a journal is relevant for a topic."""
    journal_title: str
    journal_issn: str
    is_relevant: bool
    reason: Optional[str] = None


@dataclass
class EvaluationConfig:
    """Configuration for evaluation metrics."""
    k_values: List[int] = None
    relevance_labels: List[RelevanceLabel] = None

    def __post_init__(self):
        if self.k_values is None:
            self.k_values = EVALUATION_K_VALUES
        if self.relevance_labels is None:
            self.relevance_labels = []


@dataclass
class EvaluationMetrics:
    """Computed evaluation metrics."""
    precision_at_k: Dict[int, float] = None
    recall_at_k: Dict[int, float] = None
    MAP: float = 0.0  # Mean Average Precision
    coverage: float = 0.0
    avg_similarity: float = 0.0
    similarity_distribution: Dict[str, Any] = None
    error: Optional[str] = None

    def __post_init__(self):
        if self.precision_at_k is None:
            self.precision_at_k = {}
        if self.recall_at_k is None:
            self.recall_at_k = {}
        if self.similarity_distribution is None:
            self.similarity_distribution = {}


def compute_precision_at_k(
    recommended: List[RecommendationResult],
    relevant_indices: set,
    k: int
) -> float:
    """
    Compute Precision@K.

    Precision@K = (number of relevant items in top K recommendations) / K

    Args:
        recommended: List of recommended items (sorted by similarity)
        relevant_indices: Set of indices that are relevant
        k: Cutoff rank

    Returns:
        Precision@K score
    """
    if not recommended or k <= 0:
        return 0.0

    # Get top K recommendations
    top_k = recommended[:k]

    if not top_k:
        return 0.0

    # Count relevant items in top K
    relevant_in_top_k = sum(
        1 for rec in top_k
        # Check if this journal is relevant
        # We'll use a simple check - if the journal is in relevant indices
        # In practice, this would compare journal titles/ISSNs
    )

    # Since we don't have direct index mapping, compute based on title matching
    relevant_count = 0
    for rec in top_k:
        for rel_title in relevant_indices:
            if rec.journal_title.lower() == rel_title.lower():
                relevant_count += 1
                break

    precision = relevant_count / k
    return round(precision, 4)


def compute_recall_at_k(
    recommended: List[RecommendationResult],
    relevant_indices: set,
    k: int,
    total_relevant: int
) -> float:
    """
    Compute Recall@K.

    Recall@K = (number of relevant items in top K recommendations) / total_relevant

    Args:
        recommended: List of recommended items (sorted by similarity)
        relevant_indices: Set of indices that are relevant
        k: Cutoff rank
        total_relevant: Total number of relevant items in corpus

    Returns:
        Recall@K score
    """
    if not recommended or k <= 0 or total_relevant == 0:
        return 0.0

    top_k = recommended[:k]

    if not top_k:
        return 0.0

    # Count relevant items in top K
    relevant_in_top_k = 0
    for rec in top_k:
        for rel_title in relevant_indices:
            if rec.journal_title.lower() == rel_title.lower():
                relevant_in_top_k += 1
                break

    recall = relevant_in_top_k / total_relevant
    return round(recall, 4)


def compute_map(
    recommended: List[RecommendationResult],
    relevant_indices: set,
    max_k: int = None
) -> float:
    """
    Compute Mean Average Precision (MAP).

    Args:
        recommended: List of recommended items (sorted by similarity)
        relevant_indices: Set of indices that are relevant
        max_k: Maximum rank to consider (None = all)

    Returns:
        MAP score
    """
    if not recommended or max_k is None and len(recommended) == 0:
        return 0.0

    if max_k is None:
        max_k = len(recommended)

    # Compute AP for this query
    relevant_count = 0
    ap_sum = 0.0

    for k in range(1, min(max_k, len(recommended)) + 1):
        precision_at_k = compute_precision_at_k(
            recommended[:k], relevant_indices, k
        )
        # Check if the k-th item is relevant
        if k <= len(recommended) and recommended[k-1].journal_title.lower() in relevant_indices:
            relevant_count += 1
            ap_sum += precision_at_k

    if relevant_count == 0:
        return 0.0

    ap = ap_sum / relevant_count
    return round(ap, 4)


def evaluate_recommendations(
    recommender: TFIDFRecommender,
    journal_df: pd.DataFrame,
    test_queries: List[Dict[str, Any]],
    relevance_data: Optional[List[RelevanceLabel]] = None,
    config: Optional[EvaluationConfig] = None,
) -> EvaluationMetrics:
    """
    Evaluate recommendation quality using various metrics.

    Args:
        recommender: Fitted TFIDFRecommender instance
        journal_df: DataFrame with journal metadata
        test_queries: List of query dictionaries with title/abstract/keywords
        relevance_data: Optional relevance labels for computing precision/recall
        config: Evaluation configuration

    Returns:
        EvaluationMetrics with computed scores
    """
    if config is None:
        config = EvaluationConfig()

    metrics = EvaluationMetrics()
    k_values = config.k_values

    try:
        total_queries = len(test_queries)

        # Track metrics across queries
        all_precisions = {k: [] for k in k_values}
        all_recalls = {k: [] for k in k_values}
        average_precisions = []

        # Build set of relevant journal titles if relevance data provided
        relevant_titles = set()
        total_relevant_in_corpus = 0

        if relevance_data:
            for label in relevance_data:
                relevant_titles.add(label.journal_title.lower())
            total_relevant_in_corpus = len(relevant_titles)

        # Process each query
        for i, query in enumerate(test_queries):
            logger.info("Evaluating query %d/%d", i + 1, total_queries)

            # Get recommendations
            title = query.get("title")
            abstract = query.get("abstract")
            keywords = query.get("keywords")
            subjects = query.get("subjects")

            results = recommender.recommend(
                journal_df,
                title=title,
                abstract=abstract,
                keywords=keywords,
                subjects=subjects,
                config=RecommendationConfig(
                    n_recommendations=max(k_values),
                    subject_filter=subjects,
                ),
            )

            if not results or results[0].journal_title == "No Match":
                # No meaningful results for this query
                for k in k_values:
                    all_precisions[k].append(0.0)
                    all_recalls[k].append(0.0)
                average_precisions.append(0.0)
                continue

            # Compute precision@K and recall@K for each k
            for k in k_values:
                precision = compute_precision_at_k(results, relevant_titles, k)
                recall = compute_recall_at_k(
                    results, relevant_titles, k, total_relevant_in_corpus
                )
                all_precisions[k].append(precision)
                all_recalls[k].append(recall)

            # Compute AP for this query
            # Use max_k as the number of results we got
            max_k = min(max(k_values), len(results))
            if relevant_titles:
                ap = compute_map(results, relevant_titles, max_k=max_k)
            else:
                ap = 0.0
            average_precisions.append(ap)

        # Compute averages
        for k in k_values:
            if all_precisions[k]:
                metrics.precision_at_k[k] = round(
                    sum(all_precisions[k]) / len(all_precisions[k]), 4
                )
            else:
                metrics.precision_at_k[k] = 0.0

            if all_recalls[k]:
                metrics.recall_at_k[k] = round(
                    sum(all_recalls[k]) / len(all_recalls[k]), 4
                )
            else:
                metrics.recall_at_k[k] = 0.0

        # Mean Average Precision
        if average_precisions:
            metrics.MAP = round(sum(average_precisions) / len(average_precisions), 4)
        else:
            metrics.MAP = 0.0

        # Coverage: percentage of unique journals recommended across all queries
        all_recommended_titles = set()
        for results in [
            recommender.recommend(
                journal_df,
                title=q.get("title"),
                abstract=q.get("abstract"),
                keywords=q.get("keywords"),
                subjects=q.get("subjects"),
                config=RecommendationConfig(
                    n_recommendations=max(k_values),
                ),
            ) for q in test_queries
        ]:
            for rec in results:
                if rec.journal_title != "No Match":
                    all_recommended_titles.add(rec.journal_title)

        total_journals = len(journal_df)
        if total_journals > 0:
            metrics.coverage = round(
                len(all_recommended_titles) / total_journals * 100, 2
            )
        else:
            metrics.coverage = 0.0

        # Similarity score distribution
        try:
            dist = recommender.get_similarity_distribution(journal_df)
            metrics.similarity_distribution = dist
        except Exception:
            pass

        logger.info(
            "Evaluation complete: MAP=%.4f, Coverage=%.2f%%",
            metrics.MAP, metrics.coverage * 100
        )

    except Exception as e:
        logger.error("Error during evaluation: %s", str(e))
        metrics.error = str(e)

    return metrics


def print_metrics(metrics: EvaluationMetrics) -> str:
    """
    Format evaluation metrics as a human-readable string.

    Args:
        metrics: EvaluationMetrics instance

    Returns:
        Formatted string
    """
    lines = []
    lines.append("=" * 50)
    lines.append("SUKUNA AI - Evaluation Metrics")
    lines.append("=" * 50)
    lines.append("")

    lines.append("Precision@K:")
    for k in sorted(metrics.precision_at_k.keys()):
        lines.append(
            f"  @{k}: {metrics.precision_at_k[k]:.4f}"
        )
    lines.append("")

    lines.append("Recall@K:")
    for k in sorted(metrics.recall_at_k.keys()):
        lines.append(
            f"  @{k}: {metrics.recall_at_k[k]:.4f}"
        )
    lines.append("")

    lines.append(f"Mean Average Precision (MAP): {metrics.MAP:.4f}")
    lines.append(f"Coverage: {metrics.coverage:.2f}%")
    lines.append("")

    if metrics.similarity_distribution:
        dist = metrics.similarity_distribution
        lines.append("Similarity Distribution:")
        for category, info in dist.get("similarities", {}).items():
            lines.append(
                f"  {category}: {info['count']} ({info['percentage']}%)"
            )
        lines.append(
            f"  Mean: {dist.get('statistics', {}).get('mean', 0):.4f}"
        )
        lines.append(
            f"  Min/Max: {dist.get('statistics', {}).get('min', 0):.4f} / "
            f"{dist.get('statistics', {}).get('max', 0):.4f}"
        )
    lines.append("")

    if metrics.error:
        lines.append(f"Error: {metrics.error}")
    lines.append("=" * 50)

    return "\n".join(lines)
