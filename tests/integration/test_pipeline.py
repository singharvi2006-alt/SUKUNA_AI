"""
Integration tests for SUKUNA AI Journal Recommendation System.

Tests the full Streamlit application flow and data pipelines.
"""

import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import numpy as np

# Add project to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.dataset_loader import load_csv_dataset, save_processed_dataset, load_processed_dataset, find_datasets, get_dataset_info
from src.recommender import TFIDFRecommender, quick_recommend
from src.utils import (
    init_session_state, add_to_history, clear_history,
    get_history_entries, export_results_csv, get_theme_colors,
    truncate_text, format_issn, format_subjects, validate_input_title
)
from src.services.journal_service import JournalService, get_journal_service
from src.services.history_service import get_history_service


def test_dataset_loading_pipeline():
    """Test the complete dataset loading pipeline."""
    print("=" * 60)
    print("TEST: Dataset Loading Pipeline")
    print("=" * 60)

    # Test 1: Find datasets
    datasets = find_datasets()
    print(f"✓ Found {len(datasets)} dataset files")
    assert isinstance(datasets, list)

    # Test 2: Create a sample CSV and load it
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        f.write("Journal title,Publisher,ISSN,Subjects,Keywords,Description,Website,Open access\n")
        f.write("Journal of Machine Learning Research,MLR,1548-7193,Computer Science;AI,machine learning;AI,MLR journal,http://jmlr.org,yes\n")
        f.write("Artificial Intelligence Journal,AI Pub,1550-5213,Artificial Intelligence,deep learning,AI research,http://ai-journal.org,no\n")
        csv_path = f.name

    try:
        df, error = load_csv_dataset(Path(csv_path))
        print(f"✓ Loaded CSV: df shape = {df.shape}, error = {error}")
        assert df is not None and not df.empty
        assert error is None

        # Test 3: Save processed dataset
        processed_path = Path("/tmp/doaj_processed.parquet")
        success, error = save_processed_dataset(df, processed_path)
        print(f"✓ Saved processed dataset: success = {success}, error = {error}")
        assert success == True

        # Test 4: Load processed dataset
        df2, error = load_processed_dataset(processed_path)
        print(f"✓ Loaded processed dataset: df shape = {df2.shape}, error = {error}")
        assert df2 is not None and not df2.empty
        assert error is None

        # Test 5: Get dataset info
        info = get_dataset_info(df)
        print(f"✓ Dataset info: {info}")
        assert info["total_records"] == 2

    finally:
        os.unlink(csv_path)
        if processed_path.exists():
            processed_path.unlink()

    print("✓ All dataset loading tests passed\n")


def test_preprocessing_pipeline():
    """Test the text preprocessing pipeline."""
    print("=" * 60)
    print("TEST: Text Preprocessing Pipeline")
    print("=" * 60)

    from src.preprocessing import (
        TextPreprocessor, PreprocessingConfig,
        create_search_text, extract_keywords_from_text,
        normalize_text, normalize_issn, is_valid_issn
    )

    # Test 1: Text normalization
    result = normalize_text("  Hello   World  Test  ")
    assert result == "hello world test", f"Expected 'hello world test', got '{result}'"
    print("✓ Text normalization works")

    # Test 2: Preprocessor
    preprocessor = TextPreprocessor()
    result = preprocessor.preprocess("The quick brown fox jumps over the lazy dog")
    assert result is not None
    print("✓ TextPreprocessor works")

    # Test 3: Create search text
    text = create_search_text(
        title="Machine Learning Research",
        abstract="This paper explores deep learning",
        keywords=["machine", "learning", "AI"],
        subjects=["Computer Science"],
    )
    assert text is not None and len(text) > 0
    print("✓ create_search_text works")

    # Test 4: Keyword extraction
    keywords = extract_keywords_from_text(
        "This is a comprehensive machine learning paper about deep neural networks",
        max_keywords=5
    )
    assert isinstance(keywords, list)
    assert len(keywords) <= 5
    print("✓ Keyword extraction works")

    # Test 5: ISSN normalization
    result = normalize_issn("03780173")
    assert result == "0378-0173", f"Expected '0378-0173', got '{result}'"
    print("✓ ISSN normalization works")

    # Test 6: ISSN validation
    assert is_valid_issn("0378-0173") == True
    assert is_valid_issn("1234-5678") == False
    print("✓ ISSN validation works")

    # Test 7: Format subjects
    result = format_subjects(["Computer Science", "AI"])
    assert result == "Computer Science, AI"
    print("✓ Format subjects works")

    # Test 8: Truncate text
    long_text = "A" * 300
    truncated = truncate_text(long_text, max_chars=100)
    assert len(truncated) == 103
    print("✓ Text truncation works")

    # Test 9: Validate input title
    assert validate_input_title("Valid Title") == True
    assert validate_input_title("") == False
    assert validate_input_title("Ab") == False
    print("✓ Title validation works")

    print("✅ All preprocessing tests passed\n")


def test_recommender_pipeline():
    """Test the recommendation engine pipeline."""
    print("=" * 60)
    print("TEST: Recommendation Engine Pipeline")
    print("=" * 60)

    import pandas as pd
    import numpy as np

    from src.recommender import TFIDFRecommender, quick_recommend, RecommendationConfig
    from src.services.journal_service import JournalService, get_journal_service

    # Create sample journal data
    journal_df = pd.DataFrame({
        "journal_title": [
            "Journal of Machine Learning Research",
            "Artificial Intelligence Journal",
            "Computer Vision Review",
            "Data Mining and Knowledge Discovery",
            "Natural Language Processing Journal",
        ],
        "journal_issn": [
            "1548-7193", "1550-5213", "2049-9652",
            "1573-756X", "2309-4825"
        ],
        "publisher": [
            "MLR Inc.", "AI Pub", "CV Press",
            "DM Pub", "NLP Pub"
        ],
        "subjects": [
            ["Computer Science", "AI", "Machine Learning"],
            ["Artificial Intelligence", "Robotics"],
            ["Computer Vision", "AI"],
            ["Data Mining", "Machine Learning"],
            ["Natural Language Processing"],
        ],
        "keywords": [
            ["machine learning", "AI", "neural networks"],
            ["deep learning", "robotics"],
            ["image processing", "AI"],
            ["data mining", "algorithms"],
            ["NLP", "text mining"],
        ],
        "description": [
            "ML research journal",
            "AI research journal",
            "Computer vision studies",
            "Data mining journal",
            "NLP journal",
        ],
        "website": [
            "http://jmlr.org", "http://ai-journal.org",
            "http://cv-journal.org", "http://dm-journal.org",
            "http://nlp-journal.org"
        ],
        "open_access": [True, False, True, True, False],
    })

    # Test 1: Fit recommender
    recommender = TFIDFRecommender()
    recommender.fit(journal_df)
    assert recommender._is_fitted == True
    assert recommender._fitted_journals_count == 5
    print("✓ TF-IDF recommender can be fitted")

    # Test 2: Generate recommendations
    results = recommender.recommend(
        journal_df,
        title="machine learning",
        abstract="deep neural networks",
    )
    assert isinstance(results, list)
    assert len(results) > 0
    print(f"✓ Generated {len(results)} recommendations")

    # Test 3: Check result structure
    for result in results:
        assert hasattr(result, 'journal_title')
        assert hasattr(result, 'similarity_score')
        assert hasattr(result, 'rank')
        assert hasattr(result, 'issn')
        assert hasattr(result, 'publisher')
        assert hasattr(result, 'subjects')
        assert hasattr(result, 'description')
        assert hasattr(result, 'website')
        print(f"  - {result.journal_title}: similarity={result.similarity_score:.3f}")

    # Test 4: Quick recommend function
    quick_results = quick_recommend(
        journal_df,
        title="machine learning",
        n_recommendations=3,
    )
    assert isinstance(quick_results, list)
    assert len(quick_results) > 0
    print("✓ quick_recommend function works")

    # Test 5: Subject filtering
    service = get_journal_service()
    filtered_df = service.filter_by_subjects(journal_df, ["Computer Science"])
    assert len(filtered_df) <= len(journal_df)
    print(f"✓ Subject filtering works (reduced from {len(journal_df)} to {len(filtered_df)} journals)")

    # Test 6: Normalize for recommendation
    normalized_df = service.normalize_for_recommendation(journal_df)
    assert "journal_title" in normalized_df.columns
    assert "subjects" in normalized_df.columns
    print("✓ Data normalization works")

    # Test 7: Similarity distribution
    dist = recommender.get_similarity_distribution(journal_df)
    assert isinstance(dist, dict)
    print(f"✓ Similarity distribution calculated: {dist.get('statistics', {})}")

    # Test 8: Recommendation with config
    config = RecommendationConfig(
        n_recommendations=3,
        similarity_threshold=0.1,
        subject_filter=["Artificial Intelligence"],
    )
    results_with_config = recommender.recommend(
        journal_df,
        title="machine learning",
        config=config,
    )
    print(f"✓ Recommendation with config works ({len(results_with_config)} results)")

    print("✅ All recommender tests passed\n")


def test_evaluation_pipeline():
    """Test the evaluation pipeline."""
    print("=" * 60)
    print("TEST: Evaluation Pipeline")
    print("=" * 60)

    import pandas as pd
    import numpy as np

    from src.recommender import TFIDFRecommender
    from src.evaluation import (
        EvaluationMetrics, compute_precision_at_k,
        compute_recall_at_k, compute_map, print_metrics,
        evaluate_recommendations, RelevanceLabel,
    )
    from src.recommender import RecommendationResult

    # Create sample journal data
    journal_df = pd.DataFrame({
        "journal_title": [
            "Journal of Machine Learning Research",
            "Artificial Intelligence Journal",
            "Computer Vision Review",
            "Data Mining and Knowledge Discovery",
        ],
        "journal_issn": ["1548-7193", "1550-5213", "2049-9652", "1573-756X"],
        "publisher": ["MLR Inc.", "AI Pub", "CV Press", "DM Pub"],
        "subjects": [
            ["Computer Science", "AI"],
            ["Artificial Intelligence"],
            ["Computer Vision"],
            ["Data Mining"],
        ],
        "keywords": [
            ["machine learning", "AI"],
            ["deep learning"],
            ["image processing"],
            ["data mining"],
        ],
        "description": ["ML journal", "AI research", "Computer vision", "Data mining"],
        "website": ["http://example1.com", "http://example2.com", "http://example3.com", "http://example4.com"],
        "open_access": [True, False, True, True],
    })

    # Fit recommender
    recommender = TFIDFRecommender()
    recommender.fit(journal_df)

    # Create test queries
    test_queries = [
        {"title": "machine learning", "abstract": "deep neural networks"},
        {"title": "computer vision", "abstract": "image processing"},
    ]

    # Relevance labels (which journals are relevant to which topics)
    relevance_data = [
        # Machine learning queries are relevant to Journal of ML Research
        RelevanceLabel(journal_title="Journal of Machine Learning Research", journal_issn="1548-7193", is_relevant=True, reason="ML topic"),
        # AI journals are relevant to AI queries
        RelevanceLabel(journal_title="Artificial Intelligence Journal", journal_issn="1550-5213", is_relevant=True, reason="AI topic"),
    ]

    # Evaluate recommendations
    metrics = evaluate_recommendations(
        recommender,
        journal_df,
        test_queries,
        relevance_data=relevance_data,
    )

    assert isinstance(metrics, EvaluationMetrics)
    print(f"✓ Evaluation metrics computed:")
    print(f"  - Precision@1: {metrics.precision_at_k.get(1, 0):.4f}")
    print(f"  - Precision@3: {metrics.precision_at_k.get(3, 0):.4f}")
    print(f"  - Recall@1: {metrics.recall_at_k.get(1, 0):.4f}")
    print(f"  - Recall@3: {metrics.recall_at_k.get(3, 0):.4f}")
    print(f"  - MAP: {metrics.MAP:.4f}")
    print(f"  - Coverage: {metrics.coverage:.2f}%")

    # Test individual metric computation
    results = recommender.recommend(
        journal_df,
        title="machine learning",
    )

    precision = compute_precision_at_k(results, {"Journal of Machine Learning Research"}, k=1)
    print(f"✓ compute_precision_at_k: {precision:.4f}")

    recall = compute_recall_at_k(
        results, {"Journal of Machine Learning Research"}, k=1, total_relevant=1
    )
    print(f"✓ compute_recall_at_k: {recall:.4f}")

    map_score = compute_map(results, {"Journal of Machine Learning Research"}, max_k=1)
    print(f"✓ compute_map: {map_score:.4f}")

    # Test metrics formatting
    report = print_metrics(metrics)
    assert "Precision" in report
    assert "Recall" in report
    assert "MAP" in report
    print("✓ Metrics formatting works")

    print("✅ All evaluation tests passed\n")


def test_history_service():
    """Test the SQLite history service."""
    print("=" * 60)
    print("TEST: History Service")
    print("=" * 60)

    from src.services.history_service import get_history_service, clear_history

    # Initialize history service
    history_service = get_history_service()

    # Test adding entries
    journal_df = pd.DataFrame({
        "journal_title": ["Journal of Machine Learning Research"],
        "journal_issn": ["1548-7193"],
        "publisher": ["MLR Inc."],
        "subjects": [["Computer Science"]],
        "keywords": [["machine learning"]],
        "description": ["ML journal"],
        "website": ["http://example.com"],
        "open_access": [True],
    })

    recommender = TFIDFRecommender()
    recommender.fit(journal_df)

    results = recommender.recommend(
        journal_df,
        title="machine learning",
    )

    # Add to history
    entry_id = history_service.add_entry(
        {"title": "machine learning", "abstract": "deep neural networks"},
        results
    )
    print(f"✓ Added history entry ID: {entry_id}")

    # Test getting history
    entries = history_service.get_history(limit=5)
    assert len(entries) >= 1
    print(f"✓ Retrieved {len(entries)} history entries")

    # Test getting entry by ID
    entry = history_service.get_entry_by_id(entry_id)
    assert entry is not None
    assert entry["id"] == entry_id
    print(f"✓ Retrieved entry by ID: {entry['id']}")

    # Test deleting entry
    deleted = history_service.delete_entry(entry_id)
    assert deleted == True
    print(f"✓ Deleted history entry")

    # Test clearing all
    # Re-add and clear
    entry_id2 = history_service.add_entry(
        {"title": "computer vision", "abstract": "image processing"},
        results
    )
    history_service.clear_all()
    entries_after_clear = history_service.get_history(limit=5)
    assert len(entries_after_clear) == 0
    print("✓ Cleared all history entries")

    # Test stats
    stats = history_service.get_stats()
    assert "total_entries" in stats
    print(f"✓ Got history stats: {stats}")

    print("✅ All history service tests passed\n")


def test_utils_pipeline():
    """Test utility functions pipeline."""
    print("=" * 60)
    print("TEST: Utility Functions Pipeline")
    print("=" * 60)

    from src.utils import (
        init_session_state, add_to_history, clear_history,
        get_history_entries, export_results_csv, get_theme_colors,
        format_issn, format_subjects, truncate_text,
        validate_input_title, is_valid_issn_check, safe_query_params,
        set_query_params, clear_query_params, display_journal_card
    )

    # Test init_session_state
    # We can't fully test this in headless mode, but we can check the function runs
    try:
        init_session_state()
        print("✓ init_session_state runs without error")
    except Exception as e:
        print(f"! init_session_state note: {e}")

    # Test format_issn
    assert format_issn("03780173") == "0378-0173"
    assert format_issn("") == "N/A"
    assert format_issn(None) == "N/A"
    print("✓ format_issn works")

    # Test format_subjects
    assert format_subjects(["CS", "AI"]) == "CS, AI"
    assert format_subjects([]) == "N/A"
    print("✓ format_subjects works")

    # Test truncate_text
    long_text = "A" * 500
    truncated = truncate_text(long_text, max_chars=100)
    assert len(truncated) == 103
    print("✓ truncate_text works")

    # Test validate_input_title
    assert validate_input_title("Valid Title") == True
    assert validate_input_title("") == False
    assert validate_input_title("  ") == False
    print("✓ validate_input_title works")

    # Test is_valid_issn_check
    assert is_valid_issn_check("0378-0173") == True
    assert is_valid_issn_check("1234-5678") == False
    print("✓ is_valid_issn_check works")

    # Test export_results_csv
    from src.recommender import RecommendationResult
    results = [
        RecommendationResult(
            journal_title="Journal A",
            issn="1111-1111",
            publisher="Pub A",
            subjects=["CS"],
            description="Journal A",
            website="http://a.com",
            similarity_score=0.9,
            rank=1,
        ),
    ]
    csv_data = export_results_csv(results)
    assert isinstance(csv_data, str)
    assert "Rank" in csv_data or "Journal" in csv_data
    print("✓ export_results_csv works")

    # Test get_theme_colors
    colors = get_theme_colors()
    assert isinstance(colors, dict)
    assert "primary" in colors
    print("✓ get_theme_colors works")

    # Test safe query params
    result = safe_query_params()
    assert isinstance(result, dict)
    print("✓ safe_query_params works")

    # Test set and clear query params
    set_query_params(test_key="test_value")
    clear_query_params()
    print("✓ set_clear_query_params works")

    print("✅ All utility tests passed\n")


if __name__ == "__main__":
    test_dataset_loading_pipeline()
    test_preprocessing_pipeline()
    test_recommender_pipeline()
    test_evaluation_pipeline()
    test_history_service()
    test_utils_pipeline()
    print("=" * 60)
    print("ALL INTEGRATION TESTS PASSED!")
    print("=" * 60)
