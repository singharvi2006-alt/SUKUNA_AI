"""E2E smoke test mimicking app.py's exact recommendation flow."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from src.dataset_loader import find_datasets, load_csv_dataset
from src.services.journal_service import get_journal_service
from src.recommender import TFIDFRecommender, RecommendationConfig
from src.utils import export_results_csv
from src.services.history_service import HistoryService

# --- 1. Data load (as app.py does after find_datasets fix) ---
datasets = find_datasets()
csvs = [d for d in datasets if d["type"] == "csv" and "processed" not in str(d["path"])]
assert csvs, f"no CSV dataset found: {datasets}"
print(f"[1] Dataset found: {csvs[0]['path'].name}")
journal_df, load_err = load_csv_dataset(csvs[0]["path"])
assert journal_df is not None, f"load error: {load_err}"
print(f"    Loaded {len(journal_df)} journals")

# --- 2. Journal Finder flow: normalize -> filter -> FIT -> recommend ---
service = get_journal_service()
normalized_df = service.normalize_for_recommendation(journal_df)
recommender = TFIDFRecommender()
recommender.fit(normalized_df)  # <-- the fix
results = recommender.recommend(
    normalized_df,
    title="Deep learning for early detection of diabetic retinopathy",
    abstract="We propose a convolutional neural network approach to screen fundus images for diabetic retinopathy in primary care settings.",
    keywords=["deep learning", "diabetic retinopathy", "image classification"],
    subjects=None,
    config=RecommendationConfig(n_recommendations=5, similarity_threshold=0.0),
)
meaningful = [r for r in results if r.journal_title != "No Match"]
assert meaningful, "No Match only — fit() fix not effective"
print(f"[2] Journal Finder: {len(meaningful)} real recommendations")
for r in meaningful[:3]:
    print(f"    #{r.rank} {r.journal_title}  score={r.similarity_score:.4f}  OA={r.open_access}")

# --- 3. Subject-filtered flow (fit on FILTERED df) ---
filtered_df = service.filter_by_subjects(normalized_df, ["medicine"])
if filtered_df.empty:
    print("[3] No journals in 'medicine' filter — empty-state branch exercised (warning path)")
else:
    recommender2 = TFIDFRecommender()
    recommender2.fit(filtered_df)
    r2 = recommender2.recommend(
        filtered_df,
        title="Deep learning for diabetic retinopathy screening",
        keywords=["deep learning", "diabetic retinopathy"],
        subjects=["medicine"],
        config=RecommendationConfig(n_recommendations=3, similarity_threshold=0.0),
    )
    m2 = [r for r in r2 if r.journal_title != "No Match"]
    assert m2, "subject-filtered flow returned No Match only"
    print(f"[3] Subject-filtered: {len(m2)} recommendations from {len(filtered_df)} filtered journals")
    for r in m2[:2]:
        print(f"    #{r.rank} {r.journal_title}  score={r.similarity_score:.4f}")

# --- 4. Paper Upload flow: fit on full normalized df, build query from metadata ---
from src.pdf_processor import PaperMetadata
meta = PaperMetadata(
    title="Machine-learning based prediction of heart failure from routine ECG recordings",
    abstract="This study investigates machine-learning algorithms for predicting heart failure using electrocardiography data.",
    keywords=["heart failure", "machine learning", "ECG"],
    issns=[],
    source="uploaded_pdf",
    confidence=1.0,
)
q = meta.to_query_dict()
recommender3 = TFIDFRecommender()
recommender3.fit(normalized_df)
r3 = recommender3.recommend(
    normalized_df,
    title=q["title"], abstract=q["abstract"], keywords=q["keywords"], subjects=None,
    config=RecommendationConfig(n_recommendations=10, similarity_threshold=0.0),
)
m3 = [r for r in r3 if r.journal_title != "No Match"]
assert m3, "paper-upload flow returned No Match only"
print(f"[4] Paper Upload flow: {len(m3)} recommendations; top = {m3[0].journal_title} ({m3[0].similarity_score:.4f})")

# --- 5. CSV export of the results ---
csv_out = export_results_csv(meaningful)
assert "Journal Title" in csv_out.splitlines()[0]
print(f"[5] CSV export OK ({len(csv_out)} chars)")

# --- 6. History round-trip on a temp DB ---
import tempfile, os
tmpdb = os.path.join(tempfile.mkdtemp(), "hist.sqlite")
hs = HistoryService(tmpdb)
eid = hs.add_entry(q, m3)
assert eid is not None
hist = hs.get_history(limit=5)
assert len(hist) == 1 and hist[0]["actual_results_count"] == len(m3), hist[0]
print(f"[6] History round-trip OK (entry id {eid}, {hist[0]['actual_results_count']} results stored)")

print("\n=== E2E SMOKE PASSED ===")
