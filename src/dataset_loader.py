"""
Dataset loading module for SUKUNA AI Journal Recommendation System.

Handles loading, cleaning, and processing of DOAJ journal metadata.
"""

import re
import hashlib
from datetime import datetime, timezone
from typing import List, Dict, Optional, Any, Tuple
from pathlib import Path

import pandas as pd
import numpy as np

# Import config paths
import sys
import os
sys.path.insert(0, os.path.dirname(Path(__file__).parent.parent))
from config import DATA_DIR


def get_timestamp() -> str:
    """Return ISO format timestamp."""
    return datetime.now(timezone.utc).isoformat()


def compute_hash(content: str) -> str:
    """Compute SHA256 hash of content string."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def normalize_text(text: Optional[str]) -> Optional[str]:
    """
    Normalize text by lowercasing, stripping whitespace,
    and removing excess internal whitespace.
    """
    if text is None or text == "":
        return None
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    text = text.lower()
    return text if text else None


def normalize_column_names(df: pd.DataFrame,
                           column_mapping: Dict[str, List[str]]) -> pd.DataFrame:
    """
    Rename DataFrame columns based on a mapping dictionary.
    The mapping is from standard names to lists of possible variations.
    Only renames columns that exist in the DataFrame.
    """
    if column_mapping is None:
        return df

    # Build reverse mapping: variation -> standard name
    reverse_mapping = {}
    for standard_name, variations in column_mapping.items():
        for variation in variations:
            if variation in df.columns:
                reverse_mapping[variation] = standard_name

    if not reverse_mapping:
        return df

    df = df.rename(columns=reverse_mapping)
    return df


def clean_journal_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and standardize journal metadata.
    Handles missing values, duplicates, and text normalization.
    """
    if df is None or df.empty:
        return df

    # Make a copy to avoid modifying original
    cleaned = df.copy()

    # Build case-insensitive column lookup
    column_lower_map = {col.lower().strip(): col for col in cleaned.columns}

    # --- Combine ISSN (print) and EISSN (online) into journal_issn ---
    # Prefer print ISSN; fall back to eISSN if print is missing.
    issn_col = column_lower_map.get("journal_issn")
    eissn_col = column_lower_map.get("journal_eissn")

    if issn_col is None and eissn_col is not None:
        # Rename eISSN column to journal_issn so downstream code finds it
        cleaned = cleaned.rename(columns={eissn_col: "journal_issn"})
        issn_col = "journal_issn"
        eissn_col = None
    elif issn_col is not None and eissn_col is not None:
        # Fill missing print ISSN with eISSN
        cleaned["journal_issn"] = cleaned[issn_col].where(
            cleaned[issn_col].notna() & (cleaned[issn_col].astype(str).str.strip() != ""),
            cleaned[eissn_col],
        )
        # Drop the original eISSN column to avoid confusion
        cleaned = cleaned.drop(columns=[eissn_col])

    # Normalize text columns (only string columns)
    text_columns = ["journal_title", "publisher", "description", "website"]
    for col in text_columns:
        if col in column_lower_map:
            orig_col = column_lower_map[col]
            cleaned[orig_col] = cleaned[orig_col].apply(normalize_text)

    # Handle subjects and keywords - they might be strings, lists, or numpy arrays
    for col in ["subjects", "keywords"]:
        if col in column_lower_map:
            orig_col = column_lower_map[col]
            # Check if already processed (contains lists or arrays)
            sample = cleaned[orig_col].dropna().iloc[0] if not cleaned[orig_col].dropna().empty else None
            if sample is not None and not isinstance(sample, (list, np.ndarray)):
                # Process as string
                cleaned[orig_col] = cleaned[orig_col].apply(
                    lambda x: (
                        [s.strip() for s in re.split(r"[,;/]+", str(x))
                         if s.strip()]
                        if pd.notna(x) and str(x).strip()
                        else []
                    )
                )

    # Handle missing values - fill with empty string then normalize
    fill_columns = ["journal_title", "publisher", "description", "website"]
    for col in fill_columns:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].fillna("")

    # For subjects/keywords, fill with empty list
    for col in ["subjects", "keywords"]:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].apply(
                lambda x: (
                    list(x) if isinstance(x, np.ndarray) else
                    (x if isinstance(x, list) else ([] if pd.isna(x) else x))
                    if np.isscalar(x) else x
                )
            )

    # Remove exact duplicate journals based on title and ISSN
    duplicate_columns = [c for c in ["journal_title", "journal_issn"] if c in cleaned.columns]
    if duplicate_columns:
        cleaned = cleaned.drop_duplicates(subset=duplicate_columns, keep="first")

    # Standardize open access field - DOAJ uses "Yes"/"No"
    if "open_access" in cleaned.columns:
        oa_mapping = {"yes": True, "y": True, "true": True, "1": True,
                      "no": False, "n": False, "false": False, "0": False}
        cleaned["open_access"] = cleaned["open_access"].apply(
            lambda x: oa_mapping.get(str(x).strip().lower(), None)
            if pd.notna(x) and str(x).strip() else None
        )

    # Normalize APC to numeric where possible
    if "apc" in cleaned.columns:
        cleaned["apc_numeric"] = cleaned["apc"].apply(
            lambda x: _parse_numeric(x) if pd.notna(x) and str(x).strip() else None
        )

    return cleaned


def _parse_numeric(value: Any) -> Optional[float]:
    """Parse a numeric value from a string, returning None if not possible."""
    try:
        cleaned_str = str(value).strip()
        if not cleaned_str:
            return None
        # Remove common currency/format characters
        cleaned_str = cleaned_str.replace(",", "").replace("$", "").replace("USD", "").strip()
        return float(cleaned_str)
    except (ValueError, TypeError):
        return None


def process_dataset(
    csv_path: Path,
    processed_path: Optional[Path] = None,
    force_refresh: bool = False,
) -> Tuple[Optional[pd.DataFrame], Optional[str], Optional[Dict[str, Any]]]:
    """
    Load, clean, and process the DOAJ journal dataset with caching.

    Attempts to load a previously processed parquet file first (unless
    force_refresh is True). Otherwise loads the raw CSV, cleans it, and
    saves the processed result as parquet for fast future loading.

    Returns:
        Tuple of (DataFrame, error_message, processing_stats).
        If error_message is not None, the DataFrame will be None.
    """
    stats: Dict[str, Any] = {
        "source": str(csv_path),
        "loaded_from": None,
        "raw_records": 0,
        "cleaned_records": 0,
        "duplicates_removed": 0,
        "missing_title": 0,
        "missing_issn": 0,
        "open_access_count": 0,
        "processed_at": get_timestamp(),
    }

    # Try processed parquet cache first (unless refresh forced)
    if processed_path is not None and not force_refresh and processed_path.exists():
        df, error = load_processed_dataset(processed_path)
        if df is not None and not df.empty:
            stats["loaded_from"] = "processed_parquet"
            stats["raw_records"] = len(df)
            stats["cleaned_records"] = len(df)
            return df, None, stats
        # Cache invalid — fall through to raw CSV

    # Load raw CSV
    df, error = load_csv_dataset(csv_path)
    if error is not None:
        return None, error, stats

    stats["loaded_from"] = "raw_csv"
    stats["raw_records"] = len(df)

    # Track missing essential fields before cleaning
    if "journal_title" in df.columns:
        stats["missing_title"] = int(df["journal_title"].isna().sum()) + int(
            (df["journal_title"].astype(str).str.strip() == "").sum()
        )
    if "journal_issn" in df.columns:
        stats["missing_issn"] = int(df["journal_issn"].isna().sum()) + int(
            (df["journal_issn"].astype(str).str.strip() == "").sum()
        )

    before_count = len(df)
    df = clean_journal_metadata(df)
    after_count = len(df)
    stats["duplicates_removed"] = before_count - after_count
    stats["cleaned_records"] = after_count

    if "open_access" in df.columns:
        stats["open_access_count"] = int(df["open_access"].sum())

    # Save processed dataset for future fast loads
    if processed_path is not None and not df.empty:
        save_processed_dataset(df, processed_path)

    return df, None, stats


def load_csv_dataset(csv_path: Path,
                     expected_columns: Optional[Dict[str, List[str]]] = None) -> Tuple[
        Optional[pd.DataFrame], Optional[str]]:
    """
    Load a CSV dataset with flexible column name handling.

    Returns:
        Tuple of (DataFrame, error_message). If error_message is not None,
        the DataFrame will be None.
    """
    error_msg = None
    df = None

    try:
        if not csv_path.exists():
            return None, f"CSV file not found: {csv_path}"

        # Read CSV with flexible encoding
        df = pd.read_csv(csv_path, dtype=str, encoding="utf-8", on_bad_lines="warn")

        if df.empty:
            return None, "CSV file is empty"

        # Apply column name normalization - use DOAJ mapping by default
        if expected_columns is None:
            # Import here to avoid circular imports
            from config import DOAJ_REQUIRED_COLUMNS
            expected_columns = DOAJ_REQUIRED_COLUMNS
        df = normalize_column_names(df, expected_columns)

        # Check that we have at least some journal data
        title_cols = [col for col in df.columns
                      if any(kw in str(col).lower() for kw in ["title", "journal"])]
        if not title_cols:
            # Try to find any column with substantial text content
            pass

        # Clean the metadata
        df = clean_journal_metadata(df)

        # Record source and retrieval date
        df["_source"] = str(csv_path)
        df["_retrieved_at"] = get_timestamp()
        df["_file_hash"] = compute_hash(
            df.to_csv(index=False) if not df.empty else ""
        )

        return df, None

    except pd.errors.ParserError as e:
        return None, f"CSV parsing error: {str(e)}"
    except UnicodeDecodeError:
        # Try with different encoding
        try:
            df = pd.read_csv(csv_path, dtype=str, encoding="latin-1", on_bad_lines="warn")
            df = clean_journal_metadata(df)
            df["_source"] = str(csv_path)
            df["_retrieved_at"] = get_timestamp()
            return df, None
        except Exception as e2:
            return None, f"Encoding error: {str(e2)}"
    except Exception as e:
        return None, f"Error loading dataset: {str(e)}"


def load_processed_dataset(processed_path: Path) -> Tuple[
        Optional[pd.DataFrame], Optional[str]]:
    """
    Load a previously processed (parquet) dataset.

    Returns:
        Tuple of (DataFrame, error_message).
    """
    error_msg = None
    df = None

    try:
        if not processed_path.exists():
            return None, f"Processed dataset not found: {processed_path}"

        df = pd.read_parquet(processed_path)

        if df.empty:
            return None, "Processed dataset is empty"

        # Ensure required columns exist
        if "journal_title" not in df.columns:
            return None, "Processed dataset missing journal_title column"

        # Normalize text columns
        df = clean_journal_metadata(df)

        return df, None

    except Exception as e:
        return None, f"Error loading processed dataset: {str(e)}"


def save_processed_dataset(df: pd.DataFrame,
                         processed_path: Path) -> Tuple[bool, Optional[str]]:
    """
    Save processed dataset as parquet file.

    Returns:
        Tuple of (success, error_message).
    """
    try:
        # Ensure directory exists
        processed_path.parent.mkdir(parents=True, exist_ok=True)

        # Save as parquet
        df.to_parquet(processed_path, index=False, compression="snappy")

        # Also save as CSV for backup
        csv_path = processed_path.with_suffix(".csv")
        df.to_csv(csv_path, index=False)

        return True, None
    except Exception as e:
        return False, f"Error saving processed dataset: {str(e)}"


def find_datasets(data_dir: Path = DATA_DIR) -> List[Dict[str, Any]]:
    """
    Find available dataset files in the data directory.

    Returns:
        List of dictionaries with dataset info.
    """
    datasets = []

    # Look for CSV and Parquet files in the top-level data dir and the
    # raw/ subdirectory (where the official DOAJ CSV download is expected).
    for scan_dir in (data_dir, data_dir / "raw"):
        if not scan_dir.is_dir():
            continue

        for csv_file in scan_dir.glob("*.csv"):
            datasets.append({
                "path": csv_file,
                "type": "csv",
                "name": csv_file.name,
                "size": csv_file.stat().st_size,
                "modified": datetime.fromtimestamp(
                    csv_file.stat().st_mtime).isoformat()
            })

        for pq_file in scan_dir.glob("*.parquet"):
            datasets.append({
                "path": pq_file,
                "type": "parquet",
                "name": pq_file.name,
                "size": pq_file.stat().st_size,
                "modified": datetime.fromtimestamp(
                    pq_file.stat().st_mtime).isoformat()
            })

    # Look for processed data directory contents
    if processed_path := data_dir / "processed":
        for f in processed_path.glob("*"):
            datasets.append({
                "path": f,
                "type": f.suffix.lstrip("."),
                "name": f.name,
                "size": f.stat().st_size if f.exists() else 0,
                "modified": datetime.fromtimestamp(
                    f.stat().st_mtime).isoformat()
            })

    return datasets


def get_dataset_info(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Get summary information about a dataset.

    Returns:
        Dictionary with dataset statistics.
    """
    if df is None or df.empty:
        return {"error": "DataFrame is None or empty"}

    info = {
        "total_records": len(df),
        "columns": list(df.columns),
        "memory_usage_mb": round(df.memory_usage(deep=True) / 1024 / 1024, 2),
        "retrieved_at": df["_retrieved_at"].iloc[0] if "_retrieved_at" in df.columns else None,
        "source": df["_source"].iloc[0] if "_source" in df.columns else None,
    }

    # Count records with non-null values for key fields
    key_columns = ["journal_title", "journal_issn", "publisher", "subjects"]
    for col in key_columns:
        if col in df.columns:
            info[f"{col}_non_null"] = int(df[col].notna().sum())
            info[f"{col}_empty"] = int((df[col] == "").sum())

    # Open access stats
    if "open_access" in df.columns:
        oa_valid = df["open_access"].dropna()
        if len(oa_valid) > 0:
            info["open_access_percentage"] = round(
                (oa_valid.sum() / len(oa_valid)) * 100, 2)

    return info


def validate_journal_record(record: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """
    Validate a single journal record.

    Returns:
        Tuple of (is_valid, error_message).
    """
    # Check for essential fields
    title = record.get("journal_title", "")
    issn = record.get("journal_issn", "")

    if not title or str(title).strip() == "":
        return False, "Missing journal title"

    # ISSN should be reasonable length (with possible hyphen/formatting)
    if issn and str(issn).strip():
        issn_clean = re.sub(r"[^0-9X]", "", str(issn))
        if len(issn_clean) < 3:
            return False, f"Invalid ISSN format: {issn}"

    return True, None
