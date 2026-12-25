"""
SQLite history service for SUKUNA AI Journal Recommendation System.

Provides persistent storage for search history using SQLite.
"""

import sqlite3
import logging
import os
import sys
from typing import List, Dict, Optional, Any
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.dirname(Path(__file__).parent.parent))

from config import DB_PATH, app_config
from src.utils import format_time_ago

logger = logging.getLogger(__name__)


def _safe_literal_eval(text: str) -> Any:
    """Safely parse stored query data (a Python literal) without eval.

    Tries JSON first (fast and safe), then ``ast.literal_eval``, which
    accepts only literal structures (dicts, lists, strings, numbers,
    booleans, None) and never executes code.
    """
    import ast
    import json
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        pass
    return ast.literal_eval(text)


class HistoryService:
    """
    Service for managing search history using SQLite.

    Stores query parameters and results for later retrieval and analysis.
    All SQL queries use parameterized statements to prevent injection.
    """

    def __init__(self, db_path: Path = DB_PATH):
        """
        Initialize the HistoryService.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        """Get a database connection with row factory."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        """Initialize the database schema."""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS search_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    query_hash TEXT NOT NULL,
                    query_data TEXT NOT NULL,
                    results_count INTEGER NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS result_summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    history_id INTEGER NOT NULL,
                    rank INTEGER NOT NULL,
                    journal_title TEXT NOT NULL,
                    similarity_score REAL,
                    issn TEXT,
                    publisher TEXT,
                    FOREIGN KEY (history_id) REFERENCES search_history(id)
                )
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_search_timestamp
                ON search_history(timestamp DESC)
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_search_hash
                ON search_history(query_hash)
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_result_history
                ON result_summaries(history_id)
            """)

            conn.commit()
            conn.close()
            logger.info("Database initialized at %s", self.db_path)
        except Exception as e:
            logger.error("Error initializing database: %s", str(e))
            raise

    def add_entry(self, query_dict: Dict[str, Any],
                  results: List[Any]) -> Optional[int]:
        """
        Add a search query and its results to history.

        Args:
            query_dict: Dictionary of query parameters
            results: List of recommendation results

        Returns:
            The ID of the inserted history entry, or None on failure
        """
        try:
            import hashlib
            query_hash = hashlib.sha256(
                str(sorted(query_dict.items())).encode()
            ).hexdigest()

            timestamp = datetime.now(timezone.utc).isoformat()

            conn = self._get_connection()
            cursor = conn.cursor()

            # Insert search history entry
            cursor.execute(
                """INSERT INTO search_history
                   (timestamp, query_hash, query_data, results_count)
                   VALUES (?, ?, ?, ?)""",
                (timestamp, query_hash,
                 str(query_dict),
                 len(results) if results else 0)
            )

            history_id = cursor.lastrowid

            # Insert result summaries
            for rank, result in enumerate(results, 1):
                journal_title = (
                    result.journal_title if hasattr(result, 'journal_title')
                    else str(result.get("journal_title", ""))
                )
                issn = (
                    result.issn if hasattr(result, 'issn')
                    else str(result.get("issn", ""))
                )
                publisher = (
                    result.publisher if hasattr(result, 'publisher')
                    else str(result.get("publisher", ""))
                )
                similarity = (
                    result.similarity_score if hasattr(result, 'similarity_score')
                    else float(result.get("similarity_score", 0))
                )

                cursor.execute(
                    """INSERT INTO result_summaries
                       (history_id, rank, journal_title, similarity_score, issn, publisher)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (history_id, rank, journal_title, similarity, issn, publisher)
                )

            conn.commit()
            conn.close()

            logger.info("Added search history entry ID %d", history_id)
            return history_id

        except Exception as e:
            logger.error("Error adding history entry: %s", str(e))
            return None

    def get_history(self, limit: int = 50,
                    offset: int = 0) -> List[Dict[str, Any]]:
        """
        Get history entries, most recent first.

        Args:
            limit: Maximum number of entries to return
            offset: Number of entries to skip

        Returns:
            List of history entry dictionaries
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()

            cursor.execute(
                """SELECT sh.id, sh.timestamp, sh.results_count,
                  sh.query_data
                  FROM search_history sh
                  ORDER BY sh.timestamp DESC
                  LIMIT ? OFFSET ?""",
                (limit, offset)
            )

            entries = []
            for row in cursor.fetchall():
                entry = dict(row)
                # Format time ago
                entry["formatted_time"] = format_time_ago(entry["timestamp"])

                # Parse query data. Use ast.literal_eval (never eval) so
                # stored data cannot execute arbitrary code.
                query_data = {}
                if entry["query_data"]:
                    try:
                        query_data = _safe_literal_eval(entry["query_data"])
                    except Exception:
                        query_data = {}
                entry["query"] = (
                    query_data if isinstance(query_data, dict)
                    else {"raw": entry["query_data"]}
                )

                # Fetch the stored result summaries for this entry so the
                # history page can render the recommended-journal list.
                cursor.execute(
                    """SELECT rank, journal_title, similarity_score,
                              issn, publisher
                       FROM result_summaries
                       WHERE history_id = ?
                       ORDER BY rank ASC""",
                    (entry["id"],)
                )
                entry["results"] = [dict(row) for row in cursor.fetchall()]
                entry["actual_results_count"] = len(entry["results"])

                entries.append(entry)

            conn.close()
            return entries

        except Exception as e:
            logger.error("Error getting history: %s", str(e))
            return []

    def get_entry_by_id(self, entry_id: int) -> Optional[Dict[str, Any]]:
        """
        Get a specific history entry by ID.

        Args:
            entry_id: The history entry ID

        Returns:
            History entry dictionary or None
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()

            cursor.execute(
                """SELECT sh.id, sh.timestamp, sh.results_count,
                  sh.query_data
                  FROM search_history sh
                  WHERE sh.id = ?""",
                (entry_id,)
            )

            row = cursor.fetchone()
            if not row:
                conn.close()
                return None

            entry = dict(row)

            # Get result summaries
            cursor.execute(
                """SELECT rank, journal_title, similarity_score, issn, publisher
                   FROM result_summaries
                   WHERE history_id = ?
                   ORDER BY rank""",
                (entry["id"],)
            )

            results = []
            for r in cursor.fetchall():
                results.append({
                    "rank": r[0],
                    "journal_title": r[1],
                    "similarity_score": r[2],
                    "issn": r[3],
                    "publisher": r[4],
                })

            entry["results"] = results
            entry["formatted_time"] = format_time_ago(entry["timestamp"])

            conn.close()
            return entry

        except Exception as e:
            logger.error("Error getting history entry: %s", str(e))
            return None

    def delete_entry(self, entry_id: int) -> bool:
        """
        Delete a history entry and its results.

        Args:
            entry_id: The history entry ID to delete

        Returns:
            True if deleted successfully, False otherwise
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()

            # Delete results first (foreign key cascade)
            cursor.execute(
                """DELETE FROM result_summaries WHERE history_id = ?""",
                (entry_id,)
            )

            # Delete history entry
            cursor.execute(
                """DELETE FROM search_history WHERE id = ?""",
                (entry_id,)
            )

            conn.commit()
            conn.close()

            logger.info("Deleted history entry ID %d", entry_id)
            return True

        except Exception as e:
            logger.error("Error deleting history entry: %s", str(e))
            return False

    def clear_all(self) -> bool:
        """
        Clear all history entries.

        Returns:
            True if cleared successfully, False otherwise
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()

            cursor.execute("DELETE FROM result_summaries")
            cursor.execute("DELETE FROM search_history")

            conn.commit()
            conn.close()

            logger.info("Cleared all history entries")
            return True

        except Exception as e:
            logger.error("Error clearing history: %s", str(e))
            return False

    def get_stats(self) -> Dict[str, Any]:
        """
        Get history statistics.

        Returns:
            Dictionary with statistics
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()

            cursor.execute("SELECT COUNT(*) FROM search_history")
            total_entries = cursor.fetchone()[0]

            cursor.execute(
                "SELECT COUNT(*) FROM result_summaries")
            total_results = cursor.fetchone()[0]

            cursor.execute(
                """SELECT DATE(timestamp), COUNT(*)
                   FROM search_history
                   GROUP BY DATE(timestamp)
                   ORDER BY DATE(timestamp) DESC
                   LIMIT 7""")
            daily_counts = cursor.fetchall()

            cursor.execute(
                """SELECT AVG(results_count) FROM search_history""")
            avg_results = cursor.fetchone()[0]

            conn.close()

            return {
                "total_entries": total_entries,
                "total_results": total_results,
                "daily_counts": [
                    {"date": str(row[0]), "count": row[1]}
                    for row in daily_counts
                ],
                "average_results_per_query": round(
                    avg_results, 2) if avg_results else 0
            }

        except Exception as e:
            logger.error("Error getting history stats: %s", str(e))
            return {
                "total_entries": 0,
                "total_results": 0,
                "daily_counts": [],
                "average_results_per_query": 0
            }


# Create singleton instance
_default_history_service: Optional[HistoryService] = None


def clear_history(db_path: Path = DB_PATH) -> bool:
    """Clear all history entries from the default history service."""
    service = get_history_service(db_path)
    return service.clear_all()


def get_history_service(db_path: Path = DB_PATH) -> HistoryService:
    """Get or create a default HistoryService instance."""
    global _default_history_service
    if _default_history_service is None:
        _default_history_service = HistoryService(db_path)
    return _default_history_service
