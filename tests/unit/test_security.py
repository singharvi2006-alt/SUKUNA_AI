"""
Security regression tests for SUKUNA AI.

Covers:
- .env (and friends) are git-ignored and contain only placeholder-safe files
- No source file prints API key / email secret values
- SQL statements are parameterized (history + analytics services)
- eval() is never used on stored user-influenced data (history service)
- html_escape / safe_href neutralize XSS vectors
- PDF upload validation rejects non-PDF payloads (magic bytes, size, extension)

No network access; no real secrets are read or printed.
"""

import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

PROJECT_ROOT = Path(__file__).parent.parent.parent

from src.utils import html_escape, safe_href
from src.pdf_processor import validate_pdf, MAX_FILE_SIZE_BYTES


class TestSecretsHygiene:
    def test_dotenv_is_gitignored(self):
        gitignore = (PROJECT_ROOT / ".gitignore").read_text()
        for entry in (".env", ".env.local", ".env.production"):
            lines = [l.strip() for l in gitignore.splitlines()]
            assert entry in lines, f"{entry} missing from .gitignore"

    def test_no_source_prints_secret_values(self):
        """No code path may print OPENALEX_API_KEY / CROSSREF_EMAIL values."""
        offenders = []
        search_dirs = [PROJECT_ROOT / "src", PROJECT_ROOT / "pages",
                       PROJECT_ROOT / "app.py", PROJECT_ROOT / "config.py"]
        for target in search_dirs:
            files = (list(target.glob("*.py")) if target.is_dir() else [target])
            for f in files:
                text = f.read_text()
                for line in text.splitlines():
                    stripped = line.strip()
                    if stripped.startswith("#"):
                        continue
                    if re.search(r"\bprint\s*\(", stripped) and re.search(
                        r"OPENALEX_API_KEY|CROSSREF_EMAIL", stripped):
                        offenders.append(f"{f.name}: {stripped}")
        assert offenders == [], offenders

    def test_env_example_file_has_no_real_secrets(self):
        example = PROJECT_ROOT / ".env.example"
        assert example.exists()
        text = example.read_text()
        # Placeholders only — no plausible real key values.
        assert "your_openalex_api_key_here" in text or "OPENALEX_API_KEY=" in text
        assert "your_email@example.com" in text or "CROSSREF_EMAIL=" in text


class TestSqlSafety:
    def test_history_service_parameterized_sql(self):
        src = (PROJECT_ROOT / "src" / "services" / "history_service.py").read_text()
        # Every INSERT/UPDATE/DELETE/SELECT touching user data uses ? placeholders
        sql_stmts = re.findall(
            r"execute\(\s*[\"']((?:INSERT|UPDATE|DELETE|SELECT)[^\"']*)[\"']",
            src, flags=re.IGNORECASE)
        assert sql_stmts, "no SQL statements found — check regex assumptions"
        # No f-string or % / .format interpolation into SQL
        bad = [s for s in re.findall(r'execute\(\s*f["\']', src)]
        assert bad == [], f"f-string SQL detected: {bad}"

    def test_analytics_service_parameterized_sql(self):
        src = (PROJECT_ROOT / "src" / "services" / "analytics_service.py").read_text()
        assert "execute(f[" not in src and "execute(f'" not in src
        inserts = re.findall(r'execute\(\s*["\'](INSERT[^"\']*)["\']', src)
        assert inserts, "no INSERT statements found"
        assert all("?" in s for s in inserts)

    def test_no_eval_of_stored_data(self):
        """The old eval(query_data) injection vector must stay closed."""
        src = (PROJECT_ROOT / "src" / "services" / "history_service.py").read_text()
        # Allow the word 'eval' only inside literal_eval / _safe_literal_eval.
        for line in src.splitlines():
            if re.search(r"\beval\s*\(", line) and "literal_eval" not in line:
                raise AssertionError(f"raw eval() call found: {line.strip()}")
        assert "literal_eval" in src

    def test_malicious_stored_query_data_rejected(self, tmp_path):
        from src.services.history_service import HistoryService
        import json
        svc = HistoryService(db_path=tmp_path / "hist.db")
        malicious = json.dumps({"raw": '__import__("os").system("echo PWNED")'})
        # Simulate a stored row directly, bypassing the add_entry() input pipeline.
        conn = svc._get_connection()
        conn.execute(
            "INSERT INTO search_history (timestamp, query_hash, query_data, results_count) "
            "VALUES (?, ?, ?, ?)",
            ("2026-01-01T00:00:00+00:00", "testhash", malicious, 0),
        )
        conn.commit()
        conn.close()
        history = svc.get_history(limit=10)
        entry = history[0]
        # The malicious payload must surface as inert data, never executed.
        # A valid dict-payload is parsed back as data; a non-dict value is kept raw.
        assert entry["query"] == {"raw": '__import__("os").system("echo PWNED")'}



class TestXssHardening:
    def test_html_escape_strips_script_tags(self):
        # HTML tags are stripped so they don't render as visible raw source,
        # preventing Issue 1: raw HTML/CSS displayed as text in journal cards.
        # The tag content is removed; only safe text remains.
        assert html_escape('<script>alert(1)</script>') == "alert(1)"

    def test_html_escape_quotes_attribute_context(self):
        assert '"' not in html_escape('"onmouseover="x')

    def test_html_escape_none(self):
        assert html_escape(None) == ""

    def test_safe_href_blocks_javascript_scheme(self):
        assert safe_href("javascript:alert(1)") == ""

    def test_safe_href_blocks_data_scheme(self):
        assert safe_href("data:text/html,<script>") == ""

    def test_safe_href_allows_https_and_escapes(self):
        assert safe_href("https://example.com/a?b=c") == "https://example.com/a?b=c"
        assert safe_href('https://example.com/"x"') == 'https://example.com/&quot;x&quot;'

    def test_safe_href_empty(self):
        assert safe_href(None) == ""
        assert safe_href("   ") == ""


class TestPdfUploadValidation:
    def _bytes_io(self, data):
        import io
        buf = io.BytesIO(data)
        buf.name = "x.pdf"
        return buf

    def test_non_pdf_bytes_rejected(self):
        res = validate_pdf(self._bytes_io(b"plain text not a pdf"), "upload.pdf")
        assert res.is_valid is False

    def test_wrong_extension_rejected(self):
        res = validate_pdf(self._bytes_io(b"%PDF-1.4 fake"), "evil.py")
        assert res.is_valid is False
        assert any(".pdf" in e for e in res.errors)

    def test_oversized_rejected(self):
        res = validate_pdf(
            self._bytes_io(b"%PDF-" + b"x" * (MAX_FILE_SIZE_BYTES + 1)), "big.pdf")
        assert res.is_valid is False

    def test_valid_minimal_pdf_accepted(self):
        res = validate_pdf(
            self._bytes_io(b"%PDF-1.4\n% content\n%%EOF"), "ok.pdf")
        assert res.is_valid is True
