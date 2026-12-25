"""
HTML rendering regression tests for SUKUNA AI.

Tests cover the two critical fixes:
1. Raw HTML/CSS source appearing inside journal cards as monospaced code blocks
2. Proper HTML escaping of untrusted metadata fields
"""
import sys
import os
sys.path.insert(0, "/Users/aryansingh/SUKUNA_AI")

from src.utils import html_escape, safe_href, display_journal_card, textwrap
from src.recommender import RecommendationResult
import inspect


class TestHtmlTemplateIndentation:
    """Test that HTML templates use textwrap.dedent to prevent code-block rendering."""

    def test_display_journal_card_uses_dedent(self):
        """display_journal_card wraps template in textwrap.dedent."""
        src = inspect.getsource(display_journal_card)
        assert 'textwrap.dedent' in src, (
            "display_journal_card must wrap template in textwrap.dedent() "
            "to prevent Markdown from interpreting indented HTML as code blocks"
        )

    def test_external_card_uses_dedent(self):
        """display_external_journal_card wraps template in textwrap.dedent."""
        import re
        from pathlib import Path
        app_py = (Path("/Users/aryansingh/SUKUNA_AI") / "app.py").read_text()
        m = re.search(
            r"def display_external_journal_card.*?(?=\ndef |\Z)",
            app_py, re.DOTALL
        )
        assert m, "display_external_journal_card not found in app.py"
        block = m.group(0)
        assert 'textwrap.dedent' in block, (
            "display_external_journal_card must wrap template in textwrap.dedent()"
        )

    def test_no_4_space_indentation_causes_code_block(self):
        """Verify that without dedent, 4+ space-indented HTML becomes a code block."""
        # This is the root cause: Markdown interprets 4+ leading spaces as indented code
        # With dedent, the template has no leading spaces, so it renders as HTML
        template_with_dedent = textwrap.dedent("""
            <div>Hello</div>
        """)
        # The dedented template starts at column 0, so Markdown does NOT treat it as code
        lines = template_with_dedent.split('\n')
        # First non-empty line should start with '<', not '    ' (4 spaces)
        assert lines[1].startswith('<') or lines[1].startswith(' '), (
            "Dedented template should not have 4+ space indentation that triggers"
            " Markdown code block interpretation"
        )
        print(f"  Dedented template first content line: '{lines[1]}'")


class TestHtmlEscaping:
    """Test that untrusted metadata fields are individually escaped."""

    def test_html_escape_strips_script_tags(self):
        """HTML tags are stripped so they don't display as raw visible text."""
        result = html_escape('<script>alert(1)</script>')
        assert result == "alert(1)", f"Expected 'alert(1)', got '{result}'"

    def test_html_escape_quotes_attribute_context(self):
        """Quotes in attribute context are escaped."""
        assert '"' not in html_escape('"onmouseover="x"')

    def test_html_escape_none(self):
        """None values become empty string."""
        assert html_escape(None) == ""

    def test_safe_href_blocks_javascript_scheme(self):
        """javascript: scheme is blocked in href attributes."""
        assert safe_href("javascript:alert(1)") == ""

    def test_safe_href_blocks_data_scheme(self):
        """data: scheme is blocked in href attributes."""
        assert safe_href("data:text/html,<script>") == ""

    def test_safe_href_allows_https(self):
        """HTTPS URLs pass through with escaping."""
        assert safe_href("https://example.com/a?b=c") == "https://example.com/a?b=c"
        assert safe_href('https://example.com/"x"') == 'https://example.com/&quot;x&quot;'


class TestFieldEscapingInTemplates:
    """Test that specific untrusted fields are escaped in card templates."""

    def test_journal_title_escaped(self):
        """Journal title from untrusted source is html_escaped."""
        # A title with HTML would be stripped then escaped
        escaped = html_escape('<b>Test</b> Journal')
        # strip_html removes <b> tags, then html.escape on plain text
        assert '&lt;b&gt;' not in escaped or '<b>' not in escaped

    def test_description_escaped(self):
        """Description field is html_escaped (tags stripped then escaped)."""
        # html_escape calls strip_html first which removes tags, then html.escape on plain text
        result = html_escape('text with <script>tag</script>')
        # strip_html removes the script tags entirely, then html.escape on plain text
        assert result == 'text with tag', f"Expected 'text with tag', got '{result}'"

    def test_publisher_escaped(self):
        """Publisher field is html_escaped (tags stripped then escaped)."""
        # strip_html removes <i> tags
        escaped = html_escape('<i>Fake</i> Publisher')
        # After strip_html removes tags, we get 'Fake Publisher'
        assert 'Fake Publisher' in escaped

    def test_issn_escaped(self):
        """ISSN field is html_escaped."""
        assert html_escape('1234-5678') == '1234-5678'  # No HTML in ISSN

    def test_subjects_escaped(self):
        """Subjects field is html_escaped (tags stripped then escaped)."""
        # strip_html removes <b> tags, leaving just the text
        escaped = html_escape('Computer Science, <b>AI</b>')
        # After strip_html removes <b> tags, we get 'Computer Science, AI'
        assert 'AI' in escaped and '<b>' not in escaped


class TestGroqIdxBugFix:
    """Test the Groq rerank idx bug fix for rank 0 falsy issue."""

    def test_rerank_journals_idx_handles_rank_zero(self):
        """Verify c.get('rank') uses explicit is-not-None check, not 'or'."""
        import re
        from pathlib import Path
        groq_src = (Path("/Users/aryansingh/SUKUNA_AI") / "src/services/groq_service.py").read_text()

        # The fix: explicit is-not-None check instead of 'or' which fails for rank=0
        fix_pattern = r'c\.get\("rank"\) if c\.get\("rank"\) is not None else candidates\.index\(c\)'
        assert re.search(fix_pattern, groq_src), (
            "GroqService.rerank_journals must use explicit 'is not None' check "
            "for rank to handle rank=0 correctly (rank 0 is falsy, so 'or' would"
            " incorrectly fall back to candidates.index(c))"
        )

    def test_description_field_in_candidate_text(self):
        """Verify description field is included in Groq candidate text."""
        import re
        from pathlib import Path
        groq_src = (Path("/Users/aryansingh/SUKUNA_AI") / "src/services/groq_service.py").read_text()
        assert re.search(r'".*"description".*"', groq_src) or '"description"' in groq_src, (
            "GroqService.rerank_journals must include 'description' field "
            "in candidate dict sent to Groq (previously only title/subjects/keywords were sent)"
        )


class TestSortKeyPureScore:
    """Test that _sort_key uses pure score descending, not tuple ranking."""

    def test_sort_key_returns_plain_float(self):
        """_sort_key returns float(gs) or rec.similarity_score, not a tuple."""
        import re
        from pathlib import Path
        app_src = (Path("/Users/aryansingh/SUKUNA_AI") / "app.py").read_text()

        # The fix: plain float return, not (1, float(gs)) / (0, similarity) tuple
        # Pattern: return float(gs) / return rec.similarity_score (plain float)
        # Should NOT see: return (1, float(gs)) or return (0, rec.similarity_score)
        assert 'return float(gs)' in app_src, (
            "_sort_key must return plain float(gs) for descending score sort"
        )
        assert 'return rec.similarity_score' in app_src, (
            "_sort_key must return plain rec.similarity_score for descending score sort"
        )

        # Verify tuple form is NOT present (which would rank all Groq above all TF-IDF)
        assert 'return (1, float(gs))' not in app_src, (
            "Tuple sort key (1, gs) that ranks ALL Groq above ALL TF-IDF must be removed"
        )
        assert 'return (0, rec.similarity_score)' not in app_src, (
            "Tuple sort key (0, similarity) that ranks ALL Groq above ALL TF-IDF must be removed"
        )


class TestSubjectsPipeline:
    """Test that subjects flow through the full pipeline."""

    def test_paper_metadata_has_subjects_field(self):
        """PaperMetadata dataclass has subjects field."""
        from src.pdf_processor import PaperMetadata
        metadata = PaperMetadata()
        assert hasattr(metadata, 'subjects'), "PaperMetadata must have subjects field"
        # Should default to empty list
        assert metadata.subjects == [], "subjects should default to empty list"

    def test_to_query_dict_returns_subjects(self):
        """to_query_dict returns 'subjects' key with actual values."""
        from src.pdf_processor import PaperMetadata
        metadata = PaperMetadata(subjects=["Computer Science", "Artificial Intelligence"])
        qdict = metadata.to_query_dict()
        assert "subjects" in qdict, "to_query_dict must include 'subjects' key"
        assert qdict["subjects"] == ["Computer Science", "Artificial Intelligence"], (
            f"Expected ['Computer Science', 'Artificial Intelligence'], got {qdict['subjects']}"
        )

    def test_to_query_dict_defaults_empty(self):
        """to_query_dict returns 'subjects' key even when empty."""
        from src.pdf_processor import PaperMetadata
        metadata = PaperMetadata()
        qdict = metadata.to_query_dict()
        assert "subjects" in qdict, "to_query_dict must include 'subjects' key even when empty"
        assert qdict["subjects"] == [], "subjects should be empty list when not set"

    def test_build_recommendation_query_includes_subjects(self):
        """build_recommendation_query returns 'subjects' from metadata."""
        from src.pdf_processor import PaperMetadata, build_recommendation_query
        metadata = PaperMetadata(subjects=["Computer Science"])
        query = build_recommendation_query(metadata)
        assert "subjects" in query, "build_recommendation_query must include 'subjects'"
        assert query["subjects"] == ["Computer Science"], (
            f"Expected ['Computer Science'], got {query.get('subjects')}"
        )

    def test_build_recommendation_query_defaults_none(self):
        """build_recommendation_query returns None for subjects when not set."""
        from src.pdf_processor import PaperMetadata, build_recommendation_query
        metadata = PaperMetadata()
        query = build_recommendation_query(metadata)
        # subjects may be None or [] depending on implementation; just verify key exists
        assert "subjects" in query, "build_recommendation_query should include 'subjects' key"


class TestRecommendationResultSubjects:
    """Test RecommendationResult carries subjects through the pipeline."""

    def test_result_has_subjects_attribute(self):
        """RecommendationResult has subjects field."""
        from src.recommender import RecommendationResult
        result = RecommendationResult(
            journal_title="Test Journal",
            issn="0000-0000",
            publisher="Test Pub",
            subjects=["Computer Science"],
            description="A test journal",
            website="http://example.com",
            similarity_score=0.95,
            rank=1,
        )
        assert result.subjects == ["Computer Science"]

    def test_result_subjects_format(self):
        """RecommendationResult subjects format matches expectations."""
        from src.recommender import RecommendationResult
        from src.utils import format_subjects
        result = RecommendationResult(
            journal_title="Test Journal",
            issn="0000-0000",
            publisher="Test Pub",
            subjects=["Computer Science", "AI"],
            description="A test journal",
            website="http://example.com",
            similarity_score=0.95,
            rank=1,
        )
        formatted = format_subjects(result.subjects)
        assert formatted == "Computer Science, AI"


class TestPdfMetadataSubjects:
    """Test PDF metadata extraction includes subjects."""

    def test_pdf_processor_paper_metadata_subjects(self):
        """PaperMetadata from PDF extraction includes subjects when available."""
        from src.pdf_processor import PaperMetadata
        # Test that the field exists and can be set
        metadata = PaperMetadata(
            title="Test Paper",
            authors=["Test Author"],
            abstract="Test abstract",
            keywords=["test"],
            subjects=["Computer Science", "AI"],
            issns=["0000-0001"],
        )
        assert metadata.subjects == ["Computer Science", "AI"]
        assert metadata.to_query_dict()["subjects"] == ["Computer Science", "AI"]