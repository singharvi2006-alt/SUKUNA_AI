"""
Unit tests for the PDF processing module (src/pdf_processor.py).

Covers validation (extension, magic bytes, size, empty file), metadata
extraction and ISSN detection. No real PDF files are required — inputs are
in-memory bytes.
"""

import io
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pdf_processor import (
    validate_pdf,
    extract_metadata,
    find_potential_issns,
    PaperMetadata,
    MAX_FILE_SIZE_BYTES,
    MAX_FILE_SIZE_MB,
    MAX_PAGE_COUNT,
)


def _bytes_io(data: bytes):
    buf = io.BytesIO(data)
    buf.name = "test.pdf"
    return buf


class TestValidatePDF:
    def test_rejects_wrong_extension(self):
        res = validate_pdf(_bytes_io(b"%PDF-1.4 fake"), "notes.txt")
        assert res.is_valid is False
        assert any("not a PDF" in e for e in res.errors)

    def test_rejects_missing_magic_bytes(self):
        # Right extension, wrong header
        res = validate_pdf(_bytes_io(b"hello world"), "file.pdf")
        assert res.is_valid is False
        assert any("magic" in e.lower() or "valid PDF" in e for e in res.errors)

    def test_rejects_empty_file(self):
        res = validate_pdf(_bytes_io(b""), "empty.pdf")
        assert res.is_valid is False
        assert any("empty" in e for e in res.errors)

    def test_rejects_oversized_file(self):
        data = b"%PDF-" + b"x" * (MAX_FILE_SIZE_BYTES + 1)
        res = validate_pdf(_bytes_io(data), "big.pdf")
        assert res.is_valid is False
        assert any(str(MAX_FILE_SIZE_MB) in e for e in res.errors)

    def test_rejects_non_file_input(self):
        res = validate_pdf(12345, "not-a-file.pdf")
        assert res.is_valid is False

    def test_valid_minimal_pdf(self):
        # A minimally-shaped PDF header passes the extension + magic checks.
        res = validate_pdf(_bytes_io(b"%PDF-1.4\n% some content\n%%EOF"), "ok.pdf")
        assert res.is_valid is True
        assert res.errors == []


class TestMetadataExtraction:
    def test_extract_title_abstract_keywords(self):
        text = (
            "The Effect of X on Y\n"
            "ABSTRACT\n"
            "This paper studies the effect of X on Y in detail.\n"
            "Keywords: effect, study, X, Y\n"
            "INTRODUCTION\n"
            "More text.\n"
        )
        md = extract_metadata(text, "sample.pdf")
        assert isinstance(md, PaperMetadata)
        assert "effect" in (md.title or "").lower() or "X" in md.title
        assert md.abstract and "studies" in md.abstract.lower()
        assert "study" in [k.lower() for k in (md.keywords or [])] or \
            "effect" in [k.lower() for k in (md.keywords or [])]

    def test_query_dict_shape(self):
        md = PaperMetadata(
            title="T", abstract="A", keywords=["k1", "k2"],
            issns=[], source="test",
        )
        qd = md.to_query_dict()
        assert isinstance(qd, dict)
        assert qd.get("title") == "T"
        assert "k1" in (qd.get("keywords") or [])


class TestISSNDetection:
    def test_finds_valid_issn(self):
        text = "Published in the journal ISSN 0378-5955 in 2024."
        found = find_potential_issns(text)
        assert "0378-5955" in found

    def test_rejects_invalid_issn_checksum(self):
        # 1234-5678 is not a valid ISSN by check-digit rule
        text = "ISSN 1234-5678"
        found = find_potential_issns(text)
        assert "1234-5678" not in found

    def test_no_issn_returns_empty(self):
        assert find_potential_issns("no identifiers here") == []
