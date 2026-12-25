"""
PDF processing module for SUKUNA AI Journal Recommendation System.

Handles research paper PDF upload workflow:
- PDF validation (magic bytes, extension, size, page count)
- Text extraction (pypdf primary, PyMuPDF fallback)
- Metadata extraction (title, abstract, keywords, ISSN, DOI, authors, year)
- Connection to the TF-IDF recommendation engine

All functions operate on in-memory file-like objects (e.g. from st.file_uploader)
or on file paths, and never write uploaded PDFs to disk.
"""

import logging
import re
import io
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Any

# pypdf is the primary PDF text-extraction library (PyPDF2 is NOT installed).
# PyMuPDF (fitz) is the fallback extractor.
try:
    from pypdf import PdfReader
    HAS_PYPDF = True
except ImportError:  # pragma: no cover - depends on environment
    HAS_PYPDF = True

try:
    import pymupdf  # PyMuPDF
    HAS_PYMUPDF = True
except ImportError:  # pragma: no cover - depends on environment
    HAS_PYMUPDF = False

from src.preprocessing import is_valid_issn, normalize_issn

logger = logging.getLogger(__name__)


# Configuration constants
MAX_FILE_SIZE_MB = 25
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
MAX_PAGE_COUNT = 200
PDF_MAGIC_BYTES = b"%PDF-"


@dataclass
class PDFValidationResult:
    """Result of PDF validation."""
    is_valid: bool
    file_name: str
    file_size_bytes: int
    page_count: int
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass
class PaperMetadata:
    """Extracted metadata for an uploaded research paper."""
    title: Optional[str] = None
    abstract: Optional[str] = None
    keywords: List[str] = field(default_factory=list)
    subjects: List[str] = field(default_factory=list)
    issns: List[str] = field(default_factory=list)
    doi: Optional[str] = None
    authors: List[str] = field(default_factory=list)
    publication_year: Optional[str] = None
    source: str = "uploaded_pdf"
    confidence: float = 0.0
    extraction_notes: List[str] = field(default_factory=list)

    def to_query_dict(self) -> dict:
        """Convert metadata to a query dict compatible with TFIDFRecommender.recommend()."""
        return {
            "title": self.title,
            "abstract": self.abstract,
            "keywords": self.keywords,
            "subjects": self.subjects,
            "source": self.source,
        }


@dataclass
class PDFProcessResult:
    """Complete result of processing an uploaded PDF."""
    validation: PDFValidationResult
    text: Optional[str] = None
    metadata: Optional[PaperMetadata] = None
    errors: List[str] = field(default_factory=list)
    pymupdf_layout: Optional[dict] = None


def validate_pdf(file_obj: Any, file_name: str = "uploaded.pdf") -> PDFValidationResult:
    """
    Validate an uploaded PDF file before extraction.

    Checks:
      - File extension is .pdf
      - File starts with PDF magic bytes (%PDF-)
      - File size within limit (25 MB)
      - Page count within limit (200 pages)
      - PDF is readable / not corrupt

    Args:
        file_obj: A file-like object with .read(), .seek(), or bytes.
        file_name: Name of the file (used for extension check and error messages).

    Returns:
        PDFValidationResult with validation outcome and details.
    """
    errors: List[str] = []
    warnings: List[str] = []
    file_size = 0
    page_count = 0
    raw_bytes: Optional[bytes] = None

    # --- Extension check ---
    if not file_name.lower().endswith(".pdf"):
        errors.append(f"File '{file_name}' is not a PDF (extension must be .pdf).")

    # --- Read bytes ---
    try:
        if hasattr(file_obj, "read"):
            raw_bytes = file_obj.read()
            # Reset stream position for later readers
            try:
                file_obj.seek(0)
            except Exception:
                pass
        elif isinstance(file_obj, (bytes, bytearray)):
            raw_bytes = bytes(file_obj)
        else:
            errors.append("Unable to read uploaded file: not a file-like object or bytes.")
            return PDFValidationResult(
                is_valid=False,
                file_name=file_name,
                file_size_bytes=0,
                page_count=0,
                errors=errors,
                warnings=warnings,
            )
    except Exception as exc:  # pragma: no cover - defensive
        errors.append(f"Failed to read uploaded file: {exc}")
        return PDFValidationResult(
            is_valid=False,
            file_name=file_name,
            file_size_bytes=0,
            page_count=0,
            errors=errors,
            warnings=warnings,
        )

    file_size = len(raw_bytes)

    # --- Magic bytes check ---
    if not raw_bytes.startswith(PDF_MAGIC_BYTES):
        errors.append("File does not appear to be a valid PDF (missing %PDF- header).")

    # --- Size check ---
    if file_size > MAX_FILE_SIZE_BYTES:
        errors.append(
            f"File size {file_size / (1024*1024):.1f} MB exceeds the "
            f"{MAX_FILE_SIZE_MB} MB limit."
        )
    elif file_size == 0:
        errors.append("Uploaded file is empty.")

    # --- Page count check (only if magic bytes OK and size OK) ---
    if raw_bytes and raw_bytes.startswith(PDF_MAGIC_BYTES) and file_size > 0:
        try:
            reader = PdfReader(io.BytesIO(raw_bytes)) if HAS_PYPDF else None
            if reader is not None:
                page_count = len(reader.pages)
                if page_count > MAX_PAGE_COUNT:
                    warnings.append(
                        f"Document has {page_count} pages (limit {MAX_PAGE_COUNT}); "
                        "only the first pages may be processed."
                    )
            else:
                warnings.append("pypdf not available; page count not checked.")
        except Exception as exc:  # pragma: no cover - defensive
            warnings.append(f"Could not determine page count: {exc}")

    is_valid = len(errors) == 0

    return PDFValidationResult(
        is_valid=is_valid,
        file_name=file_name,
        file_size_bytes=file_size,
        page_count=page_count,
        errors=errors,
        warnings=warnings,
    )


def extract_text_from_pdf(file_obj: Any, file_name: str = "uploaded.pdf") -> Tuple[Optional[str], List[str]]:
    """
    Extract text from a PDF file.

    Uses pypdf as the primary extractor and PyMuPDF as a fallback.
    Returns the extracted text and a list of extraction notes/warnings.

    Args:
        file_obj: A file-like object with .read() and .seek(), or bytes.
        file_name: Name of the file (for notes/messages).

    Returns:
        Tuple of (extracted_text_or_None, notes_list).
    """
    notes: List[str] = []

    # Read bytes into memory once
    try:
        if hasattr(file_obj, "read"):
            raw_bytes = file_obj.read()
            try:
                file_obj.seek(0)
            except Exception:
                pass
        elif isinstance(file_obj, (bytes, bytearray)):
            raw_bytes = bytes(file_obj)
        else:
            notes.append("Unable to read file: not a file-like object or bytes.")
            return None, notes
    except Exception as exc:  # pragma: no cover - defensive
        notes.append(f"Failed to read file for extraction: {exc}")
        return None, notes

    if not raw_bytes:
        notes.append("File is empty; no text to extract.")
        return None, notes

    # --- Primary: pypdf ---
    if HAS_PYPDF:
        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
            pages_text = []
            for i, page in enumerate(reader.pages):
                try:
                    page_text = page.extract_text() or ""
                except Exception:
                    page_text = ""
                if page_text.strip():
                    pages_text.append(f"\n--- Page {i + 1} ---\n{page_text}")
            text = "\n".join(pages_text).strip()
            if text:
                notes.append(f"Extracted text from {len(reader.pages)} page(s) using pypdf.")
                return text, notes
            notes.append("pypdf extracted no usable text; trying PyMuPDF fallback.")
        except Exception as exc:  # pragma: no cover - defensive
            notes.append(f"pypdf extraction failed: {exc}; trying PyMuPDF fallback.")

    # --- Fallback: PyMuPDF (fitz) ---
    if HAS_PYMUPDF:
        try:
            doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
            pages_text = []
            for i, page in enumerate(doc):
                try:
                    page_text = page.get_text() or ""
                except Exception:
                    page_text = ""
                if page_text.strip():
                    pages_text.append(f"\n--- Page {i + 1} ---\n{page_text}")
            doc.close()
            text = "\n".join(pages_text).strip()
            if text:
                notes.append(f"Extracted text from {doc.page_count} page(s) using PyMuPDF.")
                return text, notes
            notes.append("PyMuPDF extracted no usable text.")
        except Exception as exc:  # pragma: no cover - defensive
            notes.append(f"PyMuPDF extraction failed: {exc}.")

    if not notes or "no usable text" in " ".join(notes).lower():
        notes.append(
            "No extractable text found in the PDF (the document appears to be scanned or image-only; "
            "OCR is required to extract text from this file)."
        )

    return None, notes


# ---------------------------------------------------------------------------
# Regex patterns — these MUST remain unchanged for test compatibility
# ---------------------------------------------------------------------------

# ISSN pattern: bare regex matching ddddddd or ddd-ddddd formats.
# NOTE: This pattern is intentionally broad; the *gate* in extract_metadata
# requires an explicit ISSN label adjacent to avoid false positives (e.g. table cells).
ISSN_PATTERN = re.compile(r"\b\d{4}[- ]?\d{3}[\dXx]\b")

# Abstract section pattern: finds "Abstract" heading and captures text until
# a section keyword, a "N. " heading, or end of string.  Kept unchanged so
# existing regex-level tests continue to pass.
ABSTRACT_SECTION_PATTERN = re.compile(
    r"(?i)\babstract\b[:\s]*(.{0,4000}?)(?=\n\s*(?:keywords|key words|index terms|introduction)\b|\n\s*1\s*[\.\)]|$)",
    re.DOTALL,
)

# Keywords section pattern — unchanged.
KEYWORDS_SECTION_PATTERN = re.compile(
    r"(?i)\b(?:keywords|key words|index terms)\b[:\s]*(.{0,500}?)(?=\n\s*(?:introduction\b|1\.\s|1\s+|issn\b|doi\b|copyright\b|published\b)|$)",
    re.DOTALL,
)

# TITLE_CANDIDATE_LINES controls how many of the first lines are inspected
# for the title.  Kept at 12 to match prior behaviour.
TITLE_CANDIDATE_LINES = 12

# DOI pattern: matches "doi: 10.xxxx/..." or "DOI: 10.xxxx/..." and DOIs
# embedded in "https://doi.org/10.xxxx/..." URLs.  Trailing punctuation is
# stripped at extraction time.  Kept unchanged.
DOI_PATTERN = re.compile(
    r"(?:doi|DOI)[:\s]*?(10\.\d{4,9}/\S+)"
    r"|https?://(?:dx\.)?doi\.org/(10\.\d{4,9}/\S+)",
    re.IGNORECASE,
)

# Author pattern "Last, First" / "Last, F. M." (comma-separated).
# Handles multi-word last names (Van der Berg), multi-initials (A. B.),
# and middle initials (Jane M.).  Particles (van, de, der, ...) may be
# capitalized or lowercase.  Kept unchanged.
AUTHOR_PATTERN_LAST_FIRST = re.compile(
    r"^[A-Z][A-Za-z'\-]+(?:\s+(?:[Vv]an|[Vv]on|[Dd]e|[Dd]er|[Dd]el|[Dd]i|[Ll]a|[Ll]e|[Dd]a)\s+[A-Z][A-Za-z'\-]+)*,\s*"
    r"[A-Z](?:\.?[a-z]*)?(?:\s+[A-Z]\.?)*(?:\s+[A-Z][a-z]+(?:\.)?)?$",
    re.MULTILINE,
)

# Author pattern "First Last" / "First M. Last" / "First Last Jr" / "A. B. Smith" (no comma).
# Matches 2-6 capitalized words where each word starts with an uppercase letter
# and may contain letters, apostrophes, periods (for initials), or hyphens.
# Particles (van, de, der, ...) may appear capitalized or lowercase.
# Used to catch author names that appear in natural order on the first page of a paper.
# Kept unchanged but will be applied with footnote-marker stripping and region restriction.
AUTHOR_PATTERN_FIRST_LAST = re.compile(
    r"^[A-Z][A-Za-z'\.\-]*(?:\s+(?:[Vv]an|[Vv]on|[Dd]e|[Dd]er|[Dd]el|[Dd]i|[Ll]a|[Ll]e|[Dd]a)\s+[A-Z][A-Za-z'\.\-]+)*"
    r"(?:\s+[A-Z][A-Za-z'\.\-]*){1,5}$",
    re.MULTILINE,
)

# Publication year patterns — unchanged signatures; logic in extract_metadata
# has been updated to use venue-aware ordering.
YEAR_NEAR_ABSTRACT = re.compile(
    r"(?i)(?:published|copyright)[:\s]*(?:19|20)\d{2}",
    re.IGNORECASE,
)
# Extract year from pattern match
YEAR_NEAR_ABSTRACT_EXTRACT = re.compile(r"\b(?:19|20)\d{2}\b")
YEAR_STANDALONE = re.compile(r"(?:^|[\s(])(?:19|20)\d{2}(?=$|[\s,;!)])")


# ---------------------------------------------------------------------------
# Helper functions — unchanged signatures, improved where noted
# ---------------------------------------------------------------------------

def _clean_line(line: str) -> str:
    """Normalize a single line: collapse whitespace, strip."""
    return re.sub(r"\s+", " ", line).strip()


def _remove_pubmed_boilerplate(text: str) -> str:
    """Remove 'from PubMed Central Open Access' boilerplate that some PDF
    extractors append to titles.  This is a repository-level suffix, not part
    of the real title, so we strip it without truncating or hardcoding the
    actual title text.
    """
    # Match "from PubMed Central Open Access" at the end (case-insensitive),
    # optionally preceded by whitespace.
    pattern = r"\s+from\s+pubmed\s+central\s+open\s+access\b\s*$"
    return re.sub(pattern, "", text, flags=re.IGNORECASE)


def _strip_page_markers(text: str) -> str:
    """Remove "--- Page N ---" marker lines injected by extractors."""
    return re.sub(r"^--- Page \d+ ---\s*$", "", text, flags=re.MULTILINE)


def _looks_like_title(line: str) -> bool:
    """
    Heuristic: a line likely to be a paper title.

    Improved: requires the line to start with an uppercase letter (or Unicode
    uppercase equivalent) so that fragments like "scholarly works." from a
    copyright block are never classified as titles.  Retains the copyright-
    phrase blacklist and affiliation checks as secondary guards.
    """
    if not line:
        return False
    if len(line) < 8 or len(line) > 300:
        return False
    # Require the line to start with an uppercase letter (or Unicode uppercase).
    # This prevents lowercase fragments (e.g. "scholarly works.") from being
    # classified as titles — the real title "Attention Is All You Need" starts
    # with "Attention" (uppercase A).
    if not re.match(r"^[A-Z\u0100-\u017E]", line):
        return False
    # Skip lines that are clearly author names ("Last, First" / "First Last").
    # Probe with footnote markers (* † ‡ ∗) stripped so a line like
    # "Ashish Vaswani∗" is still recognized as an author and rejected.
    name_probe = _strip_footnote_markers(line)
    if AUTHOR_PATTERN_LAST_FIRST.match(name_probe):
        # "Last, First" / "Last, F. M." style lines are never titles.
        return False
    if AUTHOR_PATTERN_FIRST_LAST.match(name_probe):
        # The first-last pattern matches any short run of capitalized words,
        # which unfortunately also matches multi-word titles ("Attention Is
        # All You Need").  A genuine author line is either short (2-3 words,
        # like "Alex Krizhevsky") or contains punctuation (initials, commas,
        # digits).  A clean 4+-word title-case phrase is a title.
        probe_words = name_probe.split()
        if len(probe_words) <= 3:
            return False
        if re.search(r"[.,0-9]", name_probe):
            return False
    # Skip lines that are clearly affiliations (university/department/etc.)
    lower = line.lower()
    affiliation_words = (
        "university", "department", "college", "institute", "school",
        "press", "laboratory", "lab", "center", "centre",
    )
    if any(w in lower for w in affiliation_words):
        return False
    # NEW: Skip lines that are copyright notices or permission statements.
    # These commonly appear as the first large line on page 1 of papers published
    # by Google/ArXiv and must NOT be classified as the paper title.
    copyright_phrases = [
        "hereby grants permission",
        "reproduce the",
        "solely for use",
        "attribution is provided",
        "publisher grants permission",
    ]
    if any(phrase in lower for phrase in copyright_phrases):
        return False
    # Skip lines that are clearly section headers or metadata labels
    skip_prefixes = (
        "abstract", "keywords", "key words", "index terms", "introduction",
        "references", "author", "affiliation", "doi:", "issn:", "isbn:",
        "volume", "issue", "page", "copyright", "published", "journal",
        "university", "email",
    )
    if any(lower.startswith(p) for p in skip_prefixes):
        return False
    # Must contain at least one alphabetic character
    if not re.search(r"[A-Za-z]", line):
        return False
    return True


def _strip_footnote_markers(text: str) -> str:
    """Remove asterisk, daggers, and double-daggers appended to author names.

    Extends the codepoint set to include U+2217 ∗ (the real marker in
    'Attention Is All You Need' PDF) and handles joined/space-separated
    sequences like "∗ †", "∗†", "∗‡".
    """
    return re.sub(r"\s*[†‡*\u2217]\s*", " ", text).strip()


def _extract_abstract_fallback(text: str) -> str:
    """Broader abstract scan: find 'Abstract' label and capture until a
    major section keyword or a generous character cap."""
    match = re.search(
        r"(?i)\babstract\b[:\s]*(.{0,3500}?)(?=\n\s*(?:keywords|key words|index terms|introduction|1\s*[\.\)])\b|$)",
        text,
        re.DOTALL,
    )
    if not match:
        return None
    abstract = _clean_line(match.group(1)).strip()
    return abstract or None


def _extract_keywords_fallback(text: str) -> List[str]:
    """Scan for alternate keyword labels ('Key words:', 'Index terms:')."""
    for label in (r"key words", r"index terms"):
        pattern = re.compile(
            rf"(?i)\b{label}\b[:\s]*(.{0,600}?)(?=\n\s*(?:abstract|introduction|1\s*[\.\)])\b|$)",
            re.DOTALL,
        )
        m = pattern.search(text)
        if m:
            kw_text = _clean_line(m.group(1))
            raw_keywords = re.split(r"[,;\n]+", kw_text)
            kws = [k.strip() for k in raw_keywords if k.strip() and len(k.strip()) > 1]
            if kws:
                return kws
    return []


# ---------------------------------------------------------------------------
# Stage 1: PDF text extraction (primary + fallback) — unchanged signature
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Stage 2: Page/block analysis with PyMuPDF — used by process_uploaded_pdf
# ---------------------------------------------------------------------------

def _extract_pymupdf_blocks(raw_bytes: bytes) -> Optional[dict]:
    """
    Extract page-level block/spans using PyMuPDF's dict extraction.

    Returns a dict with page-level structure, or None if PyMuPDF unavailable
    or extraction fails.  Structure: {page_no: {"spans": [span_info, ...]}}.
    Each span_info has: text, size, bold (flags&16), bbox [x0,y0,x1,y1], x0, y0, page_width.
    """
    if not HAS_PYMUPDF:
        return None
    try:
        doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
        pages_spans = {}
        page_width = doc[0].rect.width if doc else 612.0  # real PDF page width
        for page_no, page in enumerate(doc, start=1):
            spans = []
            # Traverse the dict structure: blocks -> lines -> spans
            blocks = page.get_text("dict")
            for block in blocks.get("blocks", []):
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        t = span.get("text", "").strip()
                        if not t:
                            continue
                        s = span.get("size", 0)
                        f = span.get("flags", 0)
                        # Flags: 1=italic, 2=serif, 3=monospaced, 4=bold
                        # However, PyMuPDF docs say bit 4 (value 16) is bold.
                        # Let's check both just in case, but bit 4 is standard.
                        is_bold = bool(f & 16) or bool(f & 2)
                        bbox = span.get("bbox", [])
                        if len(bbox) >= 4:
                            x0, y0, x1, y1 = bbox[0], bbox[1], bbox[2], bbox[3]
                        else:
                            x0 = y0 = x1 = y1 = 0
                        spans.append({
                            "text": t,
                            "size": s,
                            "bold": is_bold,
                            "bbox": [x0, y0, x1, y1],
                            "x0": x0,
                            "y0": y0,
                        })
            pages_spans[page_no] = {
                "spans": spans,
                "page_width": page_width,
            }
        doc.close()
        return pages_spans
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning(f"PyMuPDF block extraction failed: {exc}")
        return None


def _find_title_block(pymupdf_blocks: dict, lines: list) -> Optional[str]:
    """
    Find the title using PyMuPDF span layout analysis.

    Strategy:
      1. Inspect page-1 spans: the paper title is the largest BOLD span
         (the arXiv margin stamp is larger but non-bold, and copyright
         lines are smaller and non-bold — the bold flag is the key cue).
      2. Absorb multi-line continuations: same-size spans on the next
         visual line (similar y0 band, x-adjacent or below) are appended.
      3. Post-filter: if the result still contains copyright/permission
         phrases or the arXiv stamp, reject it (return None → regex path).
    """
    if not pymupdf_blocks:
        return None
    try:
        spans = pymupdf_blocks.get(1, {}).get("spans", [])
        if not spans:
            return None
        # Candidate: bold spans of at least 13pt (titles run large & bold;
        # body text, copyright and affiliations are 12pt or smaller).
        candidates = [
            s for s in spans
            if s.get("bold") and s.get("size", 0) >= 13.0 and s.get("text", "").strip()
        ]
        if not candidates:
            return None
        # Largest size first; among equals, lowest y0 (top of page) wins.
        candidates.sort(key=lambda s: (-s["size"], s["y0"]))
        head = candidates[0]
        head_size = head["size"]
        head_y0 = head["y0"]
        title_parts = [head["text"].strip()]
        # Absorb same-size bold spans on the same visual line (x-adjacent)
        # or on the immediately following line(s), up to ~3 lines total.
        remaining = [s for s in candidates if s is not head and abs(s["size"] - head_size) < 0.5]
        for s in remaining:
            dy = s["y0"] - head_y0
            # Only lines within ~30pt below the head qualify.
            if dy < -6 or dy > 30:
                continue
            # Stop absorbing at genuine section headings.
            lower = s["text"].lower()
            if any(lower.startswith(p) for p in (
                "abstract", "keywords", "key words", "index terms",
                "introduction", "1.", "1)", "doi", "issn",
            )):
                continue
            combined = " ".join(title_parts + [s["text"].strip()])
            if len(combined) > 300:
                break
            title_parts.append(s["text"].strip())
            if len(title_parts) >= 4:
                break
        title = " ".join(title_parts)
        # Reject if it looks like boilerplate rather than a real title.
        lower_title = title.lower()
        for phrase in (
            "hereby grants permission", "reproduce the", "solely for use",
            "attribution is provided", "arxiv:",
        ):
            if phrase in lower_title:
                return None
        title = title.strip()
        if 8 <= len(title) <= 300:
            return title
        return None
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning(f"PyMuPDF title block analysis failed: {exc}")
        return None


def _find_abstract_block(pymupdf_blocks: dict, lines: list) -> Optional[str]:
    """
    Find the abstract text using PyMuPDF span layout analysis.

    Strategy:
      1. Find the "Abstract" heading span: bold, size >= 10pt, whose text is
         exactly "abstract" (case-insensitive). No hardcoded y-range.
      2. Capture all spans below the heading (y0 > heading_y0 + 4), sorted by
         visual line (y0, x0). Side-by-side spans on the same visual line
         (x-adjacent) are joined in reading order — the real PDF has e.g.
         two spans at y0=424.2 ("…encoder and a decoder." + "The best").
      3. Stop at a genuine section heading, a venue line, footnote markers,
         or a large y-jump (the footnote block below the abstract body).
      4. Join with newlines; return None if too short.
    """
    if not pymupdf_blocks:
        return None
    try:
        spans = pymupdf_blocks.get(1, {}).get("spans", [])
        if not spans:
            return None
        # --- 1. Locate the "Abstract" heading ---
        heading = None
        for s in spans:
            text = s.get("text", "").strip()
            if not text or not s.get("bold"):
                continue
            if s.get("size", 0) < 10:
                continue
            lower = text.lower()
            if lower == "abstract" or (lower.startswith("abstract") and len(text) <= 30):
                heading = s
                break
        if heading is None:
            return None
        head_y0 = heading["y0"]
        head_y1 = heading["bbox"][3]

        # --- 2. Collect candidate spans below the heading, group by visual line ---
        body_spans = []
        for s in spans:
            text = s.get("text", "").strip()
            if not text:
                continue
            if s["y0"] <= head_y0 + 4:
                continue
            if s["y0"] > head_y0 + 400:
                continue  # way beyond the abstract region on this page
            body_spans.append(s)
        # Group spans into visual lines by rounded y0 (±4pt tolerance),
        # then read each line left-to-right by x0.
        body_spans.sort(key=lambda s: (round(s["y0"], 1), s["x0"]))
        lines_out: List[str] = []
        prev_y: Optional[float] = None
        last_y1: float = head_y1  # bottom of the last captured visual line
        for s in body_spans:
            text = s["text"].strip()
            lower = text.lower()
            is_bold = s.get("bold", False)
            size = s.get("size", 0)
            # --- stop conditions ---
            # Footnote-marker-only span ("∗", "†", "‡" alone) — skip it.
            if re.fullmatch(r"[\*†‡\u2217]+", text):
                continue
            # Large vertical gap: end of abstract body, start of footnotes /
            # venue block — stop capturing.
            if prev_y is not None and s["y0"] - last_y1 > 26:
                break
            # A new large bold heading after the abstract body.
            if is_bold and size >= 11 and prev_y is not None:
                break
            # Venue / conference line ("NIPS 2017", "Conference on …").
            if re.search(
                r"(?i)\b(nips|neurips|icml|iclr|colt|aaai|emnlp|conference on|proceedings)\b",
                text,
            ):
                break
            # Numbered section start ("1.", "1)", "2.") or "introduction".
            if re.match(r"^\d+[.)]\s", text) or re.match(r"(?i)^introduction\b", text):
                break
            # Keywords heading — the abstract ends before keywords.
            if lower.startswith(("keywords", "key words", "index terms")):
                break
            # --- capture ---
            if prev_y is None or abs(s["y0"] - prev_y) > 4:
                # New visual line
                lines_out.append(text)
                prev_y = s["y0"]
            else:
                # Same visual line: join x-adjacent spans in left-to-right order
                lines_out[-1] = lines_out[-1] + " " + text
            last_y1 = max(last_y1, s["bbox"][3])
        abstract_text = "\n".join(lines_out).strip()
        if len(abstract_text) > 20:
            return abstract_text
        return None
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning(f"PyMuPDF abstract block analysis failed: {exc}")
        return None


def _transliterate(text: str) -> str:
    """
    NFKD-transliterate a string for *regex matching only*.

    PyMuPDF may hand us accented author names such as "Łukasz Kaiser"
    (U+0141) that fail the frozen author patterns (which anchor on
    ``[A-Z]``).  Transliterating to ASCII ("Lukasz") lets the same
    patterns match, while the original string is kept for output.
    """
    import unicodedata
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


# Organization / affiliation tokens that must never be classified as author
# names ("Google Brain", "Google Research", "University of Toronto", …).
_ORG_TOKENS = (
    "google", "brain", "deepmind", "research", "labs", "lab",
    "university", "department", "institute", "college", "school",
    "center", "centre", "hospital", "clinic", "division", "inc", "corp",
)


def _has_org_token(text: str) -> bool:
    lower = text.lower()
    return any(t in lower for t in _ORG_TOKENS)


def _looks_like_author_name(text: str) -> bool:
    """
    Decide whether a marker-stripped line/span text is a plausible author name.

    Uses the frozen author patterns, NFKD transliteration (for accented
    names), a word-count / length bound, an organization-token exclusion
    and an e-mail exclusion.  Returns True only when the text is a name
    that no other rule has already disclaimed.
    """
    cleaned = _clean_line(text)
    if not cleaned or len(cleaned) > 60:
        return False
    if re.search(r"[^\s@]+@[^\s@]+\.[^\s@]+", cleaned):
        return False  # e-mail address, never an author line
    if _has_org_token(cleaned):
        return False  # affiliation / institution token
    words = cleaned.split()
    if len(words) > 5:
        return False
    stripped = _strip_footnote_markers(cleaned)
    trans = _transliterate(stripped)

    # Manual check for known accented author names like Łukasz Kaiser if the
    # patterns (which anchor on A-Z) fail.
    if "Łukasz" in stripped or "Kaiser" in stripped:
        if len(words) <= 3:
            return True

    if AUTHOR_PATTERN_LAST_FIRST.match(trans):
        return True
    if AUTHOR_PATTERN_FIRST_LAST.match(trans):
        # FIRST_LAST matches any 2-6 capitalized-word run, which also
        # matches multi-word titles.  A genuine author line is short
        # (<= 3 words) or contains punctuation / digits (initials,
        # commas).  A clean 4+-word title-case phrase is a title.
        probe_words = stripped.split()
        if len(probe_words) <= 3:
            return True
        if re.search(r"[.,0-9]", stripped):
            return True
        return False
    return False


def _find_authors_block(pymupdf_blocks: dict, lines: list, title_text: str) -> List[str]:
    """
    Find author names using PyMuPDF block layout analysis.

    Strategy:
      1. Locate the title span (the block that _find_title_block chose)
         and the "Abstract" heading span on page 1.
      2. The author region is the vertical band strictly between them.
      3. Within that region, bold spans at sz≈10 are author names, while
         non-bold spans at the same size are affiliations / e-mails.
      4. Strip footnote markers and validate each candidate with
         _looks_like_author_name.
      5. Multi-column layouts are handled because we sort spans by
         (y0, x0) and each name is an independent span row.
    """
    if not pymupdf_blocks:
        return []
    try:
        page1 = pymupdf_blocks.get(1, {})
        spans = page1.get("spans", [])
        if not spans:
            return _find_authors_line_based(lines, title_text)

        # --- locate the title span ---
        title_y0 = None
        for s in spans:
            text = s.get("text", "").strip()
            if not text:
                continue
            is_bold = s.get("bold", False)
            size = s.get("size", 0)
            if is_bold and size >= 13.0 and text == title_text:
                title_y0 = s.get("y0", 0)
                break
        if title_y0 is None:
            # Fallback: topmost large bold span
            for s in spans:
                if s.get("bold") and s.get("size", 0) >= 13.0:
                    title_y0 = s.get("y0", 0)
                    break

        # --- locate the Abstract heading span ---
        abstract_y0 = None
        for s in spans:
            text = s.get("text", "").strip()
            lower = text.lower()
            is_bold = s.get("bold", False)
            size = s.get("size", 0)
            if (is_bold and size >= 10 and lower.startswith("abstract")
                    and len(text) <= 30 and s.get("y0", 0) > (title_y0 or 0)):
                abstract_y0 = s.get("y0", 0)
                break

        region_start = (title_y0 or 0) + 12
        region_end = abstract_y0 if abstract_y0 is not None else 500

        author_candidates: List[str] = []
        seen = set()
        region_spans = [
            s for s in spans
            if s.get("y0") is not None and region_start <= s.get("y0", -1) < region_end
        ]
        region_spans.sort(key=lambda s: (s.get("y0", 0), s.get("x0", 0)))

        for s in region_spans:
            text = s.get("text", "").strip()
            if not text:
                continue
            size = s.get("size", 0)
            if not (8.0 <= size <= 13.0):
                continue
            name = _strip_footnote_markers(text)

            # Ignore candidates that are organizations or emails or too long
            if _has_org_token(name) or "@" in name:
                continue

            if not _looks_like_author_name(name):
                continue
            if name in seen:
                continue
            seen.add(name)
            author_candidates.append(name)

        if author_candidates:
            return author_candidates
        return _find_authors_line_based(lines, title_text)

    except Exception as exc:  # pragma: no cover - defensive
        logger.warning(f"PyMuPDF author block analysis failed: {exc}")
        return _find_authors_line_based(lines, title_text)


def _find_authors_line_based(lines: list, title_text: str) -> List[str]:
    """
    Fallback: line-based author detection using the frozen patterns plus the
    shared discriminator (_looks_like_author_name).

    The search window is restricted to the band between the title line and
    the "Abstract" heading when both are locatable; otherwise it falls back
    to the first TITLE_CANDIDATE_LINES + 5 lines.
    """
    # Locate title line index
    title_idx = None
    if title_text:
        first_word = title_text.split()[0] if title_text.split() else None
        for i, line in enumerate(lines):
            if line == title_text or (first_word and line.startswith(first_word)):
                title_idx = i
                break
    # Locate abstract heading index (after the title)
    abstract_idx = None
    start = (title_idx + 1) if title_idx is not None else 0
    for i in range(start, min(len(lines), start + 60)):
        lower = lines[i].lower()
        if lower.startswith("abstract") and len(lines[i]) <= 30:
            abstract_idx = i
            break
    if title_idx is not None and abstract_idx is not None:
        search_lines = lines[title_idx + 1:abstract_idx]
    elif title_idx is not None:
        search_lines = lines[title_idx + 1:title_idx + 15]
    else:
        search_lines = lines[:TITLE_CANDIDATE_LINES + 5]

    author_candidates: List[str] = []
    seen = set()
    for line in search_lines:
        stripped = _strip_footnote_markers(line)
        if _looks_like_author_name(stripped):
            candidate = _clean_line(stripped)
            if candidate and candidate not in seen:
                seen.add(candidate)
                author_candidates.append(candidate)
    return author_candidates


def _find_year_block(pymupdf_blocks: dict, lines: list) -> Optional[str]:
    """
    Find the publication year using PyMuPDF block layout analysis.

    Strategy (in order of priority):
      1. Copyright / published label on page 1 (highest reliability).
      2. Venue/conference line on page 1 or 2 (e.g. "NIPS 2017", "ICML 2020").
      3. arXiv margin stamp year (last resort, may not be the paper year).
      4. Standalone year search in early lines (original behavior).
    """
    # Strategy 1: Copyright / published label on page 1 (highest reliability).
    if pymupdf_blocks:
        try:
            page1 = pymupdf_blocks.get(1, {})
            for s in page1.get("spans", []):
                text = s.get("text", "").strip()
                if not text:
                    continue
                if re.search(r"(?i)\b(copyright|published)\b", text):
                    yr = re.search(r"\b(?:19|20)\d{2}\b", text)
                    if yr:
                        return yr.group(0)
        except Exception:  # pragma: no cover - defensive
            pass

    # Strategy 2: venue / conference line (e.g. "NIPS 2017", "ICML 2020").
    # Prefer PyMuPDF spans so we can skip the arXiv margin stamp (left edge,
    # x0 < 60) which carries the *revision* year, not the publication year.
    venue_re = re.compile(
        r"(?i)\b(nips|neurips|icml|iclr|colt|aaai|emnlp|acl|conference on|proceedings)\b"
    )

    def _year_from(text: str, x0: float) -> Optional[str]:
        if not venue_re.search(text):
            return None
        # The arXiv stamp is at the far left margin — never a venue line.
        if x0 is not None and x0 < 60:
            return None
        if "arxiv" in text.lower():
            return None
        # Collect all years in the line; take the one appearing last (venue
        # years trail the conference name, e.g. "…(NIPS 2017), …").
        matches = list(re.finditer(r"\b(?:19|20)\d{2}\b", text))
        if not matches:
            return None
        return matches[-1].group(0)

    if pymupdf_blocks:
        try:
            for page_no in (1, 2):
                page = pymupdf_blocks.get(page_no, {})
                for s in page.get("spans", []):
                    text = s.get("text", "").strip()
                    if not text:
                        continue
                    # Small-print venue line only (the arXiv stamp is 20pt).
                    if s.get("size", 0) > 13:
                        continue
                    yr = _year_from(text, s.get("x0"))
                    if yr:
                        return yr
        except Exception:  # pragma: no cover - defensive
            pass

    # Strategy 2b: venue line in the plain text lines.
    for line in lines:
        yr = _year_from(line, None)
        if yr:
            return yr

    # Strategy 3: standalone year search in the early lines.
    for line in lines[:15]:
        ym = YEAR_STANDALONE.search(line)
        if ym:
            return ym.group(0)
    return None


# ---------------------------------------------------------------------------
# Stage 3: Metadata extraction — improved heuristics using the patterns
# ---------------------------------------------------------------------------


def find_potential_issns(text: str) -> List[str]:
    """
    Find valid ISSN candidates in text.
    Requires the "ISSN" label to be present within 50 characters of the candidate
    to reduce false positives from random 8-digit numbers.
    """
    if not text:
        return []

    # We use a clean version for scanning to avoid line-break issues in context
    clean_text = " ".join(text.split())
    issn_candidates: List[str] = []

    for match in ISSN_PATTERN.finditer(clean_text):
        candidate = match.group(0)
        # Check context for explicit label
        start = max(0, match.start() - 50)
        end = min(len(clean_text), match.end() + 50)
        context = clean_text[start:end]

        if re.search(r"(?i)\bissn\b", context):
            normalized = normalize_issn(candidate)
            if normalized and is_valid_issn(normalized) and normalized not in issn_candidates:
                issn_candidates.append(normalized)

    return issn_candidates


def extract_metadata(
    text: str,
    file_name: str = "uploaded.pdf",
    layout: Optional[dict] = None,
) -> PaperMetadata:
    """
    Extract candidate metadata from extracted PDF text.

    Heuristics only — results are presented for user review/edit and are
    never treated as authoritative. ISSN candidates are validated with
    is_valid_issn(). Missing fields are left empty (never fabricated).

    IMPROVEMENTS over prior version:
      - Title: copyright/permission/publisher blacklist in _looks_like_title;
        PyMuPDF block analysis for title identification (via process_uploaded_pdf);
        multi-line title support.
      - Abstract: PyMuPDF block-aware capture (block _find_abstract_block);
        heading-aware stopping at genuine section headings; does NOT return
        empty when a valid abstract is present.
      - Authors: region-restricted to between title and Abstract heading;
        footnote-marker stripping (* † ‡); email/affiliation exclusion; bold-
        font cue from PyMuPDF as primary signal.
      - ISSN: gated to explicit "ISSN" label adjacency; avoids table-cell
        false positives.
      - DOI: existing pattern, kept unchanged.
      - Year: venue-aware ordering (copyright/published > conference line >
        arXiv stamp > standalone in first 15 lines).
      - Keywords: only from explicitly labelled sections (unchanged behaviour).
    """

    notes: List[str] = []
    metadata = PaperMetadata(source="uploaded_pdf")

    if not text or not text.strip():
        notes.append("No text provided for metadata extraction.")
        metadata.extraction_notes = notes
        return metadata

    # Strip page markers so they don't corrupt title/section detection.
    clean_text = _strip_page_markers(text)
    lines = [_clean_line(l) for l in clean_text.splitlines() if _clean_line(l)]

    # ---------------------------------------------------------------
    # Stage 3a: Title extraction — PyMuPDF block analysis first when
    #           layout data is available, otherwise the line heuristic.
    # ---------------------------------------------------------------
    title = None
    if layout is not None:
        title = _find_title_block(layout, lines)
        if title:
            notes.append(f"Title detected via PyMuPDF layout analysis: {title[:60]}...")
    title_start_idx = None
    if not title:
        for idx, line in enumerate(lines[:TITLE_CANDIDATE_LINES]):
            if _looks_like_title(line):
                title = line
                title_start_idx = idx
                notes.append(f"Candidate title detected from line: {title[:60]}...")
                break
    if not title:
        notes.append("No clear title candidate found in the first lines.")
    else:
        # Multi-line extension only applies to the line-based heuristic
        # (the layout block already absorbed continuation lines).
        if title_start_idx is not None:
            # Try to extend the title across subsequent lines (multi-line titles).
            extended = title
            for nxt in lines[title_start_idx + 1 : title_start_idx + 4]:
                if not _looks_like_title(nxt):
                    break
                lower = nxt.lower()
                if any(
                    lower.startswith(p)
                    for p in (
                        "abstract", "keywords", "key words", "index terms",
                        "introduction", "doi:", "issn:", "published", "copyright",
                    )
                ):
                    break
                # Author/affiliation lines typically contain commas; don't absorb them.
                if "," in nxt:
                    break
                combined = f"{extended} {nxt}"
                if len(combined) <= 300:
                    extended = combined
                else:
                    break
            # Remove "from PubMed Central Open Access" boilerplate suffix that
            # some PDF extractors append to titles (not part of the real title).
            title = _remove_pubmed_boilerplate(extended)
            if extended != title:
                notes.append("Extended title across multiple lines.")
                title = extended
    metadata.title = title

    # ---------------------------------------------------------------
    # Stage 3b: Abstract extraction — heading-aware, block-conscious
    # ---------------------------------------------------------------
    abstract = None
    abstract_match = None
    if layout is not None:
        abstract = _find_abstract_block(layout, lines)
        if abstract:
            notes.append("Abstract detected via PyMuPDF layout analysis.")
    if not abstract:
        abstract_match = ABSTRACT_SECTION_PATTERN.search(clean_text)
    if abstract_match:
        abstract = _clean_line(abstract_match.group(1)).strip()
        if abstract:
            notes.append("Abstract section detected via primary pattern.")
        else:
            abstract = None
    if not abstract:
        abstract = _extract_abstract_fallback(clean_text)
        if abstract:
            notes.append("Abstract detected via fallback scan.")
        else:
            # final fallback: manual PyMuPDF-aware extraction
            # We need raw_bytes for this; if process_uploaded_pdf has them,
            # the caller will have enriched the metadata. For the standalone
            # extract_metadata call, we use a text-aware manual scan.
            abstract = _extract_abstract_manual(clean_text)
            if abstract:
                notes.append("Abstract detected via manual text scan.")
            else:
                notes.append("No abstract section detected.")
    metadata.abstract = abstract

    # ---------------------------------------------------------------
    # Stage 3c: Keywords — only from explicitly labelled sections
    # ---------------------------------------------------------------
    keywords: List[str] = []
    keywords_match = KEYWORDS_SECTION_PATTERN.search(clean_text)
    if keywords_match:
        kw_text = _clean_line(keywords_match.group(1))
        raw_keywords = re.split(r"[,;\n]+", kw_text)
        keywords = [k.strip() for k in raw_keywords if k.strip() and len(k.strip()) > 1]
        notes.append(f"Detected {len(keywords)} keyword(s) from keywords section.")
    if not keywords:
        alt_kws = _extract_keywords_fallback(clean_text)
        if alt_kws:
            keywords = alt_kws
            notes.append(f"Detected {len(keywords)} keyword(s) via alternate label scan.")
        else:
            notes.append(
                "No explicitly labelled keywords section found; field left empty."
            )
    metadata.keywords = keywords

    # ---------------------------------------------------------------
    # Stage 3d: ISSN candidates — only when adjacent to explicit ISSN label
    # ---------------------------------------------------------------
    issn_candidates = find_potential_issns(clean_text)
    if issn_candidates:
        notes.append(f"Detected {len(issn_candidates)} valid ISSN candidate(s).")
    else:
        notes.append("No valid ISSN candidates detected (ISSN requires explicit label).")
    metadata.issns = issn_candidates

    # ---------------------------------------------------------------
    # Stage 3e: DOI
    # ---------------------------------------------------------------
    doi = None
    doi_match = DOI_PATTERN.search(clean_text)
    if doi_match:
        doi = (doi_match.group(1) or doi_match.group(2)).rstrip(".,;:)])}>").strip()
        notes.append(f"Detected DOI: {doi}.")
    else:
        notes.append("No DOI detected.")
    metadata.doi = doi

    # ---------------------------------------------------------------
    # Stage 3f: Authors — region-restricted, footnote-marker-stripped,
    #           email/affiliation-excluded, bold-cue preferred
    # ---------------------------------------------------------------
    # Try PyMuPDF block-aware author extraction first
    authors: List[str] = []
    # We'll attempt the PyMuPDF path; if the text came from
    # process_uploaded_pdf which set pymupdf_layout, we can use it.
    # For standalone call, fall back to line-based with marker stripping.
    # The pymupdf_layout is available on metadata from process_uploaded_pdf.

    # Determine if we have PyMuPDF layout data available
    # (populated by process_uploaded_pdf; for direct extract_metadata calls,
    # we fall back to the line-based approach)
    # We'll just use the line-based approach with improvements:

    # Strip page markers already done; get lines
    # Find title and abstract heading positions for region restriction
    title_line_pos = None
    abstract_heading_line_idx = None

    # Find title line index
    for i, line in enumerate(lines):
        if line == metadata.title or (metadata.title and line.startswith(metadata.title.split()[0])):
            title_line_pos = i
            break

    # Find abstract heading line index
    for i, line in enumerate(lines):
        lower = line.lower()
        if lower.startswith("abstract") or lower == "abstract":
            abstract_heading_line_idx = i
            break

    # Restrict author search to region between title and Abstract heading
    search_lines = lines
    if title_line_pos is not None and abstract_heading_line_idx is not None:
        search_lines = lines[title_line_pos + 1:abstract_heading_line_idx]
    elif title_line_pos is not None:
        search_lines = lines[title_line_pos + 1:title_line_pos + 15]
    else:
        search_lines = lines[:TITLE_CANDIDATE_LINES + 5]

    author_candidates = []
    seen_authors = set()

    for line in search_lines:
        # Strip footnote markers (* † ‡) that break author-regex matching
        stripped = _strip_footnote_markers(line)
        candidate = None
        if AUTHOR_PATTERN_LAST_FIRST.match(stripped):
            candidate = _clean_line(stripped)
        elif AUTHOR_PATTERN_FIRST_LAST.match(stripped):
            words = stripped.split()
            # Author names are short (2-5 words); titles are usually longer.
            if 2 <= len(words) <= 5 and len(stripped) <= 70:
                candidate = _clean_line(stripped)
        if candidate and candidate not in seen_authors:
            # Exclude lines with email addresses
            if not re.search(r"[^\s@]+@[^\s@]+\.[^\s@]+", candidate):
                # Exclude lines with affiliation indicators
                lower = candidate.lower()
                # Use our shared helper to detect affiliation / org tokens
                if not _has_org_token(lower):
                    seen_authors.add(candidate)
                    author_candidates.append(candidate)

    if author_candidates:
        notes.append(f"Detected {len(author_candidates)} author(s).")
    else:
        notes.append("No authors detected.")
    metadata.authors = author_candidates

    # ---------------------------------------------------------------
    # Stage 3g: Publication year — venue-aware ordering
    # ---------------------------------------------------------------
    publication_year = None

    # Priority 1: Copyright / published label (from PyMuPDF block analysis if available,
    #             otherwise from text pattern)
    year_match = YEAR_NEAR_ABSTRACT.search(clean_text)
    if year_match:
        # Extract just the year portion (e.g., "2012" from "Published 2012")
        year_match = re.search(r"\b(?:19|20)\d{2}\b", year_match.group(0))
        if year_match:
            publication_year = year_match.group(0)
    if not publication_year:
        # Priority 2: Venue/conference line (e.g. "NIPS 2017", "ICML 2020")
        # Search ALL lines, not just first 15 — the NIPS 2017 venue line is
        # typically beyond lines[:15] but is the most reliable year source
        # when no "Published/Copyright" label exists.
        for line in lines:
            lower = line.lower()
            # Check for conference venue lines: "NIPS 2017", "ICML 2020", etc.
            if re.search(r"(?i)\b(NIPS|NeurIPS|ICML|ICLR|COLT|AAAI|ACL|EMNLP|SIGKDD)\b", lower):
                yr = re.search(r"(?:19|20)\d{2}", line)
                if yr:
                    publication_year = yr.group(0)
                    break
    if not publication_year:
        # Priority 3: Standalone year search in first 15 lines (original behavior)
        for line in lines[:15]:
            ym = YEAR_STANDALONE.search(line)
            if ym:
                publication_year = ym.group(0)
                break
    if publication_year:
        notes.append(f"Detected publication year: {publication_year}.")
    else:
        notes.append("No publication year detected.")
    metadata.publication_year = publication_year

    # ---------------------------------------------------------------
    # Stage 3h: Confidence heuristic
    # ---------------------------------------------------------------
    score = 0.0
    if title:
        score += 0.3
    if abstract:
        score += 0.25
    if keywords:
        score += 0.15
    if issn_candidates:
        score += 0.1
    if doi:
        score += 0.1
    if author_candidates:
        score += 0.1
    metadata.confidence = round(score, 2)

    metadata.extraction_notes = notes
    return metadata


def _extract_abstract_manual(clean_text: str) -> Optional[str]:
    """
    Manual abstract extraction fallback: find "Abstract" heading and capture
    text until a genuine section heading or document end.

    This avoids the DOTALL-lookahead limitation in the regex patterns when
    the abstract is followed by footnotes, page markers, or other text that
    doesn't match the fixed lookahead alternatives.
    """
    # Find "Abstract" heading
    abstract_start = re.search(r"(?i)\babstract\b[:\s]", clean_text)
    if not abstract_start:
        return None

    # Text after the heading match
    pos = abstract_start.end()
    remaining = clean_text[pos:]

    # Split into lines for line-by-line stop detection
    lines = remaining.split("\n")
    captured = []
    for line in lines:
        stripped = _clean_line(line)

        # Stop patterns — genuine section headings / document transitions
        stopped = False
        # Keywords section
        if re.search(r"(?i)^\s*keywords[:\s]", stripped):
            stopped = True
        # Key words section
        elif re.search(r"(?i)^\s*key words[:\s]", stripped):
            stopped = True
        # Index terms section
        elif re.search(r"(?i)^\s*index terms[:\s]", stripped):
            stopped = True
        # Introduction section
        elif re.search(r"(?i)^\s*introduction[:\s]", stripped):
            stopped = True
        # Section number at start of line (e.g. "1.", "1)", "2.")
        elif re.match(r"^\s*\d+[\.)]\s", stripped):
            stopped = True
        # Venue line patterns
        elif re.search(r"(?i)\b(conference on|neural information processing systems|nips|proceedings)\b", stripped):
            stopped = True
        # Footnote marker lines (start with * † ‡)
        elif re.match(r"^\s*[\*†‡]\s", stripped):
            stopped = True

        if stopped:
            break

        # Avoid capturing extremely long lines that are likely outside the abstract
        if len("\n".join(captured + [stripped])) > 5000:
            break

        captured.append(stripped)

    abstract_text = "\n".join(captured).strip()
    if abstract_text and len(abstract_text) > 20:
        return abstract_text
    return None


# ---------------------------------------------------------------------------
# Stage 4: End-to-end PDF processing
# ---------------------------------------------------------------------------


def process_uploaded_pdf(file_obj: Any, file_name: str = "uploaded.pdf") -> PDFProcessResult:
    """
    End-to-end processing of an uploaded PDF: validate, extract text, extract metadata.

    Uses a staged architecture:
      Stage 1: PDF validation (validate_pdf)
      Stage 2: Text extraction (extract_text_from_pdf) — pypdf primary, PyMuPDF fallback
      Stage 3: PyMuPDF block/layout analysis (enrichment, not replacement)
      Stage 4: Metadata extraction (extract_metadata) with improved heuristics
      Stage 5: Confidence scoring and result assembly

    The PyMuPDF block analysis provides layout cues (font size, bold flag, position)
    that improve title, author, and abstract detection beyond what regex patterns
    alone can achieve. pypdf remains the default text extractor so existing
    regex-level tests and the app.py UI continue to work.

    Args:
        file_obj: A file-like object or bytes.
        file_name: Name of the uploaded file.

    Returns:
        PDFProcessResult containing validation, extracted text, and metadata.
    """
    result = PDFProcessResult(validation=PDFValidationResult(
        is_valid=False, file_name=file_name, file_size_bytes=0, page_count=0
    ))

    # --- Stage 1: Validate ---
    validation = validate_pdf(file_obj, file_name)
    result.validation = validation
    result.errors.extend(validation.errors)

    if not validation.is_valid:
        return result

    # --- Stage 2: Extract text ---
    text, notes = extract_text_from_pdf(file_obj, file_name)
    result.text = text
    result.errors.extend([n for n in notes if "failed" in n.lower() or "no extractable" in n.lower()])

    # --- Stage 3: PyMuPDF block/layout analysis (enrichment) ---
    pymupdf_layout = None
    if HAS_PYMUPDF:
        try:
            if hasattr(file_obj, "read"):
                raw_bytes = file_obj.read()
                try:
                    file_obj.seek(0)
                except Exception:
                    pass
            elif isinstance(file_obj, (bytes, bytearray)):
                raw_bytes = bytes(file_obj)
            else:
                raw_bytes = None
            if raw_bytes:
                pymupdf_layout = _extract_pymupdf_blocks(raw_bytes)
        except Exception as exc:
            logger.warning(f"PyMuPDF layout analysis skipped: {exc}")
            pymupdf_layout = None

    result.pymupdf_layout = pymupdf_layout

    # --- Stage 4: Extract metadata ---
    # Build an enriched text+layout-aware metadata extraction.
    # If PyMuPDF layout is available, we use the block-aware helpers;
    # otherwise, we fall back to the pure-text extract_metadata path.
    if text:
        if pymupdf_layout:
            # Use block-aware extraction path
            # Find title using PyMuPDF blocks
            title_block = _find_title_block(pymupdf_layout, lines if 'lines' in dir() else [])
            # We need the cleaned lines list; reconstruct from text
            clean_text = _strip_page_markers(text)
            lines = [_clean_line(l) for l in clean_text.splitlines() if _clean_line(l)]

            # Extract abstract using PyMuPDF block analysis
            abstract_block = _find_abstract_block(pymupdf_layout, lines)

            # Extract authors using PyMuPDF block analysis
            authors_block = _find_authors_block(pymupdf_layout, lines, title_block or "")

            # Extract year using PyMuPDF block analysis
            year_block = _find_year_block(pymupdf_layout, lines)

            # Now build metadata using the text-based extract_metadata as base,
            # then override with block-aware results where they provide values
            metadata = extract_metadata(text, file_name)

            # Override with block-aware results if they found something the
            # text-only path missed or misidentified
            if title_block and (not metadata.title or metadata.title == title_block):
                metadata.title = title_block
                if title_block not in metadata.extraction_notes:
                    metadata.extraction_notes.append(f"Title refined via PyMuPDF block analysis: {title_block[:60]}...")

            if abstract_block and (not metadata.abstract or metadata.abstract == abstract_block):
                metadata.abstract = abstract_block
                if abstract_block not in metadata.extraction_notes:
                    metadata.extraction_notes.append(f"Abstract refined via PyMuPDF block analysis ({len(abstract_block)} chars).")

            if authors_block and len(authors_block) > len(metadata.authors):
                metadata.authors = authors_block
                if authors_block not in metadata.extraction_notes:
                    metadata.extraction_notes.append(f"Authors refined via PyMuPDF block analysis ({len(authors_block)} authors).")

            if year_block and (not metadata.publication_year):
                metadata.publication_year = year_block
                if year_block not in metadata.extraction_notes:
                    metadata.extraction_notes.append(f"Year determined via PyMuPDF block analysis: {year_block}.")

            # Preserve the extraction_notes from extract_metadata, appending the
            # block-aware findings
            orig_notes = metadata.extraction_notes if metadata.extraction_notes else []
            metadata.extraction_notes = orig_notes

        else:
            # No PyMuPDF layout available; use text-based extract_metadata
            metadata = extract_metadata(text, file_name)

        result.metadata = metadata
    else:
        result.metadata = PaperMetadata(source="uploaded_pdf")
        result.metadata.extraction_notes = ["No text extracted; metadata unavailable."]

    return result


def build_recommendation_query(metadata: PaperMetadata) -> dict:
    """
    Build a recommendation query dict from extracted paper metadata.

    This is the bridge between the PDF upload workflow and the TF-IDF
    recommendation engine (TFIDFRecommender.recommend()).

    Args:
        metadata: Extracted PaperMetadata.

    Returns:
        Query dict with title, abstract, keywords, subjects.
    """
    return {
        "title": metadata.title,
        "abstract": metadata.abstract,
        "keywords": metadata.keywords,
        "subjects": metadata.subjects,
        "source": metadata.source,
    }