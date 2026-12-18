"""
PDF processing module for SUKUNA AI Journal Recommendation System.

Handles research paper PDF upload workflow:
- PDF validation (magic bytes, extension, size, page count)
- Text extraction (pypdf primary, PyMuPDF fallback)
- Metadata extraction (title, abstract, keywords, ISSN)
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
    HAS_PYPDF = False

try:
    import fitz  # PyMuPDF
    HAS_PYMUPDF = True
except ImportError:  # pragma: no cover - depends on environment
    HAS_PYMUPDF = False

from src.preprocessing import is_valid_issn, normalize_issn, extract_keywords_from_text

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
    issns: List[str] = field(default_factory=list)
    source: str = "uploaded_pdf"
    confidence: float = 0.0
    extraction_notes: List[str] = field(default_factory=list)

    def to_query_dict(self) -> dict:
        """Convert metadata to a query dict compatible with TFIDFRecommender.recommend()."""
        return {
            "title": self.title,
            "abstract": self.abstract,
            "keywords": self.keywords,
            "subjects": None,
            "source": self.source,
        }


@dataclass
class PDFProcessResult:
    """Complete result of processing an uploaded PDF."""
    validation: PDFValidationResult
    text: Optional[str] = None
    metadata: Optional[PaperMetadata] = None
    errors: List[str] = field(default_factory=list)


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
        file_obj: A file-like object with .read(), .name, .size attributes,
                  or bytes.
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
            doc = fitz.open(stream=raw_bytes, filetype="pdf")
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
        notes.append("No extractable text found in the PDF (it may be image-based/scanned).")

    return None, notes


ISSN_PATTERN = re.compile(r"\b\d{4}[- ]?\d{3}[\dXx]\b")
ABSTRACT_SECTION_PATTERN = re.compile(
    r"(?i)\babstract\b[:\s]*(.{0,2500}?)(?=\n\s*\n|keywords|introduction|1\.|1\s|$)",
    re.DOTALL,
)
KEYWORDS_SECTION_PATTERN = re.compile(
    r"(?i)\bkeywords\b[:\s]*(.{0,500}?)(?=\n\s*\n|introduction|1\.|1\s|$)",
    re.DOTALL,
)
TITLE_CANDIDATE_LINES = 12


def _clean_line(line: str) -> str:
    """Normalize a single line: collapse whitespace, strip."""
    return re.sub(r"\s+", " ", line).strip()


def _looks_like_title(line: str) -> bool:
    """Heuristic: a line likely to be a paper title."""
    if not line:
        return False
    if len(line) < 8 or len(line) > 300:
        return False
    # Skip lines that are clearly section headers or metadata labels
    lower = line.lower()
    skip_prefixes = (
        "abstract", "keywords", "introduction", "references", "author",
        "affiliation", "doi:", "issn:", "isbn:", "volume", "issue", "page",
        "copyright", "published", "journal", "university", "email",
    )
    if any(lower.startswith(p) for p in skip_prefixes):
        return False
    # Must contain at least one alphabetic character
    if not re.search(r"[A-Za-z]", line):
        return False
    return True


def extract_metadata(text: str, file_name: str = "uploaded.pdf") -> PaperMetadata:
    """
    Extract candidate metadata from extracted PDF text.

    Heuristics only — results are presented for user review/edit and are
    never treated as authoritative. ISSN candidates are validated with
    is_valid_issn().

    Args:
        text: Extracted PDF text.
        file_name: Name of the source file.

    Returns:
        PaperMetadata with best-effort extracted fields.
    """
    notes: List[str] = []
    metadata = PaperMetadata(source="uploaded_pdf")

    if not text or not text.strip():
        notes.append("No text provided for metadata extraction.")
        metadata.extraction_notes = notes
        return metadata

    lines = [_clean_line(l) for l in text.splitlines() if _clean_line(l)]

    # --- Title: first meaningful non-boilerplate line ---
    title = None
    for line in lines[:TITLE_CANDIDATE_LINES]:
        if _looks_like_title(line):
            title = line
            notes.append(f"Candidate title detected from line: {title[:60]}...")
            break
    if not title:
        notes.append("No clear title candidate found in the first lines.")
    metadata.title = title

    # --- Abstract ---
    abstract_match = ABSTRACT_SECTION_PATTERN.search(text)
    abstract = None
    if abstract_match:
        abstract = _clean_line(abstract_match.group(1)).strip()
        if abstract:
            notes.append("Abstract section detected.")
        else:
            abstract = None
    if not abstract:
        notes.append("No abstract section detected.")
    metadata.abstract = abstract

    # --- Keywords ---
    keywords_match = KEYWORDS_SECTION_PATTERN.search(text)
    keywords: List[str] = []
    if keywords_match:
        kw_text = _clean_line(keywords_match.group(1))
        # Split on commas, semicolons, or newlines
        raw_keywords = re.split(r"[,;\\n]+", kw_text)
        keywords = [k.strip() for k in raw_keywords if k.strip() and len(k.strip()) > 1]
        notes.append(f"Detected {len(keywords)} keyword(s) from keywords section.")
    if not keywords:
        # Fallback: auto-extract significant words from the abstract/title
        auto_kws = extract_keywords_from_text(
            (abstract or "") + " " + (title or ""),
            max_keywords=8,
            min_word_length=4,
        )
        if auto_kws:
            keywords = auto_kws
            notes.append(f"Auto-extracted {len(keywords)} keyword(s) from title/abstract.")
        else:
            notes.append("No keywords detected.")
    metadata.keywords = keywords

    # --- ISSN candidates ---
    issn_candidates: List[str] = []
    for match in ISSN_PATTERN.finditer(text):
        candidate = match.group(0)
        normalized = normalize_issn(candidate)
        if normalized and is_valid_issn(normalized) and normalized not in issn_candidates:
            issn_candidates.append(normalized)
    if issn_candidates:
        notes.append(f"Detected {len(issn_candidates)} valid ISSN candidate(s).")
    else:
        notes.append("No valid ISSN candidates detected.")
    metadata.issns = issn_candidates

    # Confidence heuristic: title + abstract + at least one keyword/issn
    score = 0.0
    if title:
        score += 0.4
    if abstract:
        score += 0.3
    if keywords:
        score += 0.2
    if issn_candidates:
        score += 0.1
    metadata.confidence = round(score, 2)

    metadata.extraction_notes = notes
    return metadata


def find_potential_issns(text: str) -> List[str]:
    """
    Find and validate potential ISSN numbers in text.

    Args:
        text: Text to search for ISSN patterns.

    Returns:
        List of validated, normalized ISSN strings (deduplicated).
    """
    issns: List[str] = []
    if not text:
        return issns
    for match in ISSN_PATTERN.finditer(text):
        candidate = match.group(0)
        normalized = normalize_issn(candidate)
        if normalized and is_valid_issn(normalized) and normalized not in issns:
            issns.append(normalized)
    return issns


def process_uploaded_pdf(file_obj: Any, file_name: str = "uploaded.pdf") -> PDFProcessResult:
    """
    End-to-end processing of an uploaded PDF: validate, extract text, extract metadata.

    Args:
        file_obj: A file-like object or bytes.
        file_name: Name of the uploaded file.

    Returns:
        PDFProcessResult containing validation, extracted text, and metadata.
    """
    result = PDFProcessResult(validation=PDFValidationResult(
        is_valid=False, file_name=file_name, file_size_bytes=0, page_count=0
    ))

    # Step 1: Validate
    validation = validate_pdf(file_obj, file_name)
    result.validation = validation
    result.errors.extend(validation.errors)

    if not validation.is_valid:
        return result

    # Step 2: Extract text
    text, notes = extract_text_from_pdf(file_obj, file_name)
    result.text = text
    result.errors.extend([n for n in notes if "failed" in n.lower() or "no extractable" in n.lower()])

    # Step 3: Extract metadata (best-effort even if text is partial/None)
    if text:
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
        "subjects": None,
        "source": metadata.source,
    }
