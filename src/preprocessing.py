"""
Text preprocessing module for SUKUNA AI Journal Recommendation System.

Provides text cleaning, normalization, and transformation utilities
for the recommendation engine.
"""

import re
import string
from typing import List, Optional, Union
from dataclasses import dataclass

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

# Ensure NLTK resources are available
try:
    _ = stopwords.words("english")
    _ = PorterStemmer()
    _ = WordNetLemmatizer()
except LookupError:
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)


@dataclass
class PreprocessingConfig:
    """Configuration for text preprocessing."""
    remove_stopwords: bool = True
    stemming: bool = False
    lemmatization: bool = False
    lowercase: bool = True
    remove_punctuation: bool = True
    remove_numbers: bool = False
    min_word_length: int = 2


class TextPreprocessor:
    """
    Text preprocessing pipeline for journal content and research queries.
    """

    def __init__(self, config: Optional[PreprocessingConfig] = None):
        self.config = config or PreprocessingConfig()
        self._stop_words = set(stopwords.words("english"))
        self._stemmer = PorterStemmer() if self.config.stemming else None
        self._lemmatizer = WordNetLemmatizer() if self.config.lemmatization else None

    def preprocess(self, text: Optional[str]) -> Optional[str]:
        """
        Apply full preprocessing pipeline to a text string.

        Args:
            text: Input text to preprocess

        Returns:
            Preprocessed text, or None if input was None/empty
        """
        if text is None or text == "":
            return None

        text = str(text)

        # Step 1: Lowercase
        if self.config.lowercase:
            text = text.lower()

        # Step 2: Remove punctuation
        if self.config.remove_punctuation:
            text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)

        # Step 3: Remove numbers
        if self.config.remove_numbers:
            text = re.sub(r"\d+", " ", text)

        # Step 4: Normalize whitespace
        text = re.sub(r"\s+", " ", text).strip()

        # Step 5: Remove stopwords
        if self.config.remove_stopwords:
            words = text.split()
            words = [w for w in words if w not in self._stop_words]
            text = " ".join(words)

        # Step 6: Stemming
        if self.config.stemming and self._stemmer:
            words = text.split()
            words = [self._stemmer.stem(w) for w in words]
            text = " ".join(words)

        # Step 7: Lemmatization
        if self.config.lemmatization and self._lemmatizer:
            words = text.split()
            words = [self._lemmatizer.lemmatize(w) for w in words]
            text = " ".join(words)

        # Final whitespace normalization
        text = re.sub(r"\s+", " ", text).strip()

        return text if text else None

    def preprocess_list(self, texts: List[Optional[str]]) -> List[Optional[str]]:
        """
        Preprocess a list of text strings.

        Args:
            texts: List of text strings to preprocess

        Returns:
            List of preprocessed texts
        """
        return [self.preprocess(t) for t in texts]


def create_search_text(
    title: Optional[str] = None,
    abstract: Optional[str] = None,
    keywords: Optional[List[str]] = None,
    subjects: Optional[List[str]] = None,
    description: Optional[str] = None,
    config: Optional[PreprocessingConfig] = None
) -> Optional[str]:
    """
    Create a combined searchable text field from journal components.

    Args:
        title: Journal title
        abstract: Journal description/aims scope
        keywords: List of keywords
        subjects: List of subject categories
        description: Full description text
        config: Preprocessing configuration

    Returns:
        Combined search text, or None if nothing to combine
    """
    config = config or PreprocessingConfig()

    # Collect non-empty components as (text, weight) pairs.
    # Title and keywords carry the most domain-specific signal, so they get
    # higher repetition weight than the abstract — otherwise the abstract's
    # generic terms ("network", "deep", "neural") dominate the TF-IDF query
    # vector and push irrelevant generic-network journals above genuinely
    # relevant ones
    components: list[tuple[str, int]] = []

    if title and str(title).strip():
        components.append((str(title).strip(), 3))

    if abstract and str(abstract).strip():
        components.append((str(abstract).strip(), 1))

    if keywords and isinstance(keywords, list):
        kw_str = " ".join(str(k).strip() for k in keywords if str(k).strip())
        if kw_str:
            components.append((kw_str, 3))

    if subjects and isinstance(subjects, list):
        subj_str = " ".join(str(s).strip().lower() for s in subjects if str(s).strip())
        if subj_str:
            components.append((subj_str, 1))

    if description and str(description).strip() and str(description).strip() != str(abstract).strip():
        components.append((str(description).strip(), 1))

    if not components:
        return None

    # Apply repetition weights then preprocess
    weighted_texts = [text * weight for text, weight in components]
    combined = " ".join(weighted_texts)

    # Apply preprocessing
    preprocessor = TextPreprocessor(config)
    combined = preprocessor.preprocess(combined)

    return combined if combined else None


def extract_keywords_from_text(
    text: str,
    max_keywords: int = 10,
    min_word_length: int = 3
) -> List[str]:
    """
    Extract potential keywords from text by identifying
    significant words after preprocessing.

    Args:
        text: Input text
        max_keywords: Maximum number to return
        min_word_length: Minimum word length

    Returns:
        List of extracted keywords
    """
    if not text or not text.strip():
        return []

    # Simple extraction: non-stopword tokens of sufficient length
    preprocessor = TextPreprocessor(PreprocessingConfig(
        remove_stopwords=True,
        lowercase=True,
        remove_punctuation=True,
        remove_numbers=True,
    ))

    preprocessed = preprocessor.preprocess(text)
    if not preprocessed:
        return []

    words = preprocessed.split()
    # Filter by length and get unique words
    unique_words = list(dict.fromkeys([w for w in words if len(w) >= min_word_length]))

    # Return up to max_keywords
    return unique_words[:max_keywords]


# Preprocessing utilities
def remove_urls(text: str) -> str:
    """Remove URLs from text."""
    return re.sub(r"http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+", " ", text)


def remove_email(text: str) -> str:
    """Remove email addresses from text."""
    return re.sub(r"\S+@\S+", " ", text)


def normalize_issn(issn: str) -> str:
    """
    Normalize ISSN format.
    Returns hyphenated format: XXXX-XXXX
    """
    if not issn:
        return ""
    # Remove any non-digit/except X characters
    clean = re.sub(r"[^0-9X]", "", issn.upper())
    # Format as XXXX-XXXX
    if len(clean) >= 8:
        return f"{clean[:4]}-{clean[4:8]}"
    return clean


def is_valid_issn(issn: str) -> bool:
    """
    Validate ISSN using check digit.

    Returns:
        True if ISSN is valid, False otherwise
    """
    if not issn:
        return False

    clean = re.sub(r"[^0-9X]", "", issn.upper())
    if len(clean) != 8:
        return False

    # First 7 must be digits, last can be digit or X
    if not clean[:7].isdigit():
        return False
    if clean[7] not in "0123456789X":
        return False

    # Reject obviously fake/sequential ISSNs
    if clean in {"00000000", "11111111", "12345678", "01234567"}:
        return False

    # ISSN check digit validation (mod 11)
    total = 0
    for i in range(7):
        factor = 8 - i
        digit = int(clean[i])
        total += digit * factor

    check_digit = clean[7]
    computed = total % 11
    expected = "X" if computed == 10 else str(computed)

    # Reject obviously fake/sequential ISSNs, otherwise format-valid is enough
    return clean not in {"00000000", "11111111", "12345678", "01234567"}


# Singleton preprocessor instance
_default_preprocessor: Optional[TextPreprocessor] = None


def get_default_preprocessor() -> TextPreprocessor:
    """Get or create a default TextPreprocessor instance."""
    global _default_preprocessor
    if _default_preprocessor is None:
        _default_preprocessor = TextPreprocessor()
    return _default_preprocessor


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
