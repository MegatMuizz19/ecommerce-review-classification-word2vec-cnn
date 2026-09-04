"""
Text preprocessing utilities shared by training and inference.
"""

import re

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


def ensure_nltk_data():
    """Download required NLTK resources if not already present."""
    for resource in ("stopwords", "punkt", "punkt_tab"):
        try:
            nltk.data.find(f"tokenizers/{resource}" if "punkt" in resource else f"corpora/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


def remove_stopwords(text: str, stop_words=None) -> str:
    """Tokenize text and strip out English stopwords."""
    if stop_words is None:
        stop_words = set(stopwords.words("english"))
    tokens = word_tokenize(str(text))
    filtered = [w for w in tokens if w.lower() not in stop_words]
    return " ".join(filtered)


def remove_special_characters(text: str) -> str:
    """Keep only alphanumeric characters and spaces."""
    return re.sub(r"[^A-Za-z0-9\s]", "", str(text))


def clean_comment(text: str, stop_words=None) -> str:
    """Full cleaning pipeline: lowercase, strip special chars, remove stopwords."""
    text = remove_special_characters(str(text)).lower()
    text = remove_stopwords(text, stop_words=stop_words)
    return text
