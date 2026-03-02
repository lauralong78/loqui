"""Evaluation metrics for speech question-answering.

The text-normalisation and exact-match/F1 conventions follow the SQuAD scoring
recipe widely reused across spoken-language-understanding benchmarks: lowercase,
strip punctuation and articles, collapse whitespace, then compare.
"""

from __future__ import annotations

import re
import string
from typing import List

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def normalize_text(text: str) -> str:
    """SQuAD-style normalisation used before scoring."""
    text = text.lower()
    text = text.translate(_PUNCT_TABLE)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def normalized_tokens(text: str) -> List[str]:
    return normalize_text(text).split()


def exact_match(prediction: str, reference: str) -> float:
    """1.0 if the normalised strings match exactly, else 0.0."""
    return float(normalize_text(prediction) == normalize_text(reference))
