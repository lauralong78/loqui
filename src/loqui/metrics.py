"""Evaluation metrics for speech question-answering.

The text-normalisation and exact-match/F1 conventions follow the SQuAD scoring
recipe widely reused across spoken-language-understanding benchmarks: lowercase,
strip punctuation and articles, collapse whitespace, then compare.
"""

from __future__ import annotations

import re
import string
from collections import Counter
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


def token_f1(prediction: str, reference: str) -> float:
    """SQuAD-style token-level F1 between prediction and reference.

    Multiset overlap of normalised tokens; returns 1.0 when both are empty and
    0.0 when exactly one is empty.
    """
    pred_tokens = normalized_tokens(prediction)
    ref_tokens = normalized_tokens(reference)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(ref_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)
