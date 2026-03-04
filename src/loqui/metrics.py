"""Evaluation metrics for speech question-answering.

The text-normalisation and exact-match/F1 conventions follow the SQuAD scoring
recipe widely reused across spoken-language-understanding benchmarks: lowercase,
strip punctuation and articles, collapse whitespace, then compare.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Dict, List, Sequence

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


def _levenshtein(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Word-level edit distance via the classic DP table."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        curr = [i]
        for j, h in enumerate(hyp, start=1):
            cost = 0 if r == h else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def word_error_rate(reference: str, hypothesis: str, *, normalize: bool = True) -> float:
    """Word error rate = edit distance / reference length.

    With ``normalize`` (the default) both strings are lowercased before
    tokenising on whitespace.
    """
    if normalize:
        reference, hypothesis = reference.lower(), hypothesis.lower()
    ref = reference.split()
    hyp = hypothesis.split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(ref, hyp) / len(ref)


def evaluate(predictions: Sequence[str], references: Sequence[str]) -> Dict[str, float]:
    """Aggregate corpus-level exact-match and token-F1 (means over examples)."""
    if len(predictions) != len(references):
        raise ValueError("predictions and references must be the same length")
    if not predictions:
        return {"exact_match": 0.0, "token_f1": 0.0, "count": 0.0}
    ems = [exact_match(p, r) for p, r in zip(predictions, references)]
    f1s = [token_f1(p, r) for p, r in zip(predictions, references)]
    return {
        "exact_match": sum(ems) / len(ems),
        "token_f1": sum(f1s) / len(f1s),
        "count": float(len(predictions)),
    }
