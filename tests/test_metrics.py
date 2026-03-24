import pytest

from loqui.metrics import (
    evaluate,
    exact_match,
    normalize_text,
    token_f1,
    word_error_rate,
)


def test_normalize_strips_articles_and_punctuation():
    assert normalize_text("The, Cat!") == "cat"
    assert normalize_text("an Apple a day") == "apple day"


def test_exact_match_after_normalization():
    assert exact_match("The cat.", "cat") == 1.0
    assert exact_match("dog", "cat") == 0.0


def test_token_f1_partial_overlap():
    # pred has 2 tokens, ref has 3, overlap 2 -> P=1, R=2/3, F1=0.8
    assert token_f1("the quick fox", "quick fox jumps") == pytest.approx(0.8)


def test_token_f1_empty_cases():
    assert token_f1("", "") == 1.0
    assert token_f1("something", "") == 0.0


def test_wer_basic():
    # one substitution out of three reference words
    assert word_error_rate("the cat sat", "the dog sat") == pytest.approx(1 / 3)


def test_wer_perfect_and_insertions():
    assert word_error_rate("a b c", "a b c") == 0.0
    assert word_error_rate("a b", "a b c d") == pytest.approx(2 / 2)


def test_evaluate_aggregates():
    preds = ["the cat", "dog"]
    refs = ["cat", "dog"]
    out = evaluate(preds, refs)
    assert out["exact_match"] == pytest.approx(1.0)
    assert out["count"] == 2.0


def test_evaluate_length_mismatch_raises():
    with pytest.raises(ValueError):
        evaluate(["a"], ["a", "b"])


def test_f1_is_case_and_article_insensitive():
    assert token_f1("The Cat", "cat") == pytest.approx(1.0)
    assert token_f1("A dog and the cat", "dog cat") == pytest.approx(1.0)


def test_normalize_collapses_whitespace():
    assert normalize_text("  hello   world  ") == "hello world"


def test_exact_match_punctuation_only_differs():
    assert exact_match("yes!", "yes") == 1.0
