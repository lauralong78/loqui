import numpy as np

from loqui.llm.echo import EchoLM


def test_embed_text_shapes():
    lm = EchoLM(embed_dim=32)
    emb = lm.embed_text("hello speech world")
    assert emb.shape == (3, 32)


def test_embed_text_empty():
    lm = EchoLM(embed_dim=16)
    assert lm.embed_text("").shape == (0, 16)


def test_embeddings_are_deterministic_across_instances():
    a = EchoLM(embed_dim=24, seed=0)
    b = EchoLM(embed_dim=24, seed=0)
    np.testing.assert_allclose(a.embed_text("the audio"), b.embed_text("the audio"))


def test_distinct_words_get_distinct_embeddings():
    lm = EchoLM(embed_dim=32)
    emb = lm.embed_text("speech audio")
    assert not np.allclose(emb[0], emb[1])


def test_reflect_mode_reports_token_count_and_question():
    lm = EchoLM(embed_dim=16, reflect=True)
    fused = np.zeros((5, 16))
    out = lm.generate(fused, prompt_text="what was said?")
    assert "5-token" in out.text
    assert "what was said?" in out.text


def test_generate_is_deterministic():
    lm = EchoLM(embed_dim=16, reflect=False)
    fused = np.random.RandomState(0).randn(4, 16)
    a = lm.generate(fused, max_new_tokens=6).text
    b = lm.generate(fused, max_new_tokens=6).text
    assert a == b and len(a) > 0


def test_context_vector_depends_on_speech():
    lm = EchoLM(embed_dim=16)
    text = lm.embed_text("question")
    speech_a = np.ones((2, 16))
    speech_b = -np.ones((2, 16))
    ctx_a = lm.context_vector(np.concatenate([speech_a, text]))
    ctx_b = lm.context_vector(np.concatenate([speech_b, text]))
    assert not np.allclose(ctx_a, ctx_b)
