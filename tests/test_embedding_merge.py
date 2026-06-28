import numpy as np

from loqui.embedding_merge import merge_embeddings
from loqui.prompt.template import split_on_placeholder

EMBED_DIM = 4


def _embed_text(text):
    # one row per whitespace token, each row filled with the token length
    toks = text.split()
    if not toks:
        return np.zeros((0, EMBED_DIM))
    return np.array([[float(len(t))] * EMBED_DIM for t in toks])


def test_speech_lands_between_text():
    segs = split_on_placeholder("aa bbb <speech> c")
    speech = np.full((3, EMBED_DIM), 9.0)
    fused = merge_embeddings(segs, speech, _embed_text, embed_dim=EMBED_DIM)

    assert fused.seq_len == 2 + 3 + 1
    assert fused.num_speech_tokens == 3
    assert fused.num_text_tokens == 3
    # rows 2,3,4 are the speech block
    np.testing.assert_array_equal(fused.inputs_embeds[2:5], speech)


def test_attention_mask_is_all_ones():
    segs = split_on_placeholder("q <speech>")
    speech = np.ones((2, EMBED_DIM))
    fused = merge_embeddings(segs, speech, _embed_text, embed_dim=EMBED_DIM)
    np.testing.assert_array_equal(fused.attention_mask, np.ones(fused.seq_len))


def test_dim_mismatch_raises():
    segs = split_on_placeholder("<speech>")
    speech = np.ones((2, EMBED_DIM + 1))
    try:
        merge_embeddings(segs, speech, _embed_text, embed_dim=EMBED_DIM)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError on dim mismatch")


def test_no_speech_segment_is_text_only():
    segs = split_on_placeholder("just text here")
    speech = np.zeros((0, EMBED_DIM))
    fused = merge_embeddings(segs, speech, _embed_text, embed_dim=EMBED_DIM)
    assert fused.num_speech_tokens == 0
    assert fused.num_text_tokens == 3
