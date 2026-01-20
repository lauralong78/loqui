from loqui.llm.tokenizer import WordTokenizer


def test_roundtrip_adds_tokens():
    tok = WordTokenizer()
    ids = tok.encode("Hello, world", add_tokens=True)
    assert tok.decode(ids) == "hello , world"


def test_unknown_maps_to_unk_without_add():
    tok = WordTokenizer(vocab=["hello"])
    ids = tok.encode("hello world", add_tokens=False)
    assert ids[0] == tok.token_to_id["hello"]
    assert ids[1] == tok.unk_id


def test_bos_eos_markers():
    tok = WordTokenizer()
    ids = tok.encode("hi", add_tokens=True, bos=True, eos=True)
    assert ids[0] == tok.bos_id
    assert ids[-1] == tok.eos_id


def test_decode_skips_special_tokens():
    tok = WordTokenizer()
    ids = tok.encode("hi there", add_tokens=True, bos=True, eos=True)
    assert tok.decode(ids) == "hi there"


def test_vocab_grows_only_for_new_tokens():
    tok = WordTokenizer()
    before = tok.vocab_size
    tok.encode("a a a b", add_tokens=True)
    assert tok.vocab_size == before + 2  # 'a' and 'b'
