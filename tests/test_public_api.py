import loqui


def test_top_level_exports_exist():
    for name in loqui.__all__:
        assert hasattr(loqui, name), f"loqui.{name} is missing"


def test_quickstart_symbols_are_usable():
    enc = loqui.LogMelEncoder(n_mels=80)
    proj = loqui.LinearProjector(input_dim=80, output_dim=32)
    pipe = loqui.SpeechQAPipeline(enc, proj, loqui.EchoLM(embed_dim=32))
    assert isinstance(pipe, loqui.SpeechQAPipeline)
