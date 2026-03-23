import numpy as np
import pytest

from loqui.encoders import LogMelEncoder
from loqui.llm.echo import EchoLM
from loqui.pipeline import SpeechQAPipeline
from loqui.projectors.linear import LinearProjector
from loqui.projectors.qformer import WindowQFormerProjector


def _sine(freq=220.0, sr=16_000, seconds=0.5):
    t = np.arange(int(sr * seconds)) / sr
    return 0.5 * np.sin(2 * np.pi * freq * t)


def _linear_pipeline(embed_dim=32):
    enc = LogMelEncoder(n_mels=80)
    proj = LinearProjector(input_dim=80, output_dim=embed_dim, stack=2)
    llm = EchoLM(embed_dim=embed_dim)
    return SpeechQAPipeline(enc, proj, llm)


def test_answer_is_deterministic_and_nonempty():
    pipe = _linear_pipeline()
    wave = _sine()
    a = pipe.answer(wave, "what is said?", sample_rate=16_000)
    b = pipe.answer(wave, "what is said?", sample_rate=16_000)
    assert a == b
    assert len(a) > 0


def test_reflect_answer_mentions_question():
    pipe = _linear_pipeline()
    out = pipe.answer(_sine(), "who is speaking?")
    assert "who is speaking?" in out


def test_projector_llm_dim_mismatch_raises():
    enc = LogMelEncoder(n_mels=80)
    proj = LinearProjector(input_dim=80, output_dim=20)
    llm = EchoLM(embed_dim=32)
    with pytest.raises(ValueError):
        SpeechQAPipeline(enc, proj, llm)


def test_encoder_projector_dim_mismatch_raises():
    enc = LogMelEncoder(n_mels=64)
    proj = LinearProjector(input_dim=80, output_dim=32)
    llm = EchoLM(embed_dim=32)
    with pytest.raises(ValueError):
        SpeechQAPipeline(enc, proj, llm)


def test_qformer_pipeline_runs():
    enc = LogMelEncoder(n_mels=80)
    proj = WindowQFormerProjector(input_dim=80, output_dim=48, d_model=64, window_frames=25)
    llm = EchoLM(embed_dim=48)
    pipe = SpeechQAPipeline(enc, proj, llm)
    out = pipe.generate(_sine(seconds=0.8), "describe the audio")
    assert isinstance(out.text, str) and len(out.text) > 0


def test_fresh_pipelines_agree_across_runs():
    # Two independently constructed pipelines must give identical answers --
    # nothing leaks global RNG state between them.
    wave = _sine()
    out_a = _linear_pipeline().answer(wave, "what is said?")
    out_b = _linear_pipeline().answer(wave, "what is said?")
    assert out_a == out_b
