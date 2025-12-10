import numpy as np

from loqui.encoders import EncoderOutput, LogMelEncoder


def _sine(freq, sr, seconds):
    t = np.arange(int(sr * seconds)) / sr
    return np.sin(2 * np.pi * freq * t)


def test_output_dim_matches_n_mels():
    enc = LogMelEncoder(n_mels=64)
    assert enc.output_dim == 64


def test_encode_returns_encoder_output():
    enc = LogMelEncoder(hop_length=160, sample_rate=16_000)
    out = enc.encode(_sine(220, 16_000, 0.5), 16_000)
    assert isinstance(out, EncoderOutput)
    assert out.feature_dim == 80
    assert out.frame_rate == 100.0


def test_encode_resamples_input():
    enc = LogMelEncoder(sample_rate=16_000)
    # 8 kHz input gets resampled up; ~0.5 s of audio -> ~50 frames
    out = enc.encode(_sine(200, 8_000, 0.5), 8_000)
    assert abs(out.num_frames - 50) <= 3


def test_callable_casts_and_monos():
    enc = LogMelEncoder()
    stereo = np.stack([_sine(200, 16_000, 0.2)] * 2, axis=1)
    out = enc(stereo, 16_000)
    assert out.feature_dim == enc.output_dim
