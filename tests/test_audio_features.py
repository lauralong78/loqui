import numpy as np

from loqui.audio.features import (
    frame_signal,
    hz_to_mel,
    log_mel_spectrogram,
    mel_filterbank,
    mel_to_hz,
    stft_magnitude,
)


def _sine(freq, sr, seconds):
    t = np.arange(int(sr * seconds)) / sr
    return np.sin(2 * np.pi * freq * t)


def test_frame_signal_shape():
    wave = np.arange(1000.0)
    frames = frame_signal(wave, frame_length=64, hop_length=16, center=False)
    assert frames.shape[1] == 64
    assert frames.shape[0] == 1 + (1000 - 64) // 16


def test_stft_magnitude_shape():
    wave = _sine(440, 16_000, 0.3)
    mag = stft_magnitude(wave, n_fft=400, hop_length=160)
    assert mag.shape[1] == 400 // 2 + 1
    assert np.all(mag >= 0)


def test_mel_hz_roundtrip():
    hz = np.array([0.0, 100.0, 1000.0, 8000.0])
    np.testing.assert_allclose(mel_to_hz(hz_to_mel(hz)), hz, atol=1e-6)


def test_filterbank_is_nonnegative_and_shaped():
    fb = mel_filterbank(n_mels=40, n_fft=400, sample_rate=16_000)
    assert fb.shape == (40, 201)
    assert np.all(fb >= 0)
    # every mel band should have some response
    assert np.all(fb.sum(axis=1) > 0)


def test_log_mel_shape_and_frame_rate():
    sr = 16_000
    wave = _sine(220, sr, 1.0)
    feats = log_mel_spectrogram(wave, sample_rate=sr, hop_length=160, n_mels=80)
    assert feats.shape[1] == 80
    # ~100 frames per second with a 10 ms hop
    assert abs(feats.shape[0] - 100) <= 2


def test_log_mel_dynamic_range_is_bounded():
    wave = _sine(300, 16_000, 0.5)
    feats = log_mel_spectrogram(wave)
    assert feats.max() - feats.min() <= 8.0 + 1e-6


def test_frame_signal_empty_waveform():
    frames = frame_signal(np.zeros(0), frame_length=64, hop_length=16)
    assert frames.shape == (0, 64)
