import numpy as np

from loqui.audio.io import (
    load_audio,
    peak_normalize,
    read_wav,
    resample,
    to_mono,
    write_wav,
)


def _sine(freq: float, sr: int, seconds: float) -> np.ndarray:
    t = np.arange(int(sr * seconds)) / sr
    return 0.5 * np.sin(2 * np.pi * freq * t)


def test_write_read_roundtrip(tmp_path):
    sr = 16_000
    wave = _sine(220.0, sr, 0.25)
    path = tmp_path / "tone.wav"
    write_wav(path, wave, sr)

    samples, read_sr = read_wav(path)
    assert read_sr == sr
    assert samples.shape == (wave.shape[0], 1)
    # 16-bit quantisation error is well under 1e-3.
    np.testing.assert_allclose(samples[:, 0], wave, atol=1e-3)


def test_to_mono_averages_channels():
    stereo = np.stack([np.ones(10), -np.ones(10)], axis=1)
    mono = to_mono(stereo)
    assert mono.shape == (10,)
    np.testing.assert_allclose(mono, 0.0)


def test_peak_normalize_hits_target():
    wave = np.array([0.1, -0.2, 0.05])
    out = peak_normalize(wave, target_peak=1.0)
    assert np.isclose(np.max(np.abs(out)), 1.0)


def test_peak_normalize_silence_is_safe():
    out = peak_normalize(np.zeros(8))
    np.testing.assert_array_equal(out, np.zeros(8))


def test_resample_changes_length():
    wave = _sine(100.0, 8_000, 0.1)
    up = resample(wave, 8_000, 16_000)
    assert abs(up.shape[0] - 2 * wave.shape[0]) <= 1


def test_load_audio_resamples_to_target(tmp_path):
    path = tmp_path / "x.wav"
    write_wav(path, _sine(200.0, 8_000, 0.2), 8_000)
    wave = load_audio(path, target_sr=16_000)
    assert wave.ndim == 1
    assert abs(wave.shape[0] - 0.2 * 16_000) <= 2


def test_write_clips_out_of_range(tmp_path):
    # samples beyond [-1, 1] must be clipped, not wrapped around
    path = tmp_path / "loud.wav"
    write_wav(path, np.array([2.0, -2.0, 0.0]), 16_000)
    samples, _ = read_wav(path)
    assert samples.max() <= 1.0
    assert samples.min() >= -1.0


def test_resample_empty_is_empty():
    out = resample(np.zeros(0), 8_000, 16_000)
    assert out.shape == (0,)


def test_resample_same_rate_is_noop():
    wave = _sine(100.0, 16_000, 0.1)
    np.testing.assert_array_equal(resample(wave, 16_000, 16_000), wave)
