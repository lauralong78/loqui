"""Log-mel spectrogram front-end.

A small, readable reimplementation of the usual pipeline -- frame, window,
short-time Fourier transform, mel filterbank, log compression -- with
Whisper-like defaults (25 ms windows, 10 ms hop, 80 mel bands at 16 kHz).
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np

from loqui.types import FloatMatrix, Waveform


def hann_window(n: int) -> np.ndarray:
    """Periodic Hann window of length ``n`` (matches STFT conventions)."""
    if n <= 1:
        return np.ones(max(n, 0))
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)


def frame_signal(
    waveform: Waveform,
    frame_length: int,
    hop_length: int,
    *,
    center: bool = True,
) -> FloatMatrix:
    """Slice a waveform into overlapping frames of shape ``(num_frames, frame_length)``.

    When ``center`` is true the signal is reflect-padded so frame ``t`` is
    centred on sample ``t * hop_length`` (the librosa convention).
    """
    data = np.asarray(waveform, dtype=np.float64)
    if data.size == 0:
        return np.zeros((0, frame_length))
    if center:
        pad = frame_length // 2
        data = np.pad(data, pad, mode="reflect") if data.size > pad else np.pad(data, pad)
    if data.shape[0] < frame_length:
        data = np.pad(data, (0, frame_length - data.shape[0]))
    num_frames = 1 + (data.shape[0] - frame_length) // hop_length
    idx = np.arange(frame_length)[None, :] + hop_length * np.arange(num_frames)[:, None]
    return data[idx]


def stft_magnitude(
    waveform: Waveform,
    n_fft: int = 400,
    hop_length: int = 160,
    *,
    center: bool = True,
) -> FloatMatrix:
    """Magnitude short-time Fourier transform.

    Returns an array of shape ``(num_frames, n_fft // 2 + 1)`` holding the
    magnitude spectrum of each Hann-windowed frame.
    """
    frames = frame_signal(waveform, n_fft, hop_length, center=center)
    windowed = frames * hann_window(n_fft)[None, :]
    spectrum = np.fft.rfft(windowed, n=n_fft, axis=1)
    return np.abs(spectrum)


def hz_to_mel(hz: Union[np.ndarray, float]) -> np.ndarray:
    """Convert Hertz to the HTK mel scale."""
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def mel_to_hz(mel: Union[np.ndarray, float]) -> np.ndarray:
    """Inverse of :func:`hz_to_mel`."""
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(
    n_mels: int,
    n_fft: int,
    sample_rate: int,
    fmin: float = 0.0,
    fmax: Optional[float] = None,
) -> FloatMatrix:
    """Triangular mel filterbank of shape ``(n_mels, n_fft // 2 + 1)``."""
    if fmax is None:
        fmax = sample_rate / 2.0
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs)

    mel_points = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_points = mel_to_hz(mel_points)

    fb = np.zeros((n_mels, n_freqs))
    for m in range(1, n_mels + 1):
        left, center, right = hz_points[m - 1], hz_points[m], hz_points[m + 1]
        rising = (fft_freqs - left) / max(center - left, 1e-9)
        falling = (right - fft_freqs) / max(right - center, 1e-9)
        fb[m - 1] = np.clip(np.minimum(rising, falling), 0.0, None)
    return fb


def log_mel_spectrogram(
    waveform: Waveform,
    sample_rate: int = 16_000,
    n_fft: int = 400,
    hop_length: int = 160,
    n_mels: int = 80,
    fmin: float = 0.0,
    fmax: Optional[float] = None,
    power: float = 2.0,
    log_floor: float = 1e-10,
) -> FloatMatrix:
    """Compute a log-mel spectrogram of shape ``(num_frames, n_mels)``.

    The output is log10-compressed and clamped to an 80 dB dynamic range, which
    keeps the features in a tidy, model-friendly numeric range.
    """
    mag = stft_magnitude(waveform, n_fft=n_fft, hop_length=hop_length)
    power_spec = mag**power
    # TODO: cache the filterbank per (n_mels, n_fft, sr) -- it is recomputed every call.
    fb = mel_filterbank(n_mels, n_fft, sample_rate, fmin=fmin, fmax=fmax)
    mel = power_spec @ fb.T
    log_mel = np.log10(np.maximum(mel, log_floor))
    log_mel = np.maximum(log_mel, log_mel.max() - 8.0)
    return log_mel
