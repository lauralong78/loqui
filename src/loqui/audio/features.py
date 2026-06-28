"""Log-mel spectrogram front-end.

A small, readable reimplementation of the usual pipeline -- frame, window,
short-time Fourier transform, mel filterbank, log compression -- with
Whisper-like defaults (25 ms windows, 10 ms hop, 80 mel bands at 16 kHz).
"""

from __future__ import annotations

from typing import Optional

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
    if center:
        pad = frame_length // 2
        data = np.pad(data, pad, mode="reflect") if data.size > pad else np.pad(data, pad)
    if data.shape[0] < frame_length:
        data = np.pad(data, (0, frame_length - data.shape[0]))
    num_frames = 1 + (data.shape[0] - frame_length) // hop_length
    idx = np.arange(frame_length)[None, :] + hop_length * np.arange(num_frames)[:, None]
    return data[idx]
