"""Reading and writing PCM WAV files with only the standard library.

We deliberately avoid ``soundfile``/``libsndfile`` in the core so that audio I/O
works in a bare environment. The optional ``hf`` extra pulls in richer codecs.
"""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Tuple, Union

import numpy as np

from loqui.types import Waveform

PathLike = Union[str, Path]

# Full-scale integer value for each supported PCM sample width.
_INT_FULL_SCALE = {1: 128.0, 2: 32768.0, 4: 2147483648.0}


def _decode_pcm(raw: bytes, sampwidth: int) -> np.ndarray:
    """Decode interleaved PCM bytes to float64 samples in ``[-1, 1)``."""
    if sampwidth == 1:
        # 8-bit WAV is unsigned; centre it around zero.
        data = np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0
    elif sampwidth == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64)
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64)
    else:
        raise ValueError(f"unsupported PCM sample width: {sampwidth} bytes")
    return data / _INT_FULL_SCALE[sampwidth]


def read_wav(path: PathLike) -> Tuple[np.ndarray, int]:
    """Read a WAV file.

    Returns
    -------
    (samples, sample_rate)
        ``samples`` has shape ``(num_frames, num_channels)`` and dtype float64.
    """
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    samples = _decode_pcm(raw, sampwidth).reshape(-1, n_channels)
    return samples, sample_rate


def write_wav(path: PathLike, waveform: Waveform, sample_rate: int) -> None:
    """Write a float waveform to a 16-bit PCM WAV file.

    ``waveform`` may be 1-D (mono) or 2-D ``(num_frames, num_channels)`` and is
    clipped to ``[-1, 1]`` before quantisation.
    """
    data = np.asarray(waveform, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    n_channels = data.shape[1]
    clipped = np.clip(data, -1.0, 1.0)
    ints = (clipped * (_INT_FULL_SCALE[2] - 1)).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(ints.tobytes())


def to_mono(samples: np.ndarray) -> Waveform:
    """Average channels down to a 1-D mono waveform."""
    data = np.asarray(samples, dtype=np.float64)
    if data.ndim == 1:
        return data
    return data.mean(axis=1)


def peak_normalize(waveform: Waveform, target_peak: float = 0.95) -> Waveform:
    """Scale so the largest absolute sample equals ``target_peak``.

    A silent signal is returned unchanged to avoid dividing by zero.
    """
    data = np.asarray(waveform, dtype=np.float64)
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    if peak == 0.0:
        return data
    return data * (target_peak / peak)


def resample(waveform: Waveform, orig_sr: int, target_sr: int) -> Waveform:
    """Resample a mono waveform with linear interpolation.

    Linear interpolation is cheap and dependency-free. It is good enough for
    feeding a log-mel front-end; if you need high-fidelity resampling, do it
    upstream with a dedicated library and pass audio in at the target rate.
    """
    data = np.asarray(waveform, dtype=np.float64)
    if orig_sr == target_sr or data.size == 0:
        return data
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError("sample rates must be positive")
    duration = data.shape[0] / orig_sr
    n_out = int(round(duration * target_sr))
    if n_out <= 0:
        return data[:0]
    src_idx = np.linspace(0.0, data.shape[0] - 1, num=n_out)
    return np.interp(src_idx, np.arange(data.shape[0]), data)


def load_audio(path: PathLike, target_sr: int = 16_000, mono: bool = True) -> Waveform:
    """Read a WAV file and return a (mono, resampled) float waveform."""
    samples, sr = read_wav(path)
    waveform: Waveform = to_mono(samples) if mono else samples
    if mono:
        waveform = resample(waveform, sr, target_sr)
    return waveform
