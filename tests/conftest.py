"""Shared pytest fixtures: deterministic synthetic audio."""

import numpy as np
import pytest

from loqui.audio.io import write_wav


@pytest.fixture
def tone():
    """A short, deterministic mono tone and its sample rate."""
    sr = 16_000
    t = np.arange(int(sr * 0.5)) / sr
    wave = 0.4 * np.sin(2 * np.pi * 220 * t)
    return wave, sr


@pytest.fixture
def wav_file(tmp_path, tone):
    """A WAV file on disk containing the :func:`tone` fixture."""
    wave, sr = tone
    path = tmp_path / "tone.wav"
    write_wav(path, wave, sr)
    return path
