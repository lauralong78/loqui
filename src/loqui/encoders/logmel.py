"""A log-mel speech encoder.

This is the built-in, zero-dependency front-end: it turns a waveform into a
sequence of log-mel frames. It is a perfectly reasonable encoder on its own and
also the default used throughout the docs and tests. For pretrained acoustic
models, see :mod:`loqui.encoders.hf_whisper` (optional ``hf`` extra).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from loqui.audio.features import log_mel_spectrogram
from loqui.audio.io import resample, to_mono
from loqui.encoders.base import EncoderOutput, SpeechEncoder
from loqui.types import Waveform


class LogMelEncoder(SpeechEncoder):
    """Encode audio as log-mel spectrogram frames."""

    def __init__(
        self,
        sample_rate: int = 16_000,
        n_fft: int = 400,
        hop_length: int = 160,
        n_mels: int = 80,
        fmin: float = 0.0,
        fmax: Optional[float] = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.fmin = fmin
        self.fmax = fmax

    @property
    def output_dim(self) -> int:
        return self.n_mels

    @property
    def frame_rate(self) -> float:
        return self.sample_rate / self.hop_length

    def encode(self, waveform: Waveform, sample_rate: int) -> EncoderOutput:
        wave: Waveform = np.asarray(waveform, dtype=np.float64)
        if wave.ndim == 2:
            wave = to_mono(wave)
        if sample_rate != self.sample_rate:
            wave = resample(wave, sample_rate, self.sample_rate)
        feats = log_mel_spectrogram(
            wave,
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            fmin=self.fmin,
            fmax=self.fmax,
        )
        return EncoderOutput(features=feats, frame_rate=self.frame_rate)
