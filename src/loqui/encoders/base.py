"""The :class:`SpeechEncoder` abstraction.

An encoder turns a raw waveform into a sequence of frame-level acoustic
features. Concrete encoders range from a plain log-mel front-end (built in) to
wrappers around pretrained models such as Whisper (optional ``hf`` extra). The
rest of loqui only ever sees :class:`EncoderOutput`, so backends are
interchangeable.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from loqui.types import FloatMatrix, Waveform


@dataclass(frozen=True)
class EncoderOutput:
    """Frame-level features produced by a :class:`SpeechEncoder`.

    Attributes
    ----------
    features:
        Array of shape ``(num_frames, feature_dim)``.
    frame_rate:
        Number of frames per second of audio. Used by projectors that pool or
        window the sequence in time.
    """

    features: FloatMatrix
    frame_rate: float

    def __post_init__(self) -> None:
        if self.features.ndim != 2:
            raise ValueError(
                f"features must be 2-D (num_frames, feature_dim); got shape {self.features.shape}"
            )
        if self.frame_rate <= 0:
            raise ValueError(f"frame_rate must be positive; got {self.frame_rate}")

    @property
    def num_frames(self) -> int:
        return int(self.features.shape[0])

    @property
    def feature_dim(self) -> int:
        return int(self.features.shape[1])

    @property
    def duration(self) -> float:
        """Approximate duration in seconds implied by the frame count/rate."""
        return self.num_frames / self.frame_rate


class SpeechEncoder(ABC):
    """Map a waveform to a sequence of frame-level features."""

    #: Sample rate (Hz) the encoder expects its input to be at.
    sample_rate: int = 16_000

    @property
    @abstractmethod
    def output_dim(self) -> int:
        """Dimensionality of each output frame."""

    @abstractmethod
    def encode(self, waveform: Waveform, sample_rate: int) -> EncoderOutput:
        """Encode ``waveform`` (sampled at ``sample_rate``) into features."""

    def __call__(self, waveform: Waveform, sample_rate: int) -> EncoderOutput:
        return self.encode(np.asarray(waveform, dtype=np.float64), sample_rate)
