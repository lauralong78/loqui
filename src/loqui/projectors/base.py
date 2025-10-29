"""The :class:`ModalityProjector` abstraction.

A projector is the "connector" between a speech encoder and a language model.
It takes encoder features of shape ``(num_frames, in_dim)`` and returns a
(usually much shorter) sequence of *speech tokens* of shape
``(num_speech_tokens, out_dim)`` that live in the LLM's input-embedding space.

This is where most of the architectural variety lives: a linear projection, an
MLP, or a window-level Q-Former that compresses many frames into a handful of
learned query tokens.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from loqui.types import FloatMatrix


class ModalityProjector(ABC):
    """Map encoder features into the language model's embedding space."""

    @property
    @abstractmethod
    def input_dim(self) -> int:
        """Expected dimensionality of each input frame."""

    @property
    @abstractmethod
    def output_dim(self) -> int:
        """Dimensionality of each produced speech token (the LLM embed dim)."""

    @abstractmethod
    def project(self, features: FloatMatrix) -> FloatMatrix:
        """Project ``features`` ``(T, in_dim)`` to speech tokens ``(N, out_dim)``."""

    def __call__(self, features: FloatMatrix) -> FloatMatrix:
        if features.ndim != 2:
            raise ValueError(f"features must be 2-D; got shape {features.shape}")
        if features.shape[1] != self.input_dim:
            raise ValueError(
                f"expected input_dim={self.input_dim}, got {features.shape[1]}"
            )
        return self.project(features)
