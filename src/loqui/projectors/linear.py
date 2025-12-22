"""Linear modality projector with optional frame stacking.

The simplest connector: optionally stack consecutive frames to shorten the
sequence, then apply a single affine map into the LLM embedding space. Despite
its simplicity a linear adapter is a strong, fast-to-train baseline in the
SpeechLLM literature.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from loqui.projectors.base import ModalityProjector
from loqui.projectors.ops import glorot_uniform, linear
from loqui.projectors.pooling import stack_frames
from loqui.types import FloatMatrix
from loqui.utils.seeding import default_rng


class LinearProjector(ModalityProjector):
    """Affine projection ``(T, in_dim) -> (T // stack, out_dim)``."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        stack: int = 1,
        seed: int = 0,
        weight: Optional[FloatMatrix] = None,
        bias: Optional[FloatMatrix] = None,
    ) -> None:
        if stack < 1:
            raise ValueError("stack must be >= 1")
        self._input_dim = input_dim
        self._output_dim = output_dim
        self._stack = stack
        effective_in = input_dim * stack
        rng = default_rng(seed)
        self.weight = (
            np.asarray(weight, dtype=np.float64)
            if weight is not None
            else glorot_uniform(rng, effective_in, output_dim)
        )
        self.bias = (
            np.asarray(bias, dtype=np.float64) if bias is not None else np.zeros(output_dim)
        )

    @property
    def input_dim(self) -> int:
        return self._input_dim

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def _stacked(self, features: FloatMatrix) -> FloatMatrix:
        return stack_frames(features, self._stack) if self._stack > 1 else features

    def project(self, features: FloatMatrix) -> FloatMatrix:
        return linear(self._stacked(features), self.weight, self.bias)
