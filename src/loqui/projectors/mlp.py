"""Two-layer MLP modality projector.

A GELU-activated bottleneck gives the connector a little nonlinearity over the
linear baseline, at the cost of a second weight matrix. Frame stacking is shared
with :class:`~loqui.projectors.linear.LinearProjector`.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from loqui.projectors.base import ModalityProjector
from loqui.projectors.ops import gelu, glorot_uniform, linear
from loqui.projectors.pooling import stack_frames
from loqui.types import FloatMatrix
from loqui.utils.seeding import default_rng


class MLPProjector(ModalityProjector):
    """``(T, in_dim) -> (T // stack, out_dim)`` through a GELU MLP."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: Optional[int] = None,
        *,
        stack: int = 1,
        seed: int = 0,
    ) -> None:
        if stack < 1:
            raise ValueError("stack must be >= 1")
        self._input_dim = input_dim
        self._output_dim = output_dim
        self._stack = stack
        self.hidden_dim = hidden_dim if hidden_dim is not None else 2 * output_dim

        effective_in = input_dim * stack
        rng = default_rng(seed)
        self.w1 = glorot_uniform(rng, effective_in, self.hidden_dim)
        self.b1 = np.zeros(self.hidden_dim)
        self.w2 = glorot_uniform(rng, self.hidden_dim, output_dim)
        self.b2 = np.zeros(output_dim)

    @property
    def input_dim(self) -> int:
        return self._input_dim

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def project(self, features: FloatMatrix) -> FloatMatrix:
        x = stack_frames(features, self._stack) if self._stack > 1 else features
        hidden = gelu(linear(x, self.w1, self.b1))
        return linear(hidden, self.w2, self.b2)
