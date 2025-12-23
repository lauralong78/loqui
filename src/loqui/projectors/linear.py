"""Linear modality projector with optional frame stacking.

The simplest connector: optionally stack consecutive frames to shorten the
sequence, then apply a single affine map into the LLM embedding space. Despite
its simplicity a linear adapter is a strong, fast-to-train baseline in the
SpeechLLM literature.
"""

from __future__ import annotations

from typing import Optional, Sequence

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

    def fit(
        self,
        features: Sequence[FloatMatrix],
        targets: Sequence[FloatMatrix],
        *,
        ridge: float = 0.0,
    ) -> "LinearProjector":
        """Closed-form least-squares fit of the adapter weights.

        Given paired ``(features, target_embeddings)`` where the speech-token
        count (after stacking) matches the number of target rows, solve for the
        affine map that best aligns projected speech tokens to the targets. With
        ``ridge > 0`` this becomes ridge regression, which is handy when the
        design matrix is rank-deficient.
        """
        rows_x, rows_y = [], []
        for feats, tgt in zip(features, targets):
            x = self._stacked(np.asarray(feats, dtype=np.float64))
            tgt = np.asarray(tgt, dtype=np.float64)
            if x.shape[0] != tgt.shape[0]:
                raise ValueError(
                    f"frame count after stacking ({x.shape[0]}) must match "
                    f"target rows ({tgt.shape[0]})"
                )
            rows_x.append(x)
            rows_y.append(tgt)
        if not rows_x:
            raise ValueError("fit requires at least one example")

        x_all = np.concatenate(rows_x, axis=0)
        y_all = np.concatenate(rows_y, axis=0)
        x_aug = np.concatenate([x_all, np.ones((x_all.shape[0], 1))], axis=1)

        if ridge > 0.0:
            reg = ridge * np.eye(x_aug.shape[1])
            reg[-1, -1] = 0.0  # do not penalise the bias term
            solution = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y_all)
        else:
            solution, *_ = np.linalg.lstsq(x_aug, y_all, rcond=None)

        self.weight = solution[:-1]
        self.bias = solution[-1]
        return self
