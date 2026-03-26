"""Trainable ``torch.nn.Module`` projectors that mirror the NumPy ones.

These share the frame-stacking convention of the NumPy projectors so a model
trained here can be exported back to a dependency-light
:class:`~loqui.projectors.linear.LinearProjector` for inference.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn


def _stack(features: torch.Tensor, factor: int) -> torch.Tensor:
    """Frame-stack a ``(T, D)`` tensor into ``(T // factor, D * factor)``."""
    if factor == 1:
        return features
    n_frames, dim = features.shape
    keep = (n_frames // factor) * factor
    if keep == 0:
        features = torch.nn.functional.pad(features, (0, 0, 0, factor - n_frames))
        keep = factor
    else:
        features = features[:keep]
    return features.reshape(keep // factor, factor * dim)


class TorchLinearProjector(nn.Module):
    """Trainable linear adapter ``(T, in) -> (T // stack, out)``."""

    def __init__(self, input_dim: int, output_dim: int, stack: int = 1) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.stack = stack
        self.proj = nn.Linear(input_dim * stack, output_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.proj(_stack(features, self.stack))

    def to_numpy(self):
        """Export weights into a NumPy :class:`LinearProjector` for inference."""
        from loqui.projectors.linear import LinearProjector

        weight = self.proj.weight.detach().cpu().numpy().T  # (in, out)
        bias = self.proj.bias.detach().cpu().numpy()
        return LinearProjector(
            self.input_dim, self.output_dim, stack=self.stack, weight=weight, bias=bias
        )


class TorchMLPProjector(nn.Module):
    """Trainable GELU-MLP adapter."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: Optional[int] = None,
        stack: int = 1,
    ) -> None:
        super().__init__()
        hidden_dim = hidden_dim if hidden_dim is not None else 2 * output_dim
        self.stack = stack
        self.net = nn.Sequential(
            nn.Linear(input_dim * stack, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(_stack(features, self.stack))
