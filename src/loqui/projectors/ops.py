"""Small NumPy building blocks shared by the projector implementations.

Keeping these in one place means the Linear/MLP/Q-Former projectors all share
the exact same numerics (and the same tests), and that the forward passes stay
readable instead of being buried in einsum soup.
"""

from __future__ import annotations

import numpy as np

from loqui.types import FloatMatrix

_GELU_C = np.sqrt(2.0 / np.pi)


def softmax(x: FloatMatrix, axis: int = -1) -> FloatMatrix:
    """Numerically stable softmax along ``axis``."""
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def gelu(x: FloatMatrix) -> FloatMatrix:
    """Gaussian Error Linear Unit (tanh approximation)."""
    return 0.5 * x * (1.0 + np.tanh(_GELU_C * (x + 0.044715 * np.power(x, 3))))


def layer_norm(
    x: FloatMatrix,
    gamma: "np.ndarray | None" = None,
    beta: "np.ndarray | None" = None,
    eps: float = 1e-5,
    axis: int = -1,
) -> FloatMatrix:
    """Layer normalisation over the last axis."""
    mean = np.mean(x, axis=axis, keepdims=True)
    var = np.var(x, axis=axis, keepdims=True)
    normed = (x - mean) / np.sqrt(var + eps)
    if gamma is not None:
        normed = normed * gamma
    if beta is not None:
        normed = normed + beta
    return normed


def linear(x: FloatMatrix, weight: FloatMatrix, bias: "np.ndarray | None" = None) -> FloatMatrix:
    """Affine map ``x @ weight (+ bias)`` with ``weight`` of shape ``(in, out)``."""
    out = x @ weight
    if bias is not None:
        out = out + bias
    return out


def glorot_uniform(rng: np.random.Generator, in_dim: int, out_dim: int) -> FloatMatrix:
    """Xavier/Glorot uniform initialiser for a ``(in_dim, out_dim)`` weight."""
    limit = np.sqrt(6.0 / (in_dim + out_dim))
    return rng.uniform(-limit, limit, size=(in_dim, out_dim))
