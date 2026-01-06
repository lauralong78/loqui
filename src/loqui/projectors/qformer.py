"""Window-level Q-Former modality projector.

This is loqui's most expressive connector and mirrors the design used by recent
SpeechLLMs: a small set of *learnable query tokens* attends, via cross
attention, to a window of speech features and summarises it into a fixed number
of tokens. Run over consecutive windows, a long acoustic sequence collapses into
a handful of LLM-ready tokens.

The forward pass is plain NumPy. Weights are initialised deterministically; for
gradient-based training of the queries and projections, use the optional
``torch`` backend in :mod:`loqui.train`.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from loqui.projectors.base import ModalityProjector
from loqui.projectors.ops import gelu, glorot_uniform, layer_norm, linear, softmax
from loqui.types import FloatMatrix
from loqui.utils.seeding import default_rng


def _split_heads(x: FloatMatrix, num_heads: int) -> FloatMatrix:
    """``(n, d) -> (num_heads, n, d // num_heads)``."""
    n, d = x.shape
    return x.reshape(n, num_heads, d // num_heads).transpose(1, 0, 2)


def _merge_heads(x: FloatMatrix) -> FloatMatrix:
    """``(num_heads, n, dh) -> (n, num_heads * dh)``."""
    num_heads, n, dh = x.shape
    return x.transpose(1, 0, 2).reshape(n, num_heads * dh)


class WindowQFormerProjector(ModalityProjector):
    """Compress speech features with cross-attending query tokens."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        num_query: int = 1,
        d_model: int = 256,
        num_heads: int = 4,
        ffn_dim: Optional[int] = None,
        window_frames: int = 50,
        stride_frames: Optional[int] = None,
        seed: int = 0,
    ) -> None:
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        if window_frames < 1:
            raise ValueError("window_frames must be >= 1")
        self._input_dim = input_dim
        self._output_dim = output_dim
        self.num_query = num_query
        self.d_model = d_model
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim if ffn_dim is not None else 4 * d_model
        self.window_frames = window_frames
        self.stride_frames = stride_frames if stride_frames is not None else window_frames

        rng = default_rng(seed)
        scale = 1.0 / np.sqrt(d_model)
        self.query = rng.normal(size=(num_query, d_model)) * scale
        self.w_in = glorot_uniform(rng, input_dim, d_model)
        self.w_q = glorot_uniform(rng, d_model, d_model)
        self.w_k = glorot_uniform(rng, d_model, d_model)
        self.w_v = glorot_uniform(rng, d_model, d_model)
        self.w_o = glorot_uniform(rng, d_model, d_model)
        self.w_ff1 = glorot_uniform(rng, d_model, self.ffn_dim)
        self.b_ff1 = np.zeros(self.ffn_dim)
        self.w_ff2 = glorot_uniform(rng, self.ffn_dim, d_model)
        self.b_ff2 = np.zeros(d_model)
        # Final projection from model space to the LLM embedding dimension.
        self.w_out = glorot_uniform(rng, d_model, output_dim)
        self.b_out = np.zeros(output_dim)

    @property
    def input_dim(self) -> int:
        return self._input_dim

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def _cross_attention(self, query: FloatMatrix, context: FloatMatrix) -> FloatMatrix:
        dh = self.d_model // self.num_heads
        q = _split_heads(query @ self.w_q, self.num_heads)
        k = _split_heads(context @ self.w_k, self.num_heads)
        v = _split_heads(context @ self.w_v, self.num_heads)
        scores = (q @ k.transpose(0, 2, 1)) / np.sqrt(dh)
        attn = softmax(scores, axis=-1)
        merged = _merge_heads(attn @ v)
        return merged @ self.w_o

    def _block(self, window: FloatMatrix) -> FloatMatrix:
        context = window @ self.w_in
        attended = self._cross_attention(self.query, context)
        x = layer_norm(self.query + attended)
        ff = linear(gelu(linear(x, self.w_ff1, self.b_ff1)), self.w_ff2, self.b_ff2)
        return layer_norm(x + ff)

    def _window_starts(self, n_frames: int) -> range:
        """Start indices of (possibly overlapping) analysis windows.

        Striding continues until the whole sequence is covered, so the trailing
        (possibly short) window is never silently dropped.
        """
        if n_frames <= self.window_frames:
            return range(1)  # a single window covers everything
        return range(0, n_frames, self.stride_frames)

    def project(self, features: FloatMatrix) -> FloatMatrix:
        tokens = [
            self._block(features[start : start + self.window_frames])
            for start in self._window_starts(features.shape[0])
        ]
        speech_tokens = np.concatenate(tokens, axis=0)
        return linear(speech_tokens, self.w_out, self.b_out)
