"""Time-axis downsampling used by projectors.

Speech feature sequences are long (~100 frames/second). Before projecting them
into LLM tokens it is common to shrink the sequence either by *stacking*
consecutive frames (concatenating along the feature axis, lossless) or by
*mean pooling* (averaging, lossy but dimension-preserving).
"""

from __future__ import annotations

import numpy as np

from loqui.types import FloatMatrix


def _truncate_to_multiple(features: FloatMatrix, factor: int) -> FloatMatrix:
    n_frames = features.shape[0]
    keep = (n_frames // factor) * factor
    if keep == 0:
        # too short to form a full window -> pad up to exactly one window
        pad = factor - n_frames
        return np.pad(features, ((0, pad), (0, 0)))
    return features[:keep]


def stack_frames(features: FloatMatrix, factor: int) -> FloatMatrix:
    """Stack every ``factor`` consecutive frames into one wider frame.

    ``(T, D) -> (ceil(T / factor), D * factor)``. This is lossless: no
    information is discarded, only reshaped.
    """
    if factor < 1:
        raise ValueError("factor must be >= 1")
    if factor == 1:
        return np.asarray(features, dtype=np.float64)
    trimmed = _truncate_to_multiple(features, factor)
    n_out = trimmed.shape[0] // factor
    return trimmed.reshape(n_out, factor * trimmed.shape[1])


def mean_pool(features: FloatMatrix, factor: int) -> FloatMatrix:
    """Average every ``factor`` consecutive frames.

    ``(T, D) -> (ceil(T / factor), D)``.
    """
    if factor < 1:
        raise ValueError("factor must be >= 1")
    if factor == 1:
        return np.asarray(features, dtype=np.float64)
    trimmed = _truncate_to_multiple(features, factor)
    n_out = trimmed.shape[0] // factor
    return trimmed.reshape(n_out, factor, trimmed.shape[1]).mean(axis=1)
