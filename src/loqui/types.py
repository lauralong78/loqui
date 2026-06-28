"""Shared array type aliases used across loqui.

These are intentionally thin aliases over :mod:`numpy.typing`. They document
intent at call sites (a waveform vs. a feature matrix) without introducing a
runtime dependency on anything heavier than NumPy.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

# 1-D float waveform, shape ``(num_samples,)``.
Waveform = NDArray[np.floating]

# 2-D float matrix, shape ``(num_rows, dim)`` -- features or embeddings.
FloatMatrix = NDArray[np.floating]

__all__ = ["Waveform", "FloatMatrix"]
