"""Deterministic random-number helpers.

Reproducibility is a first-class concern in loqui: every component that draws
random numbers (projector initialisation, the mock language model, synthetic
test fixtures) routes through :func:`default_rng` so a single integer seed makes
a whole pipeline bit-for-bit repeatable.
"""

from __future__ import annotations

import numpy as np

DEFAULT_SEED = 0


def default_rng(seed: int | None = None) -> np.random.Generator:
    """Return a NumPy :class:`~numpy.random.Generator`.

    Passing ``None`` falls back to :data:`DEFAULT_SEED` rather than to fresh
    entropy, so the default behaviour is reproducible by construction.
    """
    if seed is None:
        seed = DEFAULT_SEED
    return np.random.default_rng(seed)
