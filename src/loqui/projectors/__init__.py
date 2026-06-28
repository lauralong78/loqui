"""Modality projectors: connect speech features to the LLM embedding space."""

from loqui.projectors.base import ModalityProjector
from loqui.projectors.linear import LinearProjector
from loqui.projectors.mlp import MLPProjector
from loqui.projectors.qformer import WindowQFormerProjector

__all__ = [
    "ModalityProjector",
    "LinearProjector",
    "MLPProjector",
    "WindowQFormerProjector",
]
