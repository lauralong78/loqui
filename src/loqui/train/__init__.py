"""Optional PyTorch backend for *training* modality projectors.

The NumPy core is inference-first: projectors run forward passes and the linear
adapter has a closed-form least-squares fit. When you want gradient-based
training of an MLP or Q-Former adapter, this subpackage provides thin
``torch.nn.Module`` equivalents plus a small trainer.

Everything here lives behind the optional ``torch`` extra::

    pip install loqui[torch]

Nothing in the core imports this module, so a torch-free install is unaffected.
"""

from __future__ import annotations

__all__ = ["ProjectorTrainer", "TorchLinearProjector", "TorchMLPProjector"]


def __getattr__(name: str) -> object:  # pragma: no cover - thin lazy re-export
    if name in {"TorchLinearProjector", "TorchMLPProjector"}:
        from loqui.train import torch_projectors

        return getattr(torch_projectors, name)
    if name == "ProjectorTrainer":
        from loqui.train.trainer import ProjectorTrainer

        return ProjectorTrainer
    raise AttributeError(f"module 'loqui.train' has no attribute '{name}'")
