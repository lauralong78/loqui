"""A tiny trainer that aligns projected speech tokens to target embeddings.

The standard recipe for connecting a frozen speech encoder to a frozen LLM is to
train only the adapter so that projected speech tokens land near useful points in
the LLM embedding space. This trainer implements the simplest version of that
objective: mean-squared error between the projector output and target
embeddings.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
import torch
from torch import nn


class ProjectorTrainer:
    """Adam-optimise a torch projector against an embedding-alignment target."""

    def __init__(self, projector: nn.Module, lr: float = 1e-3) -> None:
        self.projector = projector
        self.optimizer = torch.optim.Adam(projector.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

    def step(self, features: np.ndarray, targets: np.ndarray) -> float:
        feats = torch.as_tensor(np.asarray(features), dtype=torch.float32)
        tgt = torch.as_tensor(np.asarray(targets), dtype=torch.float32)
        self.optimizer.zero_grad()
        loss = self.loss_fn(self.projector(feats), tgt)
        loss.backward()
        self.optimizer.step()
        return float(loss.item())

    def fit(
        self,
        features: Sequence[np.ndarray],
        targets: Sequence[np.ndarray],
        *,
        epochs: int = 50,
    ) -> List[float]:
        """Train for ``epochs`` passes; return the mean loss per epoch."""
        if len(features) != len(targets):
            raise ValueError("features and targets must be the same length")
        history: List[float] = []
        for _ in range(epochs):
            epoch_loss = 0.0
            for feats, tgt in zip(features, targets):
                epoch_loss += self.step(feats, tgt)
            history.append(epoch_loss / len(features))
        return history
