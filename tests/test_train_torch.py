"""Tests for the optional torch training backend.

Skipped entirely unless PyTorch is installed (the ``torch`` extra). The core CI
job runs without torch; a dedicated extras job exercises these.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from loqui.train.torch_projectors import TorchLinearProjector, TorchMLPProjector  # noqa: E402
from loqui.train.trainer import ProjectorTrainer  # noqa: E402


def _alignment_data(seed=0):
    rng = np.random.RandomState(seed)
    true_w = rng.randn(80, 16).astype(np.float32)
    feats = [rng.randn(20, 80).astype(np.float32) for _ in range(4)]
    targets = [f @ true_w for f in feats]
    return feats, targets


def test_torch_linear_forward_shape():
    proj = TorchLinearProjector(80, 16, stack=2)
    out = proj(torch.zeros(10, 80))
    assert tuple(out.shape) == (5, 16)


def test_torch_mlp_forward_shape():
    proj = TorchMLPProjector(40, 8)
    out = proj(torch.zeros(6, 40))
    assert tuple(out.shape) == (6, 8)


def test_trainer_reduces_loss():
    feats, targets = _alignment_data()
    proj = TorchLinearProjector(80, 16)
    trainer = ProjectorTrainer(proj, lr=1e-2)
    history = trainer.fit(feats, targets, epochs=40)
    assert history[-1] < history[0]


def test_export_to_numpy_matches_torch():
    proj = TorchLinearProjector(12, 6)
    x = np.random.RandomState(1).randn(5, 12).astype(np.float32)
    with torch.no_grad():
        torch_out = proj(torch.as_tensor(x)).numpy()
    numpy_out = proj.to_numpy()(x.astype(np.float64))
    np.testing.assert_allclose(torch_out, numpy_out, atol=1e-4)
