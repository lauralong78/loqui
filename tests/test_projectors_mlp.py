import numpy as np

from loqui.projectors.mlp import MLPProjector


def test_mlp_shapes():
    proj = MLPProjector(input_dim=80, output_dim=24, hidden_dim=64, seed=3)
    out = proj(np.ones((7, 80)))
    assert out.shape == (7, 24)


def test_mlp_with_stack():
    proj = MLPProjector(input_dim=40, output_dim=16, stack=2, seed=0)
    out = proj(np.ones((10, 40)))
    assert out.shape == (5, 16)


def test_mlp_default_hidden_dim():
    proj = MLPProjector(input_dim=10, output_dim=8)
    assert proj.hidden_dim == 16


def test_mlp_is_nonlinear():
    # A pure linear map satisfies f(2x) == 2 f(x); GELU breaks that.
    proj = MLPProjector(input_dim=8, output_dim=4, seed=1)
    x = np.linspace(-1, 1, 8).reshape(1, 8)
    assert not np.allclose(proj(2 * x), 2 * proj(x), atol=1e-3)
