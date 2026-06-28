import numpy as np

from loqui.projectors.linear import LinearProjector
from loqui.utils.seeding import default_rng


def test_project_shapes_no_stack():
    proj = LinearProjector(input_dim=80, output_dim=32, seed=1)
    feats = np.ones((10, 80))
    out = proj(feats)
    assert out.shape == (10, 32)


def test_project_with_stacking_shrinks_time():
    proj = LinearProjector(input_dim=80, output_dim=16, stack=4, seed=0)
    feats = np.ones((12, 80))
    out = proj(feats)
    assert out.shape == (3, 16)  # 12 frames / stack 4


def test_input_dim_validation():
    proj = LinearProjector(input_dim=80, output_dim=8)
    try:
        proj(np.ones((4, 64)))
    except ValueError as exc:
        assert "input_dim" in str(exc)
    else:
        raise AssertionError("expected ValueError on dim mismatch")


def test_fit_recovers_known_linear_map():
    rng = default_rng(0)
    true_w = rng.normal(size=(80, 32))
    true_b = rng.normal(size=32)
    # Need an overdetermined system (rows >> 80 + 1) to recover the map exactly.
    feats = [rng.normal(size=(120, 80)), rng.normal(size=(100, 80))]
    targets = [f @ true_w + true_b for f in feats]

    proj = LinearProjector(input_dim=80, output_dim=32)
    proj.fit(feats, targets)

    np.testing.assert_allclose(proj.weight, true_w, atol=1e-6)
    np.testing.assert_allclose(proj.bias, true_b, atol=1e-6)
    np.testing.assert_allclose(proj(feats[0]), targets[0], atol=1e-6)


def test_fit_mismatched_rows_raises():
    proj = LinearProjector(input_dim=4, output_dim=2, stack=2)
    feats = [np.ones((4, 4))]  # stacked -> 2 rows
    targets = [np.ones((3, 2))]
    try:
        proj.fit(feats, targets)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError on row mismatch")
