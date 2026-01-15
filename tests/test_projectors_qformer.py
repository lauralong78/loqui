import numpy as np
import pytest

from loqui.projectors.qformer import WindowQFormerProjector


def test_output_dim_property():
    proj = WindowQFormerProjector(input_dim=80, output_dim=128, d_model=64)
    assert proj.output_dim == 128


def test_single_window_returns_num_query_tokens():
    proj = WindowQFormerProjector(
        input_dim=80, output_dim=32, num_query=2, d_model=64, window_frames=50
    )
    out = proj(np.ones((30, 80)))  # fewer frames than one window
    assert out.shape == (2, 32)


def test_token_count_scales_with_windows():
    proj = WindowQFormerProjector(
        input_dim=80, output_dim=32, num_query=1, d_model=64, window_frames=50
    )
    # 120 frames, non-overlapping 50-frame windows -> windows at 0, 50, 100
    out = proj(np.ones((120, 80)))
    assert out.shape == (3, 32)


def test_overlapping_windows():
    proj = WindowQFormerProjector(
        input_dim=80,
        output_dim=16,
        num_query=1,
        d_model=32,
        window_frames=50,
        stride_frames=25,
    )
    out = proj(np.ones((100, 80)))  # starts at 0, 25, 50, 75
    assert out.shape == (4, 16)


def test_deterministic_given_seed():
    feats = np.random.RandomState(0).randn(60, 80)
    a = WindowQFormerProjector(input_dim=80, output_dim=24, d_model=64, seed=7)
    b = WindowQFormerProjector(input_dim=80, output_dim=24, d_model=64, seed=7)
    np.testing.assert_allclose(a(feats), b(feats))


def test_heads_must_divide_d_model():
    with pytest.raises(ValueError):
        WindowQFormerProjector(input_dim=80, output_dim=32, d_model=30, num_heads=4)
