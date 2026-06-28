import numpy as np
import pytest

from loqui.projectors.pooling import mean_pool, stack_frames


def test_stack_frames_doubles_dim_halves_time():
    feats = np.arange(8 * 3, dtype=float).reshape(8, 3)
    out = stack_frames(feats, 2)
    assert out.shape == (4, 6)
    # first stacked frame is rows 0 and 1 concatenated
    np.testing.assert_array_equal(out[0], np.concatenate([feats[0], feats[1]]))


def test_stack_truncates_remainder():
    feats = np.ones((7, 4))
    out = stack_frames(feats, 3)
    assert out.shape == (2, 12)  # 7 -> 6 frames -> 2 windows


def test_stack_pads_when_too_short():
    feats = np.ones((2, 4))
    out = stack_frames(feats, 4)
    assert out.shape == (1, 16)


def test_mean_pool_reduces_time_keeps_dim():
    feats = np.array([[1.0, 1.0], [3.0, 3.0], [5.0, 5.0], [7.0, 7.0]])
    out = mean_pool(feats, 2)
    assert out.shape == (2, 2)
    np.testing.assert_array_equal(out, [[2.0, 2.0], [6.0, 6.0]])


@pytest.mark.parametrize("fn", [stack_frames, mean_pool])
def test_factor_one_is_identity(fn):
    feats = np.random.RandomState(0).randn(5, 3)
    np.testing.assert_array_equal(fn(feats, 1), feats)


@pytest.mark.parametrize("fn", [stack_frames, mean_pool])
def test_invalid_factor_raises(fn):
    with pytest.raises(ValueError):
        fn(np.ones((4, 2)), 0)
