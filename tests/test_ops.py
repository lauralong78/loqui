import numpy as np
import pytest

from loqui.projectors.ops import gelu, glorot_uniform, layer_norm, linear, softmax
from loqui.utils.seeding import default_rng


def test_softmax_sums_to_one():
    x = np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]])
    p = softmax(x, axis=-1)
    np.testing.assert_allclose(p.sum(axis=-1), 1.0)
    assert np.all(p > 0)


def test_softmax_is_shift_invariant():
    x = np.array([0.0, 1.0, 2.0])
    np.testing.assert_allclose(softmax(x), softmax(x + 10.0), atol=1e-12)


def test_gelu_zero_and_asymptotes():
    assert abs(gelu(np.array([0.0]))[0]) < 1e-12
    # GELU(x) -> x for large positive x, -> 0 for large negative x
    assert gelu(np.array([8.0]))[0] == pytest.approx(8.0, abs=1e-3)
    assert abs(gelu(np.array([-8.0]))[0]) < 1e-3


def test_gelu_monotonic_for_nonnegative():
    # GELU dips slightly negative around x ~= -0.75, so it is only monotonic
    # for x >= 0.
    xs = np.linspace(0, 4, 50)
    assert np.all(np.diff(gelu(xs)) > 0)


def test_layer_norm_zero_mean_unit_var():
    rng = default_rng(1)
    x = rng.normal(size=(4, 16)) * 5 + 2
    y = layer_norm(x)
    np.testing.assert_allclose(y.mean(axis=-1), 0.0, atol=1e-6)
    np.testing.assert_allclose(y.std(axis=-1), 1.0, atol=1e-3)


def test_linear_shapes():
    x = np.ones((3, 4))
    w = np.ones((4, 5))
    b = np.arange(5.0)
    out = linear(x, w, b)
    assert out.shape == (3, 5)
    np.testing.assert_allclose(out[0], 4.0 + b)


def test_glorot_bounds():
    rng = default_rng(0)
    w = glorot_uniform(rng, 10, 20)
    limit = np.sqrt(6.0 / 30)
    assert w.shape == (10, 20)
    assert np.all(np.abs(w) <= limit + 1e-9)
