import pytest

from loqui.registry import (
    ENCODERS,
    LANGUAGE_MODELS,
    PROJECTORS,
    Registry,
    register_builtins,
)


def test_builtins_are_registered():
    assert "logmel" in ENCODERS
    assert {"linear", "mlp", "qformer"} <= set(PROJECTORS.names())
    assert "echo" in LANGUAGE_MODELS


def test_unknown_name_raises_with_listing():
    with pytest.raises(KeyError) as exc:
        PROJECTORS.get("does-not-exist")
    assert "linear" in str(exc.value)


def test_duplicate_registration_raises():
    reg = Registry("widget")
    reg.register("a", lambda: 1)
    with pytest.raises(ValueError):
        reg.register("a", lambda: 2)


def test_register_builtins_is_idempotent():
    # Calling again must not raise even though names already exist.
    register_builtins()
    assert "echo" in LANGUAGE_MODELS


def test_create_passes_kwargs():
    reg = Registry("widget")
    reg.register("pair", lambda x, y: (x, y))
    assert reg.create("pair", x=1, y=2) == (1, 2)
