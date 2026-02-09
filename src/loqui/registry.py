"""A tiny name -> factory registry for pluggable components.

Encoders, projectors and language models register themselves here so a pipeline
can be described entirely by names and keyword options in a config file.
"""

from __future__ import annotations

from typing import Callable, Dict, Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """A named collection of factory callables."""

    def __init__(self, kind: str) -> None:
        self._kind = kind
        self._factories: Dict[str, Callable[..., T]] = {}

    def register(self, name: str, factory: Callable[..., T]) -> None:
        if name in self._factories:
            raise ValueError(f"{self._kind} '{name}' is already registered")
        self._factories[name] = factory

    def get(self, name: str) -> Callable[..., T]:
        try:
            return self._factories[name]
        except KeyError:
            known = ", ".join(sorted(self._factories)) or "<none>"
            raise KeyError(
                f"unknown {self._kind} '{name}'. Registered: {known}"
            ) from None

    def create(self, name: str, **kwargs: object) -> T:
        return self.get(name)(**kwargs)

    def names(self) -> list[str]:
        return sorted(self._factories)

    def __contains__(self, name: object) -> bool:
        return name in self._factories


# Populated with the built-in components in loqui.registry's own module load
# (see register_builtins below) and by optional backends on import.
ENCODERS: "Registry" = Registry("encoder")
PROJECTORS: "Registry" = Registry("projector")
LANGUAGE_MODELS: "Registry" = Registry("language_model")

_BUILTINS_REGISTERED = False


def register_builtins() -> None:
    """Register the dependency-light components that ship with loqui.

    Imports are deferred to call time so the registry module itself stays
    cheap to import and free of import cycles. Optional backends (Whisper,
    transformers) register themselves when their module is imported.
    """
    global _BUILTINS_REGISTERED
    if _BUILTINS_REGISTERED:
        return
    from loqui.encoders.logmel import LogMelEncoder
    from loqui.llm.echo import EchoLM
    from loqui.projectors.linear import LinearProjector
    from loqui.projectors.mlp import MLPProjector
    from loqui.projectors.qformer import WindowQFormerProjector

    ENCODERS.register("logmel", LogMelEncoder)
    PROJECTORS.register("linear", LinearProjector)
    PROJECTORS.register("mlp", MLPProjector)
    PROJECTORS.register("qformer", WindowQFormerProjector)
    LANGUAGE_MODELS.register("echo", EchoLM)
    _BUILTINS_REGISTERED = True


register_builtins()

__all__ = [
    "Registry",
    "ENCODERS",
    "PROJECTORS",
    "LANGUAGE_MODELS",
    "register_builtins",
]
