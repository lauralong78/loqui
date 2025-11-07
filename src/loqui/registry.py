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

__all__ = ["Registry", "ENCODERS", "PROJECTORS", "LANGUAGE_MODELS"]
