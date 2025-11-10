"""Declarative pipeline configuration.

A :class:`PipelineConfig` is a small, serialisable description of which
components to build and how. The actual builder that turns it into a live
pipeline lands alongside the pipeline itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict

from loqui.prompt import DEFAULT_PROMPT_TEMPLATE, SPEECH_PLACEHOLDER


@dataclass
class ComponentSpec:
    """A component to build: a registered ``name`` plus keyword ``options``."""

    name: str
    options: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def parse(cls, value: Any) -> "ComponentSpec":
        """Accept a bare name string or a ``{"name": ..., "options": {...}}`` dict."""
        if isinstance(value, str):
            return cls(name=value)
        if isinstance(value, ComponentSpec):
            return value
        if isinstance(value, dict):
            data = dict(value)
            name = data.pop("name")
            options = data.pop("options", data)
            return cls(name=name, options=dict(options))
        raise TypeError(f"cannot parse component spec from {type(value).__name__}")


@dataclass
class PipelineConfig:
    """Everything needed to construct a :class:`~loqui.pipeline.SpeechQAPipeline`."""

    encoder: ComponentSpec
    projector: ComponentSpec
    llm: ComponentSpec
    prompt_template: str = DEFAULT_PROMPT_TEMPLATE
    speech_placeholder: str = SPEECH_PLACEHOLDER
