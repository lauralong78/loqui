"""Declarative pipeline configuration.

A :class:`PipelineConfig` is a small, serialisable description of which
components to build and how. The actual builder that turns it into a live
pipeline lands alongside the pipeline itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict

from loqui.prompt import DEFAULT_PROMPT_TEMPLATE, SPEECH_PLACEHOLDER

if TYPE_CHECKING:
    from loqui.pipeline import SpeechQAPipeline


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

    @classmethod
    def from_dict(cls, spec: Dict[str, Any]) -> "PipelineConfig":
        return cls(
            encoder=ComponentSpec.parse(spec["encoder"]),
            projector=ComponentSpec.parse(spec["projector"]),
            llm=ComponentSpec.parse(spec["llm"]),
            prompt_template=spec.get("prompt_template", DEFAULT_PROMPT_TEMPLATE),
            speech_placeholder=spec.get("speech_placeholder", SPEECH_PLACEHOLDER),
        )


def build_pipeline(config: PipelineConfig) -> "SpeechQAPipeline":
    """Instantiate a pipeline from a :class:`PipelineConfig`.

    Projector dimensions are auto-wired from the encoder and language model when
    not given explicitly: ``input_dim`` defaults to the encoder output dim and
    ``output_dim`` to the LLM embedding dim. This keeps minimal configs short.
    """
    from loqui.pipeline import SpeechQAPipeline
    from loqui.prompt.template import PromptTemplate
    from loqui.registry import ENCODERS, LANGUAGE_MODELS, PROJECTORS

    encoder = ENCODERS.create(config.encoder.name, **config.encoder.options)
    llm = LANGUAGE_MODELS.create(config.llm.name, **config.llm.options)

    projector_opts = dict(config.projector.options)
    projector_opts.setdefault("input_dim", encoder.output_dim)
    projector_opts.setdefault("output_dim", llm.embed_dim)
    projector = PROJECTORS.create(config.projector.name, **projector_opts)

    template = PromptTemplate(config.prompt_template, config.speech_placeholder)
    return SpeechQAPipeline(encoder, projector, llm, template=template)


def pipeline_from_dict(spec: Dict[str, Any]) -> "SpeechQAPipeline":
    """Build a pipeline directly from a plain dict spec."""
    return build_pipeline(PipelineConfig.from_dict(spec))
