"""Language-model backends and the generation interface."""

from loqui.llm.base import GenerationOutput, LanguageModel
from loqui.llm.echo import EchoLM

__all__ = ["EchoLM", "GenerationOutput", "LanguageModel"]
