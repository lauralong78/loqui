"""The :class:`LanguageModel` abstraction.

loqui treats the LLM as a black box that can (a) turn text into input
embeddings and (b) generate text from a sequence of input embeddings. That is
exactly the surface needed to splice projected speech tokens into the prompt
at the embedding level -- the same trick SpeechLLMs use to feed audio to a
frozen text model.

The built-in :class:`~loqui.llm.echo.EchoLM` implements this interface with no
heavy dependencies so the whole pipeline runs in CI. Real backends (e.g. a
transformers causal LM) implement the same two methods.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

from loqui.types import FloatMatrix


@dataclass
class GenerationOutput:
    """Result of a generation call."""

    text: str
    token_ids: list[int] = field(default_factory=list)


class LanguageModel(ABC):
    """A minimal, embedding-level language-model interface."""

    @property
    @abstractmethod
    def embed_dim(self) -> int:
        """Dimensionality of the model's input embeddings."""

    @abstractmethod
    def embed_text(self, text: str) -> FloatMatrix:
        """Embed ``text`` into a matrix of shape ``(num_tokens, embed_dim)``."""

    @abstractmethod
    def generate(
        self,
        inputs_embeds: FloatMatrix,
        *,
        attention_mask: Optional[FloatMatrix] = None,
        max_new_tokens: int = 32,
        prompt_text: Optional[str] = None,
    ) -> GenerationOutput:
        """Generate text conditioned on a sequence of input embeddings.

        Parameters
        ----------
        inputs_embeds:
            Fused prompt embeddings of shape ``(seq_len, embed_dim)`` -- text
            embeddings with projected speech tokens spliced in.
        attention_mask:
            Optional ``(seq_len,)`` mask; ``1`` for real positions, ``0`` for
            padding. Backends are free to ignore it.
        max_new_tokens:
            Generation budget.
        prompt_text:
            The rendered textual prompt (without the speech span). Provided as a
            convenience for backends that want it; real models work purely from
            ``inputs_embeds``.
        """
