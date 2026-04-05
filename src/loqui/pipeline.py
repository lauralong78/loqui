"""The end-to-end speech question-answering pipeline.

``SpeechQAPipeline`` wires the four pieces together:

    waveform -> encoder -> projector -> [fuse with prompt] -> language model -> text

Each piece is an interchangeable component, so the same pipeline can run on the
built-in log-mel encoder + EchoLM (no extra deps) or on a Whisper encoder + a
real causal LM (the ``hf`` extra), with no code changes.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union

import numpy as np

from loqui.embedding_merge import merge_embeddings
from loqui.encoders.base import SpeechEncoder
from loqui.llm.base import GenerationOutput, LanguageModel
from loqui.projectors.base import ModalityProjector
from loqui.prompt.template import PromptTemplate
from loqui.types import Waveform

if TYPE_CHECKING:
    from loqui.config import PipelineConfig


class SpeechQAPipeline:
    """Answer questions about an audio clip."""

    def __init__(
        self,
        encoder: SpeechEncoder,
        projector: ModalityProjector,
        llm: LanguageModel,
        *,
        template: Optional[PromptTemplate] = None,
    ) -> None:
        if projector.input_dim != encoder.output_dim:
            raise ValueError(
                f"projector input_dim ({projector.input_dim}) must match "
                f"encoder output_dim ({encoder.output_dim})"
            )
        if projector.output_dim != llm.embed_dim:
            raise ValueError(
                f"projector output_dim ({projector.output_dim}) must match "
                f"llm embed_dim ({llm.embed_dim})"
            )
        self.encoder = encoder
        self.projector = projector
        self.llm = llm
        self.template = template or PromptTemplate()

    @classmethod
    def from_config(
        cls, config: "Union[PipelineConfig, dict, str, Path]"
    ) -> "SpeechQAPipeline":
        """Build a pipeline from a config object, dict, or JSON/YAML file path."""
        from loqui.config import (
            PipelineConfig,
            build_pipeline,
            load_config,
            pipeline_from_dict,
        )

        if isinstance(config, (str, Path)):
            return build_pipeline(load_config(config))
        if isinstance(config, PipelineConfig):
            return build_pipeline(config)
        if isinstance(config, dict):
            return pipeline_from_dict(config)
        raise TypeError(f"cannot build a pipeline from {type(config).__name__}")

    def generate(
        self,
        waveform: Waveform,
        question: str,
        *,
        sample_rate: int = 16_000,
        max_new_tokens: int = 64,
    ) -> GenerationOutput:
        """Run the full pipeline and return the raw generation output."""
        wave = np.asarray(waveform, dtype=np.float64)
        encoded = self.encoder.encode(wave, sample_rate)
        speech_tokens = self.projector(encoded.features)
        segments = self.template.segments(question)
        fused = merge_embeddings(
            segments, speech_tokens, self.llm.embed_text, embed_dim=self.llm.embed_dim
        )
        return self.llm.generate(
            fused.inputs_embeds,
            attention_mask=fused.attention_mask,
            max_new_tokens=max_new_tokens,
            prompt_text=question,
        )

    def answer(self, waveform: Waveform, question: str, **kwargs: Union[int, float]) -> str:
        """Convenience wrapper returning just the answer text."""
        return self.generate(waveform, question, **kwargs).text  # type: ignore[arg-type]

    def answer_file(self, path: str, question: str, *, max_new_tokens: int = 64) -> str:
        """Load a WAV file (resampled to the encoder rate) and answer."""
        from loqui.audio.io import load_audio

        wave = load_audio(path, target_sr=self.encoder.sample_rate)
        return self.answer(
            wave,
            question,
            sample_rate=self.encoder.sample_rate,
            max_new_tokens=max_new_tokens,
        )
