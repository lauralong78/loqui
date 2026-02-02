"""Splice projected speech tokens into a text embedding sequence.

This is the mechanism every SpeechLLM relies on: rather than feeding the model a
special *token id* for audio, we build the input sequence directly in embedding
space -- text embeddings on either side, projected speech tokens in the middle,
exactly where the placeholder sat. The language model never knows the difference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List

import numpy as np

from loqui.prompt.template import PromptSegment
from loqui.types import FloatMatrix


@dataclass(frozen=True)
class FusedPrompt:
    """The result of merging text and speech embeddings."""

    inputs_embeds: FloatMatrix  # (seq_len, embed_dim)
    attention_mask: FloatMatrix  # (seq_len,)
    num_speech_tokens: int
    num_text_tokens: int

    @property
    def seq_len(self) -> int:
        return int(self.inputs_embeds.shape[0])


def merge_embeddings(
    segments: List[PromptSegment],
    speech_tokens: FloatMatrix,
    embed_text: Callable[[str], FloatMatrix],
    *,
    embed_dim: int,
) -> FusedPrompt:
    """Concatenate text and speech embeddings in segment order.

    Parameters
    ----------
    segments:
        Ordered text/speech segments from :func:`loqui.prompt.template.split_on_placeholder`.
    speech_tokens:
        Projected speech tokens of shape ``(num_speech_tokens, embed_dim)``;
        used for every ``speech`` segment.
    embed_text:
        Callable turning a text span into ``(num_tokens, embed_dim)`` embeddings.
    """
    if speech_tokens.size and speech_tokens.shape[1] != embed_dim:
        raise ValueError(
            f"speech tokens have dim {speech_tokens.shape[1]}, expected {embed_dim}"
        )

    rows: List[FloatMatrix] = []
    n_speech = 0
    n_text = 0
    for seg in segments:
        if seg.kind == "text":
            emb = embed_text(seg.text)
            if emb.shape[0] == 0:
                continue
            if emb.shape[1] != embed_dim:
                raise ValueError(
                    f"text embeddings have dim {emb.shape[1]}, expected {embed_dim}"
                )
            rows.append(emb)
            n_text += emb.shape[0]
        elif seg.kind == "speech":
            rows.append(speech_tokens)
            n_speech += int(speech_tokens.shape[0])
        else:  # pragma: no cover - guarded by PromptSegment construction
            raise ValueError(f"unknown segment kind '{seg.kind}'")

    fused = np.concatenate(rows, axis=0) if rows else np.zeros((0, embed_dim))
    mask = np.ones(fused.shape[0])
    return FusedPrompt(fused, mask, n_speech, n_text)
