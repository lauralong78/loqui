"""Optional transformers causal-LM backend.

Requires the ``hf`` extra. This is the backend that turns loqui from a plumbing
demo into a real speech-LLM: a pretrained causal language model embeds text and
generates from the fused (speech + text) embedding sequence.

``torch``/``transformers`` are imported lazily at construction so the module is
import-safe without them.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from loqui.llm.base import GenerationOutput, LanguageModel
from loqui.types import FloatMatrix


class HFCausalLM(LanguageModel):
    """Wrap a pretrained causal LM as a loqui :class:`LanguageModel`."""

    def __init__(
        self,
        model_name: str = "gpt2",
        device: str = "cpu",
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - exercised only without hf
            raise ImportError(
                "HFCausalLM needs the 'hf' extra: pip install loqui[hf]"
            ) from exc

        self._torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(device).eval()
        self._embed_dim = int(self.model.get_input_embeddings().embedding_dim)

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    def embed_text(self, text: str) -> FloatMatrix:
        ids = self.tokenizer(text, return_tensors="pt").input_ids.to(self.device)
        with self._torch.no_grad():
            embeds = self.model.get_input_embeddings()(ids)[0]
        return embeds.cpu().numpy().astype(np.float64)

    def generate(
        self,
        inputs_embeds: FloatMatrix,
        *,
        attention_mask: Optional[FloatMatrix] = None,
        max_new_tokens: int = 32,
        prompt_text: Optional[str] = None,
    ) -> GenerationOutput:
        torch = self._torch
        embeds = torch.as_tensor(
            np.asarray(inputs_embeds)[None], dtype=self.model.dtype, device=self.device
        )
        mask = (
            torch.as_tensor(np.asarray(attention_mask)[None], device=self.device)
            if attention_mask is not None
            else torch.ones(embeds.shape[:2], device=self.device)
        )
        with torch.no_grad():
            generated = self.model.generate(
                inputs_embeds=embeds,
                attention_mask=mask,
                max_new_tokens=max_new_tokens,
            )
        token_ids = generated[0].tolist()
        text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        return GenerationOutput(text=text, token_ids=token_ids)
