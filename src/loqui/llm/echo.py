"""EchoLM: a deterministic, dependency-free mock language model.

EchoLM exists so the *whole* loqui pipeline -- encode, project, splice, generate
-- runs end to end with nothing but NumPy, which is what makes the test-suite
and the quickstart work out of the box.

It is **not** a pretrained model and does not understand speech or text. Token
embeddings are deterministic hashes of the token string, and "generation" is
either a transparent reflection of the prompt (the default) or greedy decoding
from an untrained tied head. For substantive answers, swap in a real backend via
the optional ``hf`` extra (:mod:`loqui.llm.hf_causal`).
"""

from __future__ import annotations

import hashlib
from typing import Iterable, List, Optional

import numpy as np

from loqui.llm.base import GenerationOutput, LanguageModel
from loqui.llm.tokenizer import WordTokenizer
from loqui.projectors.ops import glorot_uniform
from loqui.types import FloatMatrix
from loqui.utils.seeding import default_rng

# A small word list the greedy decoder can emit from. It is deliberately generic
# -- EchoLM produces word-salad, not answers.
DEFAULT_VOCAB = [
    "the",
    "a",
    "is",
    "of",
    "and",
    "to",
    "in",
    "it",
    "that",
    "this",
    "speech",
    "audio",
    "sound",
    "voice",
    "question",
    "answer",
    "yes",
    "no",
    "maybe",
    "model",
    "token",
    "signal",
    "frame",
    "word",
    "language",
    "hello",
    "i",
    "heard",
    "you",
    "said",
    "about",
    "what",
    "who",
    "where",
    "when",
    "how",
]


class EchoLM(LanguageModel):
    """A transparent mock LLM for exercising the pipeline."""

    def __init__(
        self,
        embed_dim: int = 64,
        vocab: Optional[Iterable[str]] = None,
        *,
        reflect: bool = True,
        seed: int = 0,
    ) -> None:
        self._embed_dim = embed_dim
        self.reflect = reflect
        self.seed = seed
        self.tokenizer = WordTokenizer()
        self.vocab = list(vocab) if vocab is not None else list(DEFAULT_VOCAB)
        rng = default_rng(seed)
        # A fixed random recurrence used by the (untrained) greedy decoder.
        self.w_h = glorot_uniform(rng, embed_dim, embed_dim)
        self._embed_cache: dict[str, np.ndarray] = {}

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    def _token_embedding(self, token: str) -> np.ndarray:
        """Deterministic per-token embedding derived from a hash of the string."""
        cached = self._embed_cache.get(token)
        if cached is None:
            digest = hashlib.md5(f"{self.seed}:{token}".encode()).hexdigest()
            local_seed = int(digest[:8], 16)
            cached = default_rng(local_seed).normal(size=self._embed_dim) / np.sqrt(self._embed_dim)
            self._embed_cache[token] = cached
        return cached

    def embed_text(self, text: str) -> FloatMatrix:
        tokens = self.tokenizer.tokenize(text)
        if not tokens:
            return np.zeros((0, self._embed_dim))
        return np.stack([self._token_embedding(tok) for tok in tokens])

    def context_vector(self, inputs_embeds: FloatMatrix) -> FloatMatrix:
        """Pool a fused prompt into a single conditioning vector."""
        if inputs_embeds.shape[0] == 0:
            return np.zeros(self._embed_dim)
        return np.tanh(inputs_embeds.mean(axis=0) @ self.w_h)

    def _greedy_decode(self, inputs_embeds: FloatMatrix, max_new_tokens: int) -> List[str]:
        """Greedily emit vocab words from the untrained tied head.

        The output is deterministic but meaningless -- it merely demonstrates
        that generation is conditioned on the fused (speech + text) embeddings.
        """
        vocab_embeds = np.stack([self._token_embedding(w) for w in self.vocab])
        hidden = self.context_vector(inputs_embeds)
        words: List[str] = []
        for _ in range(max_new_tokens):
            scores = vocab_embeds @ hidden
            choice = int(np.argmax(scores))
            words.append(self.vocab[choice])
            hidden = np.tanh(vocab_embeds[choice] @ self.w_h + 0.5 * hidden)
        return words

    def generate(
        self,
        inputs_embeds: FloatMatrix,
        *,
        attention_mask: Optional[FloatMatrix] = None,
        max_new_tokens: int = 32,
        prompt_text: Optional[str] = None,
    ) -> GenerationOutput:
        if self.reflect:
            n_tokens = int(inputs_embeds.shape[0])
            question = (prompt_text or "").strip()
            text = (
                f"[echo-lm] processed a {n_tokens}-token multimodal prompt. "
                "EchoLM is a mock backend and does not answer questions; install "
                'the "hf" extra and use a real LLM for a substantive response'
            )
            if question:
                text += f' to: "{question}"'
            return GenerationOutput(text=text, token_ids=[])

        words = self._greedy_decode(inputs_embeds, max_new_tokens)
        return GenerationOutput(text=" ".join(words), token_ids=[])
