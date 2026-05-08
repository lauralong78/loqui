"""Define and plug in a custom ModalityProjector.

Run with:  python run.py

Projectors are just objects with `input_dim`, `output_dim`, and `project()`.
Here we write a tiny attention-pooling connector that collapses the whole speech
sequence into a single token, then use it in a pipeline.
"""

import numpy as np

from loqui import EchoLM, LogMelEncoder, SpeechQAPipeline
from loqui.projectors.base import ModalityProjector
from loqui.projectors.ops import glorot_uniform, softmax
from loqui.utils.seeding import default_rng


class AttentionPoolProjector(ModalityProjector):
    """Soft-attention pool all frames into a single speech token."""

    def __init__(self, input_dim: int, output_dim: int, seed: int = 0) -> None:
        self._input_dim = input_dim
        self._output_dim = output_dim
        rng = default_rng(seed)
        self.score = rng.normal(size=input_dim) / np.sqrt(input_dim)
        self.proj = glorot_uniform(rng, input_dim, output_dim)

    @property
    def input_dim(self) -> int:
        return self._input_dim

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def project(self, features: np.ndarray) -> np.ndarray:
        weights = softmax(features @ self.score, axis=0)  # (T,)
        pooled = weights @ features  # (input_dim,)
        return (pooled @ self.proj)[None, :]  # (1, output_dim)


def main() -> None:
    sr = 16_000
    wave = 0.3 * np.sin(2 * np.pi * 330 * np.arange(sr // 2) / sr)

    pipeline = SpeechQAPipeline(
        encoder=LogMelEncoder(n_mels=80),
        projector=AttentionPoolProjector(input_dim=80, output_dim=64),
        llm=EchoLM(embed_dim=64),
    )
    print(pipeline.answer(wave, "summarise the audio", sample_rate=sr))


if __name__ == "__main__":
    main()
