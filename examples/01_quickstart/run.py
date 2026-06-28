"""Minimal end-to-end speech-QA pipeline (NumPy only).

Run with:  python run.py

Note: EchoLM is a deterministic *mock* language model. It exercises the whole
pipeline without any heavy dependencies, but it does not produce meaningful
answers. Swap in a real LLM via the `hf` extra for that (see docs/usage.md).
"""

import numpy as np

from loqui import EchoLM, LinearProjector, LogMelEncoder, SpeechQAPipeline


def main() -> None:
    sample_rate = 16_000
    seconds = 0.5
    t = np.arange(int(sample_rate * seconds)) / sample_rate
    waveform = 0.4 * np.sin(2 * np.pi * 220 * t)  # a 220 Hz tone

    pipeline = SpeechQAPipeline(
        encoder=LogMelEncoder(n_mels=80),
        projector=LinearProjector(input_dim=80, output_dim=64, stack=4),
        llm=EchoLM(embed_dim=64),
    )

    question = "what do you hear?"
    answer = pipeline.answer(waveform, question, sample_rate=sample_rate)
    print(f"Q: {question}")
    print(f"A: {answer}")


if __name__ == "__main__":
    main()
