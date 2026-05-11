"""Evaluate a pipeline over a JSONL manifest.

Run with:  python run.py

The manifest next to this script lists audio files, questions and reference
answers. We synthesise the referenced clips into a temp directory, run the
pipeline over them, and print corpus exact-match / token-F1.

Because the default backend is the EchoLM mock, the scores will be ~0 -- the
point here is the *evaluation workflow*, not accuracy. Swap in a real LLM (the
`hf` extra) to get meaningful numbers.
"""

import json
import tempfile
from pathlib import Path

import numpy as np

from loqui import SpeechQAPipeline, evaluate
from loqui.audio.io import write_wav
from loqui.datasets import SQADataset

HERE = Path(__file__).parent


def _tone(freq: float, sr: int = 16_000, seconds: float = 0.4) -> np.ndarray:
    t = np.arange(int(sr * seconds)) / sr
    return 0.4 * np.sin(2 * np.pi * freq * t)


def main() -> None:
    dataset = SQADataset.from_jsonl(HERE / "manifest.jsonl")

    work = Path(tempfile.mkdtemp(prefix="loqui-eval-"))
    for i, example in enumerate(dataset):
        write_wav(work / example.audio, _tone(200 + 60 * i), 16_000)

    pipeline = SpeechQAPipeline.from_config(
        {
            "encoder": "logmel",
            "projector": "linear",
            "llm": {"name": "echo", "options": {"embed_dim": 64}},
        }
    )

    predictions, references = [], []
    for example in dataset:
        predictions.append(pipeline.answer_file(str(work / example.audio), example.question))
        references.append(example.answer)

    print(json.dumps(evaluate(predictions, references), indent=2))


if __name__ == "__main__":
    main()
