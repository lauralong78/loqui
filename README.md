# loqui

[![CI](https://github.com/lauralong78/loqui/actions/workflows/ci.yml/badge.svg)](https://github.com/lauralong78/loqui/actions/workflows/ci.yml)
[![CodeQL](https://github.com/lauralong78/loqui/actions/workflows/codeql.yml/badge.svg)](https://github.com/lauralong78/loqui/actions/workflows/codeql.yml)
[![Python](https://img.shields.io/badge/python-3.9%E2%80%933.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Connect speech encoders to large language models for spoken-language
understanding and speech question answering.**

loqui is a small, dependency-light Python framework. It gives you the pieces that
sit *between* a speech encoder and an LLM — a connector (linear, MLP, or
window-level Q-Former), embedding-level prompt splicing, evaluation metrics — and
lets you swap encoders and language models freely. The core runs on NumPy alone;
real Whisper/transformers backends are one optional import away.

## Why

Feeding audio to a text LLM means turning a long acoustic sequence into a few
tokens in the model's embedding space and splicing them into the prompt. loqui
packages that pattern behind clean, pluggable interfaces so you can prototype a
speech-QA system in a few lines and scale up to pretrained models without
rewriting anything.

## Install

```bash
pip install loqui            # core, NumPy only
pip install "loqui[hf]"      # + Whisper encoder & a transformers LLM backend
pip install "loqui[torch]"   # + trainable projectors
```

## Quickstart

```python
import numpy as np
from loqui import LogMelEncoder, LinearProjector, EchoLM, SpeechQAPipeline

sr = 16_000
wave = 0.4 * np.sin(2 * np.pi * 220 * np.arange(sr // 2) / sr)

pipe = SpeechQAPipeline(
    encoder=LogMelEncoder(n_mels=80),
    projector=LinearProjector(input_dim=80, output_dim=64, stack=4),
    llm=EchoLM(embed_dim=64),
)
print(pipe.answer(wave, "what do you hear?", sample_rate=sr))
```

`EchoLM` is a deterministic **mock** language model: it makes the whole pipeline
run with zero heavy dependencies (handy for tests and demos) but does not produce
meaningful answers. For real answers, plug in a pretrained model with the `hf`
extra — see [docs/usage.md](docs/usage.md).

## Build it from a config

```python
from loqui import SpeechQAPipeline

pipe = SpeechQAPipeline.from_config({
    "encoder": "logmel",
    "projector": {"name": "qformer", "options": {"num_query": 4}},
    "llm": {"name": "echo", "options": {"embed_dim": 64}},
})
```

`build_pipeline` auto-wires the projector dimensions from the encoder and LLM.

## Command line

```bash
loqui info
loqui ask --audio clip.wav -q "what is being said?"
loqui eval --manifest data/dev.jsonl
```

## What's in the box

- **Encoders** — `LogMelEncoder` (NumPy) and `WhisperEncoder` (optional `hf`).
- **Connectors** — `LinearProjector` (with closed-form `fit`), `MLPProjector`,
  `WindowQFormerProjector`.
- **Language models** — `EchoLM` (mock) and `HFCausalLM` (optional `hf`).
- **Plumbing** — prompt templates with a `<speech>` placeholder and
  embedding-level fusion.
- **Evaluation** — SQuAD-style exact match & token F1, and word error rate.
- **Training** — closed-form linear fit, or gradient training via the `torch`
  extra.

## Documentation

- [Architecture](docs/architecture.md)
- [Usage](docs/usage.md)
- [Design notes](docs/design-notes.md)
- [API reference](docs/api-reference.md)

## License

MIT — see [LICENSE](LICENSE).
