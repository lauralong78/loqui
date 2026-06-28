# Usage

## Install

```bash
pip install loqui            # core (NumPy only)
pip install "loqui[hf]"      # + Whisper encoder & transformers LLM backend
pip install "loqui[torch]"   # + trainable projectors
pip install "loqui[yaml]"    # + YAML config files
```

## Quickstart (no heavy dependencies)

```python
import numpy as np
from loqui import LogMelEncoder, LinearProjector, EchoLM, SpeechQAPipeline

# 0.5 s of synthetic audio
sr = 16_000
wave = 0.4 * np.sin(2 * np.pi * 220 * np.arange(sr // 2) / sr)

pipe = SpeechQAPipeline(
    encoder=LogMelEncoder(n_mels=80),
    projector=LinearProjector(input_dim=80, output_dim=64, stack=4),
    llm=EchoLM(embed_dim=64),
)
print(pipe.answer(wave, "what do you hear?", sample_rate=sr))
```

> **Note.** `EchoLM` is a deterministic *mock* language model used so the whole
> pipeline runs without downloading anything. It does not understand speech and
> its answers are not meaningful — it exists to exercise and test the plumbing.
> For real answers, use the `hf` backend below.

## From a config

```python
from loqui import SpeechQAPipeline

pipe = SpeechQAPipeline.from_config({
    "encoder": "logmel",
    "projector": {"name": "qformer", "options": {"num_query": 4, "d_model": 256}},
    "llm": {"name": "echo", "options": {"embed_dim": 64}},
})
answer = pipe.answer_file("clip.wav", "how many speakers are there?")
```

Configs can also be loaded from JSON or YAML files via `loqui.load_config`.

## With a real LLM (the `hf` extra)

```python
from loqui import LogMelEncoder, LinearProjector, SpeechQAPipeline
from loqui.encoders.hf_whisper import WhisperEncoder
from loqui.llm.hf_causal import HFCausalLM

encoder = WhisperEncoder("openai/whisper-base")
llm = HFCausalLM("gpt2")
projector = LinearProjector(encoder.output_dim, llm.embed_dim, stack=4)

pipe = SpeechQAPipeline(encoder, projector, llm)
print(pipe.answer_file("clip.wav", "what is being said?"))
```

The projector starts untrained; see [design-notes.md](design-notes.md) for how to
fit it (closed-form for the linear adapter, or gradient training with the
`torch` extra).

## Command line

```bash
loqui info                                   # list registered components
loqui ask --audio clip.wav -q "what is said?"
loqui eval --manifest data/dev.jsonl         # exact-match / token-F1 over a manifest
```

A manifest is JSONL with one example per line:

```json
{"audio": "clip1.wav", "question": "what is said?", "answer": "hello there"}
```

## Evaluation metrics

```python
from loqui import exact_match, token_f1, word_error_rate, evaluate

token_f1("the cat sat", "a cat sat")          # SQuAD-style token F1
word_error_rate("the cat sat", "the cat sad") # WER
evaluate(predictions, references)             # corpus means
```
