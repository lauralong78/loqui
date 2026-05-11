# 03 · Evaluate on a manifest

`manifest.jsonl` is a tiny speech-QA dataset — one JSON object per line with an
`audio` path, a `question`, and a reference `answer`:

```json
{"audio": "clip1.wav", "question": "what is being said?", "answer": "hello there"}
```

`run.py` synthesises the referenced clips, runs the pipeline, and prints corpus
metrics:

```bash
python run.py
```

With the default `EchoLM` mock backend the scores are ~0 — this example
demonstrates the **evaluation workflow** (`SQADataset` + `evaluate`), not model
quality. The same manifest works with the CLI once the audio exists next to it:

```bash
loqui eval --manifest manifest.jsonl
```
