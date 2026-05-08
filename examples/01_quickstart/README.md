# 01 · Quickstart

The smallest possible loqui pipeline: a log-mel encoder, a linear connector, and
the built-in `EchoLM` mock language model — no downloads required.

```bash
python run.py
```

You'll see a (deterministic, not-meaningful) answer printed back. `EchoLM` is a
stub that lets the whole encode → project → splice → generate path run in CI; for
real answers, plug in a transformers model via the `hf` extra as shown in
[../../docs/usage.md](../../docs/usage.md).
