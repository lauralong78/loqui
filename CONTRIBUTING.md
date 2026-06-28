# Contributing to loqui

Thanks for your interest in loqui! Contributions of all kinds are welcome —
bug reports, new encoders/projectors/backends, docs, and tests.

## Development setup

```bash
git clone https://github.com/lauralong78/loqui.git
cd loqui
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

## Before you push

The CI runs these; please run them locally first:

```bash
ruff check .
ruff format --check .
mypy
pytest
```

The optional torch backend has its own tests:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pytest tests/test_train_torch.py
```

## Guidelines

- **Keep the core dependency-light.** The core path must work with NumPy only.
  Anything needing `torch`/`transformers` goes behind the `hf`/`torch` extras and
  is imported lazily.
- **Add a test with every change.** New components mirror an existing test file;
  prefer deterministic, seeded tests.
- **Type hints + docstrings** on public functions. Keep comments for the *why*.
- **Small, focused commits** with clear messages. Conventional Commit prefixes
  (`feat:`, `fix:`, `docs:`, …) are appreciated but not required.

## Adding a component

Implement the relevant base class (`SpeechEncoder`, `ModalityProjector`, or
`LanguageModel`) and register it in `loqui.registry` so it is usable from a
config. See `docs/architecture.md` for the interfaces.

## Reporting bugs

Open an issue using the bug template and include a minimal repro plus your loqui
version (`python -c "import loqui; print(loqui.__version__)"`).
