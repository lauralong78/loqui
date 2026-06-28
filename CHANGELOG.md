# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-06-28

First public release.

### Added
- `SpeechQAPipeline` tying an encoder, projector, and language model together,
  with `from_config` and audio-file convenience helpers.
- Encoders: `LogMelEncoder` (NumPy log-mel front-end) and an optional
  `WhisperEncoder` (`hf` extra).
- Projectors: `LinearProjector` (with a closed-form least-squares `fit`),
  `MLPProjector`, and `WindowQFormerProjector`.
- Language models: `EchoLM` (deterministic mock backend) and an optional
  `HFCausalLM` (`hf` extra).
- Prompt templating with a `<speech>` placeholder and embedding-level fusion.
- JSONL `SQADataset`, and evaluation metrics: exact match, token F1, and WER.
- A `loqui` CLI with `ask`, `info`, and `eval` subcommands.
- Optional `torch` training backend: trainable projectors and `ProjectorTrainer`.

[Unreleased]: https://github.com/lauralong78/loqui/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/lauralong78/loqui/releases/tag/v0.1.0
