"""Command-line interface: ``loqui ask | info | eval``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Sequence

from loqui.version import __version__

if TYPE_CHECKING:
    from loqui.pipeline import SpeechQAPipeline

DEFAULT_SPEC = {"encoder": "logmel", "projector": "linear", "llm": "echo"}


def _build_pipeline(config: Optional[str]) -> "SpeechQAPipeline":
    from loqui.pipeline import SpeechQAPipeline

    if config:
        return SpeechQAPipeline.from_config(config)
    return SpeechQAPipeline.from_config(DEFAULT_SPEC)


def cmd_ask(args: argparse.Namespace) -> int:
    pipeline = _build_pipeline(args.config)
    answer = pipeline.answer_file(args.audio, args.question, max_new_tokens=args.max_new_tokens)
    print(answer)
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    from loqui.registry import ENCODERS, LANGUAGE_MODELS, PROJECTORS

    print(f"loqui {__version__}")
    print("encoders:   " + ", ".join(ENCODERS.names()))
    print("projectors: " + ", ".join(PROJECTORS.names()))
    print("llms:       " + ", ".join(LANGUAGE_MODELS.names()))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from loqui.datasets import SQADataset
    from loqui.metrics import evaluate

    pipeline = _build_pipeline(args.config)
    manifest = Path(args.manifest)
    dataset = SQADataset.from_jsonl(manifest)

    predictions, references = [], []
    for example in dataset:
        audio_path = Path(example.audio)
        if not audio_path.is_absolute():
            audio_path = manifest.parent / audio_path
        predictions.append(pipeline.answer_file(str(audio_path), example.question))
        references.append(example.answer)

    scores = evaluate(predictions, references)
    print(json.dumps(scores, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="loqui",
        description="Bridge speech encoders to LLMs for speech question answering.",
    )
    parser.add_argument("--version", action="version", version=f"loqui {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="answer a question about an audio file")
    ask.add_argument("--audio", required=True, help="path to a WAV file")
    ask.add_argument("--question", "-q", required=True, help="the question to ask")
    ask.add_argument("--config", help="pipeline config (JSON/YAML); defaults to logmel+linear+echo")
    ask.add_argument("--max-new-tokens", type=int, default=64, dest="max_new_tokens")
    ask.set_defaults(func=cmd_ask)

    info = sub.add_parser("info", help="list registered components and version")
    info.set_defaults(func=cmd_info)

    ev = sub.add_parser("eval", help="evaluate a pipeline on a JSONL manifest")
    ev.add_argument("--manifest", required=True, help="path to a JSONL SQA manifest")
    ev.add_argument("--config", help="pipeline config (JSON/YAML)")
    ev.set_defaults(func=cmd_eval)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
