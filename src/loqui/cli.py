"""Command-line interface: ``loqui ask | info | eval``."""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

from loqui.version import __version__

DEFAULT_SPEC = {"encoder": "logmel", "projector": "linear", "llm": "echo"}


def _build_pipeline(config: Optional[str]):
    from loqui.pipeline import SpeechQAPipeline

    if config:
        return SpeechQAPipeline.from_config(config)
    return SpeechQAPipeline.from_config(DEFAULT_SPEC)


def cmd_ask(args: argparse.Namespace) -> int:
    pipeline = _build_pipeline(args.config)
    answer = pipeline.answer_file(
        args.audio, args.question, max_new_tokens=args.max_new_tokens
    )
    print(answer)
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

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
