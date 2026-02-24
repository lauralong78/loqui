"""A minimal dataset for speech question-answering examples.

Examples live in a JSONL manifest -- one JSON object per line with an audio
path, a question, and (optionally) a reference answer. This mirrors the manifest
conventions used by spoken-language-understanding benchmarks and is trivial to
produce from any data source.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

PathLike = Union[str, Path]


@dataclass
class SQAExample:
    """A single speech-QA example."""

    audio: str
    question: str
    answer: str = ""
    id: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json(cls, obj: Dict[str, Any]) -> "SQAExample":
        known = {"audio", "question", "answer", "id"}
        return cls(
            audio=obj["audio"],
            question=obj["question"],
            answer=obj.get("answer", ""),
            id=obj.get("id"),
            meta={k: v for k, v in obj.items() if k not in known},
        )

    def to_json(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"audio": self.audio, "question": self.question}
        if self.answer:
            out["answer"] = self.answer
        if self.id is not None:
            out["id"] = self.id
        out.update(self.meta)
        return out


class SQADataset:
    """An in-memory sequence of :class:`SQAExample` objects."""

    def __init__(self, examples: Optional[List[SQAExample]] = None) -> None:
        self.examples: List[SQAExample] = list(examples) if examples else []

    def __len__(self) -> int:
        return len(self.examples)

    def __iter__(self) -> Iterator[SQAExample]:
        return iter(self.examples)

    def __getitem__(self, index: int) -> SQAExample:
        return self.examples[index]

    @classmethod
    def from_jsonl(cls, path: PathLike) -> "SQADataset":
        examples = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                examples.append(SQAExample.from_json(json.loads(line)))
        return cls(examples)

    def to_jsonl(self, path: PathLike) -> None:
        lines = [json.dumps(ex.to_json()) for ex in self.examples]
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
