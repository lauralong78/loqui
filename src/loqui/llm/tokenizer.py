"""A tiny, reversible word-level tokenizer.

Nothing fancy: split on word/punctuation boundaries, map to integer ids, and
map back. It backs the built-in :class:`~loqui.llm.echo.EchoLM` and is handy as
a dependency-free stand-in wherever a real subword tokenizer is overkill.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Sequence

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]
_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


class WordTokenizer:
    """Word + punctuation tokenizer with a growable vocabulary."""

    def __init__(self, vocab: Optional[Iterable[str]] = None) -> None:
        self.id_to_token: List[str] = list(SPECIAL_TOKENS)
        self.token_to_id = {tok: i for i, tok in enumerate(self.id_to_token)}
        if vocab is not None:
            for tok in vocab:
                self._add(tok)

    pad_id = 0
    bos_id = 1
    eos_id = 2
    unk_id = 3

    def _add(self, token: str) -> int:
        if token not in self.token_to_id:
            self.token_to_id[token] = len(self.id_to_token)
            self.id_to_token.append(token)
        return self.token_to_id[token]

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def tokenize(self, text: str) -> List[str]:
        return _TOKEN_RE.findall(text.lower())

    def encode(
        self,
        text: str,
        *,
        add_tokens: bool = False,
        bos: bool = False,
        eos: bool = False,
    ) -> List[int]:
        ids: List[int] = [self.bos_id] if bos else []
        for tok in self.tokenize(text):
            if add_tokens:
                ids.append(self._add(tok))
            else:
                ids.append(self.token_to_id.get(tok, self.unk_id))
        if eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Sequence[int], *, skip_special: bool = True) -> str:
        toks = []
        for i in ids:
            tok = self.id_to_token[i] if 0 <= i < self.vocab_size else "<unk>"
            if skip_special and tok in SPECIAL_TOKENS:
                continue
            toks.append(tok)
        return " ".join(toks)
