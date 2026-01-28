"""Multi-turn conversation helper.

A light wrapper over an ordered list of role/content messages. It renders to a
plain instruction-style string; the speech placeholder can live inside any user
turn, so spoken-language understanding fits naturally into a chat.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

ROLE_LABELS = {"system": "SYSTEM", "user": "USER", "assistant": "ASSISTANT"}


@dataclass
class Message:
    role: str
    content: str


@dataclass
class Conversation:
    """An ordered list of messages with convenience builders."""

    messages: List[Message] = field(default_factory=list)

    def __init__(self, system: Optional[str] = None) -> None:
        self.messages = []
        if system:
            self.messages.append(Message("system", system))

    def add(self, role: str, content: str) -> "Conversation":
        if role not in ROLE_LABELS:
            raise ValueError(f"unknown role '{role}'; expected one of {list(ROLE_LABELS)}")
        self.messages.append(Message(role, content))
        return self

    def user(self, content: str) -> "Conversation":
        return self.add("user", content)

    def assistant(self, content: str) -> "Conversation":
        return self.add("assistant", content)

    def render(self, *, add_generation_prompt: bool = True) -> str:
        """Render the conversation to an instruction-style prompt string."""
        lines = [f"{ROLE_LABELS[m.role]}: {m.content}" for m in self.messages]
        text = "\n".join(lines)
        if add_generation_prompt:
            text += f"\n{ROLE_LABELS['assistant']}:"
        return text
