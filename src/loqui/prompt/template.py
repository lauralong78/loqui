"""Prompt templating with a single speech placeholder.

A prompt is a normal text string containing the placeholder token (default
``<speech>``) exactly where the projected speech tokens should go. Splitting the
rendered prompt on that placeholder yields an ordered list of segments -- runs
of text interleaved with speech slots -- which the fusion step turns into a
single embedding sequence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from loqui.prompt import DEFAULT_PROMPT_TEMPLATE, SPEECH_PLACEHOLDER


@dataclass(frozen=True)
class PromptSegment:
    """One piece of a prompt: either literal ``text`` or a ``speech`` slot."""

    kind: str  # "text" or "speech"
    text: str = ""


def split_on_placeholder(text: str, placeholder: str = SPEECH_PLACEHOLDER) -> List[PromptSegment]:
    """Split ``text`` into text/speech segments at each ``placeholder``."""
    segments: List[PromptSegment] = []
    parts = text.split(placeholder)
    for i, part in enumerate(parts):
        if i > 0:
            segments.append(PromptSegment("speech"))
        if part:
            segments.append(PromptSegment("text", part))
    return segments


class PromptTemplate:
    """Wrap a user prompt with an instruction template and a speech slot."""

    def __init__(
        self,
        template: str = DEFAULT_PROMPT_TEMPLATE,
        placeholder: str = SPEECH_PLACEHOLDER,
    ) -> None:
        if "{prompt}" not in template:
            raise ValueError("template must contain a '{prompt}' field")
        self.template = template
        self.placeholder = placeholder

    def render(self, question: str, *, speech_first: bool = True) -> str:
        """Render a full prompt string with the speech placeholder in place."""
        if speech_first:
            body = f"{self.placeholder} {question}".strip()
        else:
            body = f"{question} {self.placeholder}".strip()
        return self.template.format(prompt=body)

    def segments(self, question: str, *, speech_first: bool = True) -> List[PromptSegment]:
        return split_on_placeholder(
            self.render(question, speech_first=speech_first), self.placeholder
        )
