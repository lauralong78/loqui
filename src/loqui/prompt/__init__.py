"""Prompt assembly: templates and conversations with a speech placeholder.

Speech is injected into a text prompt at a single placeholder token. The prompt
is split there, each text side is embedded by the language model, and the
projected speech tokens are concatenated in between (see :mod:`loqui.fusion`).
"""

from __future__ import annotations

#: Marker where projected speech tokens are spliced into a prompt.
SPEECH_PLACEHOLDER = "<speech>"

#: Default instruction wrapper applied around a user turn.
DEFAULT_PROMPT_TEMPLATE = "USER: {prompt}\nASSISTANT:"

#: Default system preamble for spoken-language understanding tasks.
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant that listens to speech and answers questions about it."
)

__all__ = [
    "SPEECH_PLACEHOLDER",
    "DEFAULT_PROMPT_TEMPLATE",
    "DEFAULT_SYSTEM_PROMPT",
]
