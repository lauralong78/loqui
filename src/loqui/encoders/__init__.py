"""Speech encoder interface and shared output container."""

from loqui.encoders.base import EncoderOutput, SpeechEncoder
from loqui.encoders.logmel import LogMelEncoder

__all__ = ["EncoderOutput", "LogMelEncoder", "SpeechEncoder"]
