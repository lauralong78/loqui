"""loqui: bridge speech encoders to LLMs for spoken-language understanding.

The public API is intentionally small. A typical program builds a
:class:`SpeechQAPipeline` (directly or :meth:`~SpeechQAPipeline.from_config`)
and calls :meth:`~SpeechQAPipeline.answer`.
"""

from loqui.config import (
    PipelineConfig,
    build_pipeline,
    load_config,
    pipeline_from_dict,
)
from loqui.datasets import SQADataset, SQAExample
from loqui.encoders import EncoderOutput, LogMelEncoder, SpeechEncoder
from loqui.llm import EchoLM, GenerationOutput, LanguageModel
from loqui.metrics import evaluate, exact_match, token_f1, word_error_rate
from loqui.pipeline import SpeechQAPipeline
from loqui.projectors import (
    LinearProjector,
    MLPProjector,
    ModalityProjector,
    WindowQFormerProjector,
)
from loqui.prompt.chat import Conversation
from loqui.prompt.template import PromptTemplate
from loqui.version import __version__

__all__ = [
    "__version__",
    # pipeline + config
    "SpeechQAPipeline",
    "PipelineConfig",
    "build_pipeline",
    "pipeline_from_dict",
    "load_config",
    # encoders
    "SpeechEncoder",
    "EncoderOutput",
    "LogMelEncoder",
    # projectors
    "ModalityProjector",
    "LinearProjector",
    "MLPProjector",
    "WindowQFormerProjector",
    # language models
    "LanguageModel",
    "GenerationOutput",
    "EchoLM",
    # prompting
    "PromptTemplate",
    "Conversation",
    # data + metrics
    "SQADataset",
    "SQAExample",
    "exact_match",
    "token_f1",
    "word_error_rate",
    "evaluate",
]
