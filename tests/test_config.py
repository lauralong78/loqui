import json

import numpy as np
import pytest

from loqui.config import (
    ComponentSpec,
    PipelineConfig,
    load_config,
    pipeline_from_dict,
)
from loqui.pipeline import SpeechQAPipeline

MINIMAL_SPEC = {
    "encoder": "logmel",
    "projector": {"name": "linear", "options": {"stack": 2}},
    "llm": {"name": "echo", "options": {"embed_dim": 32}},
}


def _sine(sr=16_000, seconds=0.4):
    t = np.arange(int(sr * seconds)) / sr
    return 0.4 * np.sin(2 * np.pi * 200 * t)


def test_component_spec_parse_string_and_dict():
    assert ComponentSpec.parse("logmel") == ComponentSpec("logmel", {})
    spec = ComponentSpec.parse({"name": "linear", "options": {"stack": 4}})
    assert spec.name == "linear" and spec.options == {"stack": 4}


def test_pipeline_from_dict_auto_wires_dims():
    pipe = pipeline_from_dict(MINIMAL_SPEC)
    # encoder 80 mels -> projector input_dim; llm embed_dim 32 -> projector output_dim
    assert pipe.projector.input_dim == 80
    assert pipe.projector.output_dim == 32
    out = pipe.answer(_sine(), "what is said?")
    assert isinstance(out, str) and len(out) > 0


def test_from_config_accepts_dict_and_config_object():
    a = SpeechQAPipeline.from_config(MINIMAL_SPEC)
    b = SpeechQAPipeline.from_config(PipelineConfig.from_dict(MINIMAL_SPEC))
    assert a.projector.output_dim == b.projector.output_dim == 32


def test_load_json_config(tmp_path):
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(MINIMAL_SPEC))
    config = load_config(path)
    assert config.encoder.name == "logmel"


def test_load_yaml_config_optional(tmp_path):
    yaml = pytest.importorskip("yaml")
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(MINIMAL_SPEC))
    config = load_config(path)
    pipe = SpeechQAPipeline.from_config(config)
    assert pipe.llm.embed_dim == 32
