import json

from loqui.pipeline import SpeechQAPipeline

QFORMER_SPEC = {
    "encoder": {"name": "logmel", "options": {"n_mels": 80}},
    "projector": {
        "name": "qformer",
        "options": {"d_model": 64, "num_query": 2, "window_frames": 25},
    },
    "llm": {"name": "echo", "options": {"embed_dim": 48, "reflect": False}},
    "prompt_template": "USER: {prompt}\nASSISTANT:",
}


def test_end_to_end_from_config_file(tmp_path, wav_file):
    cfg = tmp_path / "pipeline.json"
    cfg.write_text(json.dumps(QFORMER_SPEC))

    pipe = SpeechQAPipeline.from_config(str(cfg))
    answer = pipe.answer_file(str(wav_file), "what can you hear?")
    assert isinstance(answer, str) and len(answer) > 0


def test_config_file_pipeline_is_reproducible(tmp_path, wav_file):
    cfg = tmp_path / "pipeline.json"
    cfg.write_text(json.dumps(QFORMER_SPEC))

    a = SpeechQAPipeline.from_config(str(cfg)).answer_file(str(wav_file), "q?")
    b = SpeechQAPipeline.from_config(str(cfg)).answer_file(str(wav_file), "q?")
    assert a == b
