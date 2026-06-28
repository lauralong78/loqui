import numpy as np

from loqui.audio.io import write_wav
from loqui.cli import main


def _write_tone(path):
    sr = 16_000
    t = np.arange(int(sr * 0.4)) / sr
    write_wav(path, 0.4 * np.sin(2 * np.pi * 200 * t), sr)


def test_info_runs(capsys):
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert "loqui" in out
    assert "logmel" in out
    assert "echo" in out


def test_ask_on_synthetic_wav(tmp_path, capsys):
    wav = tmp_path / "tone.wav"
    _write_tone(wav)
    code = main(["ask", "--audio", str(wav), "-q", "what is said?"])
    assert code == 0
    out = capsys.readouterr().out
    assert "what is said?" in out


def test_eval_on_manifest(tmp_path, capsys):
    wav = tmp_path / "a.wav"
    _write_tone(wav)
    manifest = tmp_path / "m.jsonl"
    manifest.write_text(
        '{"audio": "a.wav", "question": "what?", "answer": "a thing"}\n',
        encoding="utf-8",
    )
    assert main(["eval", "--manifest", str(manifest)]) == 0
    out = capsys.readouterr().out
    assert "exact_match" in out and "count" in out


def test_ask_missing_file_returns_nonzero(capsys):
    code = main(["ask", "--audio", "/no/such/file.wav", "-q", "hi"])
    assert code == 1
    assert "error" in capsys.readouterr().err
