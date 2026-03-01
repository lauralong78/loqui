import json

from loqui.datasets import SQADataset, SQAExample


def test_from_json_splits_known_and_meta():
    ex = SQAExample.from_json(
        {"audio": "a.wav", "question": "q?", "answer": "yes", "id": "x1", "lang": "en"}
    )
    assert ex.audio == "a.wav"
    assert ex.answer == "yes"
    assert ex.id == "x1"
    assert ex.meta == {"lang": "en"}


def test_jsonl_roundtrip(tmp_path):
    ds = SQADataset(
        [
            SQAExample("a.wav", "what?", "a thing", id="1"),
            SQAExample("b.wav", "who?", "someone"),
        ]
    )
    path = tmp_path / "manifest.jsonl"
    ds.to_jsonl(path)

    loaded = SQADataset.from_jsonl(path)
    assert len(loaded) == 2
    assert loaded[0].question == "what?"
    assert loaded[1].answer == "someone"


def test_from_jsonl_skips_blank_lines(tmp_path):
    path = tmp_path / "m.jsonl"
    path.write_text(
        json.dumps({"audio": "a.wav", "question": "q"}) + "\n\n",
        encoding="utf-8",
    )
    ds = SQADataset.from_jsonl(path)
    assert len(ds) == 1


def test_iteration():
    ds = SQADataset([SQAExample("a.wav", "q1"), SQAExample("b.wav", "q2")])
    assert [e.audio for e in ds] == ["a.wav", "b.wav"]
