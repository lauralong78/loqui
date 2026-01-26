from loqui.prompt import SPEECH_PLACEHOLDER
from loqui.prompt.template import PromptTemplate, split_on_placeholder


def test_split_produces_text_speech_text():
    segs = split_on_placeholder("before <speech> after")
    assert [s.kind for s in segs] == ["text", "speech", "text"]
    assert segs[0].text == "before "
    assert segs[2].text == " after"


def test_split_leading_placeholder():
    segs = split_on_placeholder("<speech> q")
    assert [s.kind for s in segs] == ["speech", "text"]


def test_split_no_placeholder_is_all_text():
    segs = split_on_placeholder("no slot here")
    assert [s.kind for s in segs] == ["text"]


def test_template_requires_prompt_field():
    try:
        PromptTemplate("no field")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_render_places_speech_first_by_default():
    tmpl = PromptTemplate("USER: {prompt}\nASSISTANT:")
    rendered = tmpl.render("what is said?")
    assert rendered.startswith(f"USER: {SPEECH_PLACEHOLDER} what is said?")


def test_segments_roundtrip():
    tmpl = PromptTemplate("USER: {prompt}\nASSISTANT:")
    segs = tmpl.segments("hi")
    assert [s.kind for s in segs] == ["text", "speech", "text"]
