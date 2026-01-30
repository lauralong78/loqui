import pytest

from loqui.prompt.chat import Conversation, Message


def test_system_preamble_is_first():
    conv = Conversation(system="be helpful")
    assert conv.messages[0] == Message("system", "be helpful")


def test_builders_append_in_order():
    conv = Conversation().user("<speech> what is said?").assistant("a greeting")
    assert [m.role for m in conv.messages] == ["user", "assistant"]


def test_render_includes_generation_prompt():
    conv = Conversation(system="sys").user("hi")
    rendered = conv.render()
    assert rendered == "SYSTEM: sys\nUSER: hi\nASSISTANT:"


def test_render_without_generation_prompt():
    conv = Conversation().user("hi")
    assert conv.render(add_generation_prompt=False) == "USER: hi"


def test_unknown_role_raises():
    with pytest.raises(ValueError):
        Conversation().add("robot", "beep")
