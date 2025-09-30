import re

import loqui


def test_version_is_string():
    assert isinstance(loqui.__version__, str)


def test_version_is_semver():
    # PEP 440 / semver-ish: MAJOR.MINOR.PATCH with optional pre-release suffix
    assert re.match(r"^\d+\.\d+\.\d+([.-]?[a-zA-Z0-9]+)*$", loqui.__version__)
