"""Shared fixtures: a fake internet, so no test needs a network, a database or a queue"""

import sys
from pathlib import Path

import dotenv
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
dotenv.load_dotenv = lambda *args, **kwargs: False  # the tests must not depend on the .env of the project

from fake_internet import PUBLIC, FakeInternet  # noqa: E402


@pytest.fixture
def internet(monkeypatch):
    fake = FakeInternet(monkeypatch)
    fake.names["example.com"] = [[PUBLIC]]
    fake.add_page("/hook", b"received")
    yield fake
    fake.close()
