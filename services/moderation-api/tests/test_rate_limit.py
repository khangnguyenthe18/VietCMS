import pytest

from app.config import settings


@pytest.fixture
def limit_of_two(monkeypatch):
    monkeypatch.setattr(settings, "API_RATE_LIMIT", 2)


def test_blocks_a_client_over_its_limit(register, submit, limit_of_two):
    credentials = register()
    codes = [submit(credentials, {"text": "hello"}).status_code for _ in range(3)]
    assert codes == [202, 202, 429]


def test_clients_do_not_share_a_limit(register, submit, limit_of_two):
    busy, quiet = register("busy@example.com"), register("quiet@example.com")
    for _ in range(3):
        submit(busy, {"text": "hello"})
    assert submit(quiet, {"text": "hello"}).status_code == 202
