"""Unit tests: the database, the queues and the HTTP call are replaced by fakes."""
import json
from contextlib import asynccontextmanager

import pytest

import dispatcher
from queues import ATTEMPT_HEADER, read_attempt, retry_delay_seconds

JOB = {
    "job_id": "job-1", "client_id": 7, "text": "xin chào", "sentiment": "positive",
    "moderation_result": "allowed", "confidence": 0.9,
}


class FakeMessage:
    def __init__(self, body=None, attempt=None):
        self.body = json.dumps(JOB).encode() if body is None else body
        self.headers = {} if attempt is None else {ATTEMPT_HEADER: attempt}
        self.requeued = False

    @asynccontextmanager
    async def process(self, requeue):
        try:
            yield
        except Exception:
            self.requeued = requeue
            raise


class FakeQueues:
    def __init__(self):
        self.retried, self.buried = [], []

    async def schedule_retry(self, body, failed_attempt):
        self.retried.append(failed_attempt)
        return 5

    async def bury(self, body, attempt):
        self.buried.append(attempt)


@pytest.fixture
def queues():
    return FakeQueues()


@pytest.fixture
def world(monkeypatch):
    """Controls what the database and the client's server do."""
    state = {"client": ("https://example.com/hook", "secret"), "status": 200, "sent": [], "logs": []}

    async def send(url, secret, payload, attempt):
        state["sent"].append(payload)
        return 200 <= state["status"] < 300, state["status"], "body", 12

    monkeypatch.setattr(dispatcher, "load_client", lambda factory, client_id: state["client"])
    monkeypatch.setattr(dispatcher, "save_webhook_log", lambda factory, entry: state["logs"].append(entry))
    monkeypatch.setattr(dispatcher, "send_webhook", send)
    monkeypatch.setattr(dispatcher.config, "WEBHOOK_MAX_RETRIES", 3)
    dispatcher.recent_webhooks.clear()
    return state


async def test_a_delivered_webhook_is_finished(world, queues):
    await dispatcher.process_webhook(FakeMessage(), queues, None)
    assert world["sent"][0]["job_id"] == "job-1"
    assert [log["status"] for log in world["logs"]] == ["success"]
    assert queues.retried == queues.buried == []


async def test_a_failed_attempt_is_scheduled_again(world, queues):
    world["status"] = 503
    await dispatcher.process_webhook(FakeMessage(attempt=2), queues, None)
    assert queues.retried == [2]
    assert (world["logs"][0]["status"], world["logs"][0]["attempt_number"]) == ("retrying", 2)


async def test_the_last_failed_attempt_goes_to_the_dead_letter_queue(world, queues):
    world["status"] = 503
    await dispatcher.process_webhook(FakeMessage(attempt=3), queues, None)
    assert (queues.retried, queues.buried) == ([], [3])
    assert world["logs"][0]["status"] == "failed"


async def test_a_database_error_is_retried_and_not_lost(world, queues, monkeypatch):
    def broken(factory, client_id):
        raise ConnectionError("database down")

    monkeypatch.setattr(dispatcher, "load_client", broken)
    await dispatcher.process_webhook(FakeMessage(), queues, None)
    assert queues.retried == [1]


async def test_a_logging_error_does_not_send_the_webhook_twice(world, queues, monkeypatch):
    def broken(factory, entry):
        raise ConnectionError("database down")

    monkeypatch.setattr(dispatcher, "save_webhook_log", broken)
    await dispatcher.process_webhook(FakeMessage(), queues, None)
    assert len(world["sent"]) == 1
    assert queues.retried == []


async def test_the_message_is_requeued_if_the_retry_cannot_be_scheduled(world, queues):
    async def broken(body, failed_attempt):
        raise ConnectionError("broker down")

    world["status"], queues.schedule_retry = 500, broken
    message = FakeMessage()
    with pytest.raises(ConnectionError):
        await dispatcher.process_webhook(message, queues, None)
    assert message.requeued


@pytest.mark.parametrize("body", [b"not json", b"[]", b'{"job_id": "x"}', b"\xff\xfe"])
async def test_a_malformed_message_is_buried_without_retrying(world, queues, body):
    await dispatcher.process_webhook(FakeMessage(body=body), queues, None)
    assert (queues.retried, queues.buried, world["sent"]) == ([], [1], [])


async def test_a_deleted_client_is_dropped(world, queues):
    world["client"] = None
    await dispatcher.process_webhook(FakeMessage(), queues, None)
    assert world["sent"] == queues.retried == queues.buried == []


async def test_external_tunnels_are_rate_limited_but_retries_are_not(world, queues):
    world["client"] = ("https://demo.ngrok.app/hook", "secret")
    for _ in range(dispatcher.MAX_WEBHOOKS_PER_MINUTE + 2):
        await dispatcher.process_webhook(FakeMessage(), queues, None)
    assert len(world["sent"]) == dispatcher.MAX_WEBHOOKS_PER_MINUTE
    assert [log["status"] for log in world["logs"]].count("skipped") == 2

    await dispatcher.process_webhook(FakeMessage(attempt=2), queues, None)
    assert len(world["sent"]) == dispatcher.MAX_WEBHOOKS_PER_MINUTE + 1


def test_backoff_doubles():
    assert [retry_delay_seconds(attempt, 5) for attempt in (1, 2, 3)] == [5, 10, 20]


def test_a_new_message_counts_as_the_first_attempt():
    assert (read_attempt(None), read_attempt({}), read_attempt({ATTEMPT_HEADER: 3})) == (1, 1, 3)
