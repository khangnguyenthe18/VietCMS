from datetime import datetime, timedelta, timezone

import pytest

from app.models import OutboxEvent
from app.outbox import relay_pending_events


@pytest.fixture
def add_events(db):
    def _add(count, age_seconds=60):
        created_at = datetime.now(timezone.utc) - timedelta(seconds=age_seconds)
        for number in range(count):
            db.add(OutboxEvent(routing_key="moderation.job.new", payload={"n": number}, created_at=created_at))
        db.commit()
    return _add


async def test_publishes_pending_events_in_order_and_removes_them(session_factory, broker, add_events, db):
    add_events(3)
    assert await relay_pending_events(session_factory, broker.publish, 10, 20) == 3
    assert [payload["n"] for _, payload in broker.messages] == [0, 1, 2]
    assert db.query(OutboxEvent).count() == 0


async def test_keeps_events_while_the_broker_is_down(session_factory, broker, add_events, db):
    add_events(2)
    broker.down = True
    assert await relay_pending_events(session_factory, broker.publish, 10, 20) == 0
    assert db.query(OutboxEvent).count() == 2

    broker.down = False
    assert await relay_pending_events(session_factory, broker.publish, 10, 20) == 2


async def test_removes_only_what_was_published_before_an_outage(session_factory, broker, add_events, db):
    add_events(3)

    async def fail_on_second(routing_key, payload):
        if payload["n"] == 1:
            raise ConnectionError("broker went away")
        await broker.publish(routing_key, payload)

    assert await relay_pending_events(session_factory, fail_on_second, 10, 20) == 1
    assert [event.payload["n"] for event in db.query(OutboxEvent).order_by(OutboxEvent.id)] == [1, 2]


async def test_leaves_recent_events_to_the_request_that_wrote_them(session_factory, broker, add_events):
    add_events(1, age_seconds=0)
    assert await relay_pending_events(session_factory, broker.publish, 10, 20) == 0


async def test_respects_the_batch_size(session_factory, broker, add_events, db):
    add_events(5)
    assert await relay_pending_events(session_factory, broker.publish, 10, 2) == 2
    assert db.query(OutboxEvent).count() == 3
