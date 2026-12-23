import asyncio
import json
from datetime import datetime, timedelta, timezone

from app.database import SessionLocal
from app.models import OutboxEvent
from app.outbox import relay_pending_events
from app.utils.rabbitmq import RabbitMQClient

HOUR_AGO = datetime.now(timezone.utc) - timedelta(hours=1)


def add_events(db, count):
    db.add_all(
        OutboxEvent(routing_key="moderation.job.new", payload={"job_id": str(n)}, created_at=HOUR_AGO)
        for n in range(count)
    )
    db.commit()


async def test_two_api_processes_never_publish_the_same_event(db):
    add_events(db, 40)
    published = []

    async def slow_publish(routing_key, payload):
        await asyncio.sleep(0.01)  # keeps both transactions open at the same time
        published.append(payload["job_id"])

    counts = await asyncio.gather(*(
        relay_pending_events(SessionLocal, slow_publish, 10, 20) for _ in range(2)
    ))
    assert counts == [20, 20]
    assert len(set(published)) == 40
    assert db.query(OutboxEvent).count() == 0


async def test_events_reach_the_queue_once_the_broker_is_reachable(db, channel):
    add_events(db, 3)
    client = RabbitMQClient()

    # Not connected yet, as during an outage
    assert await relay_pending_events(SessionLocal, client.publish, 10, 20) == 0
    assert db.query(OutboxEvent).count() == 3

    await client.connect()
    try:
        assert await relay_pending_events(SessionLocal, client.publish, 10, 20) == 3
        queue = await channel.get_queue("moderation_jobs")
        received = [json.loads((await queue.get(no_ack=True)).body)["job_id"] for _ in range(3)]
        assert received == ["0", "1", "2"]
    finally:
        await client.close()
