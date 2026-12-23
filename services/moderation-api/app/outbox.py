"""Relay for messages that could not be published while handling a request."""
import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Dict, List

from sqlalchemy.orm import Session

from app.config import settings
from app.database import SessionLocal
from app.models import OutboxEvent
from app.utils.rabbitmq import rabbitmq_client

logger = logging.getLogger(__name__)

Publish = Callable[[str, Dict[str, Any]], Awaitable[None]]


def _lock_pending_events(db: Session, min_age_seconds: float, batch_size: int) -> List[OutboxEvent]:
    """Lock the oldest pending events, skipping those another API process holds."""
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=min_age_seconds)
    return (
        db.query(OutboxEvent)
        .filter(OutboxEvent.created_at <= cutoff)
        .order_by(OutboxEvent.id)
        .limit(batch_size)
        .with_for_update(skip_locked=True)
        .all()
    )


async def relay_pending_events(
    session_factory: Callable[[], Session],
    publish: Publish,
    min_age_seconds: float,
    batch_size: int,
) -> int:
    """Publish one batch of pending events and return how many were published.

    Delivery is at least once: an event is deleted only after the broker confirmed
    it, so a crash in between publishes it again.
    """
    db = session_factory()
    try:
        events = await asyncio.to_thread(_lock_pending_events, db, min_age_seconds, batch_size)
        published = 0
        for event in events:
            try:
                await publish(event.routing_key, event.payload)
            except Exception as e:
                logger.warning(f"Outbox relay stopped, broker unavailable: {e!r}")
                break
            await asyncio.to_thread(db.delete, event)
            published += 1
        await asyncio.to_thread(db.commit)
        return published
    finally:
        await asyncio.to_thread(db.close)


async def run_outbox_relay() -> None:
    """Publish pending events for as long as the API is running."""
    while True:
        await asyncio.sleep(settings.OUTBOX_RELAY_INTERVAL_SECONDS)
        try:
            if not rabbitmq_client.exchange:
                await rabbitmq_client.connect()
            published = await relay_pending_events(
                SessionLocal,
                rabbitmq_client.publish,
                settings.OUTBOX_RELAY_MIN_AGE_SECONDS,
                settings.OUTBOX_RELAY_BATCH_SIZE,
            )
            if published:
                logger.info(f"Outbox relay published {published} message(s)")
        except Exception as e:
            logger.error(f"Outbox relay failed: {e!r}")
