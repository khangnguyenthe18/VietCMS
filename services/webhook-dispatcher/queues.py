r"""RabbitMQ queues for webhook delivery.

    job_completed --(attempt failed)--> webhook_retry_<n>s --(TTL expires)--> job_completed
                  \--(out of attempts)--> webhook_dead

Waiting in RabbitMQ rather than in the dispatcher means that pending retries survive a
restart and do not occupy one of the dispatcher's in-flight slots.
"""
import aio_pika

WORK_QUEUE = "job_completed"
DEAD_LETTER_QUEUE = "webhook_dead"
ATTEMPT_HEADER = "x-webhook-attempt"


def retry_delay_seconds(attempt: int, base_seconds: int) -> int:
    """Exponential backoff: base, 2x base, 4x base, ..."""
    return base_seconds * 2 ** (attempt - 1)


def retry_queue_name(delay_seconds: int) -> str:
    # The delay is part of the name because RabbitMQ refuses to change the TTL of an
    # existing queue.
    return f"webhook_retry_{delay_seconds}s"


def read_attempt(headers) -> int:
    return int((headers or {}).get(ATTEMPT_HEADER, 1))


class DeliveryQueues:
    def __init__(self, channel, base_seconds: int):
        self._channel = channel
        self._base_seconds = base_seconds

    async def declare(self, max_attempts: int):
        """Declare all queues and return the one to consume from."""
        work_queue = await self._channel.declare_queue(WORK_QUEUE, durable=True)
        await self._channel.declare_queue(DEAD_LETTER_QUEUE, durable=True)
        for attempt in range(1, max_attempts):
            delay = retry_delay_seconds(attempt, self._base_seconds)
            await self._channel.declare_queue(
                retry_queue_name(delay),
                durable=True,
                arguments={
                    "x-message-ttl": delay * 1000,
                    "x-dead-letter-exchange": "",
                    "x-dead-letter-routing-key": WORK_QUEUE,
                },
            )
        return work_queue

    async def schedule_retry(self, body: bytes, failed_attempt: int) -> int:
        """Queue the next attempt and return the delay in seconds."""
        delay = retry_delay_seconds(failed_attempt, self._base_seconds)
        await self._publish(body, retry_queue_name(delay), failed_attempt + 1)
        return delay

    async def bury(self, body: bytes, attempt: int) -> None:
        """Keep an undeliverable message for inspection."""
        await self._publish(body, DEAD_LETTER_QUEUE, attempt)

    async def _publish(self, body: bytes, queue_name: str, attempt: int) -> None:
        await self._channel.default_exchange.publish(
            aio_pika.Message(
                body=body,
                headers={ATTEMPT_HEADER: attempt},
                delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                content_type="application/json",
            ),
            routing_key=queue_name,
            timeout=10,
        )
