"""Runs the real dispatcher process against a local HTTP server that plays the client."""
import asyncio
import hashlib
import hmac
import json
import os
import subprocess
import sys
import time

import aio_pika
import pytest
from aiohttp import web

from app.models import WebhookLog
from conftest import DISPATCHER_DIR


@pytest.fixture
async def receiver():
    """Answers with the listed status codes, then with 200. `delay` holds the answer back."""
    state = {"calls": [], "answers": [], "delay": 0}

    async def handle(request):
        body = await request.read()
        state["calls"].append({
            "at": time.monotonic(), "body": body, "signature": request.headers["X-Hub-Signature-256"],
        })
        await asyncio.sleep(state["delay"])
        return web.Response(status=state["answers"].pop(0) if state["answers"] else 200)

    server = web.Application()
    server.router.add_post("/hook", handle)
    runner = web.AppRunner(server, shutdown_timeout=0)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    state["url"] = f"http://127.0.0.1:{runner.addresses[0][1]}/hook"
    yield state
    await runner.cleanup()


@pytest.fixture
def start_dispatcher(receiver):
    """The receiver runs on this machine, which the dispatcher refuses unless its origin is allowed."""
    processes = []

    def _start(allowed_origins=receiver["url"]):
        process = subprocess.Popen(
            [sys.executable, "dispatcher.py"], cwd=DISPATCHER_DIR, stdout=subprocess.DEVNULL,
            env={**os.environ, "WEBHOOK_ALLOWED_PRIVATE_ORIGINS": allowed_origins},
        )
        processes.append(process)
        return process

    yield _start
    for process in processes:
        process.kill()
        process.wait()


async def wait_until(condition, timeout=25):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.05)


async def publish_completed_job(channel, client_id):
    await channel.declare_queue("job_completed", durable=True)
    await channel.default_exchange.publish(
        aio_pika.Message(json.dumps({
            "job_id": "job-1", "client_id": client_id, "text": "xin chào", "sentiment": "positive",
            "moderation_result": "allowed", "confidence": 0.9,
        }).encode(), delivery_mode=aio_pika.DeliveryMode.PERSISTENT),
        routing_key="job_completed",
    )


def statuses(db):
    db.rollback()  # end the snapshot, to see rows written by the dispatcher
    return [log.status for log in db.query(WebhookLog).order_by(WebhookLog.id)]


async def test_retries_with_backoff_until_the_client_accepts(db, channel, receiver, add_client, start_dispatcher):
    receiver["answers"] = [500, 503]
    await publish_completed_job(channel, add_client(receiver["url"]))
    start_dispatcher()
    await wait_until(lambda: statuses(db) == ["retrying", "retrying", "success"])

    first, second, third = receiver["calls"]
    assert second["at"] - first["at"] >= 1
    assert third["at"] - second["at"] >= 2
    expected = hmac.new(b"whsec_test", first["body"], hashlib.sha256).hexdigest()
    assert first["signature"] == f"sha256={expected}"


async def test_gives_up_after_the_last_attempt_and_keeps_the_message(
    db, channel, receiver, add_client, start_dispatcher
):
    receiver["answers"] = [500] * 3
    await publish_completed_job(channel, add_client(receiver["url"]))
    start_dispatcher()
    await wait_until(lambda: statuses(db) == ["retrying", "retrying", "failed"])

    dead = await channel.get_queue("webhook_dead")
    message = await dead.get(timeout=5, no_ack=True)
    assert json.loads(message.body)["job_id"] == "job-1"


async def test_a_pending_retry_survives_a_dispatcher_crash(db, channel, receiver, add_client, start_dispatcher):
    receiver["answers"] = [500]
    await publish_completed_job(channel, add_client(receiver["url"]))
    process = start_dispatcher()
    await wait_until(lambda: statuses(db) == ["retrying"])
    await asyncio.sleep(0.3)  # the message is moved to the retry queue right after the log entry
    process.kill()
    process.wait()

    start_dispatcher()
    await wait_until(lambda: statuses(db) == ["retrying", "success"])


async def test_a_webhook_in_flight_during_a_crash_is_sent_again(db, channel, receiver, add_client, start_dispatcher):
    receiver["delay"] = 60
    await publish_completed_job(channel, add_client(receiver["url"]))
    process = start_dispatcher()
    await wait_until(lambda: len(receiver["calls"]) == 1)
    process.kill()
    process.wait()

    receiver["delay"] = 0
    start_dispatcher()
    await wait_until(lambda: statuses(db) == ["success"])
    assert len(receiver["calls"]) == 2


async def test_an_internal_webhook_is_refused_and_kept(db, channel, receiver, add_client, start_dispatcher):
    await publish_completed_job(channel, add_client(receiver["url"]))
    start_dispatcher(allowed_origins="")
    await wait_until(lambda: statuses(db) == ["retrying", "retrying", "failed"])

    assert receiver["calls"] == []
    dead = await channel.get_queue("webhook_dead")
    message = await dead.get(timeout=5, no_ack=True)
    assert json.loads(message.body)["job_id"] == "job-1"
