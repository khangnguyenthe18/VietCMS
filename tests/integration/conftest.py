"""Integration tests against the services in docker-compose.test.yml.

    docker compose -p vietcms-test -f docker-compose.test.yml up -d --wait
    pytest tests/integration
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
API_DIR = ROOT / "services" / "moderation-api"
DISPATCHER_DIR = ROOT / "services" / "webhook-dispatcher"

# Set, not defaulted: these tests delete data, so they must never use another database.
TEST_ENV = {
    "POSTGRES_HOST": "127.0.0.1",
    "POSTGRES_PORT": "55432",
    "POSTGRES_DB": "vietcms_test",
    "POSTGRES_USER": "vietcms",
    "POSTGRES_PASSWORD": "test-only-password",
    "RABBITMQ_HOST": "127.0.0.1",
    "RABBITMQ_PORT": "55672",
    "RABBITMQ_USER": "vietcms",
    "RABBITMQ_PASS": "test-only-password",
    "REDIS_HOST": "127.0.0.1",
    "REDIS_PORT": "56379",
    "RATE_LIMIT_STORAGE_URI": "",
    "WEBHOOK_MAX_RETRIES": "3",
    "WEBHOOK_RETRY_BASE_SECONDS": "1",
}
os.environ.update(TEST_ENV)
os.chdir(API_DIR)  # the API reads .env from the working directory: keep the real one out of the tests
sys.path[:0] = [str(API_DIR), str(DISPATCHER_DIR)]

import aio_pika
import pytest
from alembic import command
from alembic.config import Config as AlembicConfig

from app.database import SessionLocal, engine
from app.models import Client, Job, OutboxEvent, WebhookLog
from config import config as dispatcher_config

QUEUES = ["moderation_jobs", "job_completed", "webhook_dead", "webhook_retry_1s", "webhook_retry_2s"]


@pytest.fixture(scope="session")
def alembic_config():
    config = AlembicConfig(str(API_DIR / "alembic.ini"))
    config.set_main_option("script_location", str(API_DIR / "alembic"))
    return config


@pytest.fixture(scope="session", autouse=True)
def schema(alembic_config):
    """Build the schema with the real migrations, which also proves that they run."""
    command.upgrade(alembic_config, "head")
    yield
    engine.dispose()


@pytest.fixture(autouse=True)
def empty_tables(schema):
    with SessionLocal() as db:
        for model in (OutboxEvent, WebhookLog, Job, Client):
            db.query(model).delete()
        db.commit()


@pytest.fixture
def db():
    with SessionLocal() as session:
        yield session


@pytest.fixture
def add_client(db):
    def _add(webhook_url="https://example.com/webhook"):
        client = Client(
            app_id="app", organization_name="Org", email="client@example.com",
            api_key="sk_live_test", hmac_secret="whsec_test", webhook_url=webhook_url,
        )
        db.add(client)
        db.commit()
        return client.id
    return _add


@pytest.fixture
async def channel():
    """A plain RabbitMQ channel; starts and ends without leftover queues."""
    connection = await aio_pika.connect(dispatcher_config.RABBITMQ_URL, timeout=10)
    channel = await connection.channel()

    async def delete_queues():
        for name in QUEUES:
            await channel.queue_delete(name)

    await delete_queues()
    yield channel
    await delete_queues()
    await connection.close()
