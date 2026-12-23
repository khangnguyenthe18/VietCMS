"""Unit tests run on SQLite with a fake broker, so they need no running services."""
import hashlib
import hmac
import json
import os

os.environ.setdefault("RATE_LIMIT_STORAGE_URI", "memory://")

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.main import app
from app.middleware.rate_limit import limiter
from app.utils.rabbitmq import rabbitmq_client


class FakeBroker:
    """Records published messages; set `down` to simulate an outage."""

    def __init__(self):
        self.down = False
        self.messages = []

    async def publish(self, routing_key, payload):
        if self.down:
            raise ConnectionError("broker unavailable")
        self.messages.append((routing_key, payload))


@pytest.fixture
def session_factory():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    yield sessionmaker(autocommit=False, autoflush=False, bind=engine)
    engine.dispose()


@pytest.fixture
def db(session_factory):
    session = session_factory()
    yield session
    session.close()


@pytest.fixture
def broker(monkeypatch):
    fake = FakeBroker()
    monkeypatch.setattr(rabbitmq_client, "publish", fake.publish)
    return fake


@pytest.fixture
def api(session_factory, broker):
    def override_get_db():
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db
    limiter.reset()
    # Not used as a context manager: startup would connect to the real broker.
    yield TestClient(app, raise_server_exceptions=False)
    app.dependency_overrides.clear()


@pytest.fixture
def register(api):
    def _register(email="client@example.com"):
        response = api.post("/register", json={
            "organization_name": "Test Organization",
            "email": email,
            "password": "a-long-password",
            "webhook_url": "https://example.com/webhook",
        })
        assert response.status_code == 201, response.text
        return response.json()["data"]

    return _register


def sign(secret: str, body: bytes) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


@pytest.fixture
def submit(api):
    def _submit(credentials, payload, signature=None):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        return api.post("/api/v1/submit", content=body, headers={
            "Content-Type": "application/json",
            "X-API-Key": credentials["api_key"],
            "X-Hub-Signature-256": signature or sign(credentials["hmac_secret"], body),
        })

    return _submit
