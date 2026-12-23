import asyncio
import json
from contextlib import asynccontextmanager

import dispatcher
from config import config


class FakeMessage:
    def __init__(self, job):
        self.body = json.dumps(job).encode("utf-8")

    @asynccontextmanager
    async def process(self):
        yield


class FakeDatabase:
    """Answers the client query and keeps the rows for webhook_logs"""

    def __init__(self, webhook_url):
        self.client, self.logs = (webhook_url, "test-secret"), []

    def execute(self, statement, values):
        if "INSERT INTO webhook_logs" in str(statement):
            self.logs.append(values)
        return self

    def fetchone(self):
        return self.client

    def commit(self):
        pass

    def close(self):
        pass


def process(internet, monkeypatch, webhook_url):
    """Process one job. Returns the rows in webhook_logs and the pauses between the attempts."""
    database, pauses, sleep = FakeDatabase(webhook_url), [], asyncio.sleep

    async def record_pause(seconds):
        if seconds:
            pauses.append(seconds)
        await sleep(0)

    monkeypatch.setattr(dispatcher, "SessionLocal", lambda: database)
    monkeypatch.setattr(asyncio, "sleep", record_pause)
    monkeypatch.setattr(config, "WEBHOOK_MAX_RETRIES", 3, raising=False)
    job = {"job_id": "job-1", "client_id": 7, "text": "xin chào", "sentiment": "neutral",
           "moderation_result": "allowed", "confidence": 0.9}
    internet.run(dispatcher.process_webhook(FakeMessage(job)))
    return database.logs, pauses


def test_refused_webhook_is_logged_as_a_failed_delivery(internet, monkeypatch):
    internet.names["moderation-api"] = [["172.25.0.5"]]
    logs, pauses = process(internet, monkeypatch, "http://moderation-api:8000/api/v1/health")
    assert [(log["attempt_number"], log["status"]) for log in logs] == [(1, "retrying"), (2, "retrying"), (3, "failed")]
    assert pauses == [5, 10]
    assert logs[-1]["error_message"] == "Webhook refused: moderation-api is not a public host"
    assert logs[-1]["response_status_code"] is None
    assert internet.connections == []


def test_delivered_webhook_is_logged_once(internet, monkeypatch):
    logs, pauses = process(internet, monkeypatch, "http://example.com/hook")
    assert [(log["attempt_number"], log["status"], log["response_status_code"]) for log in logs] == [(1, "success", 200)]
    assert logs[0]["error_message"] is None
    assert pauses == []
    assert json.loads(internet.body)["job_id"] == "job-1"
