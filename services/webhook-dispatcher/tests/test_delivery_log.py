"""Delivers webhooks through the fake internet and checks what is logged for each attempt"""
import json
from contextlib import asynccontextmanager

import dispatcher
from config import config
from queues import ATTEMPT_HEADER

JOB = {"job_id": "job-1", "client_id": 7, "text": "xin chào", "sentiment": "neutral",
       "moderation_result": "allowed", "confidence": 0.9}


class FakeMessage:
    def __init__(self, attempt):
        self.body, self.headers = json.dumps(JOB).encode("utf-8"), {ATTEMPT_HEADER: attempt}

    @asynccontextmanager
    async def process(self, requeue):
        yield


class FakeQueues:
    def __init__(self):
        self.next_attempt, self.buried = 1, []

    async def schedule_retry(self, body, failed_attempt):
        self.next_attempt = failed_attempt + 1
        return 0

    async def bury(self, body, attempt):
        self.buried.append(attempt)


class FakeDatabase:
    """Answers the client query and keeps the rows for webhook_logs"""

    def __init__(self, webhook_url):
        self.client, self.logs = (webhook_url, "test-secret"), []

    def __enter__(self):
        return self

    def __exit__(self, *error):
        pass

    def execute(self, statement, values):
        if "INSERT INTO webhook_logs" in str(statement):
            self.logs.append(values)
        return self

    def fetchone(self):
        return self.client

    def commit(self):
        pass


def process(internet, monkeypatch, webhook_url):
    """Process one job with all its retries. Returns the rows in webhook_logs and the buried attempts."""
    monkeypatch.setattr(config, "WEBHOOK_MAX_RETRIES", 3, raising=False)
    database, queues = FakeDatabase(webhook_url), FakeQueues()
    while queues.next_attempt:
        attempt, queues.next_attempt = queues.next_attempt, None
        internet.run(dispatcher.process_webhook(FakeMessage(attempt), queues, lambda: database))
    return database.logs, queues.buried


def test_refused_webhook_is_logged_as_a_failed_delivery(internet, monkeypatch):
    internet.names["moderation-api"] = [["172.25.0.5"]]
    logs, buried = process(internet, monkeypatch, "http://moderation-api:8000/api/v1/health")
    assert [(log["attempt_number"], log["status"]) for log in logs] == [(1, "retrying"), (2, "retrying"), (3, "failed")]
    assert buried == [3]
    assert logs[-1]["error_message"] == "Webhook refused: moderation-api is not a public host"
    assert logs[-1]["response_status_code"] is None
    assert internet.connections == []


def test_delivered_webhook_is_logged_once(internet, monkeypatch):
    logs, buried = process(internet, monkeypatch, "http://example.com/hook")
    assert [(log["attempt_number"], log["status"], log["response_status_code"]) for log in logs] == [(1, "success", 200)]
    assert logs[0]["error_message"] is None
    assert buried == []
    assert json.loads(internet.body)["job_id"] == "job-1"
