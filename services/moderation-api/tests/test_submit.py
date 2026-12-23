import pytest

from app.models import Client, Job, OutboxEvent


def test_accepts_a_signed_job_and_queues_it(register, submit, broker, db):
    credentials = register()
    response = submit(credentials, {"text": "Sản phẩm rất tốt", "comment_id": "c1"})

    assert response.status_code == 202
    job_id = response.json()["data"]["job_id"]
    job = db.query(Job).one()
    assert (job.job_id, job.status, job.text) == (job_id, "queued", "Sản phẩm rất tốt")

    routing_key, message = broker.messages[0]
    assert routing_key == "moderation.job.new"
    assert message["job_id"] == job_id
    assert message["text"] == "Sản phẩm rất tốt"
    assert db.query(OutboxEvent).count() == 0


def test_accepts_the_job_when_the_broker_is_down(register, submit, broker, db):
    credentials = register()
    broker.down = True
    response = submit(credentials, {"text": "xin chào", "type": "text"})

    assert response.status_code == 202
    event = db.query(OutboxEvent).one()
    assert event.routing_key == "moderation.job.new"
    assert event.payload["job_id"] == response.json()["data"]["job_id"]
    assert event.payload["text"] == "xin chào"


def test_accepts_the_job_when_the_outbox_cannot_be_cleaned_up(register, submit, broker, db, monkeypatch):
    def broken(table):
        raise ConnectionError("database down")

    credentials = register()
    monkeypatch.setattr("app.api.submit.delete", broken)
    assert submit(credentials, {"text": "hello"}).status_code == 202
    assert len(broker.messages) == 1
    assert db.query(OutboxEvent).count() == 1  # sent again by the relay: at least once


def test_records_when_the_client_was_last_active(register, submit, db):
    submit(register(), {"text": "hello"})
    assert db.query(Client).one().last_used_at is not None


def test_rejects_a_missing_api_key(api):
    response = api.post("/api/v1/submit", json={"text": "hello"})
    assert response.status_code == 401
    assert response.json()["detail"]["code"] == "INVALID_API_KEY"


def test_rejects_an_unknown_api_key(submit):
    response = submit({"api_key": "sk_live_unknown", "hmac_secret": "x"}, {"text": "hello"})
    assert response.status_code == 401


def test_rejects_a_suspended_client(register, submit, db):
    credentials = register()
    db.query(Client).update({"status": "suspended"})
    db.commit()
    response = submit(credentials, {"text": "hello"})
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "CLIENT_SUSPENDED"


@pytest.mark.parametrize("signature", ["sha256=" + "0" * 64, "md5=abc", "sha256="])
def test_rejects_a_bad_signature(register, submit, db, signature):
    response = submit(register(), {"text": "hello"}, signature=signature)
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "INVALID_SIGNATURE"
    assert db.query(Job).count() == 0


def test_rejects_a_missing_signature(api, register):
    headers = {"X-API-Key": register()["api_key"]}
    response = api.post("/api/v1/submit", json={"text": "hello"}, headers=headers)
    assert response.status_code == 403


@pytest.mark.parametrize("payload", [{"text": ""}, {}, {"text": "x", "type": "video"}])
def test_rejects_an_invalid_payload(register, submit, payload):
    assert submit(register(), payload).status_code == 422
