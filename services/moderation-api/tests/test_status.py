from datetime import datetime, timezone

from app.models import Job
from app.utils.redis_cache import redis_cache


def test_reports_a_queued_job(api, register, submit):
    credentials = register()
    job_id = submit(credentials, {"text": "hello"}).json()["data"]["job_id"]
    response = api.get(f"/api/v1/status/{job_id}", headers={"X-API-Key": credentials["api_key"]})
    assert response.status_code == 200
    assert response.json()["data"]["status"] == "queued"


def test_reports_and_caches_a_completed_job(api, register, submit, db, monkeypatch):
    cached = {}
    monkeypatch.setattr(redis_cache, "set", lambda key, value, ttl: cached.update({key: value}))
    credentials = register()
    job_id = submit(credentials, {"text": "hello"}).json()["data"]["job_id"]
    db.query(Job).update({
        "status": "completed", "sentiment": "positive", "moderation_result": "allowed",
        "confidence_score": 0.91, "completed_at": datetime.now(timezone.utc),
    })
    db.commit()

    response = api.get(f"/api/v1/status/{job_id}", headers={"X-API-Key": credentials["api_key"]})
    assert response.json()["data"]["result"]["moderation_result"] == "allowed"
    assert [key for key in cached if job_id in key]


def test_hides_jobs_of_other_clients(api, register, submit):
    owner, other = register("owner@example.com"), register("other@example.com")
    job_id = submit(owner, {"text": "private"}).json()["data"]["job_id"]
    response = api.get(f"/api/v1/status/{job_id}", headers={"X-API-Key": other["api_key"]})
    assert response.status_code == 404


def test_requires_an_api_key(api):
    assert api.get("/api/v1/status/any").status_code == 401
