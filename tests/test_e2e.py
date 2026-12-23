"""End-to-end test against a running stack, including the real worker.

    docker compose up -d
    python -m pytest tests/test_e2e.py
"""
import hashlib
import hmac
import json
import os
import time
import uuid

import requests

BASE_URL = os.getenv("E2E_BASE_URL", "http://localhost")
TIMEOUT = 10


def register_client() -> dict:
    response = requests.post(f"{BASE_URL}/register", timeout=TIMEOUT, json={
        "organization_name": "E2E Test Corp",
        "email": f"e2e_{uuid.uuid4().hex}@example.com",
        "password": uuid.uuid4().hex,
        "webhook_url": "http://127.0.0.1:9/unused",
    })
    assert response.status_code == 201, response.text
    return response.json()["data"]


def submit(credentials: dict, payload: dict) -> str:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    signature = hmac.new(credentials["hmac_secret"].encode(), body, hashlib.sha256).hexdigest()
    response = requests.post(f"{BASE_URL}/api/v1/submit", data=body, timeout=TIMEOUT, headers={
        "X-API-Key": credentials["api_key"],
        "X-Hub-Signature-256": f"sha256={signature}",
        "Content-Type": "application/json",
    })
    assert response.status_code == 202, response.text
    return response.json()["data"]["job_id"]


def wait_for_result(credentials: dict, job_id: str, timeout_seconds: int = 60) -> dict:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        response = requests.get(
            f"{BASE_URL}/api/v1/status/{job_id}", headers={"X-API-Key": credentials["api_key"]}, timeout=TIMEOUT
        )
        assert response.status_code == 200, response.text
        data = response.json()["data"]
        if data["status"] == "completed":
            return data["result"]
        time.sleep(0.5)
    raise AssertionError(f"job {job_id} was not completed within {timeout_seconds}s")


def test_register_submit_and_read_the_result():
    credentials = register_client()
    job_id = submit(credentials, {"text": "Sản phẩm này rất tốt, tôi rất hài lòng!", "comment_id": "c1"})
    result = wait_for_result(credentials, job_id)
    assert result["moderation_result"] in {"allowed", "review", "reject"}
    assert 0 <= result["confidence"] <= 1
