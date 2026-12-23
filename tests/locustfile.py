"""Load test for POST /api/v1/submit.

Every user is a separate client with its own API key, and sends signed requests at a
fixed rate. Use enough users that API_RATE_LIMIT (per key) is not reached. See README.md.

    locust -f tests/locustfile.py --headless -H http://localhost -u 100 -r 20 -t 90s --reset-stats

Registered clients get WEBHOOK_URL. Point it at a server of your own, never at a public one.
"""
import hashlib
import hmac
import json
import os
import random
import uuid

from locust import FastHttpUser, constant_throughput, task
from locust.exception import StopUser

from sample_comments import COMMENTS

REQUESTS_PER_SECOND = float(os.getenv("REQUESTS_PER_SECOND_PER_USER", "1"))
WEBHOOK_URL = os.getenv("WEBHOOK_URL", "http://127.0.0.1:9/unused")


class ModerationUser(FastHttpUser):
    wait_time = constant_throughput(REQUESTS_PER_SECOND)

    def on_start(self):
        with self.client.post("/register", name="/register", catch_response=True, json={
            "organization_name": "Load Test",
            "email": f"load_{uuid.uuid4().hex}@example.com",
            "password": uuid.uuid4().hex,
            "webhook_url": WEBHOOK_URL,
        }) as response:
            if response.status_code != 201:
                response.failure(f"registration failed: {response.status_code}")
                raise StopUser()
            self.credentials = response.json()["data"]

    @task
    def submit_job(self):
        body = json.dumps({"text": random.choice(COMMENTS)}, ensure_ascii=False).encode("utf-8")
        signature = hmac.new(self.credentials["hmac_secret"].encode(), body, hashlib.sha256).hexdigest()
        self.client.post("/api/v1/submit", data=body, name="/api/v1/submit", headers={
            "X-API-Key": self.credentials["api_key"],
            "X-Hub-Signature-256": f"sha256={signature}",
            "Content-Type": "application/json",
        })
