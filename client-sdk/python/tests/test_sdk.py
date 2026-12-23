"""Runs both clients against a local HTTP server that checks signatures like the API does."""
import hashlib
import hmac
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from vietcms_moderation import AsyncModerationClient, ModerationAPIError, ModerationClient, WebhookHandler
from vietcms_moderation.exceptions import parse_error

SECRET = "whsec_test"


def sign(body: bytes) -> str:
    return "sha256=" + hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if self.headers["X-Hub-Signature-256"] != sign(body):
            return self.answer(403, {"detail": {"code": "INVALID_SIGNATURE", "message": "Bad signature"}})
        self.answer(202, {"data": {"job_id": "job-1", "received": json.loads(body)}})

    def do_GET(self):
        if self.path.endswith("/missing"):
            return self.answer(404, {"detail": {"code": "JOB_NOT_FOUND", "message": "Job not found"}})
        self.answer(200, {"data": {"status": "completed"}})

    def answer(self, status, payload):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode())

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def base_url():
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture
def client(base_url):
    client = ModerationClient("sk_live_test", SECRET, base_url)
    yield client
    client.close()


@pytest.mark.parametrize("text", ["hello", "Sản phẩm rất tốt 👍"])
def test_the_signature_matches_the_bytes_that_are_sent(client, text):
    result = client.submit_job(text, comment_id="c1", metadata={"nguồn": "web"})
    assert result["received"] == {"text": text, "comment_id": "c1", "metadata": {"nguồn": "web"}}


async def test_the_async_client_signs_vietnamese_text_correctly(base_url):
    result = await AsyncModerationClient("sk_live_test", SECRET, base_url).submit_job("Sản phẩm rất tốt")
    assert result["received"] == {"text": "Sản phẩm rất tốt"}


def test_api_errors_can_be_caught_and_carry_the_reason(base_url):
    with pytest.raises(ModerationAPIError) as caught:
        ModerationClient("sk_live_test", "wrong-secret", base_url).submit_job("hello")
    assert (caught.value.status_code, caught.value.error["code"]) == (403, "INVALID_SIGNATURE")
    assert "Bad signature" in str(caught.value)


async def test_status_works_and_reports_errors_in_both_clients(client, base_url):
    async_client = AsyncModerationClient("sk_live_test", SECRET, base_url)
    assert client.get_job_status("job-1") == await async_client.get_job_status("job-1") == {"status": "completed"}
    with pytest.raises(ModerationAPIError, match="Job not found"):
        client.get_job_status("missing")
    with pytest.raises(ModerationAPIError, match="Job not found"):
        await async_client.get_job_status("missing")


@pytest.mark.parametrize("body, message", [
    ('{"detail": {"message": "No"}}', "No"),
    ('{"error": "Rate limit exceeded: 2 per 1 minute"}', "Rate limit exceeded: 2 per 1 minute"),
    ('{"detail": [{"loc": ["body", "text"], "msg": "field required"}]}', "text: field required"),
    ('{"detail": "Not Found"}', "Not Found"),
    ("<html>502 Bad Gateway</html>", "<html>502 Bad Gateway</html>"),
    ("", "Empty response"),
    ("{}", "Unknown error"),
    ("[]", ""),
])
def test_every_kind_of_error_body_is_understood(body, message):
    assert parse_error(body)["message"] == message


def test_webhook_signatures():
    handler, body = WebhookHandler(SECRET), "xin chào".encode()
    assert handler.verify_signature(body, sign(body))
    assert not handler.verify_signature(b"changed", sign(body))
    assert not handler.verify_signature(body, "")
