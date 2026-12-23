import gzip
import json
import time

import pytest

from config import config
from dispatcher import generate_hmac_signature, send_webhook
from fake_internet import PUBLIC, PUBLIC_V6
from safe_connector import parse_origins

SECRET = "test-secret"
PAYLOAD = {"job_id": "job-1", "text": "xin chào"}
INTERNAL_NAMES = {
    "localhost": [["127.0.0.1", "::1"]],
    "moderation-api": [["172.25.0.5"]],
    "demo-website": [["172.25.0.9"]],
    "metadata.internal": [["169.254.169.254"]],
    "mixed.com": [[PUBLIC, "10.0.0.1"]],
    "mixed-v6.com": [[PUBLIC_V6, "fd12::1"]],
    "nowhere.com": [[]],
}


def send(internet, url):
    return internet.run(send_webhook(url, SECRET, PAYLOAD))


def allow(monkeypatch, origins):
    monkeypatch.setattr(config, "WEBHOOK_ALLOWED_PRIVATE_ORIGINS", parse_origins(origins), raising=False)


@pytest.mark.parametrize("url, host, port", [
    ("http://example.com/hook", "example.com", 80),
    ("HTTP://EXAMPLE.com:8080/hook#top", "example.com:8080", 8080),
    (f"http://{PUBLIC}/hook", PUBLIC, 80),
])
def test_public_webhook_is_delivered_to_the_checked_address(internet, url, host, port):
    success, status, body, _ = send(internet, url)
    assert (success, status, body) == (True, 200, "received")
    assert internet.connections == [(PUBLIC, port)]
    assert internet.requests == [("POST", host, "/hook")]


def test_payload_is_signed(internet):
    send(internet, "http://example.com/hook")
    assert json.loads(internet.body) == PAYLOAD
    assert internet.headers["Content-Type"] == "application/json"
    assert internet.headers["X-Hub-Signature-256"] == generate_hmac_signature(SECRET, internet.body)


@pytest.mark.parametrize("url", [
    "http://localhost/", "http://moderation-api:8000/api/v1/health", "http://demo-website:5000/webhooks/moderation",
    "http://metadata.internal/", "http://mixed.com/", "http://mixed-v6.com/", "https://moderation-api/",
    "http://127.0.0.1:8000/", "http://127.0.0.01/", "http://169.254.169.254/latest/meta-data/",
    "http://[::1]/", "http://[::ffff:127.0.0.1]/", "http://[fd12::1]/", "http://example.com@127.0.0.1/",
    # Other ways to write 127.0.0.1. Some systems resolve them and some do not.
    "http://127.1/", "http://2130706433/", "http://0x7f000001/", "http://127.0.0.1./",
    "http://no-such-host/", "http://nowhere.com/", "file:///etc/hostname", "http://", "",
])
def test_other_urls_are_refused_without_a_connection(internet, url):
    internet.names.update(INTERNAL_NAMES)
    success, status, error, _ = send(internet, url)
    assert (success, status) == (False, 0)
    assert error
    assert internet.connections == []


def test_error_does_not_reveal_the_internal_address(internet):
    internet.names.update(INTERNAL_NAMES)
    _, _, error, _ = send(internet, "http://moderation-api:8000/")
    assert error == "Webhook refused: moderation-api is not a public host"


def test_dns_rebinding_does_not_change_the_address(internet):
    internet.names["rebind.com"] = [[PUBLIC], ["127.0.0.1"]]
    assert send(internet, "http://rebind.com/hook")[0]
    assert internet.lookups == ["rebind.com"]
    assert internet.connections == [(PUBLIC, 80)]


def test_every_attempt_checks_the_host_again(internet):
    internet.names["rebind.com"] = [[PUBLIC], ["127.0.0.1"]]
    assert send(internet, "http://rebind.com/hook")[0]
    assert not send(internet, "http://rebind.com/hook")[0]
    assert internet.connections == [(PUBLIC, 80)]


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
@pytest.mark.parametrize("location", ["http://moderation-api:8000/", "http://127.0.0.1/", "/hook"])
def test_redirects_are_not_followed(internet, status, location):
    internet.names.update(INTERNAL_NAMES)
    internet.add_page("/old", status=status, Location=location)
    assert send(internet, "http://example.com/old")[:2] == (False, status)
    assert internet.lookups == ["example.com"]
    assert internet.connections == [(PUBLIC, 80)]
    assert len(internet.requests) == 1


def test_allowed_origin_may_be_internal(internet, monkeypatch):
    internet.names.update(INTERNAL_NAMES)
    allow(monkeypatch, "http://demo-website:5000,http://127.0.0.1:9000")
    assert send(internet, "http://demo-website:5000/hook")[0]
    assert send(internet, "http://127.0.0.1:9000/hook")[0]
    assert internet.connections == [("172.25.0.9", 5000), ("127.0.0.1", 9000)]


@pytest.mark.parametrize("url", [
    "http://demo-website:5432/hook", "https://demo-website:5000/hook", "http://moderation-api:5000/hook",
    "http://demo-website:5000@moderation-api/hook",
])
def test_allowed_origin_does_not_open_others(internet, monkeypatch, url):
    internet.names.update(INTERNAL_NAMES)
    allow(monkeypatch, "http://demo-website:5000")
    assert not send(internet, url)[0]
    assert internet.connections == []


def test_allowed_origin_cannot_redirect_to_other_internal_hosts(internet, monkeypatch):
    internet.names.update(INTERNAL_NAMES)
    allow(monkeypatch, "http://demo-website:5000")
    internet.add_page("/old", status=307, Location="http://moderation-api:8000/hook")
    assert send(internet, "http://demo-website:5000/old")[:2] == (False, 307)
    assert internet.connections == [("172.25.0.9", 5000)]


@pytest.mark.parametrize("status, success", [(200, True), (204, True), (404, False), (500, False)])
def test_status_decides_the_success(internet, status, success):
    internet.add_page("/status", status=status)
    assert send(internet, "http://example.com/status")[:2] == (success, status)


def test_only_the_start_of_an_endless_body_is_read(internet):
    sent = internet.add_endless_page("/endless", b"x" * 65536)
    success, _, body, _ = send(internet, "http://example.com/endless")
    assert success
    assert body == "x" * 1000
    assert sum(sent) < 20 * 1024 * 1024  # the page would send 125 MB


def test_compressed_body_is_not_unpacked(internet):
    internet.add_page("/bomb", gzip.compress(b"x" * 10_000_000), Content_Encoding="gzip")
    success, _, body, _ = send(internet, "http://example.com/bomb")
    assert success
    assert "xxx" not in body
    assert internet.headers["Accept-Encoding"] == "identity"


@pytest.mark.parametrize("body, content_type, logged", [
    ("đã nhận".encode("utf-8"), "text/plain", "đã nhận"),
    ("đã nhận".encode("utf-16-le"), "text/plain; charset=utf-16-le", "đã nhận"),
    (b"ok", "text/plain; charset=no-such-charset", "ok"),
    (b"\xff\x00ok", "application/octet-stream", "\ufffd\ufffdok"),  # PostgreSQL refuses \x00
])
def test_any_body_can_be_logged(internet, body, content_type, logged):
    internet.add_page("/body", body, Content_Type=content_type)
    assert send(internet, "http://example.com/body")[:3] == (True, 200, logged)


def test_slow_body_ends_at_the_timeout(internet, monkeypatch):
    monkeypatch.setattr(config, "WEBHOOK_TIMEOUT", 0.3, raising=False)
    internet.add_endless_page("/slow", b"x", pause=0.02)
    started = time.monotonic()
    success, status, error, _ = send(internet, "http://example.com/slow")
    assert (success, status) == (False, 0)
    assert "Timeout" in error
    assert time.monotonic() - started < 5  # the page would take 40 seconds
