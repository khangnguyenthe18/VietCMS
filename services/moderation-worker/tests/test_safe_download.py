import time

import pytest
from fake_internet import FakeInternet

from image import safe_download
from image.safe_download import DownloadError, download, is_public

PUBLIC, OTHER_PUBLIC, PUBLIC_V6 = "93.184.216.34", "1.1.1.1", "2606:4700::1111"


@pytest.fixture
def internet(monkeypatch):
    fake = FakeInternet(monkeypatch)
    fake.names["example.com"] = [[PUBLIC]]
    fake.add_page("/cat.png", b"cat")
    yield fake
    fake.close()


@pytest.mark.parametrize("address", [
    "127.0.0.1", "127.8.8.8", "0.0.0.0", "10.0.0.1", "172.18.0.5", "192.168.1.1", "100.64.0.1",
    "169.254.169.254", "192.0.0.1", "198.18.0.1", "224.0.0.1", "240.0.0.1", "255.255.255.255",
    "::", "::1", "fe80::1", "fe80::1%eth0", "fc00::1", "fd12::1", "fec0::1", "ff02::1", "ff0e::1",
    # IPv4 addresses written inside IPv6 addresses
    "::ffff:127.0.0.1", "::ffff:169.254.169.254", "::127.0.0.1", "64:ff9b::7f00:1", "2002:7f00:1::",
])
def test_internal_addresses_are_not_public(address):
    assert not is_public(address)


@pytest.mark.parametrize("address", [PUBLIC, OTHER_PUBLIC, PUBLIC_V6, f"::ffff:{PUBLIC}"])
def test_public_addresses(address):
    assert is_public(address)


@pytest.mark.parametrize("url, host, port", [
    ("http://example.com/cat.png", "example.com", 80),
    ("HTTP://EXAMPLE.com/cat.png#top", "example.com", 80),
    ("http://example.com:8080/cat.png", "example.com:8080", 8080),
    (f"http://{PUBLIC}/cat.png", PUBLIC, 80),
])
def test_public_url_is_downloaded_from_the_checked_address(internet, url, host, port):
    assert download(url) == b"cat"
    assert internet.connections == [(PUBLIC, port)]
    assert internet.requests == [(host, "/cat.png")]


def test_long_url_with_a_query_is_downloaded(internet):
    path = f"/cat.png?signature={'a' * 300}"
    internet.add_page(path, b"signed cat")
    assert download(f"http://example.com{path}") == b"signed cat"


def test_login_in_the_url_is_sent_as_a_header(internet):
    assert download("http://user:p%40ss@example.com/cat.png") == b"cat"
    assert internet.headers["Host"] == "example.com"
    assert internet.headers["Authorization"] == "Basic dXNlcjpwQHNz"


@pytest.mark.parametrize("url", [
    "http://localhost/", "http://moderation-api:8000/api/v1/health", "http://metadata.internal/",
    "http://127.0.0.1:8000/", "http://127.1/", "http://2130706433/", "http://0x7f000001/",
    "http://[::1]/", "http://[::ffff:127.0.0.1]/", "http://169.254.169.254/latest/meta-data/",
    "http://example.com@127.0.0.1/", "http://mixed.com/", "https://moderation-api/", "http://no-such-host/",
    "ftp://example.com/cat.png", "file:///etc/hostname", "http://", "http:///etc/hostname",
])
def test_other_urls_are_refused_without_a_connection(internet, url):
    internet.names.update({
        "localhost": [["127.0.0.1", "::1"]],
        "moderation-api": [["172.18.0.5"]],
        "metadata.internal": [["169.254.169.254"]],
        "mixed.com": [[PUBLIC, "10.0.0.1"]],
    })
    with pytest.raises((DownloadError, OSError)):
        download(url)
    assert internet.connections == []


def test_dns_rebinding_does_not_change_the_address(internet):
    internet.names["rebind.com"] = [[PUBLIC], ["127.0.0.1"]]
    assert download("http://rebind.com/cat.png") == b"cat"
    assert internet.lookups == ["rebind.com"]
    assert internet.connections == [(PUBLIC, 80)]


def test_next_checked_address_is_used_when_one_does_not_answer(internet):
    internet.names["example.com"] = [[PUBLIC_V6, PUBLIC]]
    internet.unreachable.add(PUBLIC_V6)
    assert download("http://example.com/cat.png") == b"cat"
    assert internet.connections == [(PUBLIC_V6, 80), (PUBLIC, 80)]


def test_host_that_does_not_answer_is_an_error(internet):
    internet.unreachable.add(PUBLIC)
    with pytest.raises(DownloadError, match="Could not connect"):
        download("http://example.com/cat.png")


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
@pytest.mark.parametrize("location", ["/cat.png", "//cdn.com/cat.png", "http://cdn.com/cat.png"])
def test_redirect_to_a_public_url_is_followed(internet, status, location):
    internet.names["cdn.com"] = [[OTHER_PUBLIC]]
    internet.add_page("/old", status=status, Location=location)
    assert download("http://example.com/old") == b"cat"


def test_redirect_location_can_be_utf8(internet):
    internet.add_page("/old", status=302, Location="/mèo.png".encode("utf-8").decode("latin-1"))
    internet.add_page("/m%C3%A8o.png", b"cat")
    assert download("http://example.com/old") == b"cat"


@pytest.mark.parametrize("location", [
    "http://moderation-api:8000/api/v1/health", "http://127.0.0.1/", "//[::1]/", "file:///etc/hostname",
])
def test_redirect_to_the_internal_network_is_refused(internet, location):
    internet.names["moderation-api"] = [["172.18.0.5"]]
    internet.add_page("/old", status=302, Location=location)
    with pytest.raises(DownloadError):
        download("http://example.com/old")
    assert internet.connections == [(PUBLIC, 80)]


def test_same_host_is_checked_again_after_a_redirect(internet):
    internet.names["rebind.com"] = [[PUBLIC], ["127.0.0.1"]]
    internet.add_page("/old", status=302, Location="/cat.png")
    with pytest.raises(DownloadError, match="not a public host"):
        download("http://rebind.com/old")
    assert internet.connections == [(PUBLIC, 80)]


def test_redirect_loop_ends(internet):
    internet.add_page("/loop", status=302, Location="/loop")
    with pytest.raises(DownloadError, match="redirects"):
        download("http://example.com/loop")
    assert len(internet.requests) == safe_download.MAX_REDIRECTS + 1


@pytest.mark.parametrize("status", [404, 500])
def test_error_status_is_an_error(internet, status):
    internet.add_page("/error", b"cat", status=status)
    with pytest.raises(DownloadError, match=str(status)):
        download("http://example.com/error")


def test_size_limit(internet, monkeypatch):
    monkeypatch.setattr(safe_download, "MAX_BYTES", 10)
    internet.add_page("/full", b"x" * 10)
    internet.add_page("/large", b"x" * 11)
    internet.add_slow_page("/endless", b"HTTP/1.0 200 OK\r\n\r\n", b"x" * 1000)  # does not announce its size
    assert download("http://example.com/full") == b"x" * 10
    for path in ("/large", "/endless"):
        with pytest.raises(DownloadError, match="larger"):
            download(f"http://example.com{path}")


@pytest.mark.parametrize("start, repeated", [
    (b"HTTP/1.1 200 OK\r\nX-Slow: ", b"x"),
    (b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n", b"x"),
    (b"HTTP/1.0 200 OK\r\n\r\n", b"x"),
])
def test_slow_server_is_cut_at_the_total_timeout(internet, monkeypatch, start, repeated):
    monkeypatch.setattr(safe_download, "TOTAL_TIMEOUT", 0.3)
    internet.add_slow_page("/slow", start, repeated)
    started = time.monotonic()
    with pytest.raises(Exception):
        download("http://example.com/slow")
    assert time.monotonic() - started < 2  # the server would send for 4 seconds


def test_https_checks_the_certificate_of_the_host_not_of_the_address():
    connection = safe_download._new_connection("https", "example.com", PUBLIC, 443, 10)
    assert (connection.host, connection.port, connection.timeout) == (PUBLIC, 443, 10)
    assert (connection.server_hostname, connection.assert_hostname) == ("example.com", "example.com")
    assert connection.cert_reqs == "CERT_REQUIRED"
