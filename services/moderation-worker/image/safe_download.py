"""
Download a file from a URL that a client sent, without letting that client reach the internal network.

The worker runs next to the API, the database and the queue. Each request therefore goes to an address
that was resolved and checked here. Connecting by name would resolve the name again, and the second
answer could be an internal address (DNS rebinding).
"""

import ipaddress
import logging
import socket
import threading
import time
from contextlib import closing, contextmanager
from urllib.parse import unquote, urljoin

import certifi
from requests.utils import default_user_agent
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.exceptions import HTTPError
from urllib3.util import Url, make_headers, parse_url

logger = logging.getLogger(__name__)

MAX_BYTES = 20 * 1024 * 1024
MAX_REDIRECTS = 5
SOCKET_TIMEOUT = 10  # seconds for one connect or read
TOTAL_TIMEOUT = 30  # seconds for the download with all its redirects

DEFAULT_PORTS = {"http": 80, "https": 443}
REDIRECT_STATUSES = {301, 302, 303, 307, 308}


class DownloadError(ValueError):
    """The URL is not allowed, or it did not give a file within the limits"""


def download(url: str) -> bytes:
    """Return the body of a public http or https URL. Every redirect is checked like the first URL."""
    deadline = time.monotonic() + TOTAL_TIMEOUT
    for _ in range(MAX_REDIRECTS + 1):
        body, location = _fetch(url, deadline)
        if location is None:
            return body
        url = urljoin(url, location)
    raise DownloadError(f"More than {MAX_REDIRECTS} redirects")


def _fetch(url: str, deadline: float):
    """Send one request. Returns (body, None), or (None, location) for a redirect."""
    target = parse_url(url)
    if target.scheme not in DEFAULT_PORTS or not target.host:
        raise DownloadError("Only http and https URLs are allowed")

    connection = _connect(target, deadline)
    with closing(connection), _cut_at(deadline, connection.sock):
        connection.request("GET", target.request_uri, headers=_headers(target),
                           preload_content=False, decode_content=False)
        with closing(connection.getresponse()) as response:
            location = _redirect_location(response)
            return (None, location) if location else (_read_body(response), None)


def _connect(target: Url, deadline: float) -> HTTPConnection:
    """Connect to the first checked address that answers"""
    host = target.host.strip("[]")
    port = target.port or DEFAULT_PORTS[target.scheme]
    for address in _public_addresses(host, port):
        connection = _new_connection(target.scheme, host, address, port, _time_left(deadline))
        try:
            connection.connect()
            return connection
        except (OSError, HTTPError) as error:
            connection.close()
            logger.warning(f"[DOWNLOAD] Could not connect to {host} at {address}: {error}")
    raise DownloadError(f"Could not connect to {host}")


def _new_connection(scheme: str, host: str, address: str, port: int, timeout: float) -> HTTPConnection:
    """A connection to the checked address. The TLS certificate must still be the one of the host."""
    if scheme == "http":
        return HTTPConnection(address, port, timeout=timeout)
    return HTTPSConnection(address, port, timeout=timeout, server_hostname=host, assert_hostname=host,
                           cert_reqs="CERT_REQUIRED", ca_certs=certifi.where())


def _public_addresses(host: str, port: int) -> list:
    """Resolve the host once. One address that is not public is enough to refuse the host."""
    found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    addresses = list(dict.fromkeys(info[4][0] for info in found))
    if not addresses or not all(map(is_public, addresses)):
        raise DownloadError(f"{host} is not a public host: {addresses}")
    return addresses


def is_public(address: str) -> bool:
    """False for private, loopback, link-local, multicast and reserved addresses"""
    ip = ipaddress.ip_address(address)
    if ip.version == 6 and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    if ip.version == 6 and ip.is_site_local:
        return False
    return ip.is_global and not ip.is_multicast and not ip.is_reserved


def _headers(target: Url) -> dict:
    headers = {
        "Host": target.netloc,
        "User-Agent": default_user_agent(),
        "Accept": "*/*",
        "Accept-Encoding": "identity",
    }
    if target.auth:
        headers.update(make_headers(basic_auth=unquote(target.auth)))
    return headers


def _redirect_location(response):
    if response.status not in REDIRECT_STATUSES:
        return None
    location = response.headers.get("Location")
    # http.client reads headers as Latin-1, but servers send UTF-8
    return location and location.encode("latin-1").decode("utf-8")


def _read_body(response) -> bytes:
    if not 200 <= response.status < 300:
        raise DownloadError(f"The server answered with status {response.status}")
    body = response.read(MAX_BYTES + 1)
    if len(body) > MAX_BYTES:
        raise DownloadError(f"The file is larger than {MAX_BYTES} bytes")
    return body


def _time_left(deadline: float) -> float:
    """Seconds for the next network operation"""
    left = deadline - time.monotonic()
    if left <= 0:
        raise DownloadError(f"The download took longer than {TOTAL_TIMEOUT} seconds")
    return min(left, SOCKET_TIMEOUT)


@contextmanager
def _cut_at(deadline: float, sock: socket.socket):
    """
    Cut the connection at the deadline. The socket timeout starts again with every byte that arrives,
    so on its own it lets a slow server hold the worker for hours.
    """
    timer = threading.Timer(deadline - time.monotonic(), _shut_down, [sock])
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()
    _time_left(deadline)


def _shut_down(sock: socket.socket):
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass  # already closed
