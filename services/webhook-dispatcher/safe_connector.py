"""
Send webhooks without letting a client reach the internal network.

Clients choose their webhook URL, and the dispatcher runs next to the API, the database and the queue.
The check is part of the connector, so aiohttp connects to the addresses that were checked. A check
before the request would resolve the name twice, and the second answer could be internal (DNS rebinding).
"""

import ipaddress
import socket

from aiohttp import TCPConnector
from aiohttp.abc import AbstractResolver
from aiohttp.helpers import is_ip_address
from aiohttp.resolver import DefaultResolver
from yarl import URL


class WebhookRefusedError(ValueError):
    """The webhook URL leads to an address that is not public"""


class PublicResolver(AbstractResolver):
    """Resolve names like aiohttp does, but refuse a host with an address that is not public"""

    def __init__(self):
        self._resolver = DefaultResolver()

    async def resolve(self, host: str, port: int = 0, family: int = socket.AF_INET) -> list:
        found = await self._resolver.resolve(host, port, family)
        _require_public(host, [item["host"] for item in found])
        return found

    async def close(self):
        await self._resolver.close()


def connector_for(url: URL, allowed_origins: frozenset) -> TCPConnector:
    """A connector for this URL that reaches only public addresses, unless the origin is allowed"""
    if url.origin() in allowed_origins:
        return TCPConnector()
    if is_ip_address(url.raw_host):  # aiohttp connects to these without asking the resolver
        _require_public(url.raw_host, [url.raw_host])
    return TCPConnector(resolver=PublicResolver())


def parse_origins(text: str) -> frozenset:
    """Read a comma-separated list such as "http://demo-website:5000". Raises ValueError without a scheme."""
    return frozenset(URL(item.strip()).origin() for item in text.split(",") if item.strip())


def _require_public(host: str, addresses: list):
    if not addresses or not all(map(is_public, addresses)):
        raise WebhookRefusedError(f"Webhook refused: {host} is not a public host")


def is_public(address: str) -> bool:
    """
    False for private, loopback, link-local, multicast and reserved addresses.
    The moderation worker has a similar function in image/safe_download.py.
    """
    ip = ipaddress.ip_address(address)
    if ip.version == 6 and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    if ip.version == 6 and (ip.is_site_local or ip.sixtofour):  # older Python versions call 6to4 global
        return False
    return ip.is_global and not ip.is_multicast and not ip.is_reserved
