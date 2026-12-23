import hashlib

from fastapi import Request
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.config import settings


def rate_limit_key(request: Request) -> str:
    """Give each API key its own limit; fall back to the IP address without a key.

    Behind Nginx every request has the proxy's address, so limiting by address alone
    would make all clients share one limit. The key is hashed because it is a secret
    and this value is stored in Redis.
    """
    api_key = request.headers.get("X-API-Key")
    if api_key:
        return "key:" + hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    return "ip:" + get_remote_address(request)


def api_rate_limit() -> str:
    return f"{settings.API_RATE_LIMIT}/minute"


# Counters live in Redis so that all API processes share them. If Redis is down,
# each process counts in memory until it is back.
limiter = Limiter(
    key_func=rate_limit_key,
    storage_uri=settings.RATE_LIMIT_STORAGE_URI or settings.REDIS_URL,
    storage_options=(
        {} if settings.RATE_LIMIT_STORAGE_URI.startswith("memory")
        else {"socket_connect_timeout": 1, "socket_timeout": 1}
    ),
    in_memory_fallback_enabled=True,
)
