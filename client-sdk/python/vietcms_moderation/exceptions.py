"""Exception classes for VietCMS Moderation SDK"""

import json
from typing import Any, Dict


class ModerationAPIError(Exception):
    """Exception raised for API errors"""
    
    def __init__(self, status_code: int, error: Dict[str, Any]):
        self.status_code = status_code
        self.error = error
        super().__init__(f"API Error {status_code}: {error.get('message', 'Unknown error')}")


def parse_error(body: str) -> Dict[str, Any]:
    """Read the error from a response body, whatever part of the server produced it.
    
    The API answers {"detail": {"code", "message"}}, request validation answers
    {"detail": [...]}, the rate limiter {"error": "..."}, and a proxy may send HTML.
    """
    try:
        data = json.loads(body)
    except ValueError:
        return {"message": body[:200] or "Empty response"}
    
    error = (data.get("error") or data.get("detail")) if isinstance(data, dict) else data
    if isinstance(error, dict):
        return error
    if isinstance(error, list):
        return {"message": "; ".join(_describe(item) for item in error)}
    return {"message": str(error or "Unknown error")}


def _describe(item: Any) -> str:
    """Format one validation error, for example "text: field required"."""
    if not isinstance(item, dict):
        return str(item)
    field = ".".join(str(part) for part in item.get("loc", []) if part != "body")
    message = item.get("msg", "invalid")
    return f"{field}: {message}" if field else message
