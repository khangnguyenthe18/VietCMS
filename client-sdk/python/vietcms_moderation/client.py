import hmac
import hashlib
import json
import requests
from typing import Optional, Dict, Any

from .exceptions import ModerationAPIError, parse_error


def _encode_job(text: str, comment_id: Optional[str], metadata: Optional[Dict[str, Any]]) -> bytes:
    """Build the request body. The signature covers these exact bytes, so send them unchanged."""
    payload: Dict[str, Any] = {"text": text}
    if comment_id:
        payload["comment_id"] = comment_id
    if metadata:
        payload["metadata"] = metadata
    return json.dumps(payload, ensure_ascii=False).encode('utf-8')


def _sign(hmac_secret: str, body: bytes) -> str:
    """Generate the HMAC-SHA256 signature header for a request body"""
    return "sha256=" + hmac.new(hmac_secret.encode('utf-8'), body, hashlib.sha256).hexdigest()


class ModerationClient:
    """Synchronous client for VietCMS Moderation API"""
    
    def __init__(
        self,
        api_key: str,
        hmac_secret: str,
        base_url: str = "https://api.vietcms-moderation.com/v1",
        timeout: int = 30
    ):
        self.api_key = api_key
        self.hmac_secret = hmac_secret
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        
        self.session = requests.Session()
        self.session.headers.update({
            'X-API-Key': self.api_key,
            'Content-Type': 'application/json'
        })
    
    def submit_job(
        self,
        text: str,
        comment_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Submit a comment for moderation"""
        body = _encode_job(text, comment_id, metadata)
        headers = {'X-Hub-Signature-256': _sign(self.hmac_secret, body)}
        
        response = self.session.post(
            f"{self.base_url}/submit",
            data=body,
            headers=headers,
            timeout=self.timeout
        )
        
        if response.status_code == 202:
            return response.json()['data']
        else:
            raise ModerationAPIError(response.status_code, parse_error(response.text))
    
    def get_job_status(self, job_id: str) -> Dict[str, Any]:
        """Get status of a job"""
        response = self.session.get(
            f"{self.base_url}/status/{job_id}",
            timeout=self.timeout
        )
        
        if response.status_code == 200:
            return response.json()['data']
        else:
            raise ModerationAPIError(response.status_code, parse_error(response.text))
    
    def close(self):
        """Close session"""
        self.session.close()


class AsyncModerationClient:
    """Async client for VietCMS Moderation API"""
    
    def __init__(self, api_key: str, hmac_secret: str, base_url: str = "https://api.vietcms-moderation.com/v1"):
        self.api_key = api_key
        self.hmac_secret = hmac_secret
        self.base_url = base_url.rstrip('/')
    
    async def submit_job(self, text: str, comment_id: Optional[str] = None, metadata: Optional[Dict[str, Any]] = None):
        """Submit a comment for moderation (async)"""
        import aiohttp
        
        body = _encode_job(text, comment_id, metadata)
        headers = {
            'X-API-Key': self.api_key,
            'X-Hub-Signature-256': _sign(self.hmac_secret, body),
            'Content-Type': 'application/json'
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(f"{self.base_url}/submit", data=body, headers=headers) as response:
                if response.status == 202:
                    data = await response.json()
                    return data['data']
                else:
                    raise ModerationAPIError(response.status, parse_error(await response.text()))
    
    async def get_job_status(self, job_id: str):
        """Get status of a job (async)"""
        import aiohttp
        
        headers = {'X-API-Key': self.api_key}
        
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{self.base_url}/status/{job_id}", headers=headers) as response:
                if response.status == 200:
                    data = await response.json()
                    return data['data']
                else:
                    raise ModerationAPIError(response.status, parse_error(await response.text()))

