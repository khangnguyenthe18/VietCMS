import asyncio
import aio_pika
import aiohttp
import json
import logging
import hmac
import hashlib
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from datetime import datetime
from functools import partial
import sys
from yarl import URL

from config import config
from queues import DEAD_LETTER_QUEUE, DeliveryQueues, read_attempt
from safe_connector import connector_for

# Setup logging
logging.basicConfig(
    level=config.LOG_LEVEL,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    stream=sys.stdout
)
logger = logging.getLogger(__name__)

# Database setup with connection pooling
engine = create_engine(
    config.DATABASE_URL,
    pool_size=50,
    max_overflow=20,
    pool_timeout=30,
    pool_pre_ping=True
)
SessionLocal = sessionmaker(bind=engine)

# Webhook rate limiting: track recent webhook sends
recent_webhooks = {}  # {client_id: [timestamp1, timestamp2, ...]}
MAX_WEBHOOKS_PER_MINUTE = 10  # Only send 10 webhooks per minute per client

MAX_RESPONSE_BYTES = 4000  # Enough for the 1000 characters that are logged


class MalformedJob(Exception):
    """The message can never be delivered, so retrying it is pointless"""


def generate_hmac_signature(secret: str, body: bytes) -> str:
    """Generate HMAC-SHA256 signature for webhook"""
    signature = hmac.new(
        secret.encode('utf-8'),
        body,
        hashlib.sha256
    ).hexdigest()
    
    return f"sha256={signature}"


async def read_start(response: aiohttp.ClientResponse) -> str:
    """Return the start of the response body. The client controls its size, so the rest is not read."""
    body = b""
    while len(body) < MAX_RESPONSE_BYTES:
        chunk = await response.content.read(MAX_RESPONSE_BYTES - len(body))
        if not chunk:
            break
        body += chunk
    return decode_for_log(body, response.charset)


def decode_for_log(body: bytes, charset: str | None) -> str:
    """Decode any bytes to text that PostgreSQL accepts"""
    try:
        text_body = body.decode(charset or "utf-8", errors="replace")
    except LookupError:  # unknown charset
        text_body = body.decode("utf-8", errors="replace")
    return text_body.replace("\x00", "\ufffd")


async def send_webhook(
    webhook_url: str,
    hmac_secret: str,
    payload: dict,
    attempt: int = 1
) -> tuple[bool, int, str, int]:
    """
    Send webhook with HMAC signature
    
    Returns:
        (success, status_code, response_body, response_time_ms)
    """
    try:
        # Prepare payload
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        
        # Generate HMAC signature
        signature = generate_hmac_signature(hmac_secret, body)
        
        headers = {
            'Content-Type': 'application/json',
            'X-Hub-Signature-256': signature,
            'User-Agent': 'VietCMS-Moderation/1.0',
            'Accept-Encoding': 'identity'
        }
        
        # Send request
        start_time = datetime.utcnow()
        
        timeout = aiohttp.ClientTimeout(total=config.WEBHOOK_TIMEOUT)
        
        url = URL(webhook_url)
        connector = connector_for(url, config.WEBHOOK_ALLOWED_PRIVATE_ORIGINS)
        
        # No redirects: they could lead to an internal address. No decompression: a small body could become huge
        async with aiohttp.ClientSession(connector=connector, timeout=timeout, auto_decompress=False) as session:
            async with session.post(url, data=body, headers=headers, allow_redirects=False) as response:
                response_body = await read_start(response)
                status_code = response.status
                
                end_time = datetime.utcnow()
                response_time_ms = int((end_time - start_time).total_seconds() * 1000)
                
                success = 200 <= status_code < 300
                
                return success, status_code, response_body[:1000], response_time_ms  # Limit response body size
    
    except asyncio.TimeoutError:
        logger.warning(f"Webhook timeout after {config.WEBHOOK_TIMEOUT}s (attempt {attempt})")
        return False, 0, f"Timeout after {config.WEBHOOK_TIMEOUT}s", config.WEBHOOK_TIMEOUT * 1000
    
    except Exception as e:
        logger.error(f"Webhook error: {e}")
        return False, 0, str(e)[:1000], 0


def load_client(session_factory, client_id: int):
    """Return (webhook_url, hmac_secret), or None if the client no longer exists"""
    with session_factory() as db:
        return db.execute(
            text("SELECT webhook_url, hmac_secret FROM clients WHERE id = :client_id"),
            {"client_id": client_id}
        ).fetchone()


def save_webhook_log(session_factory, entry: dict):
    """Record one delivery attempt"""
    with session_factory() as db:
        db.execute(text("""
            INSERT INTO webhook_logs (
                job_id, client_id, webhook_url, request_payload,
                request_headers, response_status_code, response_body,
                response_time_ms, attempt_number, status, error_message
            ) VALUES (
                :job_id, :client_id, :webhook_url, :request_payload,
                :request_headers, :response_status_code, :response_body,
                :response_time_ms, :attempt_number, :status, :error_message
            )
        """), entry)
        db.commit()


async def record_attempt(session_factory, entry: dict):
    """Log an attempt. A logging failure must not cause the webhook to be sent again."""
    try:
        await asyncio.to_thread(save_webhook_log, session_factory, entry)
    except Exception as e:
        logger.error(f"Failed to log webhook for job {entry['job_id']}: {e}")


def is_rate_limited(client_id: int, webhook_url: str) -> bool:
    """Limit webhooks to external tunnels (ngrok, cloudflare) per client and minute"""
    if not any(domain in webhook_url for domain in ['ngrok', 'cloudflare', 'trycloudflare']):
        return False
    
    now = datetime.utcnow()
    recent = [ts for ts in recent_webhooks.get(client_id, []) if (now - ts).total_seconds() < 60]
    limited = len(recent) >= MAX_WEBHOOKS_PER_MINUTE
    if not limited:
        recent.append(now)
    recent_webhooks[client_id] = recent
    return limited


def parse_job(body: bytes) -> dict:
    """Decode a completed job and build the webhook payload"""
    try:
        job = json.loads(body.decode('utf-8'))
        return {
            "client_id": job['client_id'],
            "payload": {
                "job_id": job['job_id'],
                "comment_id": job.get('comment_id'),
                "text": job['text'],
                "sentiment": job['sentiment'],
                "moderation_result": job['moderation_result'],
                "confidence": job['confidence'],
                "reasoning": job.get('reasoning'),
                "timestamp": job.get('completed_at', datetime.utcnow().isoformat())
            }
        }
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise MalformedJob(f"Malformed job message: {e!r}") from e


async def deliver(body: bytes, attempt: int, session_factory) -> bool:
    """Make one delivery attempt. Returns False if it should be tried again."""
    job = parse_job(body)
    client_id, payload = job["client_id"], job["payload"]
    job_id = payload["job_id"]
    
    client = await asyncio.to_thread(load_client, session_factory, client_id)
    if not client:
        logger.error(f"Client {client_id} not found, dropping webhook for job {job_id}")
        return True
    webhook_url, hmac_secret = client
    
    entry = {
        "job_id": job_id,
        "client_id": client_id,
        "webhook_url": webhook_url,
        "request_payload": json.dumps(payload),
        "request_headers": json.dumps({"X-Hub-Signature-256": "***"}),
    }
    
    # The limit counts webhooks, not attempts: a retry was already let through once
    if attempt == 1 and is_rate_limited(client_id, webhook_url):
        logger.info(f"Skipping webhook for job {job_id} - rate limit reached ({MAX_WEBHOOKS_PER_MINUTE}/min)")
        await record_attempt(session_factory, {
            **entry,
            "response_status_code": None,
            "response_body": "Skipped - rate limited",
            "response_time_ms": 0,
            "attempt_number": 0,
            "status": "skipped",
            "error_message": f"Rate limited: {MAX_WEBHOOKS_PER_MINUTE}/min"
        })
        return True
    
    logger.info(f"Webhook attempt {attempt}/{config.WEBHOOK_MAX_RETRIES} for job {job_id}")
    success, status_code, response_body, response_time_ms = await send_webhook(
        webhook_url, hmac_secret, payload, attempt
    )
    
    is_last = attempt >= config.WEBHOOK_MAX_RETRIES
    await record_attempt(session_factory, {
        **entry,
        "response_status_code": status_code if status_code else None,
        "response_body": response_body,
        "response_time_ms": response_time_ms,
        "attempt_number": attempt,
        "status": "success" if success else ("failed" if is_last else "retrying"),
        "error_message": response_body if not success else None
    })
    return success


async def process_webhook(message, queues: DeliveryQueues, session_factory=SessionLocal):
    """Deliver one webhook, or hand it to the retry or dead-letter queue.
    
    The message is acknowledged only after that hand-over, so a crash at any point
    redelivers it. Clients may therefore receive a webhook twice and should
    deduplicate by job_id.
    """
    async with message.process(requeue=True):
        attempt = read_attempt(message.headers)
        try:
            delivered = await deliver(message.body, attempt, session_factory)
        except MalformedJob as e:
            logger.error(f"{e}, moving it to '{DEAD_LETTER_QUEUE}'")
            await queues.bury(message.body, attempt)
            return
        except Exception as e:
            logger.error(f"Error processing webhook: {e}", exc_info=True)
            delivered = False
        
        if delivered:
            return
        if attempt >= config.WEBHOOK_MAX_RETRIES:
            logger.error(f"Webhook failed after {attempt} attempts, moving it to '{DEAD_LETTER_QUEUE}'")
            await queues.bury(message.body, attempt)
            return
        delay = await queues.schedule_retry(message.body, attempt)
        logger.info(f"Webhook attempt {attempt} failed, next attempt in {delay}s")


async def main():
    """Main dispatcher loop"""
    logger.info("Starting webhook dispatcher...")
    
    # Connect to RabbitMQ with retry
    max_retries = 10
    retry_delay = 5
    
    for attempt in range(1, max_retries + 1):
        try:
            logger.info(f"Connecting to RabbitMQ (attempt {attempt}/{max_retries})...")
            connection = await aio_pika.connect_robust(
                config.RABBITMQ_URL,
                timeout=10
            )
            logger.info("Successfully connected to RabbitMQ")
            break
        except Exception as e:
            logger.warning(f"Failed to connect to RabbitMQ: {e}")
            if attempt < max_retries:
                logger.info(f"Retrying in {retry_delay} seconds...")
                await asyncio.sleep(retry_delay)
            else:
                logger.error("Max retries reached. Unable to connect to RabbitMQ")
                raise
    
    try:
        channel = await connection.channel()
        
        # Set prefetch count for high concurrency - process 50 webhooks in parallel
        await channel.set_qos(prefetch_count=50)
        
        # Declare the work, retry and dead-letter queues
        queues = DeliveryQueues(channel, config.WEBHOOK_RETRY_BASE_SECONDS)
        queue = await queues.declare(config.WEBHOOK_MAX_RETRIES)
        
        logger.info("Webhook dispatcher ready. Listening on queue 'job_completed'")
        
        # Start consuming
        await queue.consume(partial(process_webhook, queues=queues))
        
        # Keep running
        await asyncio.Future()
    except asyncio.CancelledError:
        logger.info("Dispatcher cancelled")
        raise
    finally:
        logger.info("Closing RabbitMQ connection...")
        await connection.close()
        logger.info("Connection closed")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Dispatcher stopped by user")
    except Exception as e:
        logger.error(f"Dispatcher crashed: {e}", exc_info=True)
        sys.exit(1)

