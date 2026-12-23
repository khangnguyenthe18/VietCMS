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
import sys
from yarl import URL

from config import config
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


async def process_webhook(message: aio_pika.IncomingMessage):
    """Process webhook delivery with retry logic"""
    async with message.process():
        try:
            # Parse message
            job_data = json.loads(message.body.decode('utf-8'))
            job_id = job_data['job_id']
            client_id = job_data['client_id']
            
            logger.info(f"Processing webhook for job {job_id}")
            
            # Get client webhook URL and secret from database
            db = SessionLocal()
            try:
                result = db.execute(
                    text("SELECT webhook_url, hmac_secret FROM clients WHERE id = :client_id"),
                    {"client_id": client_id}
                ).fetchone()
                
                if not result:
                    logger.error(f"Client {client_id} not found")
                    return
                
                webhook_url, hmac_secret = result
                
                # Prepare webhook payload
                payload = {
                    "job_id": job_id,
                    "comment_id": job_data.get('comment_id'),
                    "text": job_data['text'],
                    "sentiment": job_data['sentiment'],
                    "moderation_result": job_data['moderation_result'],
                    "confidence": job_data['confidence'],
                    "reasoning": job_data.get('reasoning'),
                    "timestamp": job_data.get('completed_at', datetime.utcnow().isoformat())
                }
                
                # Selective webhook delivery: only send to external URLs if within rate limit
                should_send_webhook = True
                now = datetime.utcnow()
                
                # Check if webhook URL is external (ngrok, cloudflare, etc.)
                is_external = any(domain in webhook_url for domain in ['ngrok', 'cloudflare', 'trycloudflare'])
                
                if is_external:
                    # Rate limit external webhooks
                    if client_id not in recent_webhooks:
                        recent_webhooks[client_id] = []
                    
                    # Clean old timestamps (older than 1 minute)
                    recent_webhooks[client_id] = [
                        ts for ts in recent_webhooks[client_id]
                        if (now - ts).total_seconds() < 60
                    ]
                    
                    # Check rate limit
                    if len(recent_webhooks[client_id]) >= MAX_WEBHOOKS_PER_MINUTE:
                        should_send_webhook = False
                        logger.info(f"Skipping webhook for job {job_id} - rate limit reached ({MAX_WEBHOOKS_PER_MINUTE}/min)")
                    else:
                        recent_webhooks[client_id].append(now)
                
                # Attempt webhook delivery with retry (only if should_send_webhook is True)
                if should_send_webhook:
                    for attempt in range(1, config.WEBHOOK_MAX_RETRIES + 1):
                        logger.info(f"Webhook attempt {attempt}/{config.WEBHOOK_MAX_RETRIES} for job {job_id}")
                        
                        success, status_code, response_body, response_time_ms = await send_webhook(
                            webhook_url,
                            hmac_secret,
                            payload,
                            attempt
                        )
                        
                        # Log webhook delivery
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
                        """), {
                            "job_id": job_id,
                            "client_id": client_id,
                            "webhook_url": webhook_url,
                            "request_payload": json.dumps(payload),
                            "request_headers": json.dumps({"X-Hub-Signature-256": "***"}),
                            "response_status_code": status_code if status_code else None,
                            "response_body": response_body,
                            "response_time_ms": response_time_ms,
                            "attempt_number": attempt,
                            "status": "success" if success else ("retrying" if attempt < config.WEBHOOK_MAX_RETRIES else "failed"),
                            "error_message": response_body if not success else None
                        })
                        db.commit()
                        
                        if success:
                            logger.info(f"Webhook delivered successfully for job {job_id}")
                            break
                        
                        # Wait before retry (exponential backoff)
                        if attempt < config.WEBHOOK_MAX_RETRIES:
                            wait_time = 5 * (2 ** (attempt - 1))  # 5s, 10s, 20s
                            logger.info(f"Retrying in {wait_time}s...")
                            await asyncio.sleep(wait_time)
                    else:
                        logger.error(f"Webhook failed after {config.WEBHOOK_MAX_RETRIES} attempts for job {job_id}")
                else:
                    # Log skipped webhook (rate limited)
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
                    """), {
                        "job_id": job_id,
                        "client_id": client_id,
                        "webhook_url": webhook_url,
                        "request_payload": json.dumps(payload),
                        "request_headers": json.dumps({"X-Hub-Signature-256": "***"}),
                        "response_status_code": None,
                        "response_body": "Skipped - rate limited",
                        "response_time_ms": 0,
                        "attempt_number": 0,
                        "status": "skipped",
                        "error_message": f"Rate limited: {MAX_WEBHOOKS_PER_MINUTE}/min"
                    })
                    db.commit()
            
            finally:
                db.close()
        
        except Exception as e:
            logger.error(f"Error processing webhook: {e}", exc_info=True)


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
        
        # Declare queue
        queue = await channel.declare_queue("job_completed", durable=True)
        
        logger.info("Webhook dispatcher ready. Listening on queue 'job_completed'")
        
        # Start consuming
        await queue.consume(process_webhook)
        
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

