import asyncio
import base64
import io
import aio_pika
import json
import logging
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import sys
import time

from config import config
from results import (
    AUDIO_RESULT,
    build_completion_event,
    build_db_update,
    error_result,
    normalize_result,
    parse_job,
)

# Import inference modules
try:
    from nlp.inference_multitask import MultiTaskModerationInference
    USE_MULTITASK = True
except ImportError:
    from nlp.inference import ModerationInference
    USE_MULTITASK = False

from image.inference_image import ImageModerationInference
# Audio moderation disabled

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
    pool_size=20,  # Reduced pool size as we batch updates
    max_overflow=10,
    pool_timeout=30,
    pool_pre_ping=True
)
SessionLocal = sessionmaker(bind=engine)

# Global publisher exchange
publisher_exchange = None

# Batch processing settings
BATCH_SIZE = 32
BATCH_TIMEOUT = 0.2  # 200ms
REQUEUE_DELAY = 5  # Seconds to wait before a failed batch is tried again
job_queue = asyncio.Queue()

# --- Load Models ---

# 1. Text Model
if USE_MULTITASK and config.USE_MULTITASK_MODEL:
    logger.info("Loading Multi-Task PhoBERT model...")
    text_inference_model = MultiTaskModerationInference(
        model_path=config.MODEL_PATH,
        device=config.MODEL_DEVICE,
        confidence_threshold=config.CONFIDENCE_THRESHOLD
    )
    logger.info(f"Multi-Task model loaded from {config.MODEL_PATH}")
else:
    logger.info("Loading baseline inference model...")
    text_inference_model = ModerationInference(
        model_path=config.MODEL_PATH,
        device=config.MODEL_DEVICE
    )
    logger.info("Baseline model loaded")

# 2. Image Model (with OCR + Text Moderation)
logger.info("Loading Image Moderation model...")
try:
    image_inference_model = ImageModerationInference(
        model_name=config.IMAGE_MODEL_NAME, 
        device=config.MODEL_DEVICE,
        text_moderator=text_inference_model  # For OCR text moderation
    )
    logger.info("Image model loaded with OCR support.")
except Exception as e:
    logger.error(f"Failed to load image model: {e}")
    image_inference_model = None

# Audio moderation disabled
audio_inference_model = None


async def process_job(message: aio_pika.IncomingMessage):
    """
    Enqueue job for batch processing.
    Do NOT ack here, will be acked after batch processing.
    """
    await job_queue.put(message)


def decode_base64_file(data_string):
    """Decode base64 string (optionally a data: URL) to bytes"""
    return base64.b64decode(data_string.split(",", 1)[-1])


def is_base64(s):
    return isinstance(s, str) and (s.startswith('data:') or len(s) > 200 and ' ' not in s)


async def predict_texts(texts):
    """Run the text model on a batch. If the batch fails, only the text at fault is affected."""
    try:
        return await asyncio.to_thread(
            text_inference_model.batch_predict, texts, batch_size=len(texts)
        )
    except Exception as e:
        logger.error(f"Text batch failed, retrying one by one: {e}")
    
    results = []
    for content in texts:
        try:
            results += await asyncio.to_thread(text_inference_model.batch_predict, [content], batch_size=1)
        except Exception as e:
            logger.error(f"Text processing error: {e}")
            results.append(error_result(e))
    return results


async def predict_image(job):
    """Run the image model on a base64 image or an image URL"""
    if not image_inference_model:
        return {'action': 'review', 'confidence': 0.0, 'reasoning': 'Image model not available'}
    
    content = job.get('content') or job['text']
    try:
        source = io.BytesIO(decode_base64_file(content)) if is_base64(content) else content
        return await asyncio.to_thread(image_inference_model.predict, source)
    except Exception as e:
        logger.error(f"Image processing error for {job['job_id']}: {e}")
        return error_result(e)


async def run_models(jobs):
    """Return one result per job, in the same order"""
    results = [None] * len(jobs)
    text_indices = []
    
    for i, job in enumerate(jobs):
        job_type = job.get('type', 'text')
        if job_type == 'image':
            results[i] = await predict_image(job)
        elif job_type == 'audio':
            logger.warning(f"Audio moderation disabled - job {job['job_id']} marked for manual review")
            results[i] = AUDIO_RESULT
        else:
            text_indices.append(i)
    
    if text_indices:
        text_results = await predict_texts([jobs[i]['text'] for i in text_indices])
        for i, result in zip(text_indices, text_results):
            results[i] = result
    return results


def save_results(db_updates):
    """Write a batch of results in one transaction"""
    with SessionLocal() as db:
        db.execute(
            text("""
                UPDATE jobs 
                SET status = :status,
                    sentiment = :sentiment,
                    moderation_result = :moderation_result,
                    confidence_score = :confidence_score,
                    reasoning = :reasoning,
                    completed_at = :completed_at,
                    processing_duration_ms = :processing_duration_ms
                WHERE job_id = :job_id
            """),
            db_updates
        )
        db.commit()


async def publish_and_ack(msg, event):
    """Finish a job. If its event cannot be published, the job is queued again."""
    try:
        await publisher_exchange.publish(
            aio_pika.Message(
                body=json.dumps(event).encode('utf-8'),
                delivery_mode=aio_pika.DeliveryMode.PERSISTENT
            ),
            routing_key="moderation.job.completed",
            timeout=10
        )
    except Exception as e:
        logger.error(f"Failed to publish event for job {event['job_id']}, requeueing: {e}")
        await msg.nack(requeue=True)
        return
    await msg.ack()


async def process_batch(messages):
    """Process a batch of messages handling mixed types (text, image, audio)
    
    A message is acknowledged only after its result is stored and its event is
    published, so a failure at any point leads to another attempt.
    """
    batch = []
    for msg in messages:
        try:
            batch.append((msg, parse_job(msg.body)))
        except ValueError as e:
            logger.error(f"Dropping malformed message: {e}")
            await msg.nack(requeue=False)
    if not batch:
        return
    
    start_time = datetime.utcnow()
    try:
        jobs = [job for _, job in batch]
        results = await run_models(jobs)
        
        completed_at = datetime.utcnow()
        total_ms = (completed_at - start_time).total_seconds() * 1000
        duration_ms = int(total_ms / len(batch))
        
        db_updates, events = [], []
        for job, result in zip(jobs, results):
            outcome = normalize_result(result)
            db_updates.append(build_db_update(job, outcome, completed_at, duration_ms))
            events.append(build_completion_event(job, result, outcome, completed_at, duration_ms))
        await asyncio.to_thread(save_results, db_updates)
    except Exception as e:
        logger.error(f"Batch processing failed, requeueing {len(batch)} jobs: {e}", exc_info=True)
        await asyncio.sleep(REQUEUE_DELAY)
        for msg, _ in batch:
            await msg.nack(requeue=True)
        return
    
    for (msg, _), event in zip(batch, events):
        await publish_and_ack(msg, event)
    logger.info(f"Processed batch of {len(batch)} jobs in {total_ms:.2f}ms")


async def batch_processor_task():
    """Background task to drain queue and process batches"""
    logger.info("Batch processor started")
    while True:
        messages = []
        try:
            # Wait for first message
            msg = await job_queue.get()
            messages.append(msg)
            
            # Collect more messages up to BATCH_SIZE or timeout
            start_wait = time.time()
            while len(messages) < BATCH_SIZE:
                remaining = BATCH_TIMEOUT - (time.time() - start_wait)
                if remaining <= 0:
                    break
                
                try:
                    # Use asyncio.wait_for with timeout
                    msg = await asyncio.wait_for(job_queue.get(), timeout=remaining)
                    messages.append(msg)
                except asyncio.TimeoutError:
                    break
                except Exception:
                    break
            
            # Process the collected batch
            await process_batch(messages)
            
            # Mark tasks as done
            for _ in messages:
                job_queue.task_done()
                
        except Exception as e:
            logger.error(f"Error in batch processor: {e}", exc_info=True)
            await asyncio.sleep(1)


async def main():
    """Main worker loop"""
    logger.info("Starting moderation worker (BATCH MODE)...")
    
    # Connect to RabbitMQ
    # Connect to RabbitMQ with retry logic
    connection = None
    retries = 10
    retry_delay = 5
    
    for attempt in range(retries):
        try:
            connection = await aio_pika.connect_robust(
                config.RABBITMQ_URL,
                timeout=30,
                heartbeat=600
            )
            logger.info("Successfully connected to RabbitMQ")
            break
        except Exception as e:
            logger.warning(f"Failed to connect to RabbitMQ (attempt {attempt+1}/{retries}): {e}")
            if attempt == retries - 1:
                logger.error("Max retries reached. Exiting.")
                raise e
            logger.info(f"Retrying in {retry_delay}s...")
            await asyncio.sleep(retry_delay)
    channel = await connection.channel()
    
    # Set prefetch count higher to allow buffering
    await channel.set_qos(prefetch_count=config.WORKER_CONCURRENCY)
    
    # Declare exchange
    global publisher_exchange
    publisher_exchange = await channel.declare_exchange(
        "moderation_exchange",
        aio_pika.ExchangeType.DIRECT,
        durable=True
    )
    exchange = publisher_exchange
    
    # Declare queue
    queue = await channel.declare_queue("moderation_jobs", durable=True)
    await queue.bind(exchange, routing_key="moderation.job.new")
    
    logger.info(f"Worker ready. Batch size: {BATCH_SIZE}, Prefetch: {config.WORKER_CONCURRENCY}")
    
    # Start batch processor
    processor = asyncio.create_task(batch_processor_task())
    
    # Start consuming (pushes to queue)
    await queue.consume(process_job)
    
    # Keep running
    try:
        await processor
    finally:
        await connection.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Worker stopped by user")
    except Exception as e:
        logger.error(f"Worker crashed: {e}", exc_info=True)
        sys.exit(1)
