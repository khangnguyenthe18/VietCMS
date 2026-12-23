"""Turns queue messages into jobs and model output into database rows and events."""
import json
from typing import Any, Dict

# What the client reads when a text fails. The cause goes to the worker log only.
TEXT_ERROR_REASONING = "Text could not be processed, manual review needed"


def review_result(reasoning: str) -> Dict[str, Any]:
    """A job that no model can process goes to a human instead of being dropped."""
    return {"action": "review", "confidence": 0.0, "reasoning": reasoning}


AUDIO_RESULT = review_result("Audio moderation is disabled, manual review required")


def parse_job(body: bytes) -> Dict[str, Any]:
    """Decode a job message. Raises ValueError if required fields are missing."""
    job = json.loads(body.decode("utf-8"))
    if not isinstance(job, dict):
        raise ValueError("job is not a JSON object")
    missing = {"job_id", "client_id", "text"} - job.keys()
    if missing:
        raise ValueError(f"job has no {', '.join(sorted(missing))}")
    return job


def normalize_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """Map both model output formats to the same four fields."""
    if "action" not in result:  # baseline model
        return {
            "sentiment": result.get("sentiment", "neutral"),
            "moderation_result": result.get("moderation_result", "review"),
            "confidence": result.get("confidence", 0.0),
            "reasoning": result.get("reasoning", ""),
        }

    action = result["action"]
    reasoning = result.get("reasoning", "")
    if result.get("labels"):
        reasoning += f" | Labels: {', '.join(result['labels'])}"
    return {
        "sentiment": result.get("sentiment") or ("negative" if action == "reject" else "positive"),
        "moderation_result": action,
        "confidence": result.get("confidence", 0.0),
        "reasoning": reasoning,
    }


def build_db_update(job, outcome, completed_at, duration_ms: int) -> Dict[str, Any]:
    return {
        "job_id": job["job_id"],
        "status": "completed",
        "sentiment": outcome["sentiment"],
        "moderation_result": outcome["moderation_result"],
        "confidence_score": outcome["confidence"],
        "reasoning": outcome["reasoning"],
        "completed_at": completed_at,
        "processing_duration_ms": duration_ms,
    }


def build_completion_event(job, result, outcome, completed_at, duration_ms: int) -> Dict[str, Any]:
    event = {
        "job_id": job["job_id"],
        "client_id": job["client_id"],
        "comment_id": job.get("comment_id"),
        "text": job["text"],
        "type": job.get("type", "text"),
        **outcome,
        "processing_duration_ms": duration_ms,
        "completed_at": completed_at.isoformat(),
    }
    if "detected_labels" in result:
        event["detected_labels"] = result["detected_labels"]
    elif "labels" in result:
        event["detected_labels"] = result["labels"]
    for name in ("severity_score", "transcribed_text", "extracted_text"):
        if name in result:
            event[name] = result[name]
    return event
