from datetime import datetime

from results import build_completion_event, normalize_result


def test_labels_are_added_to_the_reasoning():
    outcome = normalize_result({"action": "reject", "confidence": 0.9, "reasoning": "rule", "labels": ["hate"]})
    assert outcome == {
        "sentiment": "negative", "moderation_result": "reject", "confidence": 0.9, "reasoning": "rule | Labels: hate",
    }


def test_the_baseline_format_is_supported():
    assert normalize_result({"sentiment": "negative", "moderation_result": "reject", "confidence": 0.7}) == {
        "sentiment": "negative", "moderation_result": "reject", "confidence": 0.7, "reasoning": "",
    }


def test_an_empty_result_needs_review():
    assert normalize_result({})["moderation_result"] == "review"


def test_the_event_carries_the_optional_model_fields():
    result = {"action": "review", "labels": ["pii"], "severity_score": 1.0, "extracted_text": "0912"}
    job = {"job_id": "a", "client_id": 1, "text": "x", "comment_id": "c"}
    event = build_completion_event(job, result, normalize_result(result), datetime(2026, 1, 1), 5)
    assert event["detected_labels"] == ["pii"]
    assert (event["severity_score"], event["extracted_text"], event["type"]) == (1.0, "0912", "text")
    assert "transcribed_text" not in event
