"""Unit tests for batch handling. The models, the database and RabbitMQ are fakes."""
import json
from unittest.mock import MagicMock

import pytest

# worker.py loads its models on import: replace the classes until that is done.
with pytest.MonkeyPatch.context() as patch:
    patch.setattr("nlp.inference_multitask.MultiTaskModerationInference", MagicMock())
    patch.setattr("image.inference_image.ImageModerationInference", MagicMock())
    import worker


class FakeMessage:
    def __init__(self, body):
        self.body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.outcome = None

    async def ack(self):
        assert self.outcome is None, "settled twice"
        self.outcome = "ack"

    async def nack(self, requeue):
        assert self.outcome is None, "settled twice"
        self.outcome = "requeue" if requeue else "drop"


class FakeTextModel:
    """Rejects texts that contain "bad" and crashes on texts that contain "poison"."""

    def batch_predict(self, texts, batch_size):
        if any("poison" in text for text in texts):
            raise RuntimeError("model crashed")
        return [
            {"action": "reject", "confidence": 0.9, "reasoning": "rule", "labels": ["toxicity"]} if "bad" in text
            else {"action": "allowed", "confidence": 0.8, "reasoning": "clean", "labels": []}
            for text in texts
        ]


@pytest.fixture
def world(monkeypatch):
    state = {"saved": [], "events": []}

    class Exchange:
        async def publish(self, message, routing_key, timeout):
            assert routing_key == "moderation.job.completed"
            state["events"].append(json.loads(message.body))

    monkeypatch.setattr(worker, "text_inference_model", FakeTextModel())
    monkeypatch.setattr(worker, "publisher_exchange", Exchange())
    monkeypatch.setattr(worker, "save_results", state["saved"].extend)
    monkeypatch.setattr(worker, "REQUEUE_DELAY", 0)
    return state


def job(job_id, text="hello", **fields):
    return FakeMessage({"job_id": job_id, "client_id": 1, "text": text, **fields})


def decisions(rows):
    return {row["job_id"]: row["moderation_result"] for row in rows}


async def test_stores_and_announces_every_result(world):
    messages = [job("a"), job("b", "bad words"), job("c", type="unknown")]
    await worker.process_batch(messages)
    expected = {"a": "allowed", "b": "reject", "c": "allowed"}
    assert decisions(world["saved"]) == decisions(world["events"]) == expected
    assert [message.outcome for message in messages] == ["ack"] * 3


async def test_a_malformed_message_does_not_shift_the_other_results(world):
    malformed = [FakeMessage(b"not json"), FakeMessage([1]), FakeMessage({"job_id": "x", "client_id": 1})]
    good = [job("a", "bad words"), job("b")]
    await worker.process_batch([*malformed, *good])
    assert decisions(world["saved"]) == {"a": "reject", "b": "allowed"}
    assert [message.outcome for message in malformed] == ["drop"] * 3
    assert [message.outcome for message in good] == ["ack"] * 2


async def test_audio_jobs_are_completed_as_review(world):
    await worker.process_batch([job("audio", type="audio"), job("a")])
    assert decisions(world["saved"]) == decisions(world["events"]) == {"audio": "review", "a": "allowed"}


async def test_images_are_passed_on_unopened_and_errors_go_to_review(world, monkeypatch):
    received = []

    def predict(source):
        received.append(source)
        if source == "https://example.com/broken.png":
            raise OSError("no route to 172.25.0.5")
        return {"action": "allowed", "confidence": 0.99, "reasoning": "safe"}

    monkeypatch.setattr(worker, "image_inference_model", MagicMock(predict=predict))
    await worker.process_batch([
        job("inline", "data:image/png;base64,aGVsbG8=", type="image"),
        job("broken", "https://example.com/broken.png", type="image"),
    ])
    assert received == ["data:image/png;base64,aGVsbG8=", "https://example.com/broken.png"]
    assert decisions(world["saved"]) == {"inline": "allowed", "broken": "review"}
    assert world["events"][1]["reasoning"] == worker.IMAGE_ERROR_REASONING


async def test_images_go_to_review_without_an_image_model(world, monkeypatch):
    monkeypatch.setattr(worker, "image_inference_model", None)
    await worker.process_batch([job("a", "https://example.com/a.png", type="image")])
    assert decisions(world["saved"]) == {"a": "review"}


async def test_one_text_that_crashes_the_model_does_not_block_the_batch(world):
    await worker.process_batch([job("a", "bad words"), job("p", "poison"), job("b")])
    assert decisions(world["saved"]) == {"a": "reject", "p": "review", "b": "allowed"}
    assert world["events"][1]["reasoning"] == worker.TEXT_ERROR_REASONING


async def test_a_database_failure_requeues_without_announcing(world, monkeypatch):
    def broken(rows):
        raise ConnectionError("database down")

    monkeypatch.setattr(worker, "save_results", broken)
    messages = [job("a"), job("b")]
    await worker.process_batch(messages)
    assert world["events"] == []
    assert [message.outcome for message in messages] == ["requeue"] * 2


async def test_only_the_job_whose_event_failed_is_requeued(world, monkeypatch):
    publish = worker.publisher_exchange.publish

    async def fail_for_b(message, routing_key, timeout):
        if json.loads(message.body)["job_id"] == "b":
            raise ConnectionError("broker down")
        await publish(message, routing_key, timeout)

    monkeypatch.setattr(worker.publisher_exchange, "publish", fail_for_b, raising=False)
    messages = [job("a"), job("b"), job("c")]
    await worker.process_batch(messages)
    assert [message.outcome for message in messages] == ["ack", "requeue", "ack"]
