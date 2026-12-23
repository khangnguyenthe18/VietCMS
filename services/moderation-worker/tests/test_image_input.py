"""Image jobs from the queue to the published result, with a fake image model and no network"""

import asyncio
import base64
import importlib
import io
import json
import logging
import socket
import sys
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from image import image_input, inference_image, safe_download
from image.image_input import ImageInputError, load_image
from image.inference_image import IMAGE_ERROR_REASONING, ImageModerationInference


def png(width=20, height=10) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(buffer, format="PNG")
    return buffer.getvalue()


PNG = png()
PNG_BASE64 = base64.b64encode(PNG).decode()


class FakeInputs(dict):
    def to(self, device):
        return self


class FakeModel:
    config = SimpleNamespace(id2label={0: "normal", 1: "nsfw"})

    def __call__(self, **inputs):
        return SimpleNamespace(logits=torch.tensor([[5.0, 0.0]]))


@pytest.fixture
def moderator(monkeypatch):
    monkeypatch.setattr(ImageModerationInference, "load_model", lambda self: None)
    monkeypatch.setattr(ImageModerationInference, "extract_text_from_image", lambda self, image: "")
    model = ImageModerationInference()
    model.processor = lambda images, return_tensors: FakeInputs()
    model.model = FakeModel()
    return model


@pytest.fixture
def worker(monkeypatch, moderator):
    """The worker module without its models, its database and the settings of this machine"""
    settings = SimpleNamespace(
        LOG_LEVEL="INFO", DATABASE_URL="postgresql://db.invalid/test", USE_MULTITASK_MODEL=True,
        MODEL_PATH="", MODEL_DEVICE="cpu", CONFIDENCE_THRESHOLD=0.7, IMAGE_MODEL_NAME="",
    )
    text_model = SimpleNamespace(MultiTaskModerationInference=lambda **kwargs: None)
    monkeypatch.setitem(sys.modules, "config", SimpleNamespace(config=settings))
    monkeypatch.setitem(sys.modules, "nlp.inference_multitask", text_model)
    monkeypatch.delitem(sys.modules, "worker", raising=False)
    module = importlib.import_module("worker")
    monkeypatch.delitem(sys.modules, "worker")
    monkeypatch.setattr(module, "image_inference_model", moderator)
    monkeypatch.setattr(module, "SessionLocal", FakeSession)
    monkeypatch.setattr(module, "publisher_exchange", FakeExchange())
    FakeSession.rows = []
    return module


class FakeSession:
    rows = []

    def __enter__(self):
        return self

    def __exit__(self, *error):
        pass

    def execute(self, statement, rows):
        FakeSession.rows = rows

    def commit(self):
        pass


class FakeExchange:
    def __init__(self):
        self.events = []

    async def publish(self, message, routing_key, timeout):
        self.events.append(json.loads(message.body))


class FakeMessage:
    def __init__(self, text):
        self.body = json.dumps({"job_id": text[:50], "client_id": 1, "type": "image", "text": text}).encode()
        self.acked = False

    async def ack(self):
        self.acked = True


def run_jobs(worker, texts):
    messages = [FakeMessage(text) for text in texts]
    asyncio.run(worker.process_batch(messages))
    assert all(message.acked for message in messages)
    return worker.publisher_exchange.events


@pytest.fixture
def no_network(monkeypatch):
    """Docker's own names resolve, and a connection to anything fails the test"""
    def resolve(host, port, *args, **kwargs):
        if host != "moderation-api":
            raise socket.gaierror("Name or service not known")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("172.18.0.5", port))]

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(safe_download, "_new_connection", lambda *args: pytest.fail(f"connected to {args}"))


def test_refused_jobs_all_get_the_same_result(worker, no_network, tmp_path, caplog):
    local_image = tmp_path / "private.png"
    local_image.write_bytes(PNG)
    with caplog.at_level(logging.ERROR):
        events = run_jobs(worker, [
            "http://moderation-api:8000/api/v1/health",
            "http://no-such-host/",
            "/etc/hostname",
            "/etc/no-such-file",
            str(local_image),
            local_image.as_uri(),
            "data:image/png;base64,not base64",
            base64.b64encode(b"not an image").decode(),
            "data:image/png;base64," + base64.b64encode(PNG[:40]).decode(),
        ])

    answers = {(e["moderation_result"], e["sentiment"], e["confidence"], e["reasoning"]) for e in events}
    assert len(events) == 9
    assert answers == {("review", "neutral", 0.0, IMAGE_ERROR_REASONING)}
    assert {row["reasoning"] for row in FakeSession.rows} == {IMAGE_ERROR_REASONING}
    assert "172.18.0.5" in caplog.text  # the cause is still in the worker log


def test_unexpected_error_is_not_sent_to_the_client(worker, monkeypatch):
    def fail(source):
        raise RuntimeError("internal detail")

    monkeypatch.setattr(worker.image_inference_model, "predict", fail)
    event, = run_jobs(worker, [PNG_BASE64])
    assert (event["moderation_result"], event["reasoning"]) == ("review", IMAGE_ERROR_REASONING)


def test_base64_and_url_jobs_are_moderated(worker, monkeypatch):
    downloaded = []
    monkeypatch.setattr(image_input, "download", lambda url: downloaded.append(url) or PNG)
    urls = ["https://example.com/cat.png", f"https://example.com/cat.png?signature={'a' * 300}"]
    large = base64.b64encode(png(600, 600)).decode()
    events = run_jobs(worker, [f"data:image/png;base64,{PNG_BASE64}", large, *urls])

    assert [event["moderation_result"] for event in events] == ["allowed"] * 4
    assert all(event["reasoning"].startswith("Image detected: normal") for event in events)
    assert downloaded == urls


@pytest.mark.parametrize("source", [
    PNG, io.BytesIO(PNG), PNG_BASE64, f"data:image/png;base64,{PNG_BASE64}", f" {PNG_BASE64[:60]}\n{PNG_BASE64[60:]}\n",
])
def test_image_is_loaded(source):
    assert load_image(source).size == (20, 10)


@pytest.mark.parametrize("source", [None, 5, ["/etc/hostname"], "", "data:image/svg+xml,<svg/>"])
def test_other_input_is_refused(source):
    with pytest.raises((ImageInputError, ValueError, OSError)):
        load_image(source)


def test_pixel_limit(monkeypatch):
    monkeypatch.setattr(image_input, "MAX_PIXELS", 200)
    assert load_image(png(20, 10)).size == (20, 10)
    with pytest.raises(ImageInputError, match="pixels"):
        load_image(png(21, 10))


def test_size_limit(monkeypatch):
    monkeypatch.setattr(image_input, "MAX_BYTES", len(PNG))
    assert load_image(PNG_BASE64).size == (20, 10)
    with pytest.raises(ImageInputError, match="bytes"):
        load_image(PNG + b"x")


def test_narrow_image_is_not_enlarged_past_the_pixel_limit(moderator, monkeypatch):
    monkeypatch.setattr(inference_image, "MAX_PIXELS", 500 * 600)
    names = [name for name, _ in moderator.preprocess_image_for_ocr(Image.new("RGB", (250, 300)))]
    narrow = [name for name, _ in moderator.preprocess_image_for_ocr(Image.new("RGB", (1, 300)))]
    assert "upscaled" in names
    assert "upscaled" not in narrow and "inverted" in narrow
