import pytest
import requests
from PIL import Image

from image import inference_image
from image.inference_image import ImageModerationInference
from image.ocrspace_vision import DEFAULT_API_KEY, DEMO_KEY_NOTICE, OCRSpaceError, OCRSpaceVision


class FakeResponse:
    def __init__(self, payload=None, status_code=200):
        self.payload = payload
        self.status_code = status_code
        self.text = str(payload)

    def json(self):
        return self.payload


class FakeEasyOCR:
    def readtext(self, image, **kwargs):
        return [(None, "đồ ngu", 0.9)]


@pytest.fixture
def answers(monkeypatch):
    """Answers that OCR.space gives, in order. An exception is raised instead of returned."""
    queue = []

    def fake_post(url, data, timeout):
        answer = queue.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(requests, "post", fake_post)
    return queue


@pytest.fixture
def moderator(monkeypatch):
    monkeypatch.setattr(ImageModerationInference, "load_model", lambda self: None)
    monkeypatch.setattr(inference_image, "get_ocrspace_ocr", lambda: OCRSpaceVision(api_key="test"))
    monkeypatch.setattr(inference_image, "get_easyocr_reader", FakeEasyOCR)
    return ImageModerationInference()


IMAGE = Image.new("RGB", (600, 600), "white")
FOUND = FakeResponse({"ParsedResults": [{"ParsedText": " xin chào "}]})
NO_TEXT = FakeResponse({"ParsedResults": [{"ParsedText": ""}]})
FAILURES = [
    FakeResponse("limit reached", status_code=403),
    FakeResponse({"IsErroredOnProcessing": True, "ErrorMessage": ["invalid key"]}),
    FakeResponse("not a JSON object"),
    requests.exceptions.ConnectionError("no network"),
]


def test_text_is_returned(answers):
    answers.append(FOUND)
    assert OCRSpaceVision(api_key="test").extract_text(IMAGE) == "xin chào"


def test_timeout_is_retried(answers):
    answers.extend([requests.exceptions.Timeout(), FOUND])
    assert OCRSpaceVision(api_key="test").extract_text(IMAGE) == "xin chào"


@pytest.mark.parametrize("failure", FAILURES)
def test_failure_is_not_reported_as_no_text(answers, failure):
    answers.append(failure)
    with pytest.raises(OCRSpaceError):
        OCRSpaceVision(api_key="test").extract_text(IMAGE)


def test_repeated_timeouts_are_a_failure(answers):
    answers.extend([requests.exceptions.Timeout()] * 3)
    with pytest.raises(OCRSpaceError):
        OCRSpaceVision(api_key="test").extract_text(IMAGE)


def test_easyocr_reads_the_image_when_ocrspace_fails(answers, moderator):
    answers.append(FakeResponse("limit reached", status_code=403))
    assert moderator.extract_text_from_image(IMAGE) == "đồ ngu"


def test_easyocr_is_not_used_when_there_is_no_text(answers, moderator):
    answers.append(NO_TEXT)
    assert moderator.extract_text_from_image(IMAGE) == ""


@pytest.mark.parametrize("text, expected", [
    (DEMO_KEY_NOTICE, ""),
    (f"{DEMO_KEY_NOTICE}\r\n\r\nxin chào", "xin chào"),
    (DEMO_KEY_NOTICE.replace("testing", "đồ ngu"), DEMO_KEY_NOTICE.replace("testing", "đồ ngu")),
])
def test_only_the_exact_demo_key_notice_is_removed(answers, text, expected):
    answers.append(FakeResponse({"ParsedResults": [{"ParsedText": text}]}))
    assert OCRSpaceVision(api_key=DEFAULT_API_KEY).extract_text(IMAGE) == expected


def test_notice_text_is_kept_with_an_own_key(answers):
    answers.append(FakeResponse({"ParsedResults": [{"ParsedText": DEMO_KEY_NOTICE}]}))
    assert OCRSpaceVision(api_key="own-key").extract_text(IMAGE) == DEMO_KEY_NOTICE
