"""
Turn what a client sent into an image.

A string is an http(s) URL or base64 data. It is never opened as a local path.
"""

import base64
import io

from PIL import Image

from .safe_download import MAX_BYTES, download

MAX_PIXELS = 60_000_000  # enough for a photo from a 50-megapixel phone


class ImageInputError(ValueError):
    """The input is not an image within the limits"""


def load_image(source) -> Image.Image:
    """
    Open an image from a client

    Args:
        source: http(s) URL, base64 string (with or without a "data:" header), bytes or BytesIO
    """
    data = _read_bytes(source)
    if len(data) > MAX_BYTES:
        raise ImageInputError(f"The image is larger than {MAX_BYTES} bytes")

    image = Image.open(io.BytesIO(data))  # reads the header only, the pixels are decoded later
    width, height = image.size
    if width * height > MAX_PIXELS:
        raise ImageInputError(f"The image has more than {MAX_PIXELS} pixels: {width}x{height}")
    return image


def _read_bytes(source) -> bytes:
    if isinstance(source, bytes):
        return source
    if isinstance(source, io.BytesIO):
        return source.getvalue()
    if not isinstance(source, str):
        raise ImageInputError(f"Invalid image input type: {type(source).__name__}")

    text = source.strip()
    if text[:8].lower().startswith(("http://", "https://")):
        return download(text)
    return _decode_base64(text)


def _decode_base64(text: str) -> bytes:
    encoded = text.split(",", 1)[-1]  # drops a header such as "data:image/png;base64,"
    return base64.b64decode("".join(encoded.split()), validate=True)
