"""Bound and identify uploaded images before decoding. Never use client filenames as paths."""
from __future__ import annotations

import io
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import BinaryIO

from fastapi import HTTPException, Request
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.datastructures import FormData
from starlette.formparsers import MultiPartException, MultiPartParser

MAX_FILE = 10 * 1024 * 1024
MAX_MULTIPART = 2 * MAX_FILE + 65536
MAX_PIXELS = 12_000_000
MAX_SIDE = 8192
FORMATS = ("JPEG", "PNG", "WEBP")


class BodyTooLarge(MultiPartException):
    pass


async def read_form(request: Request) -> FormData:
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "multipart/form-data":
        raise HTTPException(415, "Upload the image pair as multipart/form-data.")
    length = request.headers.get("content-length")
    if length is not None:
        if not re.fullmatch(r"[0-9]{1,18}", length):
            raise HTTPException(400, "Invalid Content-Length.")
        if int(length) > MAX_MULTIPART:
            raise HTTPException(413, "Image pair exceeds the upload limit.")

    async def limited_stream():
        count = 0
        async for chunk in request.stream():
            count += len(chunk)
            if count > MAX_MULTIPART:
                raise BodyTooLarge("Image pair exceeds the upload limit.")
            yield chunk

    try:
        parser = MultiPartParser(request.headers, limited_stream(), max_files=2, max_fields=2, max_part_size=512)
        return await parser.parse()
    except BodyTooLarge as exc:
        raise HTTPException(413, exc.message) from exc
    except (MultiPartException, ValueError) as exc:
        raise HTTPException(400, "Invalid multipart image pair.") from exc


def environment_name(value: str) -> str:
    name = value.strip()
    if (not name or len(name) > 96 or "/" in name or "\\" in name
            or any(unicodedata.category(c).startswith("C") for c in name)):
        raise HTTPException(422, "Use a 1–96 character environment name without slashes or control characters.")
    return name


def domain_name(value: str) -> str:
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", value):
        raise HTTPException(422, "Invalid relevance domain.")
    return value


@dataclass
class Decoded:
    image: Image.Image
    metadata: dict


def exif_capture_time(image: Image.Image) -> str | None:
    """Preserve only a dated, offset-qualified capture instant. Ignore free-form EXIF fields."""
    try:
        exif = image.getexif()
        details = exif.get_ifd(0x8769) if 0x8769 in exif else exif
        stamp, offset = details.get(0x9003), details.get(0x9011)
        if not isinstance(stamp, str) or not isinstance(offset, str):
            return None
        value = datetime.strptime(stamp.strip() + offset.strip(), "%Y:%m:%d %H:%M:%S%z")
        return value.astimezone(timezone.utc).isoformat(timespec="seconds")
    except (OSError, TypeError, ValueError, KeyError, OverflowError):
        return None


def decode_image(file: BinaryIO) -> Decoded:
    file.seek(0)
    data = file.read(MAX_FILE + 1)
    if len(data) > MAX_FILE:
        raise HTTPException(413, "Each image must be 10 MiB or smaller.")
    try:
        with Image.open(io.BytesIO(data), formats=FORMATS) as probe:
            fmt = probe.format
            w, h = probe.size
            if max(w, h) > MAX_SIDE or w * h > MAX_PIXELS:
                raise HTTPException(413, "Image exceeds the 8192-pixel side or 12-megapixel limit.")
            if min(w, h) < 32:
                raise HTTPException(422, "Each image side must be at least 32 pixels.")
            if getattr(probe, "n_frames", 1) != 1:
                raise HTTPException(415, "Provide a single-frame image.")
            probe.verify()
        with Image.open(io.BytesIO(data), formats=FORMATS) as opened:
            captured_at = exif_capture_time(opened)
            oriented = ImageOps.exif_transpose(opened)
            rgba = oriented.convert("RGBA")
            rgb = Image.new("RGB", rgba.size, (127, 127, 127))
            rgb.paste(rgba, mask=rgba.getchannel("A"))
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Decoded image exceeds the pixel limit.") from exc
    except (UnidentifiedImageError, SyntaxError, ValueError, OSError, EOFError, OverflowError) as exc:
        raise HTTPException(415, "Invalid or unsupported image. Supply a valid JPEG, PNG or WebP.") from exc
    return Decoded(rgb, {"width": rgb.width, "height": rgb.height, "format": fmt, "byte_size": len(data),
                         "captured_at": captured_at})
