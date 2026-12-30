"""Original evidence is immutable bytes held only for the local job's retention period."""
from __future__ import annotations

import hashlib
import io
import os
import re
import uuid
from dataclasses import dataclass, field
from pathlib import PurePath

from PIL import Image

FORMATS = {"JPEG": ({"jpg", "jpeg"}, "image/jpeg"), "PNG": ({"png"}, "image/png"),
           "BMP": ({"bmp"}, "image/bmp"), "WEBP": ({"webp"}, "image/webp")}
MAX_PIXELS = int(os.environ.get("JANE_MAX_PIXELS", "25000000"))
MAX_SIDE = int(os.environ.get("JANE_MAX_IMAGE_SIDE", "32768"))
MAX_BYTES = int(os.environ.get("JANE_MAX_IMAGE_BYTES", str(100 * 1024**2)))


class IngestionError(ValueError):
    def __init__(self, code: str, message: str, status: int = 422):
        super().__init__(message)
        self.code, self.status = code, status


def safe_name(name: str) -> str:
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    return re.sub(r'[<>:"|?*\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]', "_", base).strip(". ")[:255] or "upload"


def validate_image(data: bytes, filename: str | None = None, mime: str | None = None) -> str:
    if not data or len(data) > MAX_BYTES:
        raise IngestionError("file_size", "Empty image or encoded size limit exceeded.", 413)
    try:
        with Image.open(io.BytesIO(data), formats=list(FORMATS)) as im:
            kind = im.format
            if max(im.size) > MAX_SIDE or im.width * im.height > MAX_PIXELS:
                raise IngestionError("dimensions", "Decoded image dimensions exceed the configured limit.", 413)
            extensions, expected = FORMATS[kind]
            if filename and PurePath(filename).suffix.lower()[1:] not in extensions:
                raise IngestionError("extension_mismatch", "File extension disagrees with its signature.", 415)
            if mime and mime.lower().split(";")[0] not in {expected, "application/octet-stream",
                    *({"image/x-ms-bmp"} if kind == "BMP" else set())}:
                raise IngestionError("mime_mismatch", "Declared MIME type disagrees with the image signature.", 415)
            im.verify()
        # JPEG verify() alone does not decompress the scan and misses truncated files.
        with Image.open(io.BytesIO(data), formats=[kind]) as decoded:
            decoded.load()
        return kind
    except IngestionError:
        raise
    except (OSError, SyntaxError, ValueError, OverflowError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise IngestionError("invalid_image", "Invalid, unsupported or corrupt image.") from exc


@dataclass(frozen=True)
class Evidence:
    id: str
    filename: str
    format: str
    sha256: str
    original: bytes = field(repr=False)

    @classmethod
    def ingest(cls, data: bytes, name: str, mime: str | None = None) -> Evidence:
        filename = safe_name(name)
        kind = validate_image(data, filename, mime)
        return cls(uuid.uuid4().hex, filename, kind, hashlib.sha256(data).hexdigest(), data)

    def summary(self, duplicate: bool) -> dict:
        return {"id": self.id, "filename": self.filename, "format": self.format,
                "sha256": self.sha256, "size_bytes": len(self.original), "duplicate": duplicate}
