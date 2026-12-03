import hashlib
import io
from dataclasses import FrozenInstanceError

import pytest
from PIL import Image
from src.data import ingestion as ing


def encoded(fmt):
    out = io.BytesIO()
    Image.new("RGB", (96, 64)).save(out, fmt)
    return out.getvalue()


@pytest.mark.parametrize("fmt", list(ing.FORMATS))
def test_original_and_signature(fmt):
    ext, mime = ing.FORMATS[fmt]
    name = "input." + sorted(ext)[0]
    raw = encoded(fmt)
    e = ing.Evidence.ingest(raw, "../folder\\" + name, mime)
    assert e.filename == name and e.sha256 == hashlib.sha256(raw).hexdigest()
    assert e.original is raw and ing.Evidence.ingest(raw, name).id != e.id
    with pytest.raises(FrozenInstanceError):
        e.original = b""


def test_reject_invalid(monkeypatch):
    data = encoded("JPEG")
    for body, name, mime, code in [(data, "x.png", None, "extension_mismatch"),
            (data, "x.jpg", "image/png", "mime_mismatch"),
            (data[:-15], "x.jpg", None, "invalid_image"), (b"", "x.jpg", None, "file_size")]:
        with pytest.raises(ing.IngestionError) as caught:
            ing.Evidence.ingest(body, name, mime)
        assert caught.value.code == code
    monkeypatch.setattr(ing, "MAX_PIXELS", 100)
    with pytest.raises(ing.IngestionError, match="dimensions"):
        ing.validate_image(data)
    monkeypatch.setattr(ing, "MAX_BYTES", 10)
    with pytest.raises(ing.IngestionError, match="size"):
        ing.validate_image(data)
