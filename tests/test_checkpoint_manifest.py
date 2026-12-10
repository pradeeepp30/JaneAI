import hashlib
from dataclasses import replace

import pytest

from src.models import checkpoints as cp
from src.models.registry import load_app_config


def test_reviewed_inventory_and_metadata():
    specs = load_app_config().models
    for spec in specs:
        if spec.is_local:
            continue
        files = list(cp.artifacts(spec))
        assert files and all(len(rev) == 40 for _, rev, _, _ in files)
        assert cp.inventory(spec)["license"]
        with pytest.raises(ValueError, match="matching reviewed"):
            list(cp.artifacts(replace(spec, revision="main")))


def test_integrity_and_offline_missing(tmp_path, monkeypatch):
    # Isolated cache-miss unit test. No inference is mocked.
    file = tmp_path / "weights"
    file.write_bytes(b"test")
    expected = {"digest":hashlib.sha256(b"test").hexdigest(), "size":4}
    assert cp.verify(file, expected)
    file.write_bytes(b"edit")
    assert not cp.verify(file, expected)
    spec = next(s for s in load_app_config().models if s.architecture == "dda")
    monkeypatch.setenv("HF_HUB_OFFLINE","1")
    monkeypatch.setattr(cp, "cached_file", lambda *args: None)
    with pytest.raises(ValueError, match="Missing"):
        cp.prepare(spec)
