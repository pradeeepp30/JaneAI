"""Offline readiness and deployment invariants."""
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from deploy.readiness import PINS,audit,verify


def test_readiness_errors(tmp_path):
    pin=dict(role="required",size=3,digest=hashlib.sha256(b"abc").hexdigest())
    def result():
        return audit({"hub":tmp_path},{"hub/model":pin})[0]
    assert result()["status"]!="ready"
    p=tmp_path/"model"
    p.write_bytes(b"bad")
    assert result()["status"]=="digest mismatch"
    p.write_bytes(b"abc")
    assert result()["status"]=="ready"
    verify(p,dict(size=3,digest=hashlib.sha1(b"blob 3\0abc").hexdigest()))


def test_required_revisions():
    cfg=yaml.safe_load(Path("config/models.yaml").read_text(encoding="utf8"))
    for model in cfg["models"]:
        if model["enabled"]:
            source=model["source"]
            prefix=source if source.startswith("checkpoints/") else "hub/models--"+source.replace("/","--")+"/snapshots/"+model["revision"]
            assert any(n.startswith(prefix+"/") and v["role"]=="required" for n,v in PINS.items())
    assert sum("bendavidsteel" in n and v["role"]=="optional" for n,v in PINS.items())==5
    assert all(".." not in Path(n).parts and not Path(n).is_absolute() for n in PINS)


def test_volume_boundary():
    config=yaml.safe_load(Path("compose.yaml").read_text())
    api=config["services"]["backend"]
    for key,target in [("hub","/models/hub"),("checkpoints","/app/checkpoints")]:
        assert config["volumes"][key]["external"]
        assert f"{key}:{target}:ro" in api["volumes"]
    assert not api.get("ports")
