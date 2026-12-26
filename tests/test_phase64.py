import json
import secrets
import subprocess
import shutil
from pathlib import Path

import pytest

from deploy.store import BASE, transfer
from src.api import cases, identity, evidence_vault
from test_phase4_cases import original, retain


def test_cold_copy(tmp_path,monkeypatch):
    src,archive,dest=(tmp_path/n for n in ("src","archive","new"))
    monkeypatch.delenv("JANE_VAULT_DIR",raising=False)
    monkeypatch.setenv("JANE_CASE_DB",str(src/BASE))
    password=secrets.token_urlsafe()
    identity.create("tester","blue","admin",password)
    session,user=identity.authenticate("tester",password)
    first=cases.create("local")["case_id"]
    key=identity.current.set(user)
    try:
        case=cases.create("tenant")["case_id"]
        asset=original()
        eid=retain(case,asset)
        head=cases.read(case)["audit_head"]
        assert transfer(src,archive)==4
        assert transfer(archive,dest,True)==4
        with pytest.raises(ValueError,match="overwrite"):
            transfer(archive,dest,True)
        assert identity.lookup(session)
        monkeypatch.setenv("JANE_CASE_DB",str(dest/BASE))
        assert not identity.lookup(session)
        assert identity.authenticate("tester",password)[1]==user
        assert cases.read(case)["audit_head"]==head
        assert evidence_vault.original(case,eid)[0]==asset.original
        with pytest.raises(KeyError):
            cases.read(first)
        (archive/"manifest.json").write_text("{}")
        with pytest.raises(ValueError,match="digest"):
            transfer(archive,tmp_path/"invalid",True)
    finally:
        identity.current.reset(key)
    assert cases.read(first)["metadata"]["title"]=="local"


@pytest.mark.skipif(not shutil.which("docker"),reason="Compose CLI unavailable")
@pytest.mark.parametrize("gpu",[False,True])
def test_profiles(gpu):
    command=["docker","compose","-f","compose.yaml"]
    if gpu:
        command+=["-f","compose.gpu.yaml"]
    config=json.loads(subprocess.check_output(command+["config","--format","json"]))
    api=config["services"]["backend"]
    web=config["services"]["frontend"]
    assert config["networks"]["private"]["internal"]
    assert not api.get("ports") and api["network_mode"]=="service:frontend"
    relay=config["services"]["loopback"]
    assert not web.get("ports") and set(web["networks"])=={"private"}
    assert len(relay["ports"])==1 and relay["ports"][0]["host_ip"]=="127.0.0.1"
    for service in [api,web,relay]:
        assert service["read_only"] and "ALL" in service["cap_drop"] and service["healthcheck"]
    assert api["environment"]["JANE_DEVICE"]==("cuda" if gpu else "cpu")
    assert bool(api.get("deploy"))==gpu
    assert all(v["read_only"] for v in api["volumes"] if v["type"]=="bind")

def test_parity_gates():
    from scripts.smoke_phase64 import compare
    reference = dict(verdict="Uncertain", detectors={"a":["completed",0.0]}, maps={})
    assert compare(reference, dict(reference,detectors={"a":["completed",.0001]}))["passed"]
    assert not compare(reference, dict(reference,detectors={"a":["completed",.00011]}))["passed"]
    assert not compare(reference, dict(reference,verdict="different"))["passed"]
    assert not compare(reference, dict(reference,detectors={}))["passed"]


def test_copy_rejects_live_files(tmp_path):
    src = tmp_path/"snapshot"
    src.mkdir()
    (src/(BASE+"-wal")).write_bytes(b"")
    with pytest.raises(ValueError,match="journal"):
        transfer(src,tmp_path/"new")

def test_profile_portability_and_failure(monkeypatch):
    from PIL import Image
    from deploy.portable import FILES, transform
    from types import ModuleType
    for name in FILES:
        text=Path(name).read_text(encoding="utf8")
        with pytest.raises(ValueError,match="Review"):
            transform(name,text+"# changed")
        code=transform(name,text)
        if name == "src/api/local_edits.py":
            local_edits=ModuleType("isolated_local_edits")
            exec(compile(code,name,"exec"),local_edits.__dict__)
    from src.models import edit_ensemble
    profile = edit_ensemble.read_edit_ensemble()
    assert profile["runtime_fingerprint"] == edit_ensemble.edit_runtime_fingerprint()
    monkeypatch.setattr(edit_ensemble, "edit_runtime_fingerprint", lambda: "changed")
    job = {"events": [], "progress": 0}
    result = local_edits.check_local_edits(job, Image.new("RGB", (8, 8)))
    assert result["status"] == "error" and "changed after fitting" in result["message"]
    assert "score" not in result
