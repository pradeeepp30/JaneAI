"""Case migration, audit/vault integrity, and actual serialized analysis."""
import hashlib
import io
import json
import sqlite3
import time

import numpy as np
import pytest
import socket
import threading
from contextlib import contextmanager

import requests
import uvicorn
from PIL import Image

from src.api import case_batches, case_package, cases, evidence_vault as vault
from src.data.ingestion import Evidence


@pytest.fixture
def workspace(monkeypatch,tmp_path):
    monkeypatch.setenv("JANE_CASE_DB",str(tmp_path/"cases.sqlite"))
    monkeypatch.setenv("JANE_VAULT_DIR",str(tmp_path/"vault"))
    return tmp_path


def original():
    buffer=io.BytesIO()
    raster=np.random.default_rng(94).integers(0,256,(224,224,3),dtype=np.uint8)
    Image.fromarray(raster).save(buffer,"PNG")
    return Evidence.ingest(buffer.getvalue(),"scene.png","image/png")


def retain(case_id, evidence):
    with cases.database() as db:
        return vault.store_evidence(db,case_id,evidence)


def test_legacy_schema_migration_and_chain_truncation(workspace):
    case_id="a"*32
    created=time.time()
    first={"title":"Legacy"}
    head=cases.digest_event(case_id,0,"created",created,first,"")
    with sqlite3.connect(cases.database_path()) as db:
        db.execute("""CREATE TABLE case_events(case_id TEXT,seq INTEGER,kind TEXT,timestamp REAL,payload TEXT,
                      previous TEXT,digest TEXT,PRIMARY KEY(case_id,seq))""")
        db.execute("INSERT INTO case_events VALUES(?,?,?,?,?,?,?)",(case_id,0,"created",created,json.dumps(first),"",head))
    assert cases.read(case_id)["events"][0]["digest"]==head
    cases.update(case_id,{"status":"archived","tags":["research"]})
    with pytest.raises(ValueError,match="Restore"):
        cases.append(case_id,"note",{"text":"Archive edit"})
    cases.update(case_id,{"status":"open"})
    assert cases.list_cases("research","open")[0]["case_id"]==case_id
    with cases.database() as db:
        db.execute("DELETE FROM case_events WHERE case_id=? AND seq=2",(case_id,))
    with pytest.raises(ValueError,match="stored head"):
        cases.read(case_id)


def test_shared_asset_survives_case_deletion_and_verifies_corruption(workspace):
    first,second=(cases.create(name)["case_id"] for name in ("First","Second"))
    item=original()
    a,b=retain(first,item),retain(second,item)
    assert a!=b and len(list(vault.root().iterdir()))==1
    assert vault.search(second,b,0,True)[0]["relationship"]=="exact_duplicate"
    cases.delete(first)
    assert vault.collect_orphans()==0
    assert vault.original(second,b)[0]==item.original
    path=vault.asset_path(item.sha256)
    path.write_bytes(b"modified original")
    assert vault.verify(second)["assets"][0]["state"]=="digest_mismatch"
    with pytest.raises(ValueError,match="integrity"):
        case_package.export(second)
    path.unlink()
    assert vault.verify(second)["assets"][0]["state"]=="missing"


def test_portable_package_round_trip_and_artifact_scope(workspace,monkeypatch):
    case_id=cases.create("Portable")["case_id"]
    item=original()
    evidence_id=retain(case_id,item)
    with cases.database() as db:
        run_id=vault.store_run(db,case_id,evidence_id,
             {"status":"completed","result":None,"_localization_arrays":{("trufor","anomaly"):np.ones((2,2),np.float32)}})
    run=vault.run_details(case_id,evidence_id,run_id)
    artifact_id=run["artifacts"][0]["id"]
    with pytest.raises(KeyError):
        vault.artifact(cases.create("Other case")["case_id"],artifact_id)
    packed=json.loads(case_package.export(case_id))
    assert len(case_package.verify(packed)[1])==2
    with pytest.raises(ValueError,match="manifest digest"):
        case_package.verify({**packed,"sha256":"0"*64})
    monkeypatch.setenv("JANE_CASE_DB",str(workspace/"import.sqlite"))
    monkeypatch.setenv("JANE_VAULT_DIR",str(workspace/"import.vault"))
    assert case_package.restore(packed)==case_id
    assert vault.original(case_id,evidence_id)[0]==item.original
    assert np.load(io.BytesIO(vault.artifact(case_id,artifact_id)[0]),allow_pickle=False).shape==(2,2)
    assert all(row["state"]=="verified" for row in vault.verify(case_id)["assets"])


def test_audit_modified_and_reordered_events(workspace):
    case_id=cases.create("Chain")["case_id"]
    cases.append(case_id,"note",{"text":"first"})
    saved=cases.append(case_id,"note",{"text":"second"})
    events=saved["events"]
    with pytest.raises(ValueError,match="does not verify"):
        cases.verify_records(case_id,[events[0],events[2],events[1]])
    with pytest.raises(ValueError,match="does not verify"):
        cases.verify_records(case_id,[events[0],{**events[1],"previous":"wrong"},events[2]])


@contextmanager
def local_client(app):
    sock = socket.socket()
    sock.bind(("127.0.0.1",0))
    host = f"http://127.0.0.1:{sock.getsockname()[1]}"
    service = uvicorn.Server(uvicorn.Config(app,lifespan="off",log_level="warning"))
    thread = threading.Thread(target=service.run,kwargs={"sockets":[sock]},daemon=True)
    thread.start()
    try:
        for _ in range(100):
            if service.started:
                break
            time.sleep(.05)
        assert service.started
        yield host
    finally:
        service.should_exit = True
        thread.join(5)
        sock.close()


def test_local_api_and_genuine_batch(workspace):
    from src.api.server import app
    from src.models.checkpoints import inventory
    from src.models.registry import load_app_config
    specs=[spec for spec in load_app_config().models if spec.architecture in {"bfree","dda"}]
    if len(specs)!=2 or not all(inventory(spec)["cached"] for spec in specs):
        pytest.skip("Paired Quick Scan checkpoints unavailable")
    with local_client(app) as host:
        from src.api.identity import create
        import secrets
        password = secrets.token_urlsafe()
        create("tester","legacy","admin",password)
        client = requests.Session()
        client.post(host+"/auth/login",json=dict(username="tester",password=password)).raise_for_status()
        case_id=client.post(host+"/cases",json={"title":"Evidence test"}).json()["case_id"]
        path=host+"/cases/"+case_id
        item=original()
        response=client.post(path+"/evidence",files=[("files",(item.filename,item.original,"image/png"))])
        assert response.status_code==201,response.text
        identifier=response.json()["evidence_ids"][0]
        assert client.get(path+f"/evidence/{identifier}/original").content==item.original
        assert client.post(path+"/annotations",json={"text":"region","box":[0,0,5,5],"evidence_id":identifier}).ok
        options={"models":[spec.name for spec in specs],"scan_mode":"quick","fusion":"combined_vote"}
        from src.api import server
        gate = threading.Event()
        worker = server.pool.submit(gate.wait,10)
        try:
            queued=client.post(path+"/batches",json={"evidence_ids":[identifier],"options":options})
            assert queued.status_code==202 and queued.json()["counts"]["queued"]==1
            cancelled=client.post(path+"/batches/"+queued.json()["id"]+"/cancel")
            assert cancelled.json()["counts"]["cancelled"]==1
        finally:
            gate.set()
            worker.result(timeout=5)
        # A cancelled queue item releases its worker admission slot before resubmission.
        server.pool.submit(lambda:None).result(timeout=10)
        response=client.post(path+"/batches",json={"evidence_ids":[identifier],"options":options})
        assert response.status_code==202,response.text
        batch_id=response.json()["id"]
        deadline=time.monotonic()+60
        while time.monotonic()<deadline:
            batch=client.get(path+"/batches/"+batch_id).json()
            if batch["finished"]:
                break
            time.sleep(.25)
        assert batch["counts"]["completed"]==1,batch
        run_id=batch["items"][0]["run_id"]
        run=client.get(path+f"/evidence/{identifier}/runs/{run_id}").json()
        assert len(run["result"]["models"])==2 and run["checkpoint_digests"]["classifier_artifacts"]
        assert client.post(path+"/verify",json={}).json()["audit_chain"]=="verified"
        assert client.get(path+"/pdf").content.startswith(b"%PDF-")
        archive=client.get(path+"/export")
        assert archive.ok
        verified=client.post(host+"/cases/packages/verify",data=archive.content)
        assert verified.ok,verified.text
        assert client.delete(path+"?confirm="+"f"*32).status_code==422
        assert hashlib.sha256(client.get(path+f"/evidence/{identifier}/original").content).hexdigest()==item.sha256
