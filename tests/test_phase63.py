"""Loopback integration and worker isolation checks with disposable stores."""
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import requests
from fastapi import HTTPException

from src.api import cases, identity, server
from src.api.runtime import BoundedWorker
from test_phase4_cases import local_client, original


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setenv("JANE_CASE_DB",str(tmp_path/"legacy.sqlite"))
    monkeypatch.setenv("JANE_VAULT_DIR",str(tmp_path/"vault"))
    old = cases.create("Existing")["case_id"]
    password = secrets.token_urlsafe()
    for name,tenant,role in (("alice","legacy","admin"),("bob","other","admin"),
                             ("reviewer","legacy","viewer"),("peer","legacy","investigator")):
        identity.create(name,tenant,role,password)
    with local_client(server.app) as base:
        def sign(name):
            session = requests.Session()
            session.trust_env = False
            response=session.post(base+"/auth/login",json={"username":name,"password":password})
            assert response.ok and "HttpOnly" in response.headers["Set-Cookie"]
            assert "SameSite=strict" in response.headers["Set-Cookie"]
            return session
        yield base,sign,old


def test_revocation(site):
    base,sign,_=site
    assert requests.get(base+"/cases").status_code==401
    one=sign("alice")
    two=sign("alice")
    assert one.get(base+"/auth/session").status_code==401
    stolen=two.cookies.copy()
    assert two.post(base+"/auth/logout").ok
    assert requests.get(base+"/cases",cookies=stolen).status_code==401
    three=sign("alice")
    identity.revoke("alice")
    assert three.get(base+"/cases").status_code==401
    four=sign("alice")
    with identity.database() as db:
        db.execute("UPDATE sessions SET seen=0")
    assert four.get(base+"/cases").status_code==401


def test_tenants_and_roles(site):
    base,sign,old=site
    alice,bob,reader,peer=map(sign,("alice","bob","reviewer","peer"))
    case=base+"/cases/"+old
    assert alice.get(case).json()["metadata"]["title"]=="Existing"
    assert reader.get(case).ok
    assert bob.post(base+"/model-downloads",json={}).status_code==403
    assert reader.post(base+"/cases",json={"title":"forbidden"}).status_code==403
    assert reader.get(case+"/export").status_code==403
    assert peer.delete(case+"?confirm="+old).status_code==403
    assert peer.post(base+"/model-downloads",json={}).status_code==403
    item=original()
    identifier=alice.post(case+"/evidence",files={"files":(item.filename,item.original,"image/png")}).json()["evidence_ids"][0]
    evidence=case+"/evidence/"+identifier
    assert alice.get(evidence+"/original").content==item.original
    assert bob.get(base+"/cases?q=Existing").json()==[]
    for path in [case,case+"/export",case+"/pdf",evidence+"/original",evidence+"/similar?cross_case=true"]:
        assert bob.get(path).status_code==404,path
    assert bob.post(case+"/annotations",json=dict(text="test",box=[0,0,3,3],evidence_id=identifier)).status_code==404
    def submit(entry):
        name,client=entry
        return client.post(base+"/cases",json={"title":name}).status_code
    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(submit,[("one",alice),("two",bob)]))==[201,201]
    assert bob.get(base+"/cases?q=one").json()==[]
    assert alice.get(base+"/cases?q=two").json()==[]


def test_job_scope_and_failure(site, monkeypatch):
    base,sign,_=site
    alice,peer,bob=map(sign,("alice","peer","bob"))
    key=secrets.token_hex(16)
    monkeypatch.setitem(server.jobs,key,dict(id=key,_owner="alice",status="queued",events=[],cancelled=False))
    path=base+"/jobs/"+key
    assert alice.get(path).ok
    assert alice.get(base+"/jobs").json()[0]["id"]==key
    assert bob.get(base+"/jobs").json()==[]
    for client in [peer,bob]:
        for suffix in ("","/evidence","/pdf","/maps/trufor/anomaly"):
            assert client.get(path+suffix).status_code==404
        assert client.post(path+"/cancel").status_code==404
        assert client.delete(path).status_code==404
    assert not server.jobs[key]["cancelled"]
    monkeypatch.setitem(server.pending_uploads,key,b"test")
    def crash(*args):
        raise RuntimeError("private")
    monkeypatch.setattr(server,"run_analysis",crash)
    server.process_queued_upload(key,".jpg",None)
    assert server.jobs[key]["status"]=="failed" and key not in server.pending_uploads
    assert "private" not in server.jobs[key]["error"]


def test_fair_queue_context_and_recovery():
    pool=BoundedWorker(6)
    started,gate=threading.Event(),threading.Event()
    order=[]
    def blocked():
        started.set()
        gate.wait(5)
    def work():
        order.append(identity.owner())
    def submit(name,fn):
        key=identity.current.set(identity.Identity(name,name,"investigator"))
        try:
            return pool.submit(fn)
        finally:
            identity.current.reset(key)
    try:
        submit("alice",blocked)
        assert started.wait(2)
        futures=[submit("alice",work) for _ in range(3)]
        with pytest.raises(HTTPException):
            submit("alice",work)
        futures.append(submit("bob",work))
        cancelled=submit("bob",work)
        assert cancelled.cancel()
        gate.set()
        for f in futures:
            f.result(3)
        assert order==["bob","alice","alice","alice"]
        with pytest.raises(ZeroDivisionError):
            submit("bob",lambda:1/0).result(3)
        assert submit("alice",identity.owner).result(3)=="alice"
    finally:
        gate.set()
        pool.shutdown()


def test_retained_limit_and_dedup_scope(site):
    import json
    base,sign,_=site
    alice,bob=sign("alice"),sign("bob")
    item=original()
    name=next(s.name for s in server.load_app_config().models if not s.is_local)
    gate=threading.Event()
    blocker=server.pool.submit(gate.wait,25)
    created=[]
    def submit(client):
        resp=client.post(base+"/jobs",files={"file":("sample.png",item.original,"image/png")},
                         data={"options":json.dumps({"models":[name]})})
        if resp.ok:
            created.append((client,base+"/jobs/"+resp.json()["id"]))
        return resp
    try:
        for i in range(4):
            assert submit(alice).json()["evidence"]["duplicate"] == (i>0)
        assert submit(alice).status_code==429
        assert not submit(bob).json()["evidence"]["duplicate"]
        for client,path in created:
            assert client.post(path+"/cancel").json()["phase"]=="cancelled"
    finally:
        for client,path in created:
            client.delete(path)
        gate.set()
        blocker.result(5)


def test_login_limit_and_storage(tmp_path,monkeypatch):
    monkeypatch.setenv("JANE_CASE_DB",str(tmp_path/"db"))
    password=secrets.token_urlsafe()
    identity.create("tester","alpha","viewer",password)
    token,_=identity.authenticate("tester",password)
    with identity.database() as db:
        assert db.execute("SELECT digest FROM sessions").fetchone()[0]==identity.digest(token)
        assert db.execute("SELECT verifier FROM users").fetchone()[0]!=password.encode()
    for i in range(11):
        with pytest.raises(HTTPException) as error:
            identity.authenticate("tester","wrong")
        assert error.value.status_code==(401 if i<10 else 429)
