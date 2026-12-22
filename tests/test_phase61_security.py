"""Phase 6 local admission, privacy and archive invariants."""
import asyncio
import json
import os

import pytest
from src.api import case_package, cases, evidence_vault as vault
from src.api.server import app
from src.utils.privacy import safe_error


@pytest.fixture(scope="module", autouse=True)
def session(tmp_path_factory):
    import secrets
    from src.api.identity import create, authenticate
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("JANE_CASE_DB",str(tmp_path_factory.mktemp("session")/"db"))
        password = secrets.token_urlsafe()
        create("tester","legacy","admin",password)
        patch.setenv("TEST_SESSION",authenticate("tester",password)[0])
        yield


def request(path, chunks=(), headers=(), peer="127.0.0.1"):
    events = []
    pending = list(chunks)

    async def receive():
        body = pending.pop(0) if pending else b""
        return {"type":"http.request", "body":body, "more_body":bool(pending)}

    async def send(event):
        events.append(event)

    asyncio.run(app(dict(type="http", method="POST", path=path, scheme="http", query_string=b"",
                         headers=[(b"host", b"localhost:8000"),(b"cookie", b"jane_session="+os.environ["TEST_SESSION"].encode()), *headers], client=(peer, 50),
                         server=("127.0.0.1", 8000), http_version="1.1"), receive, send))
    assert dict(events[0]["headers"])[b"cache-control"] == b"private, no-store"
    return events[0]["status"], b"".join(m.get("body", b"") for m in events)


@pytest.mark.parametrize("header", [(b"origin", b"http://localhost:3001"), (b"origin", b"null"),
                                    (b"host", b"localhost"), (b"sec-fetch-site", b"cross-site")])
def test_browser_boundary(header):
    assert request("/cases", headers=[header])[0] == 403


def test_stream_and_validation_privacy():
    headers = [(b"content-type", b"application/json")]
    assert request("/cases", [b"a"*200000, b"b"*70000], headers)[0] == 413
    assert request("/cases", headers=[(b"content-length", b"300000")])[0] == 413
    assert request("/jobs", headers=[(b"content-length", b"999999999"), (b"content-type", b"multipart/form-data")])[0] == 413
    assert request("/cases", peer="192.0.2.1")[0] == 403
    status, body = request("/cases", [b'{"title":{"private-note":1}}'], headers)
    assert status == 422 and b"private-note" not in body


@pytest.mark.parametrize("data", [b'{"x":2,"x":3}', b'{"x":NaN}', b'[]', b'['*1200])
def test_archive_rejection(data):
    assert request("/cases/import", [data])[0] == 422


def test_vault_alias(tmp_path, monkeypatch):
    monkeypatch.setenv("JANE_VAULT_DIR", str(tmp_path))
    target = tmp_path / "file"
    target.write_bytes(b"local")
    os.link(target, tmp_path / ("a"*64))
    with pytest.raises(ValueError):
        vault.asset_path("a"*64)


def test_archive_preflight(tmp_path, monkeypatch):
    monkeypatch.setenv("JANE_CASE_DB", str(tmp_path / "db"))
    identifier = cases.create("Review")["case_id"]
    package = json.loads(case_package.export(identifier))
    body = package["body"]
    body["runs"].append({"id":"f"*32,"evidence_id":"f"*32})
    package["sha256"] = case_package.package_hash(body)
    with pytest.raises(ValueError, match="missing evidence"):
        case_package.verify(package)


def test_diagnostics():
    message = safe_error("https://me:secret@localhost/a?q=hidden\npassword=private C:\\Users\\name\\file")
    assert all(s not in message for s in ("secret", "hidden", "private", "name", "\n"))


def test_array_format_and_size():
    import io
    import numpy as np
    buf = io.BytesIO()
    np.save(buf, np.ones((3, 2), dtype=np.float32), allow_pickle=False)
    raw = buf.getvalue()
    case_package.validate_array(raw, [3, 2])
    for data, shape in ((raw, [2, 3]), (raw[:-1], [3, 2]), (b"invalid", [])):
        with pytest.raises(ValueError):
            case_package.validate_array(data, shape)


def test_no_promotion_before_receipt_check(tmp_path, monkeypatch):
    import io
    from PIL import Image
    from src.data.ingestion import Evidence
    monkeypatch.setenv("JANE_CASE_DB", str(tmp_path / "db"))
    monkeypatch.setenv("JANE_VAULT_DIR", str(tmp_path / "source"))
    identifier = cases.create("Review")["case_id"]
    image = io.BytesIO()
    Image.new("RGB", (64, 64)).save(image, "PNG")
    with cases.database() as db:
        vault.store_evidence(db, identifier, Evidence.ingest(image.getvalue(), "image.png"))
    package = json.loads(case_package.export(identifier))
    row = package["body"]["evidence"][0]
    row["details"] = row["details"].replace("image.png", "other.png")
    package["sha256"] = case_package.package_hash(package["body"])
    monkeypatch.setenv("JANE_CASE_DB", str(tmp_path / "new-db"))
    monkeypatch.setenv("JANE_VAULT_DIR", str(tmp_path / "dest"))
    with pytest.raises(ValueError, match="receipt"):
        case_package.restore(package)
    assert not vault.root().exists() and not cases.database_path().exists()
