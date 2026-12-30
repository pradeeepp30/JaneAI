"""CPU-only unit checks for the experimental stage. No simulated detector scores."""
import io
import json

import numpy as np
import pytest
from PIL import Image
from scripts.phase5b_controls import encode,sha,validate_partitions
from scripts.phase5b_review import read_mask
from scripts.phase5b_spatial import policies,score
from scripts import phase5b_review


def png(array):
    dst=io.BytesIO()
    Image.fromarray(array).save(dst, format="PNG")
    return dst.getvalue()


def test_matched_encoding_is_deterministic_and_preserves_original():
    data=png(np.arange(64,dtype="uint8").reshape(8,8))
    with Image.open(io.BytesIO(data)) as image:
        before=image.tobytes()
        a=encode(image,16,"JPEG")
        assert a==encode(image,16,"JPEG")
        assert image.tobytes()==before
    with Image.open(io.BytesIO(a)) as im:
        assert im.mode=="RGB" and im.size==(16,16)
        assert not im.getexif()


@pytest.mark.parametrize("key",["family","sha256","parent"])
def test_family_digest_and_parent_cannot_cross_partitions(key):
    row=dict(family="f",sha256="a",parent="b",split="development")
    other=dict(family="g",sha256="x",parent="y",split="validation")
    other[key]=row[key]
    with pytest.raises(ValueError): validate_partitions([row,other])


def test_mask_geometry_and_ignore_codes():
    data=png(np.array([[0,127,255]],dtype="uint8"))
    assert read_mask(data,(3,1)).tolist()==[[0,127,255]]
    with pytest.raises(ValueError): read_mask(data,(1,3))
    with pytest.raises(ValueError): read_mask(png(np.array([[8]],dtype="uint8")),(1,1))


def test_consensus_and_false_region_counts():
    t=np.array([[1,1,0],[0,0,0],[0,0,1]],dtype="float32")
    c=np.array([[0,1,0],[0,0,0],[0,0,0]],dtype="float32")
    result=dict(policies(t,c,None))
    assert "reliability_rank" not in result
    assert result["supported_components"].sum()==2
    assert np.array_equal(result["intersection"],c.astype(bool))
    assert score(result["union"],c.astype(bool))["false_regions"]==1
    assert score(result["intersection"],c.astype(bool))["iou"]==1
    assert score(c.astype(bool),np.zeros_like(c,bool))["iou"] is None


def test_review_disagreement_excluded(tmp_path,monkeypatch):
    monkeypatch.setattr(phase5b_review,"OUT",tmp_path/"out")
    monkeypatch.setattr(phase5b_review,"ROOT",tmp_path)
    monkeypatch.setattr(phase5b_review,"DEST",tmp_path)
    assets={name:dict(sha256=name,width=3,height=1) for name in ("source","edit","edit_request_mask")}
    original=png(np.array([[12,14,17]],dtype="uint8"))
    (tmp_path/"edit.png").write_bytes(original)
    assets["edit"].update(sha256=sha(original),path="edit.png")
    (tmp_path/"manifest.json").write_text(json.dumps(dict(families=[dict(family="coco:1",assets=assets)])))
    path=tmp_path/"pixels.png"
    path.write_bytes(png(np.array([[255,255,0]],dtype="uint8")))
    assert "Awaiting" in phase5b_review.review("coco:1","one",path,"aligned")
    with pytest.raises(ValueError):phase5b_review.review("coco:1","one",path,"aligned")
    path.write_bytes(png(np.array([[255,0,0]],dtype="uint8")))
    assert phase5b_review.review("coco:1","two",path,"aligned")=="Reference recorded"
    ref=json.loads(next(tmp_path.rglob("reference.record")).read_text())
    assert ref["ignored_pixels"]==1 and ref["status"]=="consensus_pending_review"
    assert sha((tmp_path/ref["path"]).read_bytes())==ref["sha256"]
    with pytest.raises(ValueError):
        phase5b_review.approve("coco:1","one","reviewed")
    phase5b_review.approve("coco:1","three","independent drawings, registered")
    assert json.loads(next(tmp_path.rglob("approval.record")).read_text())["status"]=="verified_reference"

def test_completed_worker_cache_resume_and_corruption(tmp_path,monkeypatch):
    from scripts import phase5b_controls as subject
    source=subject.OUT
    fixture=source/"worker/coco-140513-source-native.json"
    if not fixture.exists():
        pytest.skip("Real development worker record unavailable")
    controls=(source/"controls.json").read_bytes()
    row=next(r for r in json.loads(controls)["rows"] if r["family"]=="coco:140513" and r["role"]=="source" and r["arm"]=="native")
    dest=tmp_path/"worker"/fixture.name
    dest.parent.mkdir()
    dest.write_bytes(fixture.read_bytes())
    (tmp_path/"controls.json").write_bytes(controls)
    monkeypatch.setattr(subject,"OUT",tmp_path)
    when=dest.stat().st_mtime_ns
    # The pre-hardening fixture pins all src files, including HTTP-only code.
    # Prove rejection under today's source, then exercise genuine cached resume
    # against the original byte-verified source in a disposable directory.
    import subprocess
    from scripts.phase5_run import record_digest
    archived = json.loads(dest.read_text())
    assert archived["record_sha256"] == record_digest(archived)
    with pytest.raises(ValueError, match="Incompatible cache"):
        subject.benchmark([row])
    frozen = tmp_path / "frozen"
    revision = "660f26243ee457c0c41a7e7967bac7a09499cefd"
    spec = json.loads((source / "worker-spec.json").read_text())
    for name, digest in spec["files"].items():
        data = (subject.ROOT / name).read_bytes()
        if sha(data) != digest:
            data = subprocess.check_output(["git", "show", f"{revision}:{name}"])
            if sha(data) != digest:
                data = data.replace(b"\n", b"\r\n")
        assert sha(data) == digest, name
        target = frozen / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    monkeypatch.setattr(subject, "ROOT", frozen)
    monkeypatch.setattr(subject, "__file__", str(frozen / "scripts/phase5b_controls.py"))
    subject.benchmark([row])
    assert dest.stat().st_mtime_ns==when
    saved=json.loads(dest.read_text())
    saved["local"]["score"]=-9
    dest.write_text(json.dumps(saved))
    with pytest.raises(ValueError,match="Incompatible cache"):
        subject.benchmark([row])

def test_historical_and_cross_partition_perceptual_quarantine():
    from scripts.phase5b_governance import admit
    a=dict(family="a",sha256="first",parent="parent-a",phash=0,split="development")
    b=dict(family="b",sha256="second",parent="parent-b",phash=3,split="validation",clearance="cleared")
    with pytest.raises(ValueError,match="perceptual"):admit([a,b],[])
    with pytest.raises(ValueError,match="perceptual"):admit([b],[a])
    b.update(phash=(1<<64)-1,parent="first")
    with pytest.raises(ValueError,match="Consumed"):admit([b],[a])
    b.update(parent="fresh",clearance="pending")
    with pytest.raises(ValueError,match="uncleared"):admit([b],[])
