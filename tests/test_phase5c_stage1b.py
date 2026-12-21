"""CPU-only tests for the nonfinal intake and native-mask audit."""
import numpy as np
import pytest
from research.phase5c.stage1b import acquire,collect,study
from research.phase5c.stage1b.credit import short_id


def test_native_copy_support():
    a=np.arange(300,dtype="uint8").reshape(10,10,3)
    edit,mask=collect.copied(a,(0,0,2,2),(5,5))
    changed=np.any(collect.pixels(edit)!=a,axis=2)
    assert changed.sum()==4
    assert np.array_equal(collect.pixels(mask)[:,:,0]>0,changed)


@pytest.mark.parametrize("rectangle,dest",[((0,0,3,2),(9,0)),((0,0,0,1),(0,0)),((0,0,1,1),(0,0))])
def test_invalid_or_empty_edit(rectangle,dest):
    with pytest.raises(ValueError):collect.copied(np.zeros((10,10,3),"uint8"),rectangle,dest)


def test_final_and_path_restrictions(tmp_path,monkeypatch):
    monkeypatch.setattr(collect,"INBOX",tmp_path)
    with pytest.raises(PermissionError):collect.record({"role":"final"})
    with pytest.raises(ValueError):collect.inbox_bytes("../final.jpg")
    with pytest.raises(PermissionError):study.asset_path({"path":"data/final/image.png","sha256":"x"})


def test_capture_record_and_retry(tmp_path,monkeypatch):
    monkeypatch.setattr(collect,"INBOX",tmp_path)
    monkeypatch.setattr(collect,"DOSSIERS",tmp_path/"dossiers")
    monkeypatch.setattr(acquire,"BASE",tmp_path/"expanded")
    monkeypatch.setattr(acquire,"ROOT",tmp_path)
    (tmp_path/"sample.png").write_bytes(collect.png(np.arange(300,dtype="uint8").reshape(10,10,3)))
    (tmp_path/"rights.txt").write_text("test-only rights evidence")
    form=dict(role="nonfinal-intake",capture_id="fixture",scene_id="test-scene",device_id="test-device",
              operator_id="test",captured_at="test",rights="fixture",consent_file="rights.txt",original_file="sample.png",
              camera_model="fixture",processing_history="fixture",subject_scope="fixture")
    path=collect.record(form)
    assert collect.record(form)==path
    assert acquire.read(path)["status"]=="quarantine"
    with pytest.raises(FileExistsError):collect.record(form|{"scene_id":"other"})
    with pytest.raises(ValueError):collect.record(form|{"operation":"external-ai"})


def test_public_photo_short_id():
    assert short_id(58)=="21"
    assert short_id(1)=="2"


def test_pinned_expansion_family_count():
    from research.phase5c.stage1.governance import families,enroll
    rows=acquire.read(study.PRIOR/"assets.json")+acquire.read(acquire.OUT/"assets.json")
    dashboard=acquire.read(acquire.OUT/"dashboard.json")
    assert len(set(families(rows).values()))==dashboard["provisional_components"]
    assert dashboard["local_integrity"]==enroll([],{})
    assert all(r["training_membership"]=="unknown" for r in rows)
