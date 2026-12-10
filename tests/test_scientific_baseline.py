"""Research protocol unit tests. All numeric examples here are analytical fixtures."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts import phase5_manifest as manifest
from scripts.phase5_run import transformed
from scripts.phase5_run import record_digest,verify_resume
from scripts.scientific_archive import family_interval,holm
from scripts.summarize_scientific import calibration,classify,extract,summarize


@pytest.fixture
def sample(tmp_path,monkeypatch):
    monkeypatch.setattr(manifest,"ROOT",tmp_path)
    monkeypatch.setattr(manifest,"DATA",tmp_path)
    path=tmp_path/"sample.png"
    Image.new("RGB",(14,10)).save(path)
    return dict(id="a",path=path.name,mask=None,sha256=manifest.digest(path),format="PNG",task="A",
                label=1,family="family",dimensions=[14,10],split="development")


def test_split_and_hash(sample):
    assert manifest.validate([sample])["unknown_families"]==0
    with pytest.raises(ValueError,match="Cross-split"):
        manifest.validate([sample,dict(sample,id="b",split="validation")])
    with pytest.raises(ValueError,match="digest"):
        manifest.validate([dict(sample,sha256="0"*64)])


def test_mask_geometry(sample,tmp_path):
    path=tmp_path/"mask.png"
    Image.new("L",(1,1)).save(path)
    with pytest.raises(ValueError,match="Mask geometry"):
        manifest.validate([dict(sample,mask=path.name,mask_sha256=manifest.digest(path))])
    with pytest.raises(ValueError,match="out-of-scope"):
        manifest.validate([dict(sample,path="../x")])


def test_unknown_family(sample):
    with pytest.raises(ValueError,match="Unknown source"):
        manifest.validate([dict(sample,family=None,split="validation")])


def test_denominators():
    rows=[dict(label=y,score=s,pred=p,status=k) for y,s,p,k in
          [(1,.9,1,"accepted"),(0,.2,0,"accepted"),(1,.6,None,"abstained"),
           (0,None,None,"unsupported"),(1,None,None,"failed")]]
    d,c=classify(rows)
    assert (d["requested"],d["eligible"],d["accepted"],d["failed"],d["abstained"])==(5,4,2,1,1)
    assert d["correct_per_eligible"]==d["coverage"]==.5
    assert d["auroc"]==d["auprc"]==1 and c["recall"]
    assert classify([rows[0]])[0]["auroc"] is None


def test_cached_research_record_checks_payload_and_manifest(sample):
    record=dict(experiment="e",sample=sample["id"],task=sample["task"],cohort="fixture",label=1,
                family=sample["family"],variant="original",transformed_sha256=sample["sha256"],
                status="completed",detectors=[],score=.7)
    source={**sample,"cohort":"fixture"}
    record["record_sha256"]=record_digest(record)
    verify_resume(record,source,"original","e")
    for bad in (dict(record,score=.2),dict(record,record_sha256=None),dict(record,status="running")):
        with pytest.raises(ValueError,match="Invalid cached"):
            verify_resume(bad,source,"original","e")
    with pytest.raises(ValueError,match="Invalid cached"):
        verify_resume(record,dict(source,label=0),"original","e")


def test_probability_and_intervals():
    c=calibration([0,1],[.2,.8])
    assert c["ece"]==pytest.approx(.2) and c["brier"]==pytest.approx(.04)
    assert family_interval([0]) is None
    assert family_interval([.3,.3])==pytest.approx([.3,.3])
    assert holm([.01,.04,.03])==pytest.approx([.03,.06,.06])


def test_derived_images(sample,tmp_path):
    content=(tmp_path/sample["path"]).read_bytes()
    for v in ["half","center80","blur1","brightness110","color90","jpeg50","rgb_png"]:
        first,ext=transformed(content,v,"PNG")
        assert first==transformed(content,v,"PNG")[0]
        if v=="half":
            assert Image.open(io.BytesIO(first)).size==(7,5)
    assert hashlib.sha256(content).hexdigest()==sample["sha256"]


def test_missing_task_policy():
    row=dict(task="B",sample="s",family=None,cohort="c",variant="original",label=1,status="failed",
             local={},assessment=None,detectors=[])
    policy=list(extract(row,{}))[0]
    assert policy["pred"] is None and policy["status"]=="failed"


def test_missing_experiment_row(tmp_path):
    import scripts.phase5_manifest as pm
    folder=tmp_path/"experiment"
    folder.mkdir()
    config={"config/local_edits.json":pm.digest(Path("config/local_edits.json"))}
    spec=dict(manifest=[dict(id="id",task="A")],variants=["original"],config=config,options={"A":{"threshold":.5}})
    (folder/"experiment.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError,match="incomplete"):
        summarize(folder)


def test_benchmark_endpoint_reads_only_completed_summary(tmp_path,monkeypatch):
    import src.api.investigations as api
    monkeypatch.setattr(api,"PROJECT_ROOT",tmp_path)
    base=tmp_path/"results/phase5a"/("1"*64)
    base.mkdir(parents=True)
    assert "Scientific development experiments" not in api.benchmarks()["reports"]
    obj=dict(id=base.name,rows=[],samples=0,worker_runs=0,boundary="unit fixture")
    (base/"summary.json").write_text(json.dumps(obj))
    assert api.benchmarks()["reports"]["Scientific development experiments"]==[obj]
