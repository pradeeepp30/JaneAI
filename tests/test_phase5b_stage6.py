from dataclasses import replace
from functools import partial
import pytest
from streamlit.testing.v1 import AppTest
from research.phase5b6.routing import Input, HEADS, Settings, eligibility, route, task_evidence
from research.phase5b6.spatial import select
from research.phase5b6.study import Study, OUT, read
from research.phase5b5.calibration import disjoint


@pytest.fixture(scope="module")
def study():
    return Study()


def test_order_and_future_score_isolation(study):
    for r in study.records:
        seen=[]
        def reveal(h):
            assert h not in seen
            seen.append(h)
            if len(seen)==1:
                assert h=="trufor"
            return r["scores"][h]
        t=study.replay(r,"dual",reveal)
        assert seen==[a["head"] for a in t["actions"]]
        assert all(a["prior"]==seen[:i] for i,a in enumerate(t["actions"]))
        if len(seen)==1:
            assert t["states"][0]["decision"]!="abstain"
        else:
            assert t["states"][0]["decision"]=="abstain"
        assert t["final"]==study.replay(r,"dual")["final"]


@pytest.mark.parametrize("fault",[None,float("nan"),"exception"])
def test_failed_specialist_keeps_evidence(study,fault):
    row=study.records[0]
    def reveal(h):
        if h=="trufor":
            return row["scores"][h]
        if fault=="exception":
            raise RuntimeError("CUDA out of memory")
        return fault
    t=study.replay(row,"always_two",reveal)
    assert t["final"]=="inconclusive"
    assert t["actions"][0]["status"]=="completed"
    assert t["actions"][-1]["status"]=="attempted"


def test_budget_cancel_and_missing(study):
    row=study.records[0]
    c,k,_=study.case(row)
    args=(c,"budget",row["scores"].get,partial(study.assess,c,k),study.costs)
    assert route(*args,cancelled=lambda:True)["actions"]==[]
    t=route(*args,settings=Settings(budget_s=0))
    assert t["estimated_s"]==0 and "budget exhausted" in t["reason"]
    assert study.replay(row,"dual",available=[])["final"]=="unsupported"
    assert study.replay(row,"always_two")["estimated_s"]==sum(study.costs[h] for h in HEADS[:2])


def test_eligibility_and_separate_tasks():
    c=Input("a","spatial","JPEG",(500,500),"500_jpeg",frozenset(["catnet","face_classifier","credential_verifier"]))
    assert eligibility(c,"catnet")
    assert eligibility(replace(c,jpeg_coefficients=True),"catnet") is None
    assert eligibility(replace(c,fmt="PNG",jpeg_coefficients=True),"catnet")
    f=replace(c,task="facial_integrity")
    assert task_evidence(f,lambda _:pytest.fail())["final"]=="unsupported"
    assert task_evidence(replace(f,face=True),lambda _:0.02)["final"]=="inconclusive"
    p=task_evidence(replace(c,task="provenance"),lambda _:{"verification_status":"absent"})
    assert p["evidence"]["verification_status"]=="absent" and p["final"]=="inconclusive"
    assert eligibility(replace(c,task="origin"),"trufor")


def test_invalid_profile_and_partitions(study,monkeypatch):
    row=study.records[0]
    c,k,_=study.case(row)
    profile=study.profiles[k,"trufor","pooled"]
    monkeypatch.setitem(profile,"id","corrupt")
    assert study.replay(row,"dual")["final"]=="inconclusive"
    for f in study.folds:
        disjoint(f.values())
    assert eligibility(replace(c,size=(125,125)),"trufor")
    with pytest.raises(ValueError,match="outside registered"):
        study.assess(replace(c,key="unseen"),k,"trufor","pooled",{"trufor":.5})


def test_spatial_and_parity():
    assert select("JPEG",.1,"selective",False) is None
    assert select("PNG",.001,"selective",False)=="full"
    assert select("PNG",.1,"selective",False)=="scale_intersection"
    focus=[r for r in read(OUT/"spatial-traces.json") if r["policy"]=="focus"]
    assert len(focus)==12 and all(0<r["fine_coverage"]<r["full_coverage"] for r in focus)
    runs=read(OUT/"genuine.json")
    assert len(runs)==12 and all(r["matched"] and r["raw_max_delta"]<1e-5 for r in runs)


def test_sealed_replay():
    from research.phase5b6.verify import verify
    verify()


def test_research_viewer():
    app=AppTest.from_file(str(OUT.parent/"viewer.py")).run(timeout=40)
    assert not app.exception and app.json
    app.selectbox[0].select("Spatial localization").run()
    assert not app.exception and app.json
    app.selectbox[0].select("GPU measurements").run()
    assert not app.exception and len(app.dataframe[0].value)==12
