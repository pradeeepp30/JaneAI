"""No CUDA, model loading, account stores or dataset reads."""
import copy
import json
from scripts.audit644 import BASE, LIMIT, audit, gate
from scripts.thermal644 import thermal_state


def test_contract():
    ref=json.loads((BASE/"phase64/native-cuda.json").read_text())["deep"]
    a=copy.deepcopy(ref)
    a["local"]["score"]=0
    b=copy.deepcopy(a)
    b["local"]["score"]=LIMIT
    assert gate(a,b)["status"]=="PASS"
    b["local"]["score"]=LIMIT+1e-12
    assert gate(a,b)["status"]=="FAIL"
    for status,value in [("failed",None),("completed",None),("completed",float("nan"))]:
        b=copy.deepcopy(a)
        b["detectors"]["TruFor"]=[status,value]
        assert gate(a,b)["status"]=="FAIL"
    b=copy.deepcopy(a)
    b["local"]["review_required"]=True
    assert gate(a,b)["status"]=="FAIL"
    del b["detectors"]["CAT-Net v2"]
    assert not gate(a,b)["eligibility"]


def test_replay():
    data=audit()
    assert all(x["status"]=="FAIL" and x["eligibility"] and x["decisions"]
               for pair in data["deep"].values() for x in pair)
    assert sum(x["delta"]["fusion"]>LIMIT for x in data["local"])==6
    assert all(x["same_review"] and not x["within_limit"] for x in data["local"])
    assert not data["standard_linux_complete"]
    assert data["efficient_matches_native"]
    assert data["opensdi_no_reduction_vs_native"]["different"]==211178


def test_thermal_hold():
    assert thermal_state([40]*20)=="BLOCKED"
    for readings in ([],[None],[float("nan")],[86],[82]):
        assert thermal_state(readings,cooling_confirmed=True,running=True)=="STOP"
    assert thermal_state([60]*15,cooling_confirmed=True)=="WAIT"
    assert thermal_state([70]*16,cooling_confirmed=True)=="ELIGIBLE"
    assert thermal_state([70]*15+[71],cooling_confirmed=True)=="WAIT"
