import numpy as np
import pandas as pd
import pytest
from research.phase5b7.evidence import OUT,read,eligible,frontier,require_match,audit_allocation
from research.phase5b7.freeze import freeze,guard,decisions,screens
from research.phase5b7.registry import registry
from research.phase5b7.verify import verify
from research.phase5b7.weights import verify_weight
from research.phase5b7.precision import fixed_policy_power


def test_registry_and_protocol_identity():
    records=registry()
    ids={r["id"] for r in records}
    assert len(ids)==len(records) and ids==set(decisions())
    assert all(set(r["models"])==set(r["pins"]) for r in records)
    a,b=[next(r for r in records if r["id"]==k) for k in ("integrity/stage2_two_plus_jpeg","integrity/always_two")]
    assert a["cohort"]!=b["cohort"] and a["operating_rule"]!=b["operating_rule"]


def test_scope_and_missing_evidence():
    r=next(r for r in registry() if r["id"]=="jpeg/cand_c_high_only")
    assert guard(r,"jpeg","PNG",True,original_dct=True)=="unsupported"
    assert guard(r,"jpeg","JPEG",True)=="unsupported"
    assert guard(r,"jpeg","JPEG",False,original_dct=True)=="inconclusive"
    assert guard(r,"origin","JPEG",True,original_dct=True)=="unsupported"
    face=next(r for r in registry() if r["id"]=="face/frozen")
    assert guard(face,"face","JPEG",True)=="unsupported"


def test_match_requires_identical_labels_and_assets():
    a=pd.DataFrame({"key":["one","two"],"label":[0,1]})
    require_match(a,a.iloc[::-1],["key","label"])
    for bad in (a.iloc[:1],a.assign(label=[1,0]),pd.concat([a,a]),a.assign(key=[None,"two"])):
        with pytest.raises(ValueError):require_match(a,bad,["key","label"])


def test_budget_and_frontier():
    assert eligible(.02,.02,True) and not eligible(.02001,.02,True)
    assert not eligible(np.nan,.05,True) and not eligible(0,.05,False)
    assert frontier([[1,1],[2,2],[3,0],[np.nan,4],[2,2]])==[False,True,True,False,True]
    assert not next(r for r in screens() if r["track"]=="integrity" and r["ceiling"]==.02)["eligible"]


def test_family_isolation_and_missing_lineage():
    records=[dict(role=k,source=k,donors=[],sha256=k) for k in ("fit","threshold","validation","final")]
    audit_allocation(records)
    for patch in (dict(donors=["fit"]),dict(donors=None),dict(sha256="fit"),dict(source="fit")):
        with pytest.raises(ValueError):audit_allocation(records[:-1]+[dict(records[-1],**patch)])


def test_weights_and_unfitted_freeze(tmp_path):
    p=tmp_path/"weights";p.write_bytes(b"changed")
    with pytest.raises(ValueError):verify_weight(p,"0"*64)
    spec=freeze()
    assert spec==read(OUT/"architecture.json") and spec["independent_fit"] is None
    assert spec["numerical_thresholds"] is None and not spec["final_access"]


def test_precision_and_sealed_package():
    assert fixed_policy_power(.05,.01)["n"]==153
    verify()
