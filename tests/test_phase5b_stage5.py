"""Analytical fixtures. These tests do not estimate detector performance."""
import numpy as np
import pandas as pd
import pytest
from research.phase5b5.calibration import (apply_profile,conformal_q,decision,digest,
    disjoint,fit,predict,upper_bound)
from research.phase5b5.admission import audit
from scripts.phase5b5_study import reliability,metrics


@pytest.mark.parametrize("method",["platt","beta","isotonic","identity","temperature"])
def test_calibrators(method):
    x=np.array([0,.1,.4,.6,.9,1.])
    y=np.array([0,0,1,0,1,1])
    semantics="logit" if method=="temperature" else "forecast"
    a=fit(x,y,method,semantics)
    p=predict(a,x)
    assert np.isfinite(p).all() and min(p)>=0 and max(p)<=1 and min(np.diff(p))>=0
    assert fit(x,y,method,semantics)==a
    if method=="temperature":
        assert a["w"][0]>0
        assert predict(a,[-1e8,1e8]).tolist()==[0,1]


@pytest.mark.parametrize("x,y,s,m",[
    ([0,0,0,0],[0,0,1,1],"forecast","platt"),([0,1,2,3],[0,0,0,0],"logit","platt"),
    ([0,.2,.4,np.nan],[0,0,1,1],"forecast","platt"),([0,.2,.4,1],[0,0,1,1],"bounded_score","temperature"),
    ([0,.2,.4,1],[0,0,np.nan,1],"forecast","platt"),([0,.2,.4,1],[0,0,1,1],"bounded_score","identity")])
def test_refuse_invalid_fits(x,y,s,m):
    with pytest.raises(ValueError):
        fit(x,y,m,s)


def test_bounds_ties_and_abstention():
    assert upper_bound(0,59)<.05<upper_bound(0,58)
    assert upper_bound(0,299)<.01<upper_bound(0,298)
    assert conformal_q([.2]*4)==1
    assert conformal_q([.2]*9)==.2
    assert decision(.8,.2,.8)=="abstain"
    with pytest.raises(ValueError): decision(.5,.8,.2)


def test_metrics():
    g=pd.DataFrame(dict(y=[0,1],forecast=[.25,.75],family=["a","b"]))
    m=metrics(g)
    assert m["brier"]==.0625 and np.isclose(m["nll"],-np.log(.75))
    assert m["ece"]==.25 and sum(b["n"] for b in m["bins"])==2


def test_registry_and_eligibility():
    ctx=dict(task="edit",formats=["PNG"],checkpoint="123")
    s=dict(context=ctx,fit=dict(method="identity",semantics="forecast"),cutoffs=[.25,.75])
    s["id"]=digest(s)
    args=dict(actual_format="PNG",arm="500_png",expected_id=s["id"])
    assert apply_profile(s,ctx,.9,**args)["decision"]=="positive"
    for c,x,extra in [(ctx,None,args),(ctx,np.nan,args),(dict(ctx,checkpoint="456"),.9,args),
                      (ctx,.9,dict(args,actual_format="JPEG")),(ctx,.9,dict(args,expected_id="old"))]:
        assert apply_profile(s,c,x,**extra)["forecast"] is None
    with pytest.raises(ValueError): apply_profile(dict(s,cutoffs=[0,1]),ctx,.9,**args)


def test_governance():
    a=dict(partition="fit",family="a",donor="d",sha256="x",phash="0123",cleared=True,
           donor_reviewed=True,history_screened=True,label_provenance="paired")
    b=dict(a,partition="validation",family="b",sha256="y",phash="fffffff")
    for mutation in [{},{"donor":"other","phash":"0122"},{"donor":"other","family":"a"},{"donor":"other","parent":"x"}]:
        with pytest.raises(ValueError): audit([a,dict(b,**mutation)])
    audit([a,dict(b,donor="new")])
    with pytest.raises(ValueError): disjoint([["a"],["a"]])

