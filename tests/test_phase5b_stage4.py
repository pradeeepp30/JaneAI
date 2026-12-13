"""Synthetic geometry and policy fixtures, independent of scientific evaluation."""
import numpy as np
import pytest
from research.phase5b4.geometry import windows,restore,mosaic,focused
from research.phase5b4.policies import regions
from scripts.phase5b4_inputs import OUT,read
from scripts.phase5b4_run import cancelled,canonical,requests_for


@pytest.mark.parametrize("method",["uniform","hann","maximum"])
def test_exact_gradient_and_constant(method):
    y,x=np.indices((103,137))
    ramp=((x+y)/240).astype("float32")
    boxes=windows((137,103),50,.25)
    for field in (ramp,np.ones_like(ramp)):
        result,count,_=mosaic((137,103),[(b,field[b[1]:b[3],b[0]:b[2]]) for b in boxes],method)
        assert count.min()==1 and count.max()>1
        np.testing.assert_allclose(result,field,atol=1e-6)


def test_uncovered_is_unknown_and_native_source_unchanged():
    field=np.array([[0.,1.],[.3,.4]],np.float32)
    copy=field.copy()
    result,count,_=mosaic((16,16),[((2,3,6,7),field)])
    assert np.isnan(result[count==0]).all() and np.isfinite(result[count>0]).all()
    np.testing.assert_array_equal(field,copy)
    assert np.isnan(mosaic((2,2),[])[0]).all()
    with pytest.raises(ValueError):
        restore(np.array([[np.inf]]),(3,3))


@pytest.mark.parametrize("size,side,overlap",[((0,10),4,.25),((10,10),0,0),((100,100),3,0),((4,4),4,1)])
def test_invalid_geometry_or_admission(size,side,overlap):
    with pytest.raises(ValueError):
        windows(size,side,overlap)


def test_no_out_of_bounds_and_focus_uses_observable_field():
    with pytest.raises(ValueError):
        mosaic((10,10),[((-1,0,1,2),np.ones((2,2)))])
    coarse=np.zeros((10,12))
    coarse[:,6:]=.8
    assert focused([(0,0,6,10),(6,0,12,10)],coarse)==1


def test_fine_rescue_with_missing_or_low_reliability():
    reg=read(OUT/"registry.json")
    f=np.zeros((32,32),np.float32)
    fine=f.copy()
    fine[8:12,8:12]=.95
    seam=np.zeros_like(f,dtype=bool)
    masks,nodes=regions(f,fine,seam,reg,f,None)
    assert masks["rescue_no_reliability"].sum()==16 and not masks["rescue"].any()
    assert not masks["scale_support"].any() and "rescue_cross_detector" not in masks
    assert nodes[0]["coarse_overlap"]==0
    assert regions(f,fine,~seam,reg,None,fine)[0]["rescue"].sum()==0
    assert regions(f,fine,seam,reg,None,fine)[0]["rescue_cross_detector"].sum()==16


def test_cancel_and_cache_identity(monkeypatch,tmp_path):
    from scripts import phase5b4_run as runner
    monkeypatch.setattr(runner,"CACHE",tmp_path)
    cancelled()
    (tmp_path/"CANCEL").touch()
    with pytest.raises(InterruptedError):
        cancelled()
    assert canonical({"key":"x","box":[0,0,1,1]})!=canonical({"key":"y","box":[0,0,1,1]})
    assert list(requests_for("catnet",(64,64),"PNG",False,False,{}))==[("cat_full",(0,0,64,64))]

