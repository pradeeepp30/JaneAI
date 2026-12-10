"""Small mathematical fixtures for the research implementation."""
import io
import numpy as np
import pytest
from PIL import Image
from research.phase5b3.spatial_fusion import (SpatialEvidenceRecord, align_binary_mask,
    align_continuous_map, compute_spatial_metrics, paired_family_bootstrap,
    read_oriented_image, run_spatial_policy)
from scripts.phase5b3_evaluate import prepare
from scripts.phase5b3_maps import checked


def record(name, field, rel=None, status="completed"):
    return SpatialEvidenceRecord(name,"source",name,"rev","weights",(12,8),(12,8),
        (12,8),(12,8),field,"response",reliability=rel,status=status)


def test_oriented_and_interpolated_geometry():
    im=Image.new("RGB",(12,8))
    exif=im.getexif()
    exif[274]=6
    buf=io.BytesIO()
    im.save(buf,"JPEG",exif=exif)
    buf.seek(0)
    _,encoded,display,orientation=read_oriented_image(buf)
    assert (encoded,display,orientation)==((12,8),(8,12),6)
    ramp=np.array([[0,1]],np.float32)
    assert 0 < align_continuous_map(ramp,(3,1))[0,1] < 1
    assert align_binary_mask(ramp,(3,1)).tolist()==[[False,False,True]]


def test_missing_and_strong_single_thresholds():
    field=np.zeros((8,12),np.float32)
    field[:4,:10]=.88
    records={"trufor":record("trufor",field),"catnet":record("catnet",None,status="unsupported_format")}
    for name in ["intersection","cand_b_rel_gate","catnet"]:
        assert run_spatial_policy(name,records,(12,8))["mask"] is None
    assert run_spatial_policy("cand_c_peak_compact",records,(12,8))["mask"].sum()==40
    assert not run_spatial_policy("cand_c_high_only",records,(12,8))["mask"].any()
    assert run_spatial_policy("union",{},(12,8))["mask"] is None


def test_directional_overlap_and_pruning():
    a=np.zeros((8,12),np.float32)
    b=a.copy()
    a[1:5,1:5]=1
    b[2:4,2:4]=1
    b[7,11]=1
    rec={"trufor":record("trufor",a,a), "catnet":record("catnet",b)}
    pre,_=prepare(rec,(12,8),8)
    edge=next(e for e in pre["graph"]["edges"] if e["intersection_pixels"])
    assert edge["symmetric_overlap"]==1
    assert sorted([edge["directional_support_ab"],edge["directional_support_ba"]])==[.25,1.]
    res=run_spatial_policy("cand_a_sym20",rec,(12,8),precomputed=pre)
    assert res["mask"].sum()==16 and not res["mask"][7,11]
    refined=run_spatial_policy("cand_d_support_dilate",rec,(12,8))
    assert not np.any(refined["mask"] & ~(a.astype(bool)|b.astype(bool)))
    rec["catnet"].source_digest="other"
    with pytest.raises(ValueError,match="source"):
        run_spatial_policy("union",rec,(12,8))


def test_metrics_intervals_and_digests(tmp_path):
    a=np.eye(8,dtype=bool)
    assert compute_spatial_metrics(a,a)["iou"]==1
    assert compute_spatial_metrics(a,~(a|True))["iou"] is None
    assert paired_family_bootstrap([1,2],[0,1])["ci_low"]==1
    p=tmp_path/"cache"
    p.write_bytes(b"invalid")
    with pytest.raises(ValueError,match="Digest"):
        checked(p,"wrong")
    with pytest.raises(ValueError,match="size"):
        record("trufor",np.ones((12,8)))

def test_no_reliability_substitution_and_native_validation():
    field=np.ones((8,12),np.float32)
    streams={k:record(k,field) for k in ["trufor","catnet"]}
    for name in ["cand_b_rel_weighted","cand_b_rel_gate","reliability_rank"]:
        assert run_spatial_policy(name,streams,(12,8))["mask"] is None
    with pytest.raises(ValueError,match="finite"):
        record("trufor",field*np.nan)
    with pytest.raises(ValueError,match="bounds"):
        record("trufor",field*2)


def test_no_painted_gap_or_transitive_region_growth():
    left=np.zeros((8,12),np.float32)
    right=left.copy()
    left[1:4,1:4]=1
    right[1:4,5:8]=1
    streams={"trufor":record("trufor",left),"catnet":record("catnet",right)}
    for policy in ["cand_a_sym20","cand_c_high_only","cand_d_open_fill","cand_d_support_dilate"]:
        assert not run_spatial_policy(policy,streams,(12,8))["mask"].any()


def test_one_stream_binary_policy_has_no_continuous_ranking():
    field=np.ones((8,12),np.float32)
    result=run_spatial_policy("cand_c_high_only",{"trufor":record("trufor",field)},(12,8))
    assert result["continuous"] is None and result["selected_single"]==["trufor:1"]


def test_graph_node_cap_and_connectivity():
    from research.phase5b3.spatial_fusion import build_region_evidence_graph,extract_region_components
    arr=np.eye(8,dtype=np.float32)
    def nodes(conn):
        return extract_region_components(arr.astype(bool),arr,detector_id="x",source_digest="x",
                                         native_output_size=(8,8),connectivity=conn)
    comps, labels=nodes(4)
    assert len(nodes(8)[0])==1 and len(comps)==8
    graph=build_region_evidence_graph({"x":comps},{"x":labels},(8,8),max_components_per_detector=3)
    assert graph["node_count"]==3 and graph["edges"]==[]
