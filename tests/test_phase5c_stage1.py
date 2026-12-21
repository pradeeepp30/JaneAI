"""Only fixture metadata is used for custodian-side allocation tests."""
from hashlib import sha256
import pytest
from research.phase5c.stage1.governance import (
    allocate,disposition,enroll,families,near,staging_path,validate)


def asset(name,**kwargs):
    return dict(id=name,sha256=sha256(name.encode()).hexdigest(),source=name,
                rights="CC0-1.0",kind="source") | kwargs


def test_manifest_invalid_and_duplicate():
    a=asset("a")
    validate([a])
    for items in ([a,a],[a|{"sha256":"0"}],[a|{"kind":"none"}]):
        with pytest.raises(ValueError):validate(items)


def test_transitive_donor_scene_subject():
    a=asset("a",donors=["b"])
    b=asset("b",scene_ids=["s"])
    c=asset("c",scene_ids=["s"],subject_ids=["p"])
    d=asset("d",subject_ids=["p"])
    assert len(set(families([a,b,c,d]).values()))==1
    assert families([a,b,c,d])==families([d,c,b,a])


def test_duplicate_content_and_mask():
    a=asset("a")
    b=asset("b",sha256=a["sha256"])
    c=asset("c",kind="mask",sha256=a["sha256"])
    groups=families([a,b,c])
    assert groups["a"]==groups["b"]!=groups["c"]
    assert near("0","3f") and not near("0","7f") and not near(None,"0")


def test_rights_review_and_rejection():
    a=asset("a")
    approved={"a":dict.fromkeys(["rights","attribution","lineage","historical_screen","training_screen","label","identity"],True)}
    assert disposition(a,approved)=="quarantine"
    approved["a"]["asset_sha256"]=a["sha256"]
    assert disposition(a,approved)=="admitted"
    assert disposition(a|{"rights":"unknown"},approved)=="quarantine"
    assert disposition(a|{"known_overlap":True},approved)=="rejected"
    assert disposition(a|{"rights_denied":True},approved)=="rejected"


def test_spatial_requires_independent_review():
    a=asset("a",kind="mask")
    d=dict.fromkeys("rights attribution lineage historical_screen training_screen label identity aligned_geometry changed_pixel_reference independent_mask_review".split(),True)
    d["asset_sha256"]=a["sha256"]
    assert disposition(a,{"a":d})=="quarantine"
    d["blinded_second_review"]=True
    assert disposition(a,{"a":d})=="admitted"


def observations():
    return [dict(task="integrity",family=str(i),label=l,status="admitted",dataset="fixture",
                 mechanism="fixture",format="JPEG") for i in range(16) for l in ("negative","positive")]


def test_seeded_allocation_and_class_counts():
    rows=observations()
    roles=allocate(rows)
    assert roles==allocate(list(reversed(rows)))
    assert set(roles.values())=={"fit","threshold","validation","final"}
    counts=enroll(rows+rows,roles)
    assert sum(r["unique"] for r in counts.values())==16
    assert all(r["unique"]==r["positive"]==r["negative"] for r in counts.values())


def test_partition_rejects_ineligible_mixed_and_unassigned():
    row=observations()[0]
    with pytest.raises(ValueError):allocate([row|{"status":"quarantine"}])
    with pytest.raises(ValueError):allocate([row,row|{"task":"origin"}])
    with pytest.raises(ValueError):enroll([row],{})


def test_final_path_denied_before_read(tmp_path):
    a={"role":"intake","path":"data/phase5c1/camera/file.raw"}
    assert staging_path(tmp_path,a).name=="file.raw"
    for b in (a|{"role":"final"},a|{"path":"data/phase5c1/../final/image.png"},a|{"role":"validation"}):
        with pytest.raises(PermissionError):staging_path(tmp_path,b)


def test_external_device_stratum_stays_together():
    a,b=(asset(x,external_device_group=["reserved-device"]) for x in ("a","b"))
    assert len(set(families([a,b]).values()))==1


def test_inspected_families_excluded_from_blind_final():
    rows=[r|{"research_team_inspected":True} for r in observations()]
    roles=allocate(rows)
    assert "final" not in roles.values()
    with pytest.raises(ValueError):enroll(rows,dict.fromkeys(roles,"final"))


def test_derived_parent_link_and_known_mask_defect():
    a=asset("source")
    b=asset("derived",parent_digests=[a["sha256"]])
    assert len(set(families([a,b]).values()))==1
    mask=asset("m",kind="mask",mask_eligible=False)
    assert disposition(mask,{})=="quarantine"
