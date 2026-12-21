"""Replay new public acquisitions against the sealed Stage 1 screen."""
import re
from collections import Counter
from itertools import combinations

import numpy as np
from PIL import Image

from research.phase5c.stage1.acquire import OUT as PRIOR
from research.phase5c.stage1.governance import disposition,enroll,families,near,validate
from research.phase5c.stage1.inventory import history,inspect
from .acquire import BASE,OUT,ROOT,keep,read,save,sha
from .collect import copied,pixels


def asset_path(ref):
    p=(ROOT/ref["path"]).resolve()
    if p.parent not in ((BASE/"members").resolve(),(BASE/"coco").resolve()):
        raise PermissionError("public expansion only")
    if sha(p)!=ref["sha256"]:raise ValueError("media digest mismatch")
    return p


def audit_pair(record):
    source=asset_path(record.get("working_source",record["original"]))
    with Image.open(source) as src,Image.open(asset_path(record["edit"])) as dst,Image.open(asset_path(record["mask"])) as mask:
        result=dict(source_id=record["source_id"],dataset=record["dataset"],canvas=list(src.size),
                    mask_size=list(mask.size),edit_size=list(dst.size),aligned=src.size==dst.size==mask.size)
        if result["aligned"]:
            delta=np.any(np.asarray(src.convert("RGB"))!=np.asarray(dst.convert("RGB")),axis=2)
            m=np.asarray(mask.convert("L"))
            target=m==255
            result.update(exact_changed=int(delta.sum()),canvas_pixels=int(delta.size),white_mask_pixels=int(target.sum()),
                          different_outside_white=int((delta&~target).sum()),different_inside_white=int((delta&target).sum()),
                          mask_levels=int(np.unique(m).size))
        return result


def prior_evidence():
    checks=[]
    for r in read(PRIOR/"camera-intake.json")["assets"]:
        path=ROOT/r["exif_path"]
        if sha(path)!=r["exif_sha256"]:raise ValueError("camera EXIF receipt mismatch")
        tags=dict(re.findall(r"^(Exif\.\S+)\s+([^\r\n]*)",path.read_text(errors="replace"),re.M))
        checks.append(dict(asset=r["sha256"],kind="publisher EXIF",
            make=tags.get("Exif.Image.Make"),model=tags.get("Exif.Image.Model"),
            capture_timestamp_present=bool(tags.get("Exif.Photo.DateTimeOriginal")),
            device_serial_tag_present=any("serial" in k.lower() and v.strip() for k,v in tags.items()),
            unresolved="metadata corroboration only; confirm device, operator, scene, processing and publication"))
    for r in read(PRIOR/"mask-audit.json"):
        if r.get("source","").startswith("cg1050:"):
            checks.append(dict(source=r["source"],kind="publisher binary mask",alignment=r["geometry_match"],
                               resolution="requires publisher coordinate transform or independent native retracing"))
    return checks


def public_study():
    prior=read(PRIOR/"assets.json")
    records=read(OUT/"traditional.json")+read(OUT/"modern.json")
    exemplar=records[0]
    img=pixels(asset_path(exemplar["original"]).read_bytes())
    edit,mask=copied(img,(10,10,12,12),(32,32))
    records.append(dict(dataset="controlled demonstration",source_id=exemplar["source_id"],
        original=exemplar["original"],rights=exemplar["rights"],edit=keep(edit),mask=keep(mask),
        revision="copy-move-v1",editor="local lossless copy-move",mask_semantics="exact RGB difference"))
    rows=[]
    for r in records:
        for slot in ("original","working_source","edit","mask"):
            if slot not in r:continue
            ref=r[slot]
            fmt,size,ph=inspect(asset_path(ref))
            source_id="coco:"+str(r["source_id"])
            rows.append(dict(id=f'{r["dataset"]}/{source_id}/{slot}',source=source_id,kind=slot if slot in {"edit","mask"} else "source",
                rights=r["rights"]["url"],role="intake",research_team_inspected=True,training_membership="unknown",
                format=fmt,size=size,phash=ph,dataset=r["dataset"],revision=r["revision"],editor=r["editor"],
                parent_digests=[r.get("working_source",r["original"])["sha256"]] if slot=="edit" else [],
                mask_semantics=r["mask_semantics"] if slot=="mask" else None,**ref))
    all_rows=prior+rows
    validate(all_rows)
    groups=families(all_rows)
    past=history()
    matches=[]
    for a in rows:
        if a["kind"]=="mask":continue
        for h,v in past.items():
            if h==a["sha256"] or near(v,a["phash"]):
                matches.append(dict(asset=a["id"],historical_sha256=h,exact=h==a["sha256"]))
                if h==a["sha256"]:a["known_overlap"]=True
    duplicate=[]
    new_ids={r["id"] for r in rows}
    for a,b in combinations(all_rows,2):
        if not ({a["id"],b["id"]}&new_ids) or "mask" in (a["kind"],b["kind"]):continue
        if a["sha256"]==b["sha256"] or near(a["phash"],b["phash"]):
            duplicate.append(dict(a=a["id"],b=b["id"],exact=a["sha256"]==b["sha256"],same_component=groups[a["id"]]==groups[b["id"]]))
    blocked={groups[r["id"]] for r in all_rows if disposition(r,{})=="rejected"}
    queue=[]
    for f in sorted(set(groups.values())):
        members=[r for r in all_rows if groups[r["id"]]==f]
        queue.append(dict(family=f,sources=sorted({r["source"] for r in members}),assets=[r["id"] for r in members],
            state="rejected for independent primary use" if f in blocked else "quarantine",
            tasks=["verify item attribution and scope","trace device, editor, subject, donor and scene","adjudicate historical and training overlap","independently assess task label"]+
            (["review native mask boundaries; blinded second reader for tiny or disputed edits"] if any(r["kind"]=="mask" for r in members) else [])))
    credits={str(r["coco_id"]):r for r in read(OUT/"credits.json")}
    for item in queue:
        item["photo_attribution"]=[credits[s[5:]] for s in item["sources"] if s.startswith("coco:") and s[5:] in credits]
        item["native_reference_candidates"]=[r["id"] for r in rows if r["dataset"]=="COCO-CMFD" and r["kind"]=="mask" and r["source"] in item["sources"]]
    decisions=Counter(r["state"] for r in queue)
    if any(row["state"]=="admitted" for row in queue):
        raise ValueError("public queue cannot enroll without a custodian")
    return {"assets.json":rows,"review-queue.json":queue,"prior-evidence.json":prior_evidence(),
            "overlap.json":dict(history_digests=len(past),historical=matches,new_neighbors=duplicate),
            "mask-checks.json":[audit_pair(r) for r in records],
            "dashboard.json":dict(previous_assets=len(prior),expansion_records=len(rows),distinct_expansion_bytesets=len({r["sha256"] for r in rows}),
                provisional_components=len(queue),component_states=decisions,local_integrity=enroll([],{}),
                spatial_admitted=read(PRIOR/"enrollment.json")["spatial"],independent_reviewer=None,custodian=None)}


if __name__=="__main__":
    for name,value in public_study().items():save(OUT/name,value)
