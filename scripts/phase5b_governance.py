"""Check file identity, known derivatives and family grouping before any admission."""
import csv
import json
from collections import Counter
from pathlib import Path
from PIL import Image,ImageOps
from scripts.phase5b_controls import OUT,ROOT,DEST,save,sha,validate_partitions
from src.data.fingerprints import perceptual_hash



def admit(rows, historical):
    """Reject unresolved independent assignments, including derivatives of seen assets."""
    validate_partitions(rows)
    candidates=[]
    known={h["sha256"] for h in historical}
    known_families={h["family"] for h in historical if h.get("family")}
    for row in rows:
        split=row["split"]
        if split not in {"development","calibration","validation","final"}:
            raise ValueError("Unknown partition")
        if split!="development":
            if (not row["family"] or row["family"] in known_families or row["parent"] in known
                or row["sha256"] in known or row.get("clearance")!="cleared"):
                raise ValueError("Consumed, unresolved or uncleared family")
            if any((row["phash"]^h["phash"]).bit_count()<=6 for h in historical):
                raise ValueError("Historical perceptual candidate requires quarantine")
        if any(s!=split and (row["phash"]^ph).bit_count()<=6 for s,ph in candidates):
            raise ValueError("Cross-partition perceptual candidate requires quarantine")
        candidates.append((split,row["phash"]))

def inspect(rows):
    validate_partitions(rows)
    checked={}
    collisions=[]
    historic=json.loads((ROOT/"results/phase5a/historical-leakage.json").read_text())["rows"]
    previous=[]
    for r in historic:
        previous.append((r["sha"],r["path"],r["family"],"historical"))
    fitted = ROOT/"results/fused_evaluation/predictions.csv"
    recorded_groups = set()
    with fitted.open(newline="",encoding="utf8") as stream:
        for r in csv.DictReader(stream):
            p = Path(r["path"])
            if r["domain"] == "cocoglide":
                family = "coco:"+r["group"].split(":")[-1]
                recorded_groups.add(family)
            else:
                family = r["group"] or None
            previous.append((sha(p.read_bytes()),str(p),family,"historical"))
    fitted_union_size=len({digest for digest,_,_,bucket in previous if bucket=="historical"})
    archive_dir=ROOT/"data/local_edit_benchmark"
    with (archive_dir/"table.csv").open(newline="",encoding="utf8") as stream:
        for r in csv.DictReader(stream):
            group="coco:"+Path(r["real"]).stem.rsplit("_",1)[-1]
            recorded_groups.add(group)
            for role in ("real","fake"):
                p=archive_dir/r[role]
                previous.append((sha(p.read_bytes()),str(p),group,"historical"))
    family_overlap = sorted(recorded_groups & {r["family"] for r in rows})
    for r in rows:
        previous.append((r["sha256"],r["path"],r["family"],"intake"))
    index=[]
    for digest,path,family,bucket in previous:
        if digest not in checked:
            p=ROOT/path
            if sha(p.read_bytes())!=digest:
                raise ValueError("Asset failed checksum")
            with Image.open(p) as im:
                checked[digest]=int(perceptual_hash(ImageOps.exif_transpose(im)),16)
        item=(digest,family,bucket)
        if item in index:
            continue
        if bucket=="intake":
            for other,group,origin in index:
                if family==group and origin=="intake":
                    continue
                dist=(checked[digest]^checked[other]).bit_count()
                if digest==other or dist<=6:
                    collisions.append(dict(a=digest,b=other,other_partition=origin,distance=dist))
        index.append(item)
    history=[dict(sha256=d,family=g,phash=checked[d]) for d,g,o in index if o=="historical"]
    admit([{**r,"phash":checked[r["sha256"]]} for r in rows],history)
    return dict(historical_inputs=len(set(r["sha"] for r in historic)),including_fitted=fitted_union_size,all_historical_unique=len({digest for digest,_,_,bucket in previous if bucket=="historical"}),known_coco_family_overlap=family_overlap,control_rows=len(rows),
                control_unique=len(set(r["sha256"] for r in rows)),collisions=collisions)


def main():
    rows=json.loads((OUT/"controls.json").read_text())["rows"]
    result=inspect(rows)
    save(OUT/"admission.json",result)
    families=json.loads((DEST/"manifest.json").read_text())["families"]
    queue=[]
    for family in families:
        a=family["assets"]
        queue.append(dict(family=family["family"],source=a["source"],edit=a["edit"],
            instruction=family["instruction"],requested_mask=a["edit_request_mask"],
            automatic_region=None,human_reviewed_mask=None,verified_reference=None,status="awaiting independent masks"))
    save(OUT/"review-queue.json",queue)
    ledger=dict(development=sorted({r["family"] for r in rows}),calibration=[],validation=[],
                final=dict(admitted_count=0,custodian_manifest_digest=None),
                camera_assets_pending_review=len(json.loads((OUT/"camera-intake.json").read_text())),
                historical_digest_set="admission.json",controls_sha256=sha((OUT/"controls.json").read_bytes()))
    save(OUT/"partitions.json",ledger)
    print(result)


if __name__=="__main__":
    main()
