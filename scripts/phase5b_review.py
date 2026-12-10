"""Import blinded research annotations and admit independently agreed references."""
import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.phase5b_controls import DEST, OUT, ROOT, save, sha


def read_mask(data, size):
    with Image.open(io.BytesIO(data)) as im:
        if im.format != "PNG" or im.mode != "L" or im.size != tuple(size):
            raise ValueError("Use an 8-bit grayscale PNG in the edit's native coordinates")
        mask = np.array(im)
    if not np.isin(mask,[0,127,255]).all():
        raise ValueError("Use 0 unchanged, 127 ignored/uncertain and 255 changed")
    return mask


def review(family, reviewer, annotation, notes):
    families = json.loads((DEST/"manifest.json").read_text())["families"]
    item = next(f for f in families if f["family"]==family)
    if not reviewer.strip() or not notes.strip():
        raise ValueError("Reviewer and alignment/uncertainty notes are required")
    edit = item["assets"]["edit"]
    data = annotation.read_bytes()
    mask = read_mask(data,(edit["width"],edit["height"]))
    key = sha(data)
    if key in {a["sha256"] for a in item["assets"].values()}:
        raise ValueError("Submit an independently drawn annotation")
    directory = OUT/"reviews"/family.replace(":","-")
    directory.mkdir(parents=True,exist_ok=True)
    rec = dict(family=family, reviewer=reviewer.strip().casefold(), notes=notes,
               source=item["assets"]["source"]["sha256"],edit=edit["sha256"],
               request=item["assets"]["edit_request_mask"]["sha256"],mask=key,
               ignored_pixels=int((mask==127).sum()),status="human_reviewed")
    if (directory/"approval.record").exists():
        raise ValueError('Approved review is sealed')
    actor = sha(rec["reviewer"].encode())
    dest = directory/(actor+".json")
    if dest.exists():
        raise ValueError("Reviewer already submitted for this family")
    maskdir = ROOT/"data/phase5b-controls/reviews"
    maskdir.mkdir(parents=True,exist_ok=True)
    path = maskdir/(key+".png")
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    prior = list(directory.glob("*.json"))
    save(dest,rec)
    records = [json.loads(p.read_text()) for p in prior]+[rec]
    arrays = []
    for r in records:
        evidence=(maskdir/(r["mask"]+".png")).read_bytes()
        if sha(evidence)!=r["mask"] or r["edit"]!=edit["sha256"]:
            raise ValueError("Review evidence changed")
        arrays.append(read_mask(evidence,(edit["width"],edit["height"])))
    if len(arrays)<2:
        return "Awaiting independent reviewer"
    stack=np.stack(arrays)
    agreed=np.all(stack==stack[0],axis=0)
    reference=np.where(agreed,stack[0],127).astype("uint8")
    buf=io.BytesIO()
    Image.fromarray(reference).save(buf,format="PNG")
    export=buf.getvalue()
    reference_path=maskdir/(sha(export)+".png")
    if not reference_path.exists():
        reference_path.write_bytes(export)
    usable=bool((reference==255).any() and (reference==0).any())
    save(directory/"reference.record",dict(status="consensus_pending_review" if usable else "insufficient_agreement",
         method="unanimous labels; disagreement ignored", reviewers=[r["reviewer"] for r in records],
         inputs=[r["mask"] for r in records],edit=edit["sha256"],sha256=sha(export),
         path=reference_path.relative_to(ROOT).as_posix(),ignored_pixels=int((reference==127).sum())))
    return "Reference recorded" if usable else "Insufficient agreement"


def approve(family, coordinator, notes):
    item=next(f for f in json.loads((DEST/"manifest.json").read_text())["families"] if f["family"]==family)
    folder=OUT/"reviews"/family.replace(":","-")
    path=folder/"reference.record"
    rec=json.loads(path.read_text())
    actor=coordinator.strip().casefold()
    if rec["status"]!="consensus_pending_review" or not actor or actor in rec["reviewers"] or not notes.strip():
        raise ValueError("A separate coordinator must confirm independent review, registration and coverage")
    if (folder/"approval.record").exists():
        raise ValueError("Approval already recorded")
    edit=item["assets"]["edit"]
    if rec["edit"]!=edit["sha256"] or sha((ROOT/edit["path"]).read_bytes())!=rec["edit"]:
        raise ValueError("Edited asset changed")
    data=(ROOT/rec["path"]).read_bytes()
    if sha(data)!=rec["sha256"]:
        raise ValueError("Consensus reference changed")
    read_mask(data,(edit["width"],edit["height"]))
    save(folder/"approval.record",dict(status="verified_reference",family=family,coordinator=actor,
         notes=notes,reference_record_sha256=sha(path.read_bytes()),edit=rec["edit"],mask=rec["sha256"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    add=sub.add_parser("submit")
    add.add_argument("family")
    add.add_argument("reviewer")
    add.add_argument("mask",type=Path)
    add.add_argument("notes")
    confirm=sub.add_parser("approve")
    confirm.add_argument("family")
    confirm.add_argument("coordinator")
    confirm.add_argument("notes")
    args=parser.parse_args()
    if args.action=="submit":
        print(review(args.family,args.reviewer,args.mask,args.notes))
    else:
        approve(args.family,args.coordinator,args.notes)
        print("Verified reference admitted")
