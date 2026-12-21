"""Record prospective nonfinal captures and deterministic controlled PNG edits."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from .acquire import BASE, keep, read

INBOX=BASE/"nonfinal-inbox"
DOSSIERS=BASE/"nonfinal-dossiers"


def inbox_bytes(name):
    if not isinstance(name,str) or not re.fullmatch(r"[A-Za-z0-9_-]+\.[A-Za-z0-9]+",name):
        raise ValueError("use a flat inbox filename")
    p=(INBOX/name).resolve()
    if p.parent!=INBOX.resolve() or p.stat().st_size>32*1024**2:
        raise ValueError("invalid intake file or size")
    return p.read_bytes()


def pixels(content):
    with Image.open(io.BytesIO(content)) as image:
        if image.format not in {"JPEG","PNG"} or image.width*image.height>25000000 or getattr(image,"n_frames",1)!=1:
            raise ValueError("requires single-frame native JPEG/PNG up to 25 MP")
        return np.array(image.convert("RGB"))


def png(array):
    out=io.BytesIO()
    Image.fromarray(array).save(out,format="PNG")
    return out.getvalue()


def copied(source,rectangle,destination):
    x,y,w,h=rectangle
    u,v=destination
    height,width=source.shape[:2]
    if any(type(i) is not int for i in (*rectangle,*destination)) or min(x,y,u,v)<0 or min(w,h)<1 or max(x,u)+w>width or max(y,v)+h>height:
        raise ValueError("copy region exceeds native canvas")
    edit=source.copy()
    edit[v:v+h,u:u+w]=source[y:y+h,x:x+w]
    mask=np.any(edit!=source,axis=2)
    if not mask.any():raise ValueError("operation produced no changed pixels")
    return png(edit),png(mask.astype("uint8")*255)


def record(form):
    if form.get("role")!="nonfinal-intake":
        raise PermissionError("requires explicitly designated nonfinal intake")
    required=("capture_id","scene_id","device_id","operator_id","captured_at","rights","consent_file",
              "original_file","camera_model","processing_history","subject_scope")
    if any(not isinstance(form.get(k),str) or not form[k].strip() for k in required):
        raise ValueError("incomplete capture declaration")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}",form["capture_id"]):raise ValueError("invalid capture ID")
    original=inbox_bytes(form["original_file"])
    consent=inbox_bytes(form["consent_file"])
    if not consent:raise ValueError("empty rights evidence")
    array=pixels(original)
    row=dict(form=form,original=keep(original),rights_evidence_sha256=sha256(consent).hexdigest(),
             research_team_inspected=True,status="quarantine",training_membership="unknown")
    op=form.get("operation","capture")
    if op=="copy-move":
        edit,mask=copied(array,form["rectangle_xywh"],form["destination_xy"])
        row.update(edit=keep(edit),mask=keep(mask),mask_semantics="exact RGB differences on decoded source, PNG export")
    elif op=="external-ai":
        if any(not form.get(k) for k in ("editor_revision","prompt","generation_settings","working_source_file","edited_file","mask_file","mask_semantics")):
            raise ValueError("missing external editor provenance")
        working=inbox_bytes(form["working_source_file"])
        edit=inbox_bytes(form["edited_file"])
        mask=inbox_bytes(form["mask_file"])
        if len({pixels(b).shape for b in (working,edit,mask)})!=1:
            raise ValueError("working image, edit and mask must share a canvas")
        row.update(working_source=keep(working),edit=keep(edit),mask=keep(mask),mask_semantics=form["mask_semantics"])
    elif op!="capture":raise ValueError("unknown operation")
    DOSSIERS.mkdir(parents=True,exist_ok=True)
    path=DOSSIERS/(form["capture_id"]+".json")
    if path.exists() and read(path)==row:return path
    with path.open("x",encoding="utf8") as stream:
        json.dump(row,stream,indent=2,sort_keys=True)
    return path


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("form",help="filename in the nonfinal inbox")
    print(record(json.loads(inbox_bytes(parser.parse_args().form))))
