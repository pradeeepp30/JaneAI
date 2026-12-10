"""Controlled preprocessing checks on consumed development inputs, without fitting."""
import csv
import io
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModelForImageClassification

from scripts.phase5_run import asset, digest, transformed
from scripts.scientific_followup import mask_transform
from src.data.faces import FaceDetector
from src.models.localization import load_trufor
from src.models.registry import load_app_config


def faces(base, original):
    config=load_app_config()
    split=json.loads((base/"internal-face-splits.json").read_text())
    cases={r["sha"]:r for r in split if r["experimental_split"]=="validation"}
    spec=json.loads((original/"experiment.json").read_text())
    for r in spec["manifest"]:
        if r["task"]=="C":
            cases.setdefault(r["sha256"],dict(path=r["path"],label=r["label"],experimental_split="pilot"))
    detector=FaceDetector(**asdict(config.face_detection))
    images={}
    for sha,r in cases.items():
        path=asset(r["path"])
        assert digest(path)==sha
        with Image.open(path) as im:
            image=ImageOps.exif_transpose(im).convert("RGB")
        image.thumbnail((1600,1600))
        crops=[f.crop for f in detector.detect_faces(image)]
        images[sha]=(image,crops)
    del detector
    out=[]
    for model in config.models:
        if model.architecture not in {"vit","siglip"} or model.is_local:
            continue
        processor=AutoImageProcessor.from_pretrained(model.source,revision=model.revision,local_files_only=True)
        network=AutoModelForImageClassification.from_pretrained(model.source,revision=model.revision,
            local_files_only=True,attn_implementation="eager").to("cuda").eval()
        # Publisher reference label order, checked at the pinned release.
        fake_index=1 if model.source.endswith("v2-Model") else 0
        for sha,(image,crops) in images.items():
            with torch.inference_mode():
                scores=[]
                for view in [image,*crops]:
                    batch=processor(images=view,return_tensors="pt").to("cuda")
                    scores.append(float(network(**batch).logits.softmax(-1)[0,fake_index]))
            rec=dict(sha=sha,subset=cases[sha]["experimental_split"],label=cases[sha]["label"],model=model.name,
                whole=scores[0],crop_scores=scores[1:],revision=model.revision)
            archived=original/f"C-{sha}-original.json"
            if archived.is_file():
                rows=json.loads(archived.read_text())["detectors"]
                prior=next(d["region_scores"] for d in rows if d["name"]==model.name)
                assert len(prior)==len(crops)
                rec["pilot_max_delta"]=float(np.max(np.abs(np.array(prior)-scores[1:])))
            out.append(rec)
        del network
        torch.cuda.empty_cache()
    return out


def resize():
    model=load_trufor("cuda")
    records=[]
    try:
        with Path("data/hybrid_probe/manifest.csv").open(newline="") as f:
            samples=[r for r in csv.DictReader(f) if r["cohort"]=="CASIA v2"]
        for r in samples:
            path=asset(r["path"])
            assert digest(path)==r["sha256"]
            with Image.open(asset(r["mask"])) as source:
                mask=source.convert("L")
            for variant in ["original","half","rgb_png"]:
                data,_=transformed(path.read_bytes(),variant,"JPEG")
                with Image.open(io.BytesIO(data)) as im:
                    view=ImageOps.exif_transpose(im).convert("RGB")
                truth=np.asarray(mask_transform(mask,variant))>127
                assert truth.shape==view.size[::-1]
                result=model.predict(view)
                pred=cv2.resize(result["anomaly"],view.size,interpolation=cv2.INTER_LINEAR)>=.5
                union=int((truth|pred).sum())
                records.append(dict(sha=r["sha256"],label=int(r["label"]),variant=variant,
                    truth_pixels=int(truth.sum()),highlighted=int(pred.sum()),score=result["score"],
                    iou=float((truth&pred).sum()/union) if union else None))
    finally:
        model.offload()
    return records


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    base=Path("results/phase5a")
    folder=next(base.glob("*/community-origin.json")).parent
    out=Path("results/phase5a-readiness")
    out.mkdir(exist_ok=True)
    for name,rows in [("face-reference",faces(base,folder)),("resize",resize())]:
        (out/(name+".json")).write_text(json.dumps(rows,indent=2,allow_nan=False))
        print(name,len(rows))
