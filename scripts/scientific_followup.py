"""Task A whole-frame Community Forensics and Task F aligned mask diagnostics."""
import argparse
import io
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image,ImageOps
from scripts.measure_localization import pixel_metrics
from scripts.phase5_manifest import asset,validate
from scripts.phase5_run import VARIANTS,save,transformed
from src.models.localization import load_trufor
from src.models.registry import load_app_config
from src.models.wrapper import ModelWrapper


def mask_transform(mask,variant):
    w,h=mask.size
    if variant=="center80":
        return mask.crop((w//10,h//10,w-w//10,h-h//10))
    if variant=="half":
        return mask.resize((max(1,w//2),max(1,h//2)),Image.Resampling.NEAREST)
    return mask


def run(folder):
    spec=json.loads((folder/"experiment.json").read_text())
    rows=spec["manifest"]
    validate(rows)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=ModelWrapper(next(s for s in load_app_config().models if s.architecture=="community_forensics"))
    output=[]
    try:
        start=time.perf_counter()
        model.load()
        loaded=time.perf_counter()-start
        for row in rows:
            if row["task"]!="A":
                continue
            with Image.open(asset(row["path"])) as im:
                image=ImageOps.exif_transpose(im).convert("RGB")
                image.thumbnail((1600,1600))
            start=time.perf_counter()
            s=float(model.predict_proba([image],batch_size=1)[0])
            output.append(dict(id=row["id"],label=row["label"],cohort=row["cohort"],score=s,
                               prediction=int(s>=spec["options"]["A"]["threshold"]),seconds=time.perf_counter()-start))
        save(folder/"community-origin.json",dict(load_seconds=loaded,model=model.spec.name,rows=output))
    finally:
        model.offload()
    del model
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=load_trufor(device)
    output=[]
    try:
        for label in (0,1):
            row=next(r for r in rows if r["cohort"]=="CASIA v2" and r["label"]==label)
            with Image.open(asset(row["mask"])) as im:
                mask=im.convert("L")
            content=asset(row["path"]).read_bytes()
            for variant in VARIANTS:
                data,_=transformed(content,variant,row["format"])
                with Image.open(io.BytesIO(data)) as im:
                    image=ImageOps.exif_transpose(im).convert("RGB")
                truth=np.asarray(mask_transform(mask,variant))>127
                if truth.shape!=image.size[::-1]:
                    raise ValueError("Transformed mask geometry mismatch")
                start=time.perf_counter()
                result=model.predict(image)
                seconds=time.perf_counter()-start
                pred=cv2.resize(result["anomaly"],image.size,interpolation=cv2.INTER_LINEAR)
                output.append(dict(sample=row["id"],family=row["family"],variant=variant,label=label,
                    modified_pixels=int(truth.sum()),removed_entire_edit=bool(label and not truth.any()),
                    seconds=seconds,score=result["score"],pixel=pixel_metrics(pred,truth,.5)))
        save(folder/"spatial-transforms.json",dict(device=device,model="TruFor",rows=output))
    finally:
        model.offload()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    run(cli.parse_args().folder)
