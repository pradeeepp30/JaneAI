"""Run both approved localizers serially on the existing 48-row development probe."""
import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.measure_localization import pixel_metrics
from src.models.catnet import run_catnet
from src.models.localization import load_trufor
from src.models.local_edits import read_local_profile


def main():
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    folder = Path("results/phase3-probe")
    folder.mkdir(exist_ok=True,parents=True)
    manifest = Path("data/hybrid_probe/manifest.csv")
    with manifest.open(newline="",encoding="utf-8") as stream:
        samples = list(csv.DictReader(stream))
    cutoff=read_local_profile()["review_threshold"]
    rows=[]
    for name in ("trufor","catnet"):
        model=load_trufor(device) if name=="trufor" else None
        for row in samples:
            content=Path(row["path"]).read_bytes()
            if hashlib.sha256(content).hexdigest()!=row["sha256"]:
                raise ValueError("Probe fixture digest differs")
            with Image.open(row["path"]) as asset:
                fmt=asset.format
                image=ImageOps.exif_transpose(asset).convert("RGB")
            record=dict(model=name,device=device,file=Path(row["path"]).name,sha256=row["sha256"],label=int(row["label"]),
                        cohort=row["cohort"],source_group=row["source_group"] or None,revision=row["revision"],format=fmt)
            rows.append(record)
            if name=="catnet" and fmt!="JPEG":
                record["status"]="unsupported"
                continue
            start=time.perf_counter()
            try:
                out=model.predict(image) if model else run_catnet(content,device,lambda:None)[0]
                record.update(seconds=time.perf_counter()-start,status="completed")
                if model:
                    record.update(image_score=out["score"],review=out["score"]>cutoff)
                score=cv2.resize(out["anomaly"],image.size)
                np.savez_compressed(folder/(name+"-"+row["sha256"]+".npz"),anomaly=out["anomaly"])
                if row["mask"]:
                    with Image.open(row["mask"]) as m:
                        if m.size != image.size:
                            record["mask_status"]="shape mismatch"
                            continue
                        truth=np.asarray(m.convert("L"))>127
                    record["mask_sha256"]=hashlib.sha256(Path(row["mask"]).read_bytes()).hexdigest()
                elif record["label"]==0:
                    truth=np.zeros(score.shape,bool)
                else:
                    record["mask_status"]="unavailable"
                    continue
                record["metrics"]=pixel_metrics(score,truth,.5)
            except (OSError,ValueError,RuntimeError) as exc:
                record.update(status="failed",error=str(exc))
            finally:
                if model:
                    model.offload()
        del model
    grouped=defaultdict(list)
    for r in rows:
        grouped[r["model"],r["cohort"],r["label"]].append(r)
    summary=[]
    for (model,cohort,label),items in grouped.items():
        metrics=[r["metrics"] for r in items if r.get("metrics")]
        summary.append(dict(model=model,cohort=cohort,label=label,n=len(items),completed=sum(r["status"]=="completed" for r in items),
                        masks=len(metrics),mean_iou=np.mean([m["iou"] for m in metrics if m["iou"] is not None]).item()
                        if any(m["iou"] is not None for m in metrics) else None,
                        reviewed=sum(r["review"] for r in items if "review" in r) if any("review" in r for r in items) else None))
    (folder/"report.json").write_text(json.dumps(dict(manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        image_cutoff=cutoff,region_cutoff=.5,aggregation="per-image",rows=rows,summary=summary),indent=2))
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    main()
