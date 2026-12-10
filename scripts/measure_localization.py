"""Sequential development check on two pinned CASIA examples; no fitting."""
import csv
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch
from PIL import Image, ImageOps
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.catnet import run_catnet
from src.models.local_edits import LocalEditDetector
from src.models.localization import inventory
from src.models.tiled_edits import tiled_map


def pixel_metrics(score, truth, threshold=.5):
    valid = np.isfinite(truth)
    expected = truth[valid].astype(bool)
    score = score[valid]
    predicted = score >= threshold
    tp = int((predicted & expected).sum())
    fp = int((predicted & ~expected).sum())
    fn = int((~predicted & expected).sum())

    def ratio(a, b):
        return a / b if b else None

    both = len(np.unique(expected)) == 2
    return dict(iou=ratio(tp,tp+fp+fn), dice=ratio(2*tp,2*tp+fp+fn), precision=ratio(tp,tp+fp),
                recall=ratio(tp,tp+fn), false_positive_fraction=ratio(fp,int((~expected).sum())),
                auroc=float(roc_auc_score(expected,score)) if both else None,
                auprc=float(average_precision_score(expected,score)) if both else None)


def main():
    torch.set_num_threads(4)
    with open("data/hybrid_probe/manifest.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    samples = [next(r for r in rows if r["cohort"]=="CASIA v2" and r["label"]==label) for label in ("0","1")]
    results = []
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,default=Path("results/phase3-localization.json"))
    output=cli.parse_args().output
    for device in (["cuda","cpu"] if torch.cuda.is_available() else ["cpu"]):
        for name in ("trufor","catnet"):
            start = time.perf_counter()
            model = LocalEditDetector(device) if name=="trufor" else None
            init = time.perf_counter()-start
            for row in samples:
                path = Path(row["path"])
                data = path.read_bytes()
                assert hashlib.sha256(data).hexdigest()==row["sha256"]
                with Image.open(path) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                with Image.open(row["mask"]) as mask:
                    assert mask.size == image.size
                    truth = np.asarray(mask.convert("L")) > 127
                if device=="cuda":
                    torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                measured = model.predict(image) if model else run_catnet(data,device,lambda:None)[0]
                seconds = time.perf_counter()-start
                response = measured["anomaly"]
                metrics = pixel_metrics(cv2.resize(response,image.size),truth)
                record = dict(model=name,device=device,sha256=row["sha256"],file=path.name,
                              mask_sha256=hashlib.sha256(Path(row["mask"]).read_bytes()).hexdigest(),
                              size=image.size,threshold=.5,metrics=metrics,seconds=seconds,
                              raw_score=measured.get("score"),rss=psutil.Process().memory_info().rss,
                              init_seconds=init if model else None,
                              peak_allocated=torch.cuda.max_memory_allocated() if device=="cuda" else None,
                              peak_reserved=torch.cuda.max_memory_reserved() if device=="cuda" else None)
                if model and row["label"]=="1":
                    start = time.perf_counter()
                    tiled, windows = tiled_map(model,image,image.size,lambda:None,tile=256,overlap=64)
                    record.update(tile_count=windows,tiled_seconds=time.perf_counter()-start,
                                  tiled_mean_absolute_difference=float(np.abs(tiled-response).mean()),
                                  tiled_metrics=pixel_metrics(tiled,truth))
                if model:
                    model.offload()
                results.append(record)
                output.write_text(json.dumps(dict(torch=torch.__version__,gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                                                  models=inventory(),rows=results),indent=2))
                print(name,device,path.name,round(seconds,3),flush=True)
            del model

if __name__=="__main__":
    main()
