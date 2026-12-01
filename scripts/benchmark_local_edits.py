"""GPU test on source-disjoint CocoGlide pairs and existing genuine controls.

Fit a conservative review threshold using calibration real images only. Test
labels never select the threshold. This is an inpainting probe, not a universal
retouch benchmark. Public assets persist; user uploads never enter this dataset.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.metrics import roc_auc_score
from src.models.local_edits import LocalEditDetector
from src.models.registry import PROJECT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs-per-split", type=int, default=60)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires the requested CUDA GPU")
    root = PROJECT_ROOT/"data/local_edit_benchmark"
    pairs = pd.read_csv(root/"table.csv").sample(frac=1, random_state=2029).head(args.pairs_per_split*2)
    rows = []
    for position, (_, row) in enumerate(pairs.iterrows()):
        group = Path(row["real"]).stem.rsplit("_",1)[-1]
        split = "calibration" if position < args.pairs_per_split else "test"
        for kind in ("real", "fake"):
            rows.append(dict(path=str(root/row[kind]), label=int(kind=="fake"), group=f"cocoglide:{group}",
                split=split, domain="cocoglide", mask=str(root/row["mask"]) if kind=="fake" else ""))
    # Existing face fitting/test groups remain separate. Candidate calibration is
    # a superset of the face fitting sources used by the combined stack.
    for source, domain in (("results/gpu_candidates/predictions.csv","face"),("data/viral_benchmark/manifest.csv","viral")):
        frame = pd.read_csv(PROJECT_ROOT/source, dtype={"group":str})
        if "variant" in frame:
            frame = frame[frame.variant=="original"]
        for _, row in frame[frame.label==0].iterrows():
            rows.append(dict(path=row.path, label=0, group=f"{domain}:{row.group}", split=row.split, domain=domain, mask=""))
    manifest = pd.DataFrame(rows).drop_duplicates("path")
    if set(manifest[manifest.split=="calibration"].group) & set(manifest[manifest.split=="test"].group):
        raise ValueError("Source leakage across fitting and test partitions")
    output = PROJECT_ROOT/"results/local_edits"
    output.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output/"manifest.csv",index=False)
    detector = LocalEditDetector("cuda")
    records = []
    started = time.monotonic()
    for i, row in manifest.iterrows():
        with Image.open(row.path) as image:
            result = detector.predict(ImageOps.exif_transpose(image))
        record = {**row.to_dict(), "score":result["score"], "resized":result["resized"],
                  "width":result["analyzed_size"][0], "height":result["analyzed_size"][1]}
        if row["mask"]:
            mask = np.asarray(Image.open(row["mask"]).convert("L").resize(tuple(result["analyzed_size"]))) > 127
            if len(np.unique(mask))==2:
                record["pixel_auc"] = float(roc_auc_score(mask.ravel(),result["anomaly"].ravel()))
        records.append(record)
        if len(records)%20==0:
            print(f"{len(records)}/{len(manifest)} images, {time.monotonic()-started:.1f}s",flush=True)
        pd.DataFrame(records).to_csv(output/"predictions.csv",index=False)
    detector.offload()
    frame = pd.DataFrame(records)
    calibration = frame[(frame.split=="calibration") & (frame.label==0)]
    thresholds = {domain:float(np.quantile(values.score,.95,method="higher")) for domain,values in calibration.groupby("domain")}
    threshold = max(.5,*thresholds.values())
    evaluations = {}
    for domain, values in frame[frame.split=="test"].groupby("domain"):
        real, fake = values[values.label==0], values[values.label==1]
        evaluations[domain] = {"images":len(values), "real_images":len(real), "edited_images":len(fake),
            "false_alarms":int((real.score>threshold).sum()), "flagged_edits":int((fake.score>threshold).sum()),
            "auc":float(roc_auc_score(values.label, values.score)) if len(fake) and len(real) else None,
            "mean_pixel_auc":float(fake.pixel_auc.mean()) if len(fake) else None}
    profile = {"model":"TruFor", "source_revision":detector.metadata["source_revision"],
        "label_mapping":detector.mapping.summary(),
        "weights_sha256":detector.metadata["weights_sha256"], "max_side":1024,
        "review_threshold":threshold, "threshold_policy":"strictly above max(0.5, per-domain calibration-real 95th percentile, higher quantile)",
        "fit_real_counts":calibration.groupby("domain").size().to_dict(), "fit_domain_thresholds":thresholds,
        "seed":2029, "test":evaluations, "gpu":torch.cuda.get_device_name(),
        "peak_allocated_gb":torch.cuda.max_memory_allocated()/1024**3,
        "limitations":["Small public inpainting probe; unknown pretrained training overlap.",
            "Face/viral genuine controls reuse existing development test sources; web versions are correlated.",
            "No dedicated clothes/background replacement or pimple-removal validation.",
            "Manipulation evidence does not identify an AI tool; subtle retouch may be missed.",
            "Raw detector score is not calibrated probability. Resizing can erase forensic traces."]}
    profile["profile_id"] = hashlib.sha256(json.dumps(profile,sort_keys=True).encode()).hexdigest()[:16]
    (output/"report.json").write_text(json.dumps(profile,indent=2))
    print(json.dumps(profile,indent=2))


if __name__ == "__main__":
    main()
