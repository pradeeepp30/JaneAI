"""Evaluate saved continuous localization predictions on a versioned CSV manifest.

Columns: path,mask,prediction,source_group,split,cohort,sha256,mask_sha256.
Prediction is a float .npy map in oriented mask coordinates. Optional
image_score and image_label are evaluated only as a pair. No fitting.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, average_precision_score, precision_recall_fscore_support, roc_auc_score

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.measure_localization import pixel_metrics


def evaluate(manifest, split, threshold, image_threshold, ignore):
    groups, hashes, results, paired = {}, {}, [], []
    if not 0 < threshold < 1 or not 0 < image_threshold < 1 or ignore in (0,255):
        raise ValueError("Specify thresholds inside (0,1) and a distinct ignore value.")
    with manifest.open(newline="",encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            for seen, key in ((groups,"source_group"), (hashes,"sha256")):
                value = row[key]
                if not value or seen.setdefault(value,row["split"]) != row["split"]:
                    raise ValueError("Missing or cross-split family/digest")
            if row["split"] != split:
                continue
            for key,digest in (("path","sha256"), ("mask","mask_sha256")):
                if hashlib.sha256((manifest.parent/row[key]).read_bytes()).hexdigest()!=row[digest]:
                    raise ValueError("Evaluation fixture digest differs")
            scores = np.load(manifest.parent/row["prediction"],allow_pickle=False)
            with Image.open(manifest.parent/row["mask"]) as image:
                mask = np.asarray(image.convert("L"))
            if scores.shape != mask.shape or not np.isfinite(scores).all() or scores.min()<0 or scores.max()>1:
                raise ValueError("Invalid map geometry or range")
            allowed = [0,255] if ignore is None else [0,255,ignore]
            if not np.isin(mask,allowed).all():
                raise ValueError("Unexpected annotation values")
            truth = (mask==255).astype(float)
            if ignore is not None:
                truth[mask==ignore] = np.nan
            results.append(dict(cohort=row["cohort"],sha256=row["sha256"],source_group=row["source_group"],
                                pixel=pixel_metrics(scores,truth,threshold)))
            if row.get("image_score"):
                label, score = int(row["image_label"]), float(row["image_score"])
                if label not in (0,1) or not 0<=score<=1:
                    raise ValueError("Invalid image label or score")
                paired.append((label,score))
    if not results:
        raise ValueError("No samples in requested split")
    metrics = None
    if paired:
        truth,score = np.array(paired).T
        predicted = score>=image_threshold
        precision, recall, f1, _ = precision_recall_fscore_support(truth,predicted,average="binary",zero_division=0)
        both = np.unique(truth).size==2
        metrics = dict(accuracy=float(accuracy_score(truth,predicted)),precision=float(precision),recall=float(recall),
                       f1=float(f1),auroc=float(roc_auc_score(truth,score)) if both else None,
                       auprc=float(average_precision_score(truth,score)) if both else None)
    return dict(split=split,threshold=threshold,image_threshold=image_threshold,image_metrics=metrics,images=results)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--split",default="test")
    cli.add_argument("--threshold",required=True,type=float)
    cli.add_argument("--image-threshold",type=float,default=.5)
    cli.add_argument("--ignore",type=int)
    args=cli.parse_args()
    args.output.write_text(json.dumps(evaluate(args.manifest,args.split,args.threshold,args.image_threshold,args.ignore),indent=2))
