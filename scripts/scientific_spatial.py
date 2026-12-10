"""Rescore the archived development maps including common-JPEG overlap; never retune."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from scripts.measure_localization import pixel_metrics
from scripts.phase5_manifest import asset, digest
from scripts.summarize_scientific import write_csv


def main():
    source=Path("results/phase3-probe")
    manifest=Path("data/hybrid_probe/manifest.csv")
    old=json.loads((source/"report.json").read_text())
    if digest(manifest)!=old["manifest_sha256"]:
        raise ValueError("Phase 3 sample list changed")
    data={r["sha256"]:r for r in csv.DictReader(manifest.open())}
    table=[]
    matched={}
    for entry in old["rows"]:
        sha=entry["sha256"]
        row=data[sha]
        image=asset(row["path"])
        if digest(image)!=sha:
            raise ValueError("Source bytes changed")
        base=dict(sha256=sha,cohort=row["cohort"],label=int(row["label"]),model=entry["model"],status=entry["status"])
        metrics=dict.fromkeys(("iou","dice","precision","recall","false_positive_fraction","auroc","auprc"))
        result={**base,"map_sha256":None,**metrics}
        table.append(result)
        if entry["status"]!="completed":
            continue
        file=source/(entry["model"]+"-"+sha+".npz")
        result["map_sha256"]=digest(file)
        with np.load(file,allow_pickle=False) as archive:
            raw=archive["anomaly"]
        with Image.open(image) as im:
            size=ImageOps.exif_transpose(im).size
        if not np.isfinite(raw).all() or raw.ndim!=2 or raw.min()<0 or raw.max()>1:
            raise ValueError("Unexpected response")
        if row["mask"]:
            mask=asset(row["mask"])
            if digest(mask)!=entry["mask_sha256"]:
                raise ValueError("Annotation changed")
            with Image.open(mask) as im:
                if im.size!=size:
                    raise ValueError("Mask outside display coordinates")
                truth=np.asarray(im.convert("L"))>127
        elif row["label"]=="0":
            truth=np.zeros(size[::-1],bool)
        else:
            result["status"]="missing_mask"
            continue
        score=cv2.resize(raw,size,interpolation=cv2.INTER_LINEAR)
        result.update(pixel_metrics(score,truth,old["region_cutoff"]))
        member=cv2.resize((raw>=old["region_cutoff"]).astype("uint8"),size,interpolation=cv2.INTER_NEAREST)
        if entry["model"]=="trufor":
            matched[sha]=np.packbits(member)
        elif sha in matched:
            other=np.unpackbits(matched.pop(sha),count=member.size).reshape(member.shape)
            # A threshold intersection has no continuous ranking semantics.
            joint=pixel_metrics(other & member,truth,.5)
            table.append({**base,"model":"binary intersection","map_sha256":None,**joint,"auroc":None,"auprc":None})
    out=Path("results/phase5a")
    out.mkdir(exist_ok=True)
    write_csv(out/"spatial.csv",table)
    print("Measured rows including unsupported/missing masks:",len(table))


if __name__=="__main__":
    main()
