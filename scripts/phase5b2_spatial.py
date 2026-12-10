"""Archived common-JPEG comparisons in oriented display coordinates."""
import csv
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageOps
from scripts.phase5b2_policies import OUT,save,sha,read5b1
from scripts.phase5b_spatial import policies,score


def components(mask,support,minimum,fraction):
    if mask.shape!=support.shape or minimum<1 or not 0<=fraction<=1:raise ValueError("Invalid support geometry or cutoff")
    n,lbl=cv2.connectedComponents(mask.astype("uint8"),connectivity=8)
    counts=np.bincount(lbl.ravel(),minlength=n)
    intersection=np.bincount(lbl[support],minlength=n)
    keep=(intersection>=minimum)&(intersection>=fraction*counts)
    keep[0]=False
    return keep[lbl]


def main():
    cv2.setNumThreads(1)
    prior={r["sha256"]:r for r in read5b1("spatial.json")}
    with Path("results/phase5a/spatial.csv").open(newline="") as f:
        pins={(r["sha256"],r["model"]):r["map_sha256"] for r in csv.DictReader(f)}
    rows=[]
    for item in csv.DictReader(Path("data/hybrid_probe/manifest.csv").read_text().splitlines()):
        key=item["sha256"];old=prior[key]
        if not old["policies"]:continue
        with Image.open(item["path"]) as im:size=ImageOps.exif_transpose(im).size
        if item["mask"]:
            with Image.open(item["mask"]) as im:
                if im.size!=size:raise ValueError("Reference geometry")
                truth=np.asarray(im.convert("L"))>127
        else:truth=np.zeros(size[::-1],bool)
        maps={}
        for name in ("trufor","catnet"):
            if not pins.get((key,name)):continue
            p=Path("results/phase3-probe")/(name+"-"+key+".npz")
            if sha(p.read_bytes())!=pins[key,name]:raise ValueError("Archive changed")
            with np.load(p,allow_pickle=False) as z:maps[name]=cv2.resize(z["anomaly"],size)
        a=maps["trufor"]>=.5
        members={"trufor":a}
        if "catnet" in maps:
            b=maps["catnet"]>=.5
            members.update(policies(maps["trufor"],maps["catnet"],None))
            for m,frac in [(4,0),(4,.1)]:
                members[f"support_{m}_{frac}"]=components(a,b,m,frac)|components(b,a,m,frac)
        nr,regions=cv2.connectedComponents(truth.astype("uint8"),connectivity=8)
        for name,pred in members.items():
            v=score(pred,truth)
            if name in old["policies"] and v!=old["policies"][name]:raise ValueError("Historical replay differs")
            v.update(precision=float(truth[pred].mean()) if pred.any() else None,
                     reference_regions=nr-1,hit_regions=len(np.unique(regions[pred & truth])))
            rows.append(dict(sha256=key,family=item.get("source_group") or None,cohort=item["cohort"],edited=old["edited"],paired="catnet" in maps,policy=name,**v))
    save(OUT/"component-pixels.json",rows)
    print("spatial observations",len(rows))
if __name__=="__main__":main()
