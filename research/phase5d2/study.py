"""Bounded development screen. Run from repository root."""
import json
import time
from pathlib import Path
import cv2
import numpy as np
import psutil
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score, f1_score
from scripts.phase5b4_score import arrays, restore, mosaic, checked, read
from scripts.phase5b2_policies import model
from scripts.phase5b_factorial import load

OUT=Path("research/phase5d2/v1")
CACHE=Path("results/phase5d2")
PAIRS=Path("research/phase5d1/v1/development-pairs.json")


def select(rgb):
    """Face proposals or a central object proposal; GrabCut is a selection heuristic."""
    h,w=rgb.shape[:2]
    cascade=cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalface_default.xml")
    faces=cascade.detectMultiScale(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),1.1,5)
    rect=(w//8,h//8,3*w//4,3*h//4)
    kind="object proposal"
    if len(faces):
        rect=tuple(map(int,max(faces,key=lambda f:f[2]*f[3])))
        kind="face proposal"
    mask=np.zeros((h,w),np.uint8)
    cv2.setRNGSeed(2028)
    cv2.grabCut(rgb,mask,rect,None,None,3,cv2.GC_INIT_WITH_RECT)
    fg=(mask&1).astype(bool)
    if fg.sum()<64: return None
    x,y,bw,bh=cv2.boundingRect(fg.astype("uint8"))
    box=(max(0,x-16),max(0,y-16),min(w,x+bw+16),min(h,y+bh+16))
    return (box,fg,kind) if min(box[2]-box[0],box[3]-box[1])>=64 else None


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    CACHE.mkdir(parents=True,exist_ok=True)
    pairs=read(PAIRS)
    old=read(Path("research/phase5b3/v1/trufor-maps.json"))
    index=list(read(Path("research/phase5b4/v1/trufor-index.json")).values())
    net=None
    rows=[]
    for family,pair in pairs.items():
        for label,role in enumerate(["matched_source_control","edit"]):
            asset=pair[role]
            key=asset["sha256"]
            checked(asset["path"],key)
            im=Image.open(asset["path"]).convert("RGB")
            selected=select(np.array(im))
            logs=[x for x in index if x["key"]==key]
            full=old.get(key) or next(x for x in logs if x["scale"]=="full")
            field=restore(arrays(full)["anomaly"],im.size)
            tiles=[(r["box"],arrays(r)["anomaly"]) for r in logs if r["scale"]=="tiles"]
            tiled,_,_=mosaic(im.size,tiles)
            region=field.copy()
            row=dict(family=family,label=label,key=key,region=None)
            if selected:
                box,fg,kind=selected
                x,y,r,b=box
                path=CACHE/(key+".npz")
                if not path.exists():
                    if net is None: net=load("trufor")
                    torch.cuda.reset_peak_memory_stats()
                    start=time.perf_counter()
                    out=net.predict(im.crop(box))
                    torch.cuda.synchronize()
                    np.savez_compressed(path,map=restore(out["anomaly"],(r-x,b-y)),box=box,seconds=time.perf_counter()-start,
                                        rss=psutil.Process().memory_info().rss,vram=torch.cuda.max_memory_allocated())
                with np.load(path) as data:
                    if tuple(data["box"])!=box: raise ValueError("Selector changed")
                    crop=data["map"]
                    support=fg[y:b,x:r]
                    region[y:b,x:r][support]=crop[support]
                    row.update(region=kind,box=box,support=float(fg.mean()),seconds=float(data["seconds"]),rss=int(data["rss"]),vram=int(data["vram"]))
            truth=np.zeros(field.shape,bool)
            if label:
                mask=pair["publisher_mask"];checked(mask["path"],mask["sha256"])
                truth=np.array(Image.open(mask["path"]).convert("L"))>127
            for k,m in [("full",field),("tiles",tiled),("regional",region)]:
                pred=m>=.5; hit=(pred&truth).sum()
                row[k]=dict(score=float(np.quantile(m,.99)),area=float(pred.mean()),iou=float(hit/(pred|truth).sum()) if label else None,
                            dice=float(2*hit/(pred.sum()+truth.sum())) if label else None)
            rows.append(row)
    (OUT/"observations.json").write_text(json.dumps(rows,indent=2))
    metrics={}
    y=np.array([r["label"] for r in rows]);g=np.array([r["family"] for r in rows])
    for name,keys in [("full",["full"]),("tiles",["tiles"]),("regional",["full","regional"])]:
        X=np.array([[r[k]["score"] for k in keys] for r in rows]);scores=np.zeros(len(y))
        for family in set(g):
            train=g!=family
            scores[~train]=model().fit(X[train],y[train]).predict_proba(X[~train])[:,1]
        pred=scores>.5
        metrics[name]=dict(recall=pred[y==1].mean(),fpr=pred[y==0].mean(),f1=f1_score(y,pred),auc=roc_auc_score(y,scores),
                           iou=np.mean([r[name]["iou"] for r in rows if r["label"]]),dice=np.mean([r[name]["dice"] for r in rows if r["label"]]),
                           benign_area=np.mean([r[name]["area"] for r in rows if not r["label"]]),coverage=1)
    (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2))
    print(metrics)


if __name__=="__main__": main()

