"""Restore empirical fields, compare fixed policies and preserve per-image provenance."""
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from research.phase5b3.spatial_fusion import (SpatialEvidenceRecord,compute_spatial_metrics,
                                            run_spatial_policy,paired_family_bootstrap)
from research.phase5b4.geometry import focused,mosaic,restore
from research.phase5b4.policies import regions,seam_metrics
from scripts.phase5b4_inputs import OUT,CACHE,PRIOR,checked,read,save,sha
from scripts.phase5b4_run import canonical


def arrays(record):
    checked(record["path"],record["sha256"])
    with np.load(record["path"],allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def measure(field,truth,seam=None):
    mask=field if field.dtype==bool else field>=.5
    metrics=compute_spatial_metrics(mask,truth,continuous_map=None if field.dtype==bool else field)
    if seam is not None:
        metrics.update(seam_metrics(mask,truth,seam))
    metrics["hit_any"]=bool((mask & truth).any()) if truth.any() else None
    return metrics


def main():
    cv2.setNumThreads(1)
    cases=read(OUT/"cases.json")
    models=["trufor","fused_sofake","catnet","sota_top","fused_opensdi"]
    archives={m:read(PRIOR/(m+"-maps.json")) for m in models}
    pins=read(PRIOR/"verification.json")["artifacts"]
    registry=read(OUT/"registry.json")
    inventory={d["id"]:d for d in read(PRIOR/"detector-inventory.json")["detectors"]}
    logs={}
    for m in models[:3]:
        for r in read(OUT/(m+"-index.json")).values():
            logs.setdefault((r["key"],m,r["scale"]),[]).append(r)
    rows=[]
    for case in cases:
        key=case["sha256"]
        checked(case["path"],key)
        start=time.perf_counter()
        size=None
        fields={}
        provenance={}
        reliabilities={}
        geom=[]
        for m in models:
            old=archives[m].get(key)
            if old and old["status"]=="completed":
                entry=old
            else:
                fresh=logs.get((key,m,"full"),[])
                entry=fresh[0] if fresh and fresh[0]["status"]=="completed" else None
            if entry:
                data=arrays(entry)
                size=tuple(entry["size"])
                fields[m]=restore(data["anomaly"],size)
                if "reliability" in data:
                    reliabilities[m]=restore(data["reliability"],size)
                provenance[m]=dict(origin="stage3" if old else "stage4",artifact=entry["sha256"],
                    input_size=entry.get("input_size") or entry.get("native_input_size"),native_size=data["anomaly"].shape[::-1],
                    display_size=size,checkpoint=inventory[m]["checkpoint_digest"],status="completed")
            else:
                provenance[m]=dict(status=old["status"] if old else "not_run")
        with Image.open(case["path"]) as im:
            fmt=im.format
        if size is None:
            raise ValueError("No full-frame geometry")
        if case["mask"]:
            checked(case["mask"],case["mask_sha256"])
            with Image.open(case["mask"]) as im:
                if im.size!=size:
                    raise ValueError("Reference geometry mismatch")
                truth=np.asarray(im.convert("L"))>127
        else:
            if int(case["label"]):
                raise ValueError("Edited input without reference")
            truth=np.zeros(size[::-1],bool)
        base=dict(key=key,family=case["family"],cohort=case["cohort"],group=case["group"],condition=case["condition"],
                  format=fmt,label=int(case["label"]),truth_area=float(truth.mean()))
        visible={"reference":truth}
        def score(model,arm,policy,field,coverage=1.,tiles=0,seconds=0.,seam=None):
            rows.append(dict(**base,model=model,arm=arm,policy=policy,coverage=coverage,tiles=tiles,
                             measured_tile_seconds=seconds,**measure(field,truth,seam)))
        for model,full in fields.items():
            visible[model+"_full"]=full
            score(model,"full","full",full)
        pair={}
        for m in ["trufor","catnet"]:
            pair[m]=SpatialEvidenceRecord(m,key,m,inventory[m]["model_revision"],inventory[m]["checkpoint_digest"],
                size,size,size,size,fields.get(m),"restored field",reliability=reliabilities.get(m),
                status="completed" if m in fields else "unsupported_format")
        strict=run_spatial_policy("cand_c_high_only",pair,size)["mask"]
        if strict is not None:
            score("pair","full","strict",strict)
            if key in archives["trufor"]:
                file="per-input/"+key+".json"
                checked(PRIOR/file,pins[file])
                ref=next(o for o in read(PRIOR/file)["observations"] if o["arm"]=="pair8" and o["policy"]=="cand_c_high_only")
                if rows[-1]["iou"]!=ref["metrics"]["iou"] or rows[-1]["highlighted"]!=ref["metrics"]["highlighted"]:
                    raise ValueError("Strict policy replay differs")
        for model in models[:3]:
            full=fields.get(model)
            if full is None:
                continue
            for arm in ["tiles","more_overlap","larger_tile","lower384","cat_full"]:
                recs=logs.get((key,model,arm),[])
                if not recs:
                    continue
                good=[r for r in recs if r["status"]=="completed"]
                if not good:
                    geom.append(dict(model=model,arm=arm,coverage=0,status=recs[0]["status"]))
                    continue
                boxes=[r["box"] for r in good]
                raw=[arrays(r) for r in good]
                pairs=list(zip(boxes,[f["anomaly"] for f in raw]))
                elapsed=sum(r["seconds"] for r in good)
                t=time.perf_counter()
                fine,count,seam=mosaic(size,pairs)
                coverage=float((count>0).mean())
                g=dict(model=model,arm=arm,coverage=coverage,tiles=len(pairs),failed=len(recs)-len(good),
                       box_ids=[r["digest"] for r in good],coverage_counts=[int(count.min()),int(count.max())],
                       aggregation_s=time.perf_counter()-t,seconds=elapsed,
                       allocation=max(r["allocated"] for r in good),reservation=max(r["reserved"] for r in good))
                geom.append(g)
                if coverage<1:
                    g["status"]="partial"
                    continue
                g.update(status="completed",mean_abs_difference=float(np.abs(full-fine).mean()),
                         max_abs_difference=float(np.abs(full-fine).max()),seam_pixels=int(seam.sum()))
                if seam.any():
                    g["mean_seam_delta"]=float((fine-full)[seam].mean())
                valid=(count>1)
                if valid.any():
                    variance=np.zeros(count.shape,np.float64)
                    avg=mosaic(size,pairs,"uniform")[0]
                    for box,field in pairs:
                        x,y,r,b=box
                        variance[y:b,x:r]+=(restore(field,(r-x,b-y))-avg[y:b,x:r])**2
                    g["overlap_rms"]=float(np.sqrt((variance[valid]/count[valid]).mean()))
                if arm in ("lower384","cat_full"):
                    score(model,arm,arm,fine,coverage,len(pairs),elapsed)
                    continue
                def emit(name,field,tiles=len(pairs),seconds=elapsed):
                    score(model,arm,name,field,coverage,tiles,seconds,seam)
                emit("hann",fine)
                if arm!="tiles":
                    continue
                visible.update({model+"_tiles":fine,model+"_coverage":count,model+"_seam":seam})
                for method,label in [("uniform","uniform"),("maximum","maximum_tile")]:
                    emit(label,mosaic(size,pairs,method)[0])
                emit("scale_mean",(full+fine)/2)
                emit("scale_max",np.maximum(full,fine))
                emit("scale_intersection",(full>=.5)&(fine>=.5))
                for label,i in [("focus_one",focused(boxes,full)),("raster_one",0)]:
                    partial,covered,_=mosaic(size,[pairs[i]])
                    hybrid=np.where(covered>0,np.maximum(full,partial),full)
                    emit(label,hybrid,1,good[i]["seconds"])
                    g[label]=dict(box=boxes[i],fine_coverage=float((covered>0).mean()),record=good[i]["digest"])
                    if label=="focus_one":
                        visible[model+"_focus_coverage"]=covered
                rel=mosaic(size,list(zip(boxes,[f["reliability"] for f in raw])))[0] if all("reliability" in f for f in raw) else None
                other=fields.get("fused_sofake" if model=="trufor" else "trufor")
                t=time.perf_counter()
                masks,nodes=regions(full,fine,seam,registry,rel,other)
                g.update(region_fusion_s=time.perf_counter()-t,regions=nodes)
                for name,mask in masks.items():
                    emit(name,mask)
                visible[model+"_rescue"]=masks["rescue"]
        view=CACHE/"display"/(key+".npz")
        view.parent.mkdir(parents=True,exist_ok=True)
        tmp=view.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f,**visible)
        tmp.replace(view)
        ys,xs=np.nonzero(truth)
        save(OUT/"geometry"/(key+".json"),dict(**base,size=size,baseline=provenance,scales=geom,
            mask_bbox=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)] if len(xs) else None,
            display_sha256=sha(view.read_bytes()),processing_s=time.perf_counter()-start))
    save(OUT/"per-image.json",rows)
    print(len(rows),"policy observations")


if __name__=="__main__":
    main()

