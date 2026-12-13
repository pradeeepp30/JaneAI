"""Summarize matched development arms and produce the measured accuracy/cost figure."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scripts.phase5b4_inputs import OUT,PRIOR,CACHE,read,save
from src.data.fingerprints import perceptual_hash
from research.phase5b3.spatial_fusion import paired_family_bootstrap


def aggregate(df):
    rows=[]
    for (model,arm,policy),g in df.groupby(["model","arm","policy"]):
        edits=g[g.label==1]
        controls=g[g.label==0]
        rows.append(dict(model=model,arm=arm,policy=policy,edits=len(edits),controls=len(controls),
            mean_iou=edits.iou.mean(),median_iou=edits.iou.median(),recall=edits.recall.mean(),
            region_recall=edits.region_recall.mean(),hit_rate=edits.hit_any.astype(float).mean(),
            benign=controls.highlighted.mean(),benign_median=controls.highlighted.median(),
            benign_p90=controls.highlighted.quantile(.9),benign_max=controls.highlighted.max(),
            above_one=(controls.highlighted>.01).mean(),above_two=(controls.highlighted>.02).mean(),
            above_five=(controls.highlighted>.05).mean(),false_regions=controls.false_regions.mean(),
            false_seam=controls.false_regions_touching_seam.mean(),tile_seconds=g.measured_tile_seconds.median(),
            tile_count=g.tiles.mean(),coverage=g.coverage.min()))
    return pd.DataFrame(rows)


def main():
    cases=read(OUT/"cases.json")
    df=pd.DataFrame(read(OUT/"per-image.json"))
    df.to_csv(OUT/"per-image.csv",index=False)
    png=df[df.cohort=="CocoGlide"]
    summary=aggregate(png)
    summary.to_csv(OUT/"png-comparison.csv",index=False)
    complete=summary[(summary.edits==6)&(summary.controls==6)]
    ceilings=[]
    for ceiling in [.01,.02,.05]:
        pool=complete[complete.benign<=ceiling].sort_values(["mean_iou","tile_seconds"],ascending=[False,True])
        ceilings.append(dict(ceiling=ceiling,eligible=len(pool),best=pool.iloc[0][["model","arm","policy","mean_iou","benign"]].to_dict() if len(pool) else None))
    save(OUT/"budgets.json",ceilings)
    family=png[png.label==1].pivot_table(index="family",columns=["model","arm","policy"],values="iou")
    family.to_csv(OUT/"family-iou.csv")
    comparisons={}
    for col in family:
        for baseline in [("pair","full","strict"),(col[0],"full","full")]:
            if baseline not in family or col==baseline:
                continue
            subset=family[col].notna() & family[baseline].notna()
            if subset.sum()==6:
                comparisons["/".join(col)+" vs "+"/".join(baseline)]=paired_family_bootstrap(family[col][subset],family[baseline][subset])
    save(OUT/"family-differences.json",comparisons)
    df["area_stratum"]=pd.cut(df.truth_area,[0,.0025,.01,.05,.15,1.001],labels=["<0.25%","0.25-1%","1-5%","5-15%",">=15%"],right=False)
    edits=df[df.label==1]
    edits.groupby(["group","area_stratum","model","arm","policy"],observed=True).agg(n=("key","size"),
        mean_iou=("iou","mean"),median_iou=("iou","median"),region_recall=("region_recall","mean"),
        pixel_recall=("recall","mean")).to_csv(OUT/"small-regions.csv")
    df[df.group=="compression"].to_csv(OUT/"compression.csv",index=False)
    g=pd.DataFrame([dict(key=r["sha256"],cohort=r["cohort"],**{k:v for k,v in arm.items() if k not in ["regions","box_ids","focus_one","raster_one"]})
        for r in cases for arm in read(OUT/"geometry"/(r["sha256"]+".json"))["scales"]])
    g.to_csv(OUT/"scale-resources.csv",index=False)
    logs=[r for m in ["trufor","fused_sofake","catnet"] for r in read(OUT/(m+"-index.json")).values()]
    stats={}
    for m in ["trufor","fused_sofake","catnet"]:
        group=[r for r in logs if r["model"]==m]
        ok=[r for r in group if r["status"]=="completed"]
        stats[m]=dict(forwards=len(ok),failed=sum(r["status"]=="failed" for r in group),
            unsupported=sum(r["status"]=="unsupported_format" for r in group),max_allocated=max(r["allocated"] for r in ok),
            max_reserved=max(r["reserved"] for r in ok),median_forward_s=float(np.median([r["seconds"] for r in ok])),
            load_s=next((r["load_s"] for r in ok if r["load_s"] is not None),None),max_rss=max(r["rss"] for r in ok))
    save(OUT/"resources.json",dict(detectors=stats,cache_bytes=sum(p.stat().st_size for p in CACHE.rglob("*.npz"))))
    acquired=read(OUT/"acquisition.json")
    prior=read(PRIOR/"cases.json")+read(PRIOR.parents[1]/"phase5b1/v1/controls.json")["rows"]
    def ph(path):
        with Image.open(path) as im:
            return int(perceptual_hash(im),16)
    known={r["sha256"]:r["path"] for r in prior}
    hashes={key:ph(path) for key,path in known.items()}
    screen={}
    for name,r in acquired.items():
        fingerprint=ph(r["path"])
        screen[name]=dict(exact=r["sha256"] in known,
            perceptual_candidates=[k for k,v in hashes.items() if (v^fingerprint).bit_count()<=6])
    save(OUT/"partition-audit.json",dict(development=len(cases),calibration=0,validation=0,
        final_provisioned_by_study=False,known_png_families=6,new_constructed_families=1,planned_tiny_families=97,
        verified_independent_natural_tiny_families=0,prior_inputs_screened=len(known),source_screen=screen,
        limits="Development-only comparison. Unresolved JPEG family IDs and unknown pretraining membership. Bounded screen cannot prove independence."))
    fig,ax=plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
    methods=["full","hann","scale_mean","scale_intersection","scale_support","rescue","focus_one"]
    for model,color in [("trufor","#19767b"),("fused_sofake","#ae552f")]:
        points=complete[(complete.model==model)&complete.policy.isin(methods)&complete.arm.isin(["full","tiles"])].set_index("policy").reindex(methods)
        ax[0].plot(methods,points.mean_iou,"o-",color=color,label=model)
        ax[1].plot(methods,points.benign*100,"o-",color=color,label=model)
    for a in ax:
        a.set_xticks(range(len(methods)),["Full","Tiled","Mean","Intersection","Support","Rescue","Focused"],rotation=32)
        a.legend(fontsize=8)
    ax[0].set(title="Six edited PNGs",ylabel="Mean IoU")
    ax[1].set(title="Six paired source PNGs",ylabel="Mean highlighted area (%)")
    fig.savefig(OUT/"png-tradeoffs.png",dpi=160)
    plt.close(fig)
    # Join direct latency and accuracy on precisely the two timed images.
    timing=pd.DataFrame(read(OUT/"direct-timing.json"))
    timing["policy"]=timing.arm.map({"full":"full","focus_one":"focus_one","exhaustive":"scale_max"})
    scores=png[png.arm.isin(["full","tiles"])][["key","model","policy","label","iou","highlighted"]]
    matched=timing.merge(scores,on=["key","model","policy"],validate="one_to_one")
    matched.to_csv(OUT/"matched-accuracy-cost.csv",index=False)
    print(complete[complete.policy.isin(methods+["strict"])].to_string(index=False))


if __name__=="__main__":
    main()

