"""Export measured robustness, risk/coverage and resource comparisons for one completed experiment."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def export(folder):
    obs=pd.read_csv(folder/"observations.csv")
    orig=obs[obs.variant=="original"]
    resources=[]
    for file in folder.glob("*-original.json"):
        r=json.loads(file.read_text())
        for d in r["detectors"]:
            resources.append(dict(sample=r["sample"],task=r["task"],model=d["name"],device=d["device"],status=d["status"],
                seconds=d.get("inference_seconds"),load_seconds=d.get("load_seconds"),peak_bytes=d.get("peak_allocated_bytes")))
    if (folder/"community-origin.json").is_file():
        independent=json.loads((folder/"community-origin.json").read_text())
        for r in independent["rows"]:
            resources.append(dict(sample=r["id"],task="A",model=independent["model"],device=None,status="completed",
                seconds=r["seconds"],load_seconds=None,peak_bytes=None))
    telemetry=pd.DataFrame(resources)
    telemetry.to_csv(folder/"per-model-resources.csv",index=False)
    same=orig.merge(telemetry,on=["task","model","sample"],suffixes=("","_run"))
    same=same.dropna(subset=["pred","seconds"]).copy()
    same["correct"]=same.pred==same.label
    costs=same.groupby(["task","model"]).agg(n=("sample","size"),correct=("correct","sum"),accuracy=("correct","mean"),
        median_seconds=("seconds","median"),p95_seconds=("seconds",lambda x:x.quantile(.95)),peak_bytes=("peak_bytes","max")).reset_index()
    costs.to_csv(folder/"cost-accuracy.csv",index=False)
    merged=obs[obs.variant!="original"].merge(orig,on=["task","model","sample"],suffixes=("","_original"))
    merged["delta"]=merged.score-merged.score_original
    merged["abstention_changed"]=merged.pred.isna()!=merged.pred_original.isna()
    merged["decision_changed"]=np.where(merged.pred.notna() & merged.pred_original.notna(),merged.pred!=merged.pred_original,np.nan)
    merged.to_csv(folder/"paired-transforms.csv",index=False)
    # Diagnostic confidence ordering for single origin detectors only, grouped by tied margin.
    curves=[]
    for model,group in orig[(orig.task=="A") & orig.model.isin(telemetry.model)].dropna(subset=["pred","score"]).groupby("model"):
        g=group.assign(margin=(group.score-.5).abs(),error=group.pred!=group.label)
        for margin in sorted(set(g.margin),reverse=True):
            keep=g[g.margin>=margin]
            curves.append(dict(model=model,margin=margin,n=len(g),accepted=len(keep),coverage=len(keep)/len(g),risk=keep.error.mean()))
    pd.DataFrame(curves).to_csv(folder/"risk-coverage.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for ax,task in zip(axes,["A","C"]):
        part=costs[costs.task==task].sort_values("median_seconds")
        labels=[n.split(" (")[0] for n in part.model]
        ax.barh(labels,part.median_seconds,color="#376477")
        ax.set_xlabel("Median inference time (seconds)")
        ax.set_title({"A":"Whole-image origin","C":"Facial manipulation"}[task])
        for y,(_,row) in enumerate(part.iterrows()):
            ax.annotate(f" {int(row.correct)}/{row.n} correct",(row.median_seconds,y),va="center",fontsize=8)
        ax.margins(x=.4)
    fig.suptitle("Frozen detector performance on original development inputs")
    fig.savefig(folder/"cost-accuracy.png",dpi=180)
    plt.close(fig)
    summary=json.loads((folder/"summary.json").read_text())
    summary["cost"]=json.loads(costs.to_json(orient="records"))
    robustness=merged.groupby(["model","variant"]).agg(pairs=("sample","size"),paired_decisions=("decision_changed","count"),
              decision_flips=("decision_changed",lambda x:x.sum(min_count=1)),
              abstention_changes=("abstention_changed","sum"),score_pairs=("delta","count"),
              mean_abs_delta=("delta",lambda x:x.abs().mean())).reset_index()
    summary["robustness"]=json.loads(robustness.to_json(orient="records"))
    summary["curves"]=[r for r in json.loads((folder/"curves.json").read_text()) if r["variant"]=="original"]
    calibration=folder.parent/"archival-calibration.json"
    if calibration.is_file():
        summary["archival_calibration"]=json.loads(calibration.read_text())
    spatial=folder.parent/"spatial.csv"
    if spatial.is_file():
        maps=pd.read_csv(spatial)
        by=maps.groupby(["model","cohort","label"]).agg(requested=("status","size"),masks_with_iou=("iou","count"),
            unsupported=("status",lambda x:(x=="unsupported").sum()),mean_iou=("iou","mean"),
            false_positive_area=("false_positive_fraction","mean")).reset_index()
        summary["archival_spatial"]=json.loads(by.to_json(orient="records"))
    temp=folder/"summary.tmp"
    temp.write_text(json.dumps(summary,indent=2,allow_nan=False))
    temp.replace(folder/"summary.json")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    export(cli.parse_args().folder)
