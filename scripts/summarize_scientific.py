"""Summarize measured Phase 5A runs by task and matched cohort."""
import argparse
import csv
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn import metrics as m


def divide(x, n):
    return float(x/n) if n else None


def classify(rows):
    """Rows include label, binary decision or None, optional ranking score and execution status."""
    accepted = [r for r in rows if r["pred"] is not None]
    truth = [r["label"] for r in accepted]
    pred = [r["pred"] for r in accepted]
    tn, fp, fn, tp = map(int,m.confusion_matrix(truth,pred,labels=[0,1]).ravel())
    eligible = sum(r["status"] != "unsupported" for r in rows)
    ranked = [r for r in rows if r["score"] is not None]
    y, s = [r["label"] for r in ranked], [r["score"] for r in ranked]
    both = len(set(y)) == 2
    out = dict(requested=len(rows),eligible=eligible,accepted=len(pred),unsupported=len(rows)-eligible,
               failed=sum(r["status"]=="failed" for r in rows),abstained=sum(r["status"]=="abstained" for r in rows),
               skipped=sum(r["status"]=="skipped" for r in rows),
               score_only=sum(r["status"]=="score_only" for r in rows),scored=sum(r["score"] is not None for r in rows),
               coverage=divide(len(pred),eligible),correct_per_eligible=divide(tp+tn,eligible),
               accuracy=divide(tp+tn,len(pred)),risk=divide(fp+fn,len(pred)),tp=tp,tn=tn,fp=fp,fn=fn,
               recall=divide(tp,tp+fn),specificity=divide(tn,tn+fp),fpr=divide(fp,tn+fp),fnr=divide(fn,fn+tp),
               precision=divide(tp,tp+fp),f1=divide(2*tp,2*tp+fp+fn),score_count=len(y),
               macro_f1=float(m.f1_score(truth,pred,average="macro",labels=[0,1],zero_division=0)) if len(set(truth))==2 else None,
               mcc=float(m.matthews_corrcoef(truth,pred)) if len(set(truth))==2 and len(set(pred))==2 else None,
               auroc=float(m.roc_auc_score(y,s)) if both else None,auprc=float(m.average_precision_score(y,s)) if both else None)
    out["balanced_accuracy"] = (out["recall"]+out["specificity"])/2 if tp+fn and tn+fp else None
    curves = {}
    if both:
        fpr,tpr,_ = m.roc_curve(y,s)
        p,r,_ = m.precision_recall_curve(y,s)
        curves.update(fpr=fpr.tolist(),tpr=tpr.tolist(),precision=p.tolist(),recall=r.tolist())
    return out,curves


def calibration(y,p):
    """Equal-width ten-bin ECE. Caller must establish a calibrated probability contract."""
    y,p=np.asarray(y),np.asarray(p)
    if not len(p) or not np.isin(y,[0,1]).all() or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError("Invalid calibration sample")
    bins=np.minimum((p*10).astype(int),9)
    reliability=[dict(n=int((bins==i).sum()),p=float(p[bins==i].mean()),observed=float(y[bins==i].mean()))
                 for i in sorted(set(bins))]
    return dict(brier=float(np.mean((p-y)**2)), nll=float(m.log_loss(y,p,labels=[0,1])),
                ece=sum(b["n"]*abs(b["observed"]-b["p"]) for b in reliability)/len(y),bins=reliability)


def extract(r, spec):
    task=r["task"]
    def item(model,score,pred,status):
        return dict(sample=r["sample"],family=r["family"],task=task,cohort=r["cohort"],variant=r["variant"],
                    model=model,label=r["label"],score=score,pred=pred,status=status)
    for d in r["detectors"]:
        role=d["specialization"]
        if task=="B" and role=="generation" and d.get("status")=="completed":
            raw=d["raw_score"]
            yield item(d["name"]+" (origin response on edit task)",raw,int(raw>=spec["decision_threshold"]),"accepted")
        if (task=="A" and role!="generation") or (task=="C" and role!="facial") or (task=="B" and role!="localization"):
            continue
        if task=="B" and d["name"]=="CAT-Net v2":
            continue  # Evaluated against masks; it has no image classification policy.
        score=d.get("raw_score") if d["status"]=="completed" else None
        pred={"fake":1,"real":0}.get(str(d.get("predicted_class")).lower()) if task!="B" else None
        if task=="B" and score is not None and "trufor" in d["name"].lower():
            pred=int(score>spec["trufor_cutoff"])
        elif task=="B" and score is not None and d["name"] in spec.get("specialist_thresholds",{}):
            pred=int(score>spec["specialist_thresholds"][d["name"]])
        if task=="B" and pred is None and score is not None:
            # Specialist continuous response only. It has no standalone operating policy.
            status="score_only"
        else:
            status={"failed":"failed","unsupported":"unsupported","not_applicable":"unsupported",
                    "completed":"accepted" if pred is not None else "abstained"}.get(d["status"],"skipped")
        yield item(d["name"],score,pred if score is not None else None,status)
    dim,classes={"A":("origin",["Photographic","AI-generated"]),"B":("integrity",["No manipulation detected","Suspected manipulation"]),
                 "C":("facial_integrity",["No facial manipulation detected","Suspected facial manipulation"])}[task]
    value=(r["assessment"] or {}).get(dim)
    pred=classes.index(value) if value in classes else None
    score=r["local"].get("score") if task=="B" else None
    yield item("Worker "+dim,score,pred,"failed" if r["status"]=="failed" else "abstained" if pred is None else "accepted")
    if task=="A":
        verdict=r["verdict"]
        pred={"Likely Fake":1,"Likely Real":0}.get(verdict)
        yield item("Quick Scan fused verdict",r["score"],pred,"failed" if r["status"]=="failed" else "abstained" if pred is None else "accepted")


def write_csv(path,rows):
    if rows:
        with path.open("w",newline="",encoding="utf8") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def summarize(folder):
    experiment=json.loads((folder/"experiment.json").read_text())
    profile=Path("config/local_edits.json")
    from scripts.phase5_manifest import digest
    if digest(profile)!=experiment["config"]["config/local_edits.json"]:
        raise ValueError("Frozen profile changed")
    cfg=dict(trufor_cutoff=json.loads(profile.read_text())["review_threshold"],
             decision_threshold=experiment["options"][next(iter(experiment["options"]))]["threshold"])
    if any(r["task"]=="B" for r in experiment["manifest"]):
        advanced=Path("config/advanced_edits.json")
        if digest(advanced)!=experiment["config"]["config/advanced_edits.json"]:
            raise ValueError("Frozen edit thresholds changed")
        from src.api.advanced_edits import NAMES
        operating=json.loads(advanced.read_text())["test"]
        cfg["specialist_thresholds"]={name:operating[key]["threshold"] for key,name in NAMES.items()}
    groups=defaultdict(list)
    observations=[]
    runtimes=[]
    pairs=defaultdict(dict)
    expected={(r["id"],v) for r in experiment["manifest"] for v in (experiment["variants"] if r["task"]=="A" else ["original"])}
    for sample,variant in sorted(expected):
        path=folder/(sample+"-"+variant+".json")
        if not path.exists():
            raise ValueError("Experiment incomplete: "+path.name)
        r=json.loads(path.read_text())
        if experiment.get("schema",1)>=2:
            from scripts.phase5_run import verify_resume
            verify_resume(r,next(s for s in experiment["manifest"] if s["id"]==sample),variant,folder.name)
        if r["experiment"]!=folder.name or r["sample"]!=sample or r["variant"]!=variant:
            raise ValueError("Wrong experiment or sample")
        runtimes.append(dict(sample=sample,variant=variant,task=r["task"],seconds=r["seconds"],
                            peak_allocated=(r["performance"] or {}).get("peak_allocated_bytes"),
                            peak_reserved=(r["performance"] or {}).get("peak_reserved_bytes")))
        for row in extract(r,cfg):
            observations.append(row)
            groups[row["task"],row["cohort"],row["variant"],row["model"]].append(row)
            if variant=="original" and row["pred"] is not None:
                pairs[row["task"],row["model"]][sample]=row["pred"]==row["label"]
    additional=folder/"community-origin.json"
    if additional.is_file():
        report=json.loads(additional.read_text())
        sources={r["id"]:r for r in experiment["manifest"] if r["task"]=="A"}
        if sorted(sources)!=sorted(r["id"] for r in report["rows"]):
            raise ValueError("Independent whole-image run does not match the manifest")
        for r in report["rows"]:
            src=sources[r["id"]]
            row=dict(sample=r["id"],family=src["family"],task="A",cohort=src["cohort"],variant="original",
                     model=report["model"],label=src["label"],score=r["score"],pred=r["prediction"],status="accepted")
            observations.append(row)
            groups["A",src["cohort"],"original",report["model"]].append(row)
            pairs["A",report["model"]][r["id"]]=row["pred"]==row["label"]
    tables,curves,comparisons=[],[],[]
    for (task,cohort,variant,model),items in groups.items():
        fields=dict(task=task,cohort=cohort,variant=variant,model=model)
        metrics,curve=classify(items)
        tables.append({**fields,**metrics})
        if curve:
            curves.append({**fields,**curve})
    for ((ta,a),ra),((tb,b),rb) in combinations(pairs.items(),2):
        if ta!=tb:
            continue
        common=ra.keys() & rb.keys()
        comparisons.append(dict(task=ta,a=a,b=b,common=len(common),a_only=sum(ra[i] and not rb[i] for i in common),
                                b_only=sum(rb[i] and not ra[i] for i in common),both_wrong=sum(not ra[i] and not rb[i] for i in common)))
    for name,rows in [("metrics",tables),("observations",observations),("runtime",runtimes),("paired",comparisons)]:
        write_csv(folder/(name+".csv"),rows)
    (folder/"curves.json").write_text(json.dumps(curves,allow_nan=False))
    view=dict(id=folder.name,samples=len(experiment["manifest"]),worker_runs=len(expected),
              boundary="Previously examined development images. Training overlap unresolved.",
              rows=[r for r in tables if r["variant"]=="original"])
    (folder/"summary.json").write_text(json.dumps(view,indent=2,allow_nan=False))
    return view


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    summarize(cli.parse_args().folder)
