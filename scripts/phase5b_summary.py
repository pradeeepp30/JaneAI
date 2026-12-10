"""Summarize experimental endpoints with explicit eligibility and paired families."""
import json
from collections import Counter

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from scripts.phase5b_controls import OUT,ROOT,save


def summarize(values):
    positives=[v for v in values if v["role"]=="edit"]
    negatives=[v for v in values if v["role"]=="source"]
    eligible=[v for v in values if v["flag"] is not None]
    scored=[v for v in values if v["score"] is not None]
    both=len({v["role"] for v in scored})==2
    group={(v["family"],v["role"]):v["score"] for v in scored}
    diffs=[v["score"]-group[v["family"],"source"] for v in scored if v["role"]=="edit" and (v["family"],"source") in group]
    return dict(n=len(values),positive=len(positives),negative=len(negatives),decided=len(eligible),
        abstained=len(values)-len(eligible),positive_flags=sum(v["flag"] is True for v in positives),
        benign_flags=sum(v["flag"] is True for v in negatives),
        positive_decided=sum(v["flag"] is not None for v in positives),
        benign_decided=sum(v["flag"] is not None for v in negatives),
        auroc=float(roc_auc_score([v["role"]=="edit" for v in scored],[v["score"] for v in scored])) if both else None,
        ap=float(average_precision_score([v["role"]=="edit" for v in scored],[v["score"] for v in scored])) if both else None,
        paired_families=len(diffs),edit_score_above_source=sum(d>0 for d in diffs),
        mean_paired_delta=float(np.mean(diffs)) if diffs else None)


def main():
    profile=json.loads((ROOT/"config/advanced_edits.json").read_text())
    models={"TruFor":"trufor","FUSED OpenSDID":"fused_opensdi","FUSED So-Fake":"fused_sofake",
            "DetectiveSAM newer-editor release":"sota_top"}
    inputs=json.loads((OUT/"controls.json").read_text())["rows"]
    rows=[json.loads(p.read_text()) for p in sorted((OUT/"worker").glob("*.json"))]
    assert len(rows)==102
    arms={}
    for arm in ("native","500_jpeg","1024_png"):
        subset=[r for r in rows if r["arm"]==arm]
        assert len({(r["family"],r["role"]) for r in subset})==34
        fields={}
        for name in [*models,"fitted","integrity"]:
            vals=[]
            for r in subset:
                assessment=r["assessment"] or {}
                if name in models:
                    det=next((d for d in r["detectors"] if d["name"]==name and d["status"]=="completed"),{})
                    score=det.get("raw_score")
                    flag=None if score is None else score>profile["test"][models[name]]["threshold"]
                else:
                    score=r["local"]["score"] if r["local"]["status"]=="completed" else None
                    flag=r["local"]["review_required"] if score is not None else None
                    if name=="integrity":
                        flag={"Suspected manipulation":True,"No manipulation detected":False}.get(assessment.get("integrity"))
                        score=None
                vals.append(dict(role=r["role"],family=r["family"],score=score,flag=flag))
            fields[name]=summarize(vals)
        prop={}
        for role in ("source","edit"):
            sample=[r for r in subset if r["role"]==role]
            prop[role]=dict(Counter((r["assessment"] or {}).get("origin","unavailable") for r in sample))
        origins={}
        for arch in ("bfree","dda"):
            raw={role:[d["raw_score"] for r in subset if r["role"]==role for d in r["detectors"]
                       if d["architecture"]==arch and d["status"]=="completed"] for role in ("source","edit")}
            origins[arch]={k:dict(n=len(v),mean=float(np.mean(v)) if v else None) for k,v in raw.items()}
        arm_inputs=[r for r in inputs if r["arm"]==arm]
        fields["bytes_only_auc"]=float(roc_auc_score([r["role"]=="edit" for r in arm_inputs],[r["bytes"] for r in arm_inputs]))
        fields.update(origin=prop,generation_raw=origins,
                      status=dict(Counter(r["status"] for r in subset)),
                      catnet=dict(Counter((r["assessment"] or {}).get("localization",{}).get("streams",{}).get("catnet","unavailable") for r in subset)))
        arms[arm]=fields
    performance=dict(n=len(rows),seconds_total=sum(r["seconds"] for r in rows),
                     seconds_median=float(np.median([r["seconds"] for r in rows])),
                     seconds_p95=float(np.percentile([r["seconds"] for r in rows],95)))
    for key in ["peak_allocated_bytes","peak_reserved_bytes"]:
        vals=[r["performance"][key] for r in rows if r["performance"] and r["performance"].get(key) is not None]
        performance[key]=max(vals,default=None)
    performance["largest_sampled_rss"]=max((r["performance"]["memory_after"]["process_rss_bytes"]
                for r in rows if r["performance"] and r["performance"].get("memory_after")),default=None)
    by_status={}
    for r in rows:
        for d in r["detectors"]:
            by_status.setdefault(d["name"],Counter())[d["status"]]+=1
    save(OUT/"baseline-summary.json",dict(arms=arms,performance=performance,detector_status=by_status))
    spatial=json.loads((OUT/"spatial.json").read_text())
    sums={}
    for fmt in ("paired_jpeg","trufor_only"):
        subset=[r for r in spatial if (r["catnet_status"]=="completed")== (fmt=="paired_jpeg")]
        sums[fmt]={}
        for policy in sorted({p for r in subset for p in r["policies"]}):
            records=[r for r in subset if policy in r["policies"]]
            stats={}
            for edited,keys in [(True,["iou","dice","recall"]),(False,["highlighted","false_regions"])]:
                sample=[r["policies"][policy] for r in records if r["edited"]==edited]
                stats["edited" if edited else "controls"]=len(sample)
                for key in keys:
                    v=[s[key] for s in sample if s[key] is not None]
                    stats[key]=float(np.mean(v)) if v else None
            sums[fmt][policy]=stats
    dis=[r["disagreement_fraction"] for r in spatial if "disagreement_fraction" in r]
    save(OUT/"spatial-summary.json",dict(policies=sums,mean_disagreement=float(np.mean(dis)),paired_maps=len(dis)))
if __name__=="__main__":
    main()
