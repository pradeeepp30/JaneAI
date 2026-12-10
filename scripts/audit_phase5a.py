"""Read-only checks of the frozen research artifacts. Print JSON to stdout."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import expit, logit
from scipy.stats import rankdata

from scripts.phase5_manifest import asset, digest, validate

BASE = Path("results/phase5a")


def check_metrics(folder):
    records = pd.read_csv(folder / "observations.csv")
    published = pd.read_csv(folder / "metrics.csv")
    keys = ["task", "cohort", "variant", "model"]
    checked = 0
    for key, group in records.groupby(keys):
        report = published.set_index(keys).loc[key]
        decided = group.dropna(subset=["pred"])
        y, pred = decided.label, decided.pred
        counts = [int(((y == truth) & (pred == guess)).sum()) for truth, guess in [(0,0),(0,1),(1,0),(1,1)]]
        assert counts == list(report[["tn","fp","fn","tp"]])
        eligible = sum(group.status != "unsupported")
        assert eligible == report.eligible and len(group) == report.requested
        if eligible:
            assert np.isclose(report.coverage, len(decided)/eligible)
        rank = group.dropna(subset=["score"])
        positives = int(rank.label.sum())
        negatives = len(rank) - positives
        if positives and negatives:
            ranks = rankdata(rank.score)
            auc = (ranks[rank.label==1].sum()-positives*(positives+1)/2)/(positives*negatives)
            bins = rank.groupby("score",sort=True).label.agg(["sum","size"]).iloc[::-1]
            ap = ((bins["sum"]/positives)*bins["sum"].cumsum()/bins["size"].cumsum()).sum()
            assert np.allclose([auc,ap], [report.auroc,report.auprc])
            checked += 1
        else:
            assert pd.isna(report.auroc) and pd.isna(report.auprc)
    return dict(groups=len(published),two_class_rankings=checked,observations=len(records))


def spatial():
    old = pd.read_csv(BASE/"spatial.csv")
    sources = pd.read_csv("data/hybrid_probe/manifest.csv").set_index("sha256")
    rows = []
    for sha, group in old.groupby("sha256"):
        if not ((group.model=="binary intersection").any() and sources.loc[sha,"label"]==1):
            continue
        with Image.open(asset(sources.loc[sha,"mask"])) as im:
            mask=np.asarray(im.convert("L"))>127
        size=mask.shape[::-1]
        def iou(pred):
            return float((mask & pred).sum()/(mask | pred).sum())
        membership=[]
        for model in ["trufor","catnet"]:
            file=Path("results/phase3-probe")/(model+"-"+sha+".npz")
            assert digest(file)==group.loc[group.model==model,"map_sha256"].item()
            with np.load(file,allow_pickle=False) as z:
                pred=cv2.resize(z["anomaly"],size,interpolation=cv2.INTER_LINEAR)>=.5
            assert np.isclose(iou(pred),group.loc[group.model==model,"iou"].item())
            membership.append(pred)
        rows.append(dict(cohort=group.cohort.iloc[0],a=iou(membership[0]),b=iou(membership[1]),
            intersection=iou(membership[0]&membership[1]),published=group.loc[group.model=="binary intersection","iou"].item()))
    return pd.DataFrame(rows).groupby("cohort").agg(n=("a","size"),trufor=("a","mean"),catnet=("b","mean"),
        matched_intersection=("intersection","mean"),published_intersection=("published","mean")).to_dict("index")


def archive():
    raw=pd.read_csv("results/combined_evaluation/predictions.csv",dtype={"group":str})
    profile=json.loads(Path("config/combined.json").read_text())
    assert digest(Path("config/combined.json"))==digest(Path("results/combined_evaluation/combined.json"))
    value=profile["intercept"]+raw.has_face.astype(int)*profile["has_face_coefficient"]
    for model,cfg in profile["models"].items():
        value+=cfg["coefficient"]*logit(raw[model].fillna(.5).clip(1e-6,1-1e-6))
    diff=float(abs(expit(value)-raw.combined).max())
    assert diff<1e-12
    face=raw[(raw.domain=="face_manipulation")&(raw.split=="test")].copy()
    pe=next(m for m in profile["models"] if "GenD PE" in m)
    face["delta"]=((face.combined>=.5)==face.label).astype(int)-((face[pe]>=.5)==face.label).astype(int)
    groups=face.groupby("group").delta.mean().to_numpy()
    means=np.random.default_rng(1707).choice(groups,(20000,len(groups))).mean(axis=1)
    edits=pd.read_csv("results/fused_evaluation/predictions.csv")
    edit=json.loads(Path("config/advanced_edits.json").read_text())
    eta=sum(coef*logit(edits[name].clip(1e-6,1-1e-6)) for name,coef in edit["coefficients"].items())+edit["intercept"]
    margins=[logit(expit(eta).clip(1e-6,1-1e-6))-logit(edit["stack_review_threshold"])]
    margins.extend(logit(edits[k].clip(1e-6,1-1e-6))-logit(v) for k,v in edit["specialist_cutoffs"].items())
    strength=expit(np.max(margins,axis=0))
    edit_diff=float(abs(strength-edits.review_strength).max())
    assert edit_diff<1e-8
    return dict(combined_rows=len(raw),max_delta=diff,edit_rows=len(edits),edit_max_delta=edit_diff,
        face_groups=len(groups),paired_accuracy_delta=float(groups.mean()),bootstrap95=np.quantile(means,[.025,.975]).tolist())


def main():
    folder=next(BASE.glob("*/community-origin.json")).parent
    spec=json.loads((folder/"experiment.json").read_text())
    assert hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()==folder.name
    assert all(digest(Path(k))==v for k,v in spec["config"].items())
    splits=pd.read_json(BASE/"internal-face-splits.json")
    assert splits.groupby("family").experimental_split.nunique().max()==1
    assert splits.groupby("sha").experimental_split.nunique().max()==1
    inputs=spec["manifest"]
    validate(inputs)
    edit_inputs=pd.read_csv("results/fused_evaluation/predictions.csv")
    edit_inputs["digest"]=[digest(asset(p)) for p in edit_inputs.path]
    overlap={}
    for split,group in edit_inputs.groupby("split"):
        targets=[r for r in inputs if r["task"]=="B"]
        overlap[split]=dict(exact=sum(r["sha256"] in set(group.digest) for r in targets),
            known_family=sum(bool(r["family"]) and r["family"].split(":",1)[1] in set(group.group) for r in targets))
    print(json.dumps(dict(experiment=folder.name,metrics=check_metrics(folder),spatial=spatial(),archive=archive(),
        historical_edit_overlap=overlap,internal_face_groups=splits.groupby("experimental_split").family.nunique().to_dict(),
        launch_files_changed=[k for k,v in spec["protocol_files"].items() if digest(Path(k))!=v]),indent=2))


if __name__=="__main__":
    main()
