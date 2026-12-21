"""Matched CPU replay on the hash-verified, consumed Phase 5B.2 development matrix."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from scripts.phase5b2_policies import model, read5b1

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/phase5d1/v1"


def family_splits(groups):
    for family in sorted(set(groups)):
        yield groups != family, groups == family


def run():
    rows = read5b1("factorial.json")
    controls = {(r["family"],r["role"],r["arm"]):r for r in read5b1("controls.json")["rows"]}
    x, y, groups = [], [], []
    for r in rows:
        jpeg = int(controls[r["family"],r["role"],r["arm"]]["format"]=="JPEG")
        a,b = (r["scores"][k] for k in ("trufor","fused_sofake"))
        x.append([a,b,jpeg,a*jpeg,b*jpeg])
        y.append(int(r["role"]=="edit"))
        groups.append(r["family"])
    x,y,groups = np.asarray(x),np.asarray(y),np.asarray(groups)
    artifact, metrics = [], {}
    for name,net in [("logistic",model()),("tree_depth2",DecisionTreeClassifier(max_depth=2,min_samples_leaf=8,random_state=2028))]:
        forecasts=np.zeros(len(y)); decisions=np.zeros(len(y),dtype=bool)
        for train,test in family_splits(groups):
            net.fit(x[train],y[train])
            scores=net.predict_proba(x)[:,1]
            cutoff=np.quantile([max(scores[(groups==g)&(y==0)]) for g in set(groups[train])],.95,method="higher")
            forecasts[test]=scores[test]
            decisions[test]=scores[test]>cutoff
            for i in np.flatnonzero(test):
                artifact.append(dict(policy=name,family=groups[i],arm=rows[i]["arm"],label=int(y[i]),score=scores[i],cutoff=cutoff,positive=bool(decisions[i])))
        metrics[name]=dict(n=len(y),families=len(set(groups)),coverage=1.,recall=decisions[y==1].mean(),fpr=decisions[y==0].mean(),
                           f1=f1_score(y,decisions),auc=roc_auc_score(y,forecasts),brier=brier_score_loss(y,forecasts))
    baseline=json.loads((ROOT/"research/phase5b2/v1/cv-predictions.json").read_text())
    lookup={(r["family"],r["arm"],r["y"]):r for r in baseline if r["policy"]=="two_plus_jpeg"}
    for r in artifact:
        if r["policy"]=="logistic":
            ref=lookup[r["family"],r["arm"],r["label"]]
            if not np.isclose(r["score"],ref["score"],rtol=0,atol=1e-9) or r["positive"]!=ref["decision"]:
                raise ValueError("Archived logistic replay mismatch")
    with (OUT/"predictions.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(artifact[0]))
        writer.writeheader();writer.writerows(artifact)
    (OUT/"fusion.json").write_text(json.dumps(metrics,indent=2))
    return metrics


if __name__=="__main__":
    print(run())
