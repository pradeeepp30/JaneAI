"""Paired source-family analysis of frozen margins and the full processing design."""
import json
from collections import defaultdict
import numpy as np
from scripts.phase5b_controls import OUT,save


def main():
    data=json.loads((OUT/"factorial.json").read_text())
    groups=json.loads((OUT/"instruction-groups.json").read_text())
    index={("coco:"+family):name for name,ids in groups.items() for family in ids}
    assert len(index)==17 and set(index)=={r["family"] for r in data}
    table={(r["family"],r["role"],r["arm"]):r["margin"] for r in data}
    effects={}
    rng=np.random.default_rng(1707)
    for role in ("source","edit"):
        for a,b in [("500_png","500_jpeg"),("1024_png","1024_jpeg"),("500_png","1024_png"),("500_jpeg","1024_jpeg")]:
            left=np.array([table[f,role,a] for f in sorted(index)])
            right=np.array([table[f,role,b] for f in sorted(index)])
            diff=right-left
            means=rng.choice(diff,size=(10000,len(diff)),replace=True).mean(axis=1)
            effects[f"{role}:{b} minus {a}"]=dict(families=len(diff),mean_margin_difference=float(diff.mean()),
                descriptive_resample_interval=np.quantile(means,[.025,.975]).tolist(),flags_added=int(((left<=.5)&(right>.5)).sum()),
                flags_lost=int(((left>.5)&(right<=.5)).sum()))
    ops=defaultdict(dict)
    for arm in sorted({r["arm"] for r in data}):
        for group,ids in groups.items():
            scores=[table["coco:"+i,"edit",arm] for i in ids]
            ops[arm][group]=dict(n=len(scores),flags=sum(v>.5 for v in scores))
    save(OUT/"paired-factors.json",dict(effects=effects,instruction_strata=ops))
if __name__=="__main__":
    main()
