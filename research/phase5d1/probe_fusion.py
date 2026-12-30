"""Apply the development-only Phase 5B.2 fitting procedure to this isolated probe."""
import json
import numpy as np
from research.phase5d1.portrait import OUT
from scripts.phase5b2_policies import model, read5b1


def run():
    rows=read5b1("factorial.json")
    def features(a,b,j):
        return [a,b,j,a*j,b*j]
    x=[features(r["scores"]["trufor"],r["scores"]["fused_sofake"],int(r["arm"].endswith("_jpeg"))) for r in rows]
    y=np.array([r["role"]=="edit" for r in rows])
    groups=np.array([r["family"] for r in rows])
    estimator=model().fit(x,y)
    fitted=estimator.predict_proba(x)[:,1]
    cutoff=float(np.quantile([max(fitted[(groups==g)&~y]) for g in set(groups)],.95,method="higher"))
    source=json.loads((OUT/"portrait.json").read_text())
    original={r["name"]:r["score"] for r in source["local_inputs"]}
    inputs={"original":features(original["TruFor"],original["FUSED So-Fake"],1)}
    perturb=json.loads((OUT/"portrait-perturbations.json").read_text())
    for arm in ("50","95"):
        inputs[arm]=features(*(perturb["detectors"][k][arm]["score"] for k in ("trufor","fused_sofake")),1)
    forecasts={k:float(estimator.predict_proba([v])[0,1]) for k,v in inputs.items()}
    record=dict(family=source["sha256"],role="development_diagnostic_only",label_source="submitter",
                reported_regions=["background","clothing","skin retouching"],reviewed_mask=None,
                reference_status="unreliable; see reference-comparison.json",
                training_families=len(set(groups)),training_observations=len(rows),
                policy="two_plus_jpeg refit on consumed development cohort",cutoff=cutoff,scores=forecasts)
    (OUT/"portrait-benchmark.json").write_text(json.dumps(record,indent=2))
    print(cutoff,forecasts)


if __name__=="__main__":
    run()
