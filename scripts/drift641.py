"""Localize the stored Deep score drift, without changing any fitted parameters."""
import json
from pathlib import Path
from src.models.edit_ensemble import apply_edit_review,read_edit_ensemble

root=Path("performance/phase641")
def load(name):
    return json.loads((root/name).read_text())

a,b=load("native-full.json"),load("linux-full.json")
assert a["input"]==b["input"] and a["pixels"]==b["pixels"]
first=next((i for i,(x,y) in enumerate(zip(a["rows"],b["rows"],strict=True)) if x!=y),None)
ref=load("../phase64/native-cuda.json")
linux=load("../phase64/cuda-linux-default.json")
assert ref["input"]==linux["input"]==a["input"]
names={"trufor":"TruFor","sota_top":"DetectiveSAM newer-editor release",
       "fused_opensdi":"FUSED OpenSDID","fused_sofake":"FUSED So-Fake"}
def scores(out):
    return {k:out["detectors"][name][1] for k,name in names.items()}
x=scores(ref["deep"])
y=scores(linux["runs"][2]["outputs"])
def evaluate(values):
    return apply_edit_review(values,read_edit_ensemble())[0]
assert abs(evaluate(x)-ref["deep"]["local"]["score"])<1e-10
assert abs(evaluate(y)-linux["runs"][2]["outputs"]["local"]["score"])<1e-10
report=dict(first=first,layer=a["rows"][first][0] if first is not None else None,
            input_equal=a["rows"][0]==b["rows"][0],native=evaluate(x),linux=evaluate(y),
            one_stream_delta={k:evaluate({**x,k:y[k]})-evaluate(x) for k in names})
print(report)
(root/"drift.json").write_text(json.dumps(report,indent=2))
