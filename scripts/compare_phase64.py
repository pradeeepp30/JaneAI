"""Re-evaluate the stored score gates against current native runs without inference."""
import json
from scripts.smoke_phase64 import OUT, GOLD, compare


def summarize(profile):
    read=lambda name: json.loads((OUT/(name+".json")).read_text())
    native=read("native" if profile=="cpu" else "native-cuda")
    doc=read(profile)
    baseline=json.loads(GOLD.read_text())
    if not (native["input"]==doc["input"]==baseline["input"]):
        raise ValueError("Input mismatch")
    runs=doc["runs"]
    if [r["mode"] for r in runs]!=["quick","quick","deep","deep"]:
        raise ValueError("Incomplete run set")
    rows=[]
    for run in runs:
        mode=run["mode"]
        reference=native[mode]
        actual=run["outputs"]
        if not actual["models"] or run["performance"]["failed_detectors"]:
            raise ValueError("Missing detector evidence")
        if mode=="deep" and (not reference["maps"] or reference["maps"].keys()!=actual["maps"].keys()):
            raise ValueError("Missing maps")
        row=dict(mode=mode,seconds=run["seconds"],same_device=compare(actual,reference),
                 local_delta=abs(actual["local"]["score"]-reference["local"]["score"]) if mode=="deep" else None,
                 detector_deltas={k:abs(v[1]-reference["detectors"][k][1]) for k,v in actual["detectors"].items()
                                  if v[1] is not None and reference["detectors"][k][1] is not None})
        rows.append(row)
    return rows


if __name__=="__main__":
    report={p:summarize(p) for p in ("cpu","cuda")}
    (OUT/"parity.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    for profile,rows in report.items():
        for row in rows:
            print(profile,row["mode"],row["same_device"])
    raise SystemExit(int(not all(r["same_device"]["passed"] for rows in report.values() for r in rows)))
