"""Compare archived complete production assessments on their exact matched arms."""
import pandas as pd
from .study import BASE, OUT, pinned, read, save


def main():
    root=BASE/"research/phase5b1/v1"
    matched=pd.read_csv(OUT/"per-image.csv")
    matched=matched[matched.policy=="always_two"].set_index(["family","arm","y"])
    rows=[]
    for path in sorted((root/"worker").glob("*.json")):
        r=read(pinned("phase5b1","worker/"+path.name))
        idx=(r["family"],r["arm"],int(r["role"]=="edit"))
        if idx not in matched.index:
            continue
        other=matched.loc[idx]
        if r["sha256"]!=other.key:
            raise ValueError("complete worker input mismatch")
        rows.append(dict(key=other.key,family=r["family"],arm=r["arm"],y=idx[2],assessment=r["assessment"],
                         performance=r["performance"],status=r["status"],record_sha256=r["record_sha256"],
                         pair_decision=other.decision))
    save("production-assessments.json",rows)
    counts=pd.DataFrame([dict(arm=r["arm"],y=r["y"],finding=r["assessment"]["integrity"],
                              pair=r["pair_decision"]) for r in rows]).value_counts().rename("n")
    counts.to_csv(OUT/"production-comparison.csv")
    print(len(rows),"complete matched worker assessments")


if __name__=="__main__":
    main()
