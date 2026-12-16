"""Replay area-triggered spatial policies. Join reference metrics only after action selection."""
import pandas as pd
from .study import OUT, pinned, read, save

def select(fmt, highlighted, policy, coefficients):
    if not 0 <= highlighted <= 1:
        raise ValueError("invalid observed mask area")
    if fmt not in {"PNG","JPEG"}:
        return None
    if policy == "full" or (policy=="selective" and not .01<=highlighted<=.20):
        return "full"
    if fmt=="JPEG":
        return "strict" if coefficients and policy!="focus" else None
    return "focus_one" if policy=="focus" else "scale_intersection"


def main():
    archived = pd.read_csv(pinned("phase5b5","spatial-images.csv"))
    png = pd.read_csv(pinned("phase5b4","per-image.csv"))
    rows, traces = [], []
    for key, group in archived.groupby("key"):
        fmt = group.format.iloc[0]
        jpeg = fmt=="JPEG"
        head = "trufor" if jpeg else "fused_sofake"
        baseline = group[group.policy==("trufor" if jpeg else "fused_sofake/full")].iloc[0]
        for policy in (["full","always","selective"] if jpeg else ["full","always","selective","focus"]):
            chosen = select(fmt,baseline.highlighted,policy,jpeg and "catnet" in set(group.policy))
            actions = [head+"/full"]
            fine, tiles = 0., 0
            blocked = chosen is None
            if blocked or chosen=="full":
                result = baseline
            elif jpeg:
                result = group[group.policy=="cand_c_high_only"].iloc[0]
                actions.append("catnet/original_coefficients")
            else:
                result = png[(png.key==key)&(png.model==head)&(png.arm=="tiles")&(png.policy==chosen)].iloc[0]
                tiles = int(result.tiles)
                geo = read(pinned("phase5b4","geometry/"+key+".json"))
                scale = next(g for g in geo["scales"] if g["model"]==head and g["arm"]=="tiles")
                fine = scale["focus_one"]["fine_coverage"] if chosen=="focus_one" else scale["coverage"]
                actions.append(head+"/"+chosen)
            trace = dict(schema=1,task="spatial",key=key,format=fmt,policy=policy,
                         observed_full_area=float(baseline.highlighted),actions=actions,
                         reason="specialist evidence unavailable; coarse evidence retained" if blocked else "fixed policy" if policy!="selective" else "observed full area inside [1%,20%]" if len(actions)>1 else "outside escalation band",
                         fine_coverage=fine,full_coverage=1.,tiles=tiles,output=chosen,
                         unexamined_fine_fraction=1-fine)
            traces.append(trace)
            rows.append(dict(key=key,format=fmt,policy=policy,family=baseline.family,y=int(result.label),
                             choice=chosen,heads=2 if jpeg and chosen=="strict" else 1,tiles=tiles,fine_coverage=fine,
                             **{k:result[k] for k in ("iou","recall","region_recall","false_regions","highlighted")}))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"spatial-images.csv",index=False)
    metrics = []
    for (fmt,p),g in df.groupby(["format","policy"]):
        a,b = g[g.y==1],g[g.y==0]
        area = b.highlighted.mean()
        metrics.append(dict(format=fmt,policy=p,edits=len(a),controls=len(b),iou=a.iou.mean(),
                            pixel_recall=a.recall.mean(),region_recall=a.region_recall.mean(),
                            control_area=area,false_regions=b.false_regions.mean(),tiles=g.tiles.mean(),
                            heads=g.heads.mean(),fine_coverage=g.fine_coverage.mean(),escalations=g.choice.ne("full").sum(),
                            **{f"violations_{n}pct":(b.highlighted>n/100).sum() for n in (1,2,5)},
                            **{f"mean_within_{n}pct":area<=n/100 for n in (1,2,5)}))
    pd.DataFrame(metrics).to_csv(OUT/"spatial-metrics.csv",index=False)
    save("spatial-traces.json",traces)


if __name__=="__main__":
    main()
