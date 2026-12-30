"""Rebuild the comparison from paired worker records."""
import json
from pathlib import Path
import numpy as np

root = Path("performance/phase62")


def summary(rows):
    def ms(key):
        return round(1000 * float(np.median([r[key] for r in runs])), 2)

    def peak(key):
        return round(max(r[key] for r in runs) / 2**20, 1)

    runs = [run for row in rows for run in row["runs"]]
    latency = [row["elapsed"] for row in rows]
    return dict(n=len(rows), median=round(float(np.median(latency)),3),
                p95=round(float(np.percentile(latency,95)),3),
                rss=round(max(row["rss"] for row in rows)/2**20,1),
                allocated=peak("allocated"),reserved=peak("reserved"),
                load_ms=ms("load"), inference_ms=ms("inference"),worker_ms=ms("worker"),
                stages_ms={key:round(1000*float(np.median([r["stages"].get(key,0) for r in runs])),3)
                           for key in runs[0]["stages"]})


def compare(a,b):
    assert all(a[k]==b[k] for k in ("input","torch","threads","gpu"))
    stats = {}
    for mode in ("quick","batch","deep"):
        groups = [[r for r in doc["records"] if r["mode"]==mode] for doc in (a,b)]
        for rows in groups:
            assert [r["index"] for r in rows]==list(range(4))
            assert all(len(r["runs"])==(2 if mode=="batch" else 1) for r in rows)
        for left,right in zip(*groups):
            for x,y in zip(left["runs"],right["runs"]):
                assert x["outputs"]==y["outputs"] and x["device"]==y["device"], mode
        stats[mode] = [dict(first=summary(rows[:1]),warm=summary(rows[1:])) for rows in groups]
    return stats


if __name__=="__main__":
    results = compare(*(json.loads((root/(name+".json")).read_text()) for name in ("before","after")))
    (root/"comparison.json").write_text(json.dumps(results,indent=2))
    for mode,pair in results.items():
        for entry in pair:
            print(mode,entry["first"]["median"],entry["warm"])
