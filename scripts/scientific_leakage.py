"""Audit historical research partitions. Export quarantine candidates without merging families."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image,ImageOps
from scripts.phase5_manifest import asset,digest
from src.data.fingerprints import perceptual_hash


def main():
    items=[]
    seen={}
    for name in ("public_benchmark","candidate_benchmark","external_probe","viral_benchmark","openai_edit_probe","hybrid_probe"):
        source=Path("data")/name/"manifest.csv"
        for r in csv.DictReader(source.open(newline="",encoding="utf8")):
            path=asset(r["path"])
            sha=r["sha256"]
            if digest(path)!=sha:
                raise ValueError("Unexpected historical input")
            if sha not in seen:
                with Image.open(path) as image:
                    seen[sha]=int(perceptual_hash(ImageOps.exif_transpose(image)),16)
            group=r.get("source_group") or r.get("group")
            namespace="celebrity-frame" if name in ("candidate_benchmark","public_benchmark") else name
            items.append(dict(dataset=name,sha=sha,path=path.relative_to(Path.cwd()).as_posix(),
                              label=int(r["label"]),split=r.get("split") or "consumed-probe",
                              family=namespace+":"+group if group else None))
    issues=defaultdict(list)
    quarantine=set()
    for i,a in enumerate(items):
        for b in items[:i]:
            if a["split"]==b["split"]:
                continue
            distance=(seen[a["sha"]]^seen[b["sha"]]).bit_count()
            reason="same digest" if a["sha"]==b["sha"] else "declared family" if a["family"] and a["family"]==b["family"] else "candidate pHash" if distance<=6 else None
            if reason:
                issues[reason].append(dict(a=a,b=b,distance=distance))
                quarantine.update([a["sha"],b["sha"]])
    out=Path("results/phase5a")
    out.mkdir(exist_ok=True)
    for row in items:
        row["strict_independence"]= "quarantine" if not row["family"] or row["sha"] in quarantine else "unverified training overlap"
    (out/"historical-leakage.json").write_text(json.dumps(dict(rows=items,candidates=issues,threshold=6,
         final_holdout_samples=0),indent=2))
    # Consumed data can support internal validation. Never assign it to Phase 5C.
    partition=[]
    blocked_families={r["family"] for r in items if r["family"] and r["strict_independence"]=="quarantine"}
    for row in items:
        if row["dataset"]!="candidate_benchmark" or row["split"]!="test" or not row["family"] or row["family"] in blocked_families:
            continue
        bucket=int.from_bytes(hashlib.sha256(row["family"].encode()).digest()[:4],"big")%4
        partition.append({**row,"experimental_split":"validation" if bucket==0 else "development"})
    ambiguous=set()
    for i,a in enumerate(partition):
        for b in partition[:i]:
            if a["experimental_split"]!=b["experimental_split"] and (seen[a["sha"]]^seen[b["sha"]]).bit_count()<=6:
                ambiguous.update([a["family"],b["family"]])
    for row in partition:
        if row["family"] in ambiguous:
            row["experimental_split"]="quarantine"
    (out/"internal-face-splits.json").write_text(json.dumps(partition,indent=2))
    print(len(items),"records;",len(seen),"unique assets;",{k:len(v) for k,v in issues.items()})


if __name__=="__main__":
    main()
