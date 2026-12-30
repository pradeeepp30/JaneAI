"""Re-index existing development pairs and pin cached spatial and resource measurements."""
import csv
import hashlib
import json
from pathlib import Path
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"research/phase5d1/v1"


def run():
    upstream=ROOT/"research/phase5b4/v1"
    groups={}
    for row in json.loads((upstream/"cases.json").read_text()):
        if row["split"]!="development" or row["condition"]!="original" or row["cohort"]!="CocoGlide":
            continue
        group=groups.setdefault(row["family"],{})
        for field,sha,role in [("path","sha256","edit" if row["label"]=="1" else "matched_source_control"),("mask","mask_sha256","publisher_mask")]:
            if not row[field]:
                continue
            path=Path(row[field])
            if not path.resolve().is_relative_to((ROOT/"data/local_edit_benchmark").resolve()):
                raise ValueError("Unexpected archived path")
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            if digest!=row[sha]:
                raise ValueError("Archived asset changed")
            with Image.open(path) as im:
                asset=dict(path=path.relative_to(ROOT).as_posix(),sha256=digest,size=im.size)
            if role in group and group[role]!=asset:
                raise ValueError("Ambiguous pair")
            group[role]=asset
    for group in groups.values():
        if set(group)!={"edit","matched_source_control","publisher_mask"}:
            raise ValueError("Incomplete historical pair")
    (OUT/"development-pairs.json").write_text(json.dumps(groups,indent=2))
    refs={}
    for rel in ["phase5b7/v1/spatial.csv","phase5b7/v1/measured-cost.csv","phase5b4/v1/scale-resources.csv","phase5b4/v1/direct-timing.json","phase5b4/v1/per-image.csv","phase5b2/v1/cv-predictions.json"]:
        refs[rel]=hashlib.sha256((ROOT/"research"/rel).read_bytes()).hexdigest()
    (OUT/"archive-pins.json").write_text(json.dumps(refs,indent=2))
    print(len(groups),"development pairs")


if __name__=="__main__":
    run()
