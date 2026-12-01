"""Build a new paired-source experiment, excluding every previously examined group."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from prepare_benchmark import DATASET, REVISION


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/candidate_benchmark"))
    parser.add_argument("--exclude", type=Path, default=Path("data/public_benchmark/manifest.csv"))
    parser.add_argument("--groups", type=int, default=120)
    args = parser.parse_args()
    old = pd.read_csv(args.exclude, dtype={"group": str})
    excluded_groups, excluded_hashes = set(old.group), set(old.sha256)
    args.output.mkdir(parents=True, exist_ok=True)
    candidates = defaultdict(dict)
    shards = {}
    for shard in range(3):
        file = f"data/train-{shard:05}-of-00003.parquet"
        path = hf_hub_download(DATASET, file, repo_type="dataset", revision=REVISION)
        shards[shard] = path
        rows = pq.read_table(path, columns=["label", "original_file_name"]).to_pylist()
        for index, row in enumerate(rows):
            group = row["original_file_name"].split("_")[0].split(".")[0]
            if group in excluded_groups:
                continue
            if row["label"] not in {"Real", "Fake"}:
                raise ValueError("Unexpected dataset label")
            label = {"Real": 0, "Fake": 1}[row["label"]]
            candidates[group].setdefault(label, {"shard": shard, "row": index,
                "group": group, "label": label, "video": row["original_file_name"]})
    groups = sorted(group for group, labels in candidates.items() if set(labels) == {0, 1})
    random.Random(2027).shuffle(groups)
    groups = groups[:args.groups]
    if len(groups) < 30:
        raise ValueError(f"Only {len(groups)} fresh paired groups; refusing a tiny purported validation")
    cutoff = int(len(groups) * .6)
    selected = [{**row, "split": "calibration" if i < cutoff else "test"}
                for i, group in enumerate(groups) for row in candidates[group].values()]
    records = []
    seen = set(excluded_hashes)
    # Read each image column only once, release the large table before the next shard.
    for shard, path in shards.items():
        column = pq.read_table(path, columns=["image"])["image"]
        for row in selected:
            if row["shard"] != shard:
                continue
            content = column[row["row"]].as_py()["bytes"]
            digest = hashlib.sha256(content).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            file = args.output / f"{row['group']}-{row['label']}-{digest[:12]}.jpg"
            file.write_bytes(content)
            records.append({**row, "path": str(file.resolve()), "sha256": digest})
        del column
    frame = pd.DataFrame(records)
    paired = set(frame.groupby("group").filter(lambda group: set(group.label) == {0, 1}).group)
    frame = frame[frame.group.isin(paired)].sort_values(["split", "group", "label"])
    frame.to_csv(args.output / "manifest.csv", index=False)
    provenance = {"dataset": DATASET, "revision": REVISION, "seed": 2027,
        "source_url": f"https://huggingface.co/datasets/{DATASET}",
        "protocol": "New experiment using publisher train shards. Exclude ALL source-prefix groups and image hashes in the prior experiment. Deterministic 60/40 source-group fitting/test split. One image per label per group. All quality variants inherit the source split.",
        "previous_groups_excluded": len(excluded_groups), "groups": len(paired),
        "limitations": ["Community labels and source names are not independently audited.",
            "Not the official Celeb-DF protocol; source-prefix groups do not ensure identity independence.",
            "Pretrained detector training-data overlap is unknown.",
            "Face-only sample and four fixed corruptions cannot establish universal robustness."]}
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(frame.groupby(["split", "label"]).size().to_string(), flush=True)
    print(f"Saved {len(frame)} images from {len(paired)} fresh groups", flush=True)


if __name__ == "__main__":
    main()
