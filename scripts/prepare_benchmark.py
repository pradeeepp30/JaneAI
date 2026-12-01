"""Prepare a small public, community-labeled, source-group-disjoint face benchmark.

This is an exploratory sample, not the official Celeb-DF evaluation protocol.
No claim is made about training-data overlap or identity-level independence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

DATASET = "thenewsupercell/with_id_celeb-df-image-dataset"
REVISION = "d787b90650fc5b52f4e068855bda5501a6e2e921"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/public_benchmark"))
    parser.add_argument("--groups", type=int, default=60)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tables = {}
    candidates = []
    for split in ("validation", "test"):
        path = hf_hub_download(DATASET, f"data/{split}-00000-of-00001.parquet",
                               repo_type="dataset", revision=REVISION)
        table = pq.read_table(path)
        tables[split] = table
        metadata = table.select(["label", "original_file_name"]).to_pylist()
        for index, row in enumerate(metadata):
            label = {"Real": 0, "Fake": 1}.get(row["label"])
            if label is None:
                raise ValueError(f"Unknown dataset label: {row['label']}")
            group = row["original_file_name"].split("_")[0].split(".")[0]
            candidates.append({"source_split": split, "row": index, "label": label,
                               "group": group, "video": row["original_file_name"]})
        print(f"Read {split}: {len(metadata)} labeled rows", flush=True)
    by_group = {}
    for row in candidates:
        # One frame and one video per label per conservative source-family group.
        by_group.setdefault(row["group"], {}).setdefault(row["label"], row)
    groups = sorted(group for group, labels in by_group.items() if set(labels) == {0, 1})
    random.Random(2026).shuffle(groups)
    groups = groups[:args.groups]
    if len(groups) < 20:
        raise ValueError(f"Only {len(groups)} paired source groups; not enough for this check")
    cutoff = int(len(groups) * 0.6)
    seen = set()
    records = []
    for position, group in enumerate(groups):
        pair = []
        for label, row in sorted(by_group[group].items()):
            value = tables[row["source_split"]]["image"][row["row"]].as_py()
            content = value["bytes"]
            digest = hashlib.sha256(content).hexdigest()
            if digest in seen or digest in {entry["sha256"] for entry in pair}:
                pair = []
                break
            filename = f"{group}-{label}-{digest[:12]}.jpg"
            (args.output / filename).write_bytes(content)
            pair.append({**row, "sha256": digest, "path": str((args.output / filename).resolve()),
                         "split": "calibration" if position < cutoff else "test"})
        if len(pair) == 2:
            seen.update(row["sha256"] for row in pair)
            records.extend(pair)
    frame = pd.DataFrame(records)
    frame.to_csv(args.output / "manifest.csv", index=False)
    provenance = {"dataset": DATASET, "revision": REVISION, "seed": 2026,
        "source_url": f"https://huggingface.co/datasets/{DATASET}",
        "protocol": "Community-label exploratory sample. Regrouped publisher validation/test rows by filename source prefix; one real and one fake frame per paired group. No group or exact-image overlap between fitting and test.",
        "limitations": ["Community-provided labels and provenance have not been independently audited.",
            "Source-prefix grouping is conservative but does not establish identity-level independence.",
            "Unknown overlap with detector training data; not a certified cross-dataset benchmark.",
            "Small, balanced face-only sample; does not validate general AI-image or temporal video detection."],
        "counts": frame.groupby(["split", "label"]).size().to_dict().__str__()}
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(frame.groupby(["split", "label"]).size().to_string(), flush=True)
    print(f"Manifest: {args.output / 'manifest.csv'}", flush=True)


if __name__ == "__main__":
    main()
