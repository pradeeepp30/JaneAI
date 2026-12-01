"""Download publisher-labeled real/fake viral images with strict hash checks and source splits."""
from __future__ import annotations

import hashlib
import io
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

REVISION = "c6a9f898782fb466b29af01f21960b67415afb0e"
URL = f"https://raw.githubusercontent.com/grip-unina/B-Free/{REVISION}/viral_images_dataset/BFree_viral_images.csv"


def main() -> None:
    root = Path("data/viral_benchmark")
    root.mkdir(parents=True, exist_ok=True)
    response = requests.get(URL, timeout=30)
    response.raise_for_status()
    source = pd.read_csv(io.StringIO(response.text))
    records = []
    for label, text in [(0, "REAL"), (1, "FAKE")]:
        part = source[source.label == text]
        groups = sorted(part.source_id.unique())
        random.Random(2028).shuffle(groups)
        for index, group in enumerate(groups):
            variants = part[part.source_id == group].sort_values(["days_since_1st_post", "filename"])
            # First, middle and latest versions; all inherit the same source split.
            positions = sorted({0, len(variants) // 2, len(variants) - 1})
            for position in positions:
                row = variants.iloc[position]
                records.append({**row.to_dict(), "label": label, "group": "viral:" + group,
                    "split": "calibration" if index < 10 else "test"})
    def fetch(row):
        target = root / (row["md5"] + ".img")
        try:
            if target.exists():
                content = target.read_bytes()
            else:
                url = row["url"].replace("http://", "https://", 1)
                response = requests.get(url, timeout=15, headers={"User-Agent": "JANE-AI-local-research/1.0"})
                response.raise_for_status()
                content = response.content
            if hashlib.md5(content).hexdigest() != row["md5"]:
                raise ValueError("Bytes no longer match the publisher's MD5")
            with Image.open(io.BytesIO(content)) as image:
                image.verify()
            target.write_bytes(content)
            return {**row, "path": str(target.resolve()), "sha256": hashlib.sha256(content).hexdigest()}, None
        except (requests.RequestException, ValueError, OSError) as exc:
            return None, {"filename": row["filename"], "group": row["group"], "split": row["split"], "reason": str(exc)}
    good, excluded = [], []
    with ThreadPoolExecutor(6) as pool:
        for number, (row, error) in enumerate(pool.map(fetch, records), 1):
            if row:
                good.append(row)
            else:
                excluded.append(error)
            if number % 20 == 0:
                print(f"Checked {number}/{len(records)} links; verified {len(good)}", flush=True)
    frame = pd.DataFrame(good).drop_duplicates("sha256")
    if frame.groupby(["split", "label"]).group.nunique().min() < 4:
        raise ValueError("Too few accessible independent source groups; do not claim validation")
    frame.to_csv(root / "manifest.csv", index=False)
    (root / "provenance.json").write_text(json.dumps({"dataset": "B-Free viral images", "revision": REVISION,
        "source": URL, "seed": 2028, "protocol": "Ten source groups per class for fitting, remaining groups for testing; up to three web versions per source. MD5 verified against publisher, SHA256 deduplication. Dead or changed links excluded without replacement.",
        "limitations": ["Small number of independent source stories; web variants are correlated.",
            "Accessible-link subset is not the full B-Free viral benchmark.",
            "Publisher labels and detector training overlap are not independently audited."],
        "excluded": excluded}, indent=2), encoding="utf8")
    print(frame.groupby(["split", "label"]).agg(images=("path", "size"), groups=("group", "nunique")), flush=True)


if __name__ == "__main__":
    main()
