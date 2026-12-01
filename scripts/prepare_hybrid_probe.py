"""Prepare small external test-only cohorts from pinned dataset-viewer revisions."""
import csv
import hashlib
import io
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from PIL import Image

ROOT = Path("data/hybrid_probe")
DATASETS = {
    "CASIA v2": ("Casia-v2.0", "cross_test", "679a3c1d24cac5538d41c87cb350a91a12de51a8"),
    "IMD2020 mirror": ("IMD2020", "test", "13b7cb128a79796423a4b43cbe8f334eca7aed19"),
    "AutoSplice": ("AutoSplice", "cross_test", "5fea60d8537e48d7094882fc5395d31c408dddb7"),
}


def download(url):
    response = requests.get(url, timeout=35)
    response.raise_for_status()
    return response.content


def mirror(cohort):
    repo, split, revision = DATASETS[cohort]
    query = {"dataset": "KhangTruong/" + repo, "config": "default", "split": split}
    response = requests.get("https://datasets-server.huggingface.co/first-rows", params=query, timeout=35)
    response.raise_for_status()
    rows = response.json()["rows"]
    if cohort == "CASIA v2":
        tail = requests.get("https://datasets-server.huggingface.co/rows",
                            params={**query, "offset": 12540, "length": 20}, timeout=35)
        tail.raise_for_status()
        rows.extend(tail.json()["rows"])
    random.Random(366).shuffle(rows)
    selected = []
    counts = [0, 0]
    for row in rows:
        index, values = row["row_idx"], row["row"]
        for value in (values["image"], values["mask"]):
            if value and f"/{revision}/" not in value["src"]:
                raise ValueError(f"{repo} revision changed")
        raw_mask = download(values["mask"]["src"]) if values["mask"] else None
        label = int(raw_mask is not None and np.any(np.asarray(Image.open(io.BytesIO(raw_mask)).convert("L")) > 127))
        if counts[label] >= 6:
            continue
        media = download(values["image"]["src"])
        filename = ROOT / f"{repo}-{index}.img"
        filename.write_bytes(media)
        mask = ROOT / f"{repo}-{index}.mask"
        if raw_mask:
            mask.write_bytes(raw_mask)
        selected.append({"cohort": cohort, "path": str(filename), "mask": str(mask) if raw_mask else "",
                         "label": label, "source_group": "", "revision": revision,
                         "sha256": hashlib.sha256(media).hexdigest()})
        counts[label] += 1
        if min(counts) >= 6:
            break
    print(cohort, counts, flush=True)
    return selected


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    # Viewer mirrors omit source IDs. Every mirror row is test-only and is
    # excluded from new fitting. Preserve the original source grouping locally.
    with ThreadPoolExecutor(3) as pool:
        rows = [row for batch in pool.map(mirror, DATASETS) for row in batch]
    for source, cohort in [("results/local_edits/predictions.csv", "CocoGlide"),
                           ("data/openai_edit_probe/manifest.csv", "GPT-Image-1 edits")]:
        with Path(source).open(encoding="utf-8", newline="") as stream:
            candidates = [row for row in csv.DictReader(stream)
                          if row["split"] == "test" and (cohort != "CocoGlide" or row["domain"] == "cocoglide")]
        groups = sorted({row["group"] for row in candidates})[:6]
        for row in candidates:
            if row["group"] not in groups:
                continue
            media = Path(row["path"]).read_bytes()
            rows.append({"cohort": cohort, "path": row["path"], "mask": row.get("mask", ""),
                         "label": row["label"], "source_group": row["group"], "revision": "",
                         "sha256": hashlib.sha256(media).hexdigest()})
            if cohort == "CocoGlide" and int(row["label"]) == 0:
                path = ROOT / f"benign-{hashlib.sha256(media).hexdigest()[:16]}.jpg"
                with Image.open(io.BytesIO(media)) as photo:
                    photo.convert("RGB").resize((200, 200)).save(path, quality=75)
                rows.append({"cohort": "Benign JPEG + resize", "path": str(path), "mask": "", "label": 0,
                             "source_group": row["group"], "revision": "",
                             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    with (ROOT / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
