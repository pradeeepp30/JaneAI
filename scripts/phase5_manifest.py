"""Build and verify the bounded, local Phase 5A development manifest."""
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps
from src.data.fingerprints import perceptual_hash

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def asset(name):
    path = (ROOT / name).resolve()
    if not path.is_relative_to(DATA.resolve()) or not path.is_file():
        raise ValueError("Missing or out-of-scope research asset")
    return path


def validate(rows):
    ids, partitions, hashes = set(), {}, []
    candidates = []
    for row in rows:
        if (row["id"] in ids or row["label"] not in (0, 1) or row["task"] not in {"A","B","C"}
                or row["split"] not in {"development","validation","calibration","train","test"}):
            raise ValueError("Invalid sample ID, task or label")
        ids.add(row["id"])
        path = asset(row["path"])
        if digest(path) != row["sha256"]:
            raise ValueError("Image digest changed")
        for key in (row["sha256"], row.get("family")):
            if key and partitions.setdefault(key, row["split"]) != row["split"]:
                raise ValueError("Cross-split source or exact duplicate")
        with Image.open(path) as im:
            oriented = ImageOps.exif_transpose(im)
            if list(oriented.size) != row["dimensions"] or im.format != row["format"]:
                raise ValueError("Image geometry or format changed")
            ph = int(perceptual_hash(oriented), 16)
        for other, split, prior in hashes:
            if split != row["split"] and (ph ^ prior).bit_count() <= 6:
                candidates.append([other, row["id"]])
        hashes.append((row["id"], row["split"], ph))
        if row["mask"]:
            mask = asset(row["mask"])
            with Image.open(mask) as im:
                if digest(mask) != row["mask_sha256"] or list(im.size) != row["dimensions"]:
                    raise ValueError("Mask geometry or digest differs")
        if row["split"] != "development" and not row.get("family"):
            raise ValueError("Unknown source family outside development")
    if candidates and any(r["split"]!="development" for r in rows):
        raise ValueError("Quarantine cross-split perceptual candidates pending review")
    return dict(samples=len(rows), unknown_families=sum(not r["family"] for r in rows),
                cross_split_candidates=candidates, independent_holdout=False)


def build(per_stratum):
    if not 1 <= per_stratum <= 128:
        raise ValueError("Choose 1 through 128 samples per class/stratum")
    buckets = defaultdict(list)
    for folder, task in [("external_probe","A"), ("hybrid_probe","B"), ("candidate_benchmark","C")]:
        with (DATA / folder / "manifest.csv").open(newline="", encoding="utf-8") as stream:
            for source in csv.DictReader(stream):
                if task == "C" and source["split"] != "test":
                    continue
                cohort = source.get("cohort") or source.get("generator") or folder
                buckets[task, cohort, int(source["label"])].append((folder, source))
    rows = []
    for (task, cohort, label), group in sorted(buckets.items()):
        for folder, source in sorted(group, key=lambda item: item[1]["sha256"])[:per_stratum]:
            path = asset(source["path"])
            mask = asset(source["mask"]) if source.get("mask") else None
            family = source.get("source_group") or source.get("group")
            with Image.open(path) as image:
                rows.append(dict(schema_version=1, id=task+"-"+source["sha256"], task=task, cohort=cohort,
                    dataset=folder, version=source.get("revision") or {"A":"7d4a74a88d2cac93b513c0853bf92c260eaceea0","C":"d787b90650fc5b52f4e068855bda5501a6e2e921"}.get(task),
                    split="development", historical_split=source.get("split"), label=label,
                    family=(folder+":"+family) if family else None, sha256=source["sha256"],
                    path=path.relative_to(ROOT).as_posix(), mask=mask.relative_to(ROOT).as_posix() if mask else None,
                    mask_sha256=digest(mask) if mask else None, mask_coordinates="oriented raster" if mask else None,
                    dimensions=list(ImageOps.exif_transpose(image).size), format=image.format,
                    license_reference="research/DATASET_REGISTRY.md", generator=source.get("generator") if label else None,
                    origin_label=label if task=="A" else None, manipulation_label=label if task=="B" else None,
                    facial_label=label if task=="C" else None, parent_id=None, ignore_value=None,
                    editor="GPT-Image-1" if cohort=="GPT-Image-1 edits" else None,
                    provenance="Previously consumed publisher or mirror subset"))
    return rows
