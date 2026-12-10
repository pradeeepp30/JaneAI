"""Stage a pinned, development-only MagicBrush row group for data-readiness review."""
import hashlib
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from PIL import Image, ImageOps

from src.data.fingerprints import perceptual_hash

REVISION = "6c254560879df7851233ea0fd2ae2a62764d0ef2"
SHARD = "data/dev-00000-of-00004-f147d414270a90e1.parquet"
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/phase5b-intake/magicbrush" / REVISION


def archive(directory, role, data):
    digest = hashlib.sha256(data).hexdigest()
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        width, height = image.size
        fmt = image.format.lower()
        fingerprint = perceptual_hash(ImageOps.exif_transpose(image))
    path = directory / f"{role}-{digest}.{fmt}"
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Existing intake asset failed integrity check: {path.name}")
    else:
        with path.open("xb") as out:
            out.write(data)
    return dict(path=path.relative_to(ROOT).as_posix(), sha256=digest, phash=fingerprint,
                width=width, height=height)


def main():
    history = json.loads((ROOT / "results/phase5a/historical-leakage.json").read_text())["rows"]
    historical = {}
    for row in history:
        if row["sha"] in historical:
            continue
        data = (ROOT / row["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha"]:
            raise ValueError("Historical reference changed")
        with Image.open(io.BytesIO(data)) as im:
            historical[row["sha"]] = int(perceptual_hash(ImageOps.exif_transpose(im)), 16)
    source = f"datasets/osunlp/MagicBrush@{REVISION}/{SHARD}"
    with HfFileSystem().open(source, "rb", block_size=65536) as handle:
        group = pq.ParquetFile(handle).read_row_group(0)
    families = []
    for row in group.to_pylist():
        if row["turn_index"] != 1:
            continue
        identifier = str(row["img_id"])
        if not identifier.isascii() or not identifier.isdecimal():
            raise ValueError("Unexpected source ID")
        directory = DEST / identifier
        directory.mkdir(parents=True, exist_ok=True)
        assets = {role: archive(directory, role, row[key]["bytes"]) for role, key in
                  [('source','source_img'), ('edit','target_img'), ('edit_request_mask','mask_img')]}
        with Image.open(io.BytesIO(row["source_img"]["bytes"])) as image:
            output = io.BytesIO()
            image.convert("RGB").save(output, "JPEG", quality=85, subsampling=2)
            assets["benign_jpeg"] = archive(directory, "benign_jpeg", output.getvalue())
        if any(assets["edit"][axis] != assets["edit_request_mask"][axis] for axis in ("width", "height")):
            raise ValueError("Edit request mask and output dimensions differ")
        hits = []
        for role in ("source","edit","benign_jpeg"):
            asset = assets[role]
            for sha, fingerprint in historical.items():
                distance = (int(asset["phash"],16) ^ fingerprint).bit_count()
                if distance <= 6 or sha == asset["sha256"]:
                    hits.append(dict(role=role, historical_sha256=sha, phash_distance=distance,
                                     exact=sha == asset["sha256"]))
        families.append(dict(family="coco:"+identifier,instruction=row["instruction"],
                             assets=assets, historical_candidates=hits))
    if len({f["family"] for f in families}) != len(families):
        raise ValueError("Repeated first turn")
    record = dict(source=source,row_group=0,split="development-intake",
                  historical_unique=len(historical),families=families)
    (DEST / "manifest.json").write_text(json.dumps(record,indent=2),encoding="utf8")
    print(f"{len(families)} families, {len(historical)} historical digests, "
          f"{sum(len(f['historical_candidates']) for f in families)} candidate matches")


if __name__ == "__main__":
    main()
