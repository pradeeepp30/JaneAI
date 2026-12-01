"""Evaluate patch fusion on a controlled, source-grouped development probe.

Uses local CocoGlide pairs and fully generated rows from the existing external
probe. Mixed examples paste a real region into a generated source; they do not
represent the range of real-world mixed edits. Never installs a serving profile.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import time
from pathlib import Path

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.fit_multistream import SPLITS, fit_profile
from src.api.multistream import global_stream
from src.models.catnet import run_catnet
from src.models.combined import WHOLE_ARCHITECTURES, read_combined
from src.models.local_edits import LocalEditDetector
from src.models.manipulation_regions import spatial_agreement, summarize
from src.models.multistream import CLASSES, ready
from src.models.registry import PROJECT_ROOT, load_app_config
from src.models.wrapper import ModelWrapper
from src.utils.device import get_device


def jpeg(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=92)
    return buffer.getvalue()


def samples(groups_per_split: int) -> list[dict]:
    from random import Random

    cg_root = PROJECT_ROOT / "data/local_edit_benchmark"
    with (cg_root / "table.csv").open(newline="", encoding="utf-8") as source:
        pairs = list(csv.DictReader(source))
    with (PROJECT_ROOT / "data/external_probe/manifest.csv").open(newline="", encoding="utf-8") as source:
        generated = [row for row in csv.DictReader(source) if row["label"] == "1"]
    count = len(SPLITS) * groups_per_split
    seed = Random(41)
    rows, seen = [], set()
    for n, (pair, row) in enumerate(zip(seed.sample(pairs, count), seed.sample(generated, count))):
        real, edit, synthetic = cg_root / pair["real"], cg_root / pair["fake"], Path(row["path"])
        if len({real.resolve(), edit.resolve(), synthetic.resolve()} & seen):
            raise ValueError("The probe source was selected more than once.")
        seen.update((real.resolve(), edit.resolve(), synthetic.resolve()))
        if hashlib.sha256(synthetic.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("The external probe asset differs from the manifest.")
        images = []
        for path in (real, synthetic, edit):
            with Image.open(path) as source:
                images.append(ImageOps.exif_transpose(source).convert("RGB").resize((256, 256)))
        mixed = images[1].copy()
        x, y = seed.randrange(24, 137), seed.randrange(24, 137)
        mixed.paste(images[0].crop((x, y, x + 96, y + 96)), (x, y))
        group = f"{real.stem}:{row['sha256']}"
        for label, image in zip(CLASSES, [*images, mixed]):
            content = jpeg(image)
            rows.append({"label": label, "source_group": group, "split": SPLITS[n // groups_per_split],
                         "sha256": hashlib.sha256(content).hexdigest(), "content": content, "streams": {}})
    return rows


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--groups", type=int, default=6, help="Source groups per split")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = samples(args.groups)
    device = get_device()
    artifact = read_combined()
    specs = [spec for spec in load_app_config().models if spec.architecture in WHOLE_ARCHITECTURES]
    for row in rows:
        row["image"] = Image.open(io.BytesIO(row["content"])).convert("RGB")
        row["scores"] = {}
    for spec in specs:
        print(f"Running {spec.architecture}", flush=True)
        classifier = ModelWrapper(spec, device=device)
        try:
            values = classifier.predict_proba([row["image"] for row in rows], batch_size=2)
        finally:
            classifier.offload()
        del classifier
        for row, value in zip(rows, values):
            row["scores"][spec.name] = float(value)
    meta = {spec.name: {"architecture": spec.architecture} for spec in specs}
    trufor = LocalEditDetector(str(device))
    for i, row in enumerate(rows):
        started = time.monotonic()
        row["streams"]["global"] = global_stream({
            "models": row.pop("scores"), "model_metadata": meta, "fusion_used": "combined_vote",
            "calibration": {"artifact_id": artifact["artifact_id"]},
        })
        image = row.pop("image")
        try:
            measured = trufor.predict(image)
        finally:
            trufor.offload()
        local = summarize(measured["anomaly"], image.size, measured["reliability"])
        row["streams"]["trufor"] = ready(
            f"trufor-1024-f32-reliable-v1:{trufor.metadata['weights_sha256']}:{device}",
            {**local.features, "image_score": measured["score"]})
        measured, signature = run_catnet(row.pop("content"), str(device), lambda: None)
        cat = summarize(measured["anomaly"], image.size)
        row["streams"]["catnet"] = ready(signature, cat.features)
        agreement = f"continuous-overlap-v1:{row['streams']['trufor']['signature']}:{signature}"
        row["streams"]["agreement"] = ready(agreement, {"soft_overlap": spatial_agreement(local, cat)})
        row["local_seconds"] = time.monotonic() - started
        if i % 12 == 0:
            print(f"Measured {i+1}/{len(rows)}", flush=True)

    (args.output / "evidence.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    profiles = {}
    for tags in (["global", "trufor"], ["global", "trufor", "catnet", "agreement"]):
        try:
            profiles["+".join(tags)] = fit_profile(rows, tags, max_error=.15, minimum_groups=max(1, args.groups // 2))
        except ValueError as exc:
            profiles["+".join(tags)] = {"status": "rejected", "reason": str(exc)}
    report = {"device": str(device), "samples": len(rows), "profiles": profiles,
              "limitations": ["Controlled development probe with source-group separation and a shared JPEG export.",
                              "Mixed examples use a single scripted splice. Provenance and SRM were unavailable for calibration.",
                              "These sources do not establish performance on user photos or unseen Photoshop edits."]}
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote development results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
