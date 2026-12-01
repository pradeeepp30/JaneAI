"""Small, unfitted whole-image domain-shift probe on an official public dataset.

This deliberately does NOT claim to reproduce the full CompEval benchmark or the
app's face-crop protocol. Two fixed accessible shards contain matched-source real
and generated classes. Images are not redistributed. No probe labels enter weights.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps

from scripts.benchmark_candidates import CANDIDATE_SOURCES
from scripts.calibrate_ensemble import metrics
from src.models.calibration import apply_calibration, model_fingerprint, read_artifact
from src.models.registry import load_app_config
from src.models.wrapper import ModelWrapper

DATASET = "OwensLab/CommunityForensics-Eval"
REVISION = "7d4a74a88d2cac93b513c0853bf92c260eaceea0"
SHARDS = (263, 279)


def prepare(output: Path) -> pd.DataFrame:
    """Deterministic balanced samples within each generator, without score inspection."""
    output.mkdir(parents=True, exist_ok=True)
    selected, seen = [], set()
    for shard in SHARDS:
        file = f"data/CompEval-{shard:05}-of-00413.parquet"
        path = hf_hub_download(DATASET, file, repo_type="dataset", revision=REVISION)
        table = pq.read_table(path)
        rows = table.to_pylist()
        generators = sorted({row["model_name"] for row in rows})
        for generator in generators:
            by_label = {label: [] for label in (0, 1)}
            local_labels = {}
            for index, row in enumerate(rows):
                if row["model_name"] != generator or str(row["nsfw_flag"]).lower() != "false":
                    continue
                label = row["label"]
                if label not in by_label:
                    raise ValueError("Unexpected dataset label")
                digest = hashlib.sha256(row["image_data"]).hexdigest()
                if digest in local_labels:
                    if local_labels[digest] != label:
                        raise ValueError("Identical probe image has conflicting labels")
                    continue
                local_labels[digest] = label
                if digest not in seen:
                    by_label[label].append((digest, index, row))
            for label in by_label:
                by_label[label].sort(key=lambda value: value[0])
            count = min(40, *(len(value) for value in by_label.values()))
            for label in (0, 1):
                for digest, index, row in by_label[label][:count]:
                    if digest in seen:
                        raise ValueError("Duplicate image across selected classes")
                    seen.add(digest)
                    target = output / f"{digest}.img"
                    target.write_bytes(row["image_data"])
                    selected.append({"path": str(target.resolve()), "sha256": digest,
                        "label": label, "generator": generator, "real_source": row["real_source"],
                        "shard": shard, "row": index, "image_name": row["image_name"]})
        del table, rows
    frame = pd.DataFrame(selected)
    if set(frame.label) != {0, 1}:
        raise ValueError("External probe must contain real and generated images")
    frame.to_csv(output / "manifest.csv", index=False)
    (output / "provenance.json").write_text(json.dumps({"dataset": DATASET, "revision": REVISION,
        "shards": SHARDS, "protocol": "At most 40 images/class/generator, SHA256-sorted, deduplicated; explicit NSFW flag false only. Test-only, no fitting. Raw images are bounded to 1600 px but not face-cropped.",
        "license": "CC-BY-NC-SA-4.0; local research evaluation only, images not redistributed",
        "limitations": ["Small nonrepresentative two-generator shard sample, not the full CompEval benchmark.",
            "This is an unfitted whole-image domain-shift probe, not the app's face-crop pipeline.",
            "Detector training-data overlap is not independently audited; no identity/source-instance grouping is available.",
            "Full-image results do not validate the face-only fitted ensemble for universal AI-image detection."]}, indent=2), encoding="utf-8")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/external_probe"))
    parser.add_argument("--output", type=Path, default=Path("results/external_probe"))
    parser.add_argument("--artifact", type=Path, default=Path("results/gpu_candidates/ensemble.json"))
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    frame = prepare(args.data)
    print(frame.groupby(["generator", "label"]).size().to_string(), flush=True)
    if args.prepare_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("This evaluation requires CUDA")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    artifact_bytes = args.artifact.read_bytes()
    artifact = read_artifact(args.artifact)
    cfg = load_app_config()
    specs = [spec for spec in cfg.models if spec.source in CANDIDATE_SOURCES]
    for spec in specs:
        if model_fingerprint(spec) != artifact["models"][spec.name]["fingerprint"]:
            raise ValueError("Candidate definitions do not match the frozen artifact")
    targets = []
    for _, row in frame.iterrows():
        if hashlib.sha256(Path(row.path).read_bytes()).hexdigest() != row.sha256:
            raise ValueError("Probe image changed")
        with Image.open(row.path) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            rgb.thumbnail((1600, 1600))
            targets.append(rgb)
    args.output.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        wrapper = ModelWrapper(spec, device=torch.device("cuda"))
        print(f"CUDA external probe: {spec.name}", flush=True)
        frame[spec.name] = wrapper.predict_proba(targets, batch_size=2)
        wrapper.offload()
        del wrapper
        gc.collect()
        torch.cuda.empty_cache()
    frame["robust_ensemble"] = [apply_calibration({s.name: row[s.name] for s in specs}, artifact)[0]
                                for _, row in frame.iterrows()]
    result = {}
    for generator in ["overall", *sorted(frame.generator.unique())]:
        part = frame if generator == "overall" else frame[frame.generator == generator]
        result[generator] = {name: metrics(part.label.to_numpy(), part[name].to_numpy())
                            for name in [*(spec.name for spec in specs), "robust_ensemble"]}
    frame.to_csv(args.output / "predictions.csv", index=False)
    provenance = json.loads((args.data / "provenance.json").read_text())
    report = {"dataset": provenance, "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "artifact_id": artifact["artifact_id"], "artifact_sha256": hashlib.sha256(artifact_bytes).hexdigest(),
        "refitted": False, "whole_image_ood_probe": True, "samples": len(frame), "metrics": result}
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["metrics"]["overall"], indent=2), flush=True)


if __name__ == "__main__":
    main()
