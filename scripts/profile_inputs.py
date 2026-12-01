"""Record observed input bounds from calibration rows only; no labels or refitting."""
from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch
from PIL import Image, ImageOps
from src.data.faces import FaceDetector
from src.models.calibration import DEFAULT_ARTIFACT, preprocessing_fingerprint, read_artifact
from src.models.input_scope import write_input_scope
from src.models.registry import load_app_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path("results/ensemble_evaluation/predictions.csv"))
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows = pd.read_csv(args.predictions)
    rows = rows[rows.split == "calibration"]
    cfg = load_app_config()
    artifact = read_artifact(args.artifact)
    if preprocessing_fingerprint(cfg.face_detection) != artifact["preprocessing_fingerprint"]:
        raise ValueError("Preprocessing changed after fitting")
    detector = FaceDetector(**asdict(cfg.face_detection))
    sizes = []
    for _, row in rows.iterrows():
        if hashlib.sha256(Path(row.path).read_bytes()).hexdigest() != row.sha256:
            raise ValueError("A fitting image changed")
        with Image.open(row.path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((1600, 1600))
        faces = detector.detect_faces(image)
        if len(faces) != 1:
            raise ValueError("Input no longer matches the single-face fitting pipeline")
        sizes.append(faces[0].crop.size)
    profile = write_input_scope(rows.path.tolist(), sizes, args.artifact, args.output or args.artifact.parent / "input_scope.json")
    print(profile)


if __name__ == "__main__":
    main()
