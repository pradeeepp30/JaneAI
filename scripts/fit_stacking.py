"""Fit a LogisticRegression stacking meta-classifier on validation-set model probabilities.

Usage:
    python scripts/fit_stacking.py --val-dir data/processed/val --output checkpoints/meta.pkl
"""

from __future__ import annotations

import argparse
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.registry import load_app_config
from src.models.wrapper import ModelLoadError, ModelWrapper
from src.utils.device import get_device

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("fit_stacking")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def collect_labeled_images(split_dir: Path) -> tuple[list[Image.Image], np.ndarray]:
    images: list[Image.Image] = []
    labels: list[int] = []
    for cls_name, label_val in (("real", 0), ("fake", 1)):
        cls_dir = split_dir / cls_name
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Expected class directory '{cls_dir}'.")
        for img_path in sorted(cls_dir.rglob("*")):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                images.append(Image.open(img_path).convert("RGB"))
                labels.append(label_val)
    if not images:
        raise ValueError(f"No images found under {split_dir}.")
    return images, np.asarray(labels, dtype=np.int64)


def fit_stacking_meta(
    val_dir: Path,
    output_path: Path,
    config_path: Path | None = None,
    batch_size: int = 16,
) -> Path:
    cfg = load_app_config(config_path=config_path)
    device = get_device()
    images, y_true = collect_labeled_images(val_dir)

    feature_names: list[str] = []
    feature_cols: list[np.ndarray] = []

    for spec in cfg.models:
        if not spec.enabled:
            continue
        wrapper = ModelWrapper(spec=spec, device=device)
        try:
            wrapper.load()
        except ModelLoadError as exc:
            logger.warning("Skipping model '%s': %s", spec.name, exc)
            continue
        probs = wrapper.predict_proba(images, batch_size=batch_size)
        feature_names.append(spec.name)
        feature_cols.append(probs)

    if len(feature_cols) < 2:
        raise RuntimeError("Need at least 2 loaded models to fit stacking meta-classifier.")

    X = np.column_stack(feature_cols)
    clf = LogisticRegression(random_state=42, max_iter=1000)
    clf.fit(X, y_true)

    val_preds = clf.predict_proba(X)[:, 1]
    val_auc = float(roc_auc_score(y_true, val_preds)) if len(np.unique(y_true)) > 1 else 0.5
    logger.info("Fitted stacking LogisticRegression on %s | Val ROC-AUC=%.4f", feature_names, val_auc)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": clf,
        "feature_names": feature_names,
        "val_roc_auc": val_auc,
    }
    with output_path.open("wb") as fh:
        pickle.dump(artifact, fh)

    logger.info("Saved stacking artifact to %s", output_path)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit LogisticRegression stacking meta-model.")
    parser.add_argument("--val-dir", type=Path, default=Path("data/processed/val"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/meta.pkl"))
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    fit_stacking_meta(
        val_dir=args.val_dir,
        output_path=args.output,
        config_path=args.config,
        batch_size=args.batch_size,
    )
