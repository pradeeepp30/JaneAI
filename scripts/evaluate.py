"""Evaluate individual models and ensemble fusion on a test folder (real/ and fake/).

Writes metrics CSV, confusion matrix PNG, and ROC curve PNG to results/.
Supports cross-dataset benchmarking via --dataset-name.

Usage:
    python scripts/evaluate.py --test-dir data/processed/test --dataset-name FaceForensicsPP
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.fusion import soft_vote, stacking_vote, weighted_vote
from src.models.registry import load_app_config, resolve_project_path, stacking_checkpoint_exists
from src.models.wrapper import ModelLoadError, ModelWrapper
from src.utils.device import get_device

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("evaluate")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_test_images(test_dir: Path) -> tuple[list[Image.Image], np.ndarray]:
    images: list[Image.Image] = []
    labels: list[int] = []
    for cls_name, label_val in (("real", 0), ("fake", 1)):
        cls_dir = test_dir / cls_name
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Expected class directory '{cls_dir}'.")
        for img_path in sorted(cls_dir.rglob("*")):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                images.append(Image.open(img_path).convert("RGB"))
                labels.append(label_val)
    if not images:
        raise ValueError(f"No images found in {test_dir}.")
    return images, np.asarray(labels, dtype=np.int64)


def compute_binary_metrics(
    name: str,
    y_true: np.ndarray,
    p_fake: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, float | str]:
    preds = (p_fake >= threshold).astype(np.int64)
    auc = float(roc_auc_score(y_true, p_fake)) if len(np.unique(y_true)) > 1 else float("nan")
    return {
        "model": name,
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(auc, 4) if not np.isnan(auc) else float("nan"),
        "n_samples": int(len(y_true)),
    }


def evaluate_dataset(
    test_dir: Path,
    output_dir: Path = Path("results"),
    dataset_name: str = "in_domain",
    config_path: Path | None = None,
    threshold: float = 0.50,
    batch_size: int = 16,
) -> pd.DataFrame:
    """Evaluate all enabled models and ensemble methods, saving CSV and PNGs to ``output_dir``."""
    cfg = load_app_config(config_path=config_path)
    device = get_device()
    images, y_true = load_test_images(test_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    per_model_scores: dict[str, np.ndarray] = {}
    weights: dict[str, float] = {}

    for spec in cfg.models:
        if not spec.enabled:
            continue
        wrapper = ModelWrapper(spec=spec, device=device)
        try:
            wrapper.load()
        except ModelLoadError as exc:
            logger.warning("Skipping '%s': %s", spec.name, exc)
            continue
        per_model_scores[spec.name] = wrapper.predict_proba(images, batch_size=batch_size)
        weights[spec.name] = spec.weight

    if not per_model_scores:
        raise RuntimeError("No enabled models could be loaded for evaluation.")

    # Compute ensemble probabilities
    n = len(images)
    soft_scores = np.array(
        [soft_vote({m: float(per_model_scores[m][i]) for m in per_model_scores}) for i in range(n)]
    )
    weighted_scores = np.array(
        [
            weighted_vote({m: float(per_model_scores[m][i]) for m in per_model_scores}, weights)
            for i in range(n)
        ]
    )

    all_curves: dict[str, np.ndarray] = dict(per_model_scores)
    all_curves["Ensemble (Soft Vote)"] = soft_scores
    all_curves["Ensemble (Weighted Vote)"] = weighted_scores

    meta_path = resolve_project_path(cfg.fusion.stacking_model_path)
    if stacking_checkpoint_exists(cfg.fusion.stacking_model_path):
        try:
            stacking_scores = np.array(
                [
                    stacking_vote({m: float(per_model_scores[m][i]) for m in per_model_scores}, meta_path)
                    for i in range(n)
                ]
            )
            all_curves["Ensemble (Stacking)"] = stacking_scores
        except Exception as exc:
            logger.warning("Skipping stacking evaluation: %s", exc)

    rows = []
    for name, scores in all_curves.items():
        row = compute_binary_metrics(name, y_true, scores, threshold=threshold)
        row["dataset"] = dataset_name
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = output_dir / f"metrics_{dataset_name}.csv"
    df.to_csv(csv_path, index=False)
    logger.info("Saved metrics CSV to %s", csv_path)

    # ROC Curve PNG
    fig_roc, ax_roc = plt.subplots(figsize=(7.5, 5.5))
    if len(np.unique(y_true)) > 1:
        for name, scores in all_curves.items():
            fpr, tpr, _ = roc_curve(y_true, scores)
            auc_val = roc_auc_score(y_true, scores)
            lw = 2.5 if name.startswith("Ensemble") else 1.4
            ax_roc.plot(fpr, tpr, linewidth=lw, label=f"{name} (AUC={auc_val:.3f})")
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title(f"ROC Curves ({dataset_name})")
    ax_roc.legend(loc="lower right", fontsize=8)
    ax_roc.grid(alpha=0.25)
    roc_path = output_dir / f"roc_{dataset_name}.png"
    fig_roc.tight_layout()
    fig_roc.savefig(roc_path, dpi=160)
    plt.close(fig_roc)

    # Confusion Matrix PNG (primary ensemble: Weighted Vote)
    primary_scores = all_curves["Ensemble (Weighted Vote)"]
    primary_preds = (primary_scores >= threshold).astype(np.int64)
    cm = confusion_matrix(y_true, primary_preds, labels=[0, 1])
    fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4.8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Real", "Fake"])
    disp.plot(ax=ax_cm, cmap="Blues", values_format="d")
    ax_cm.set_title(f"Confusion Matrix — Ensemble ({dataset_name})")
    cm_path = output_dir / f"confusion_matrix_{dataset_name}.png"
    fig_cm.tight_layout()
    fig_cm.savefig(cm_path, dpi=160)
    plt.close(fig_cm)

    logger.info("Saved ROC plot to %s and Confusion Matrix to %s", roc_path, cm_path)
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate deepfake models and ensemble on real/fake test set.")
    parser.add_argument("--test-dir", type=Path, required=True, help="Folder containing real/ and fake/ subdirectories.")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--dataset-name", type=str, default="test", help="Label for output files (supports cross-dataset eval).")
    parser.add_argument("--cross-dataset", action="store_true", help="Mark run as cross-dataset evaluation.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    tag = f"cross_{args.dataset_name}" if args.cross_dataset and not args.dataset_name.startswith("cross_") else args.dataset_name
    results_df = evaluate_dataset(
        test_dir=args.test_dir,
        output_dir=args.output_dir,
        dataset_name=tag,
        config_path=args.config,
        threshold=args.threshold,
        batch_size=args.batch_size,
    )
    print(results_df.to_string(index=False))
