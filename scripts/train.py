"""Fine-tune ViT, Swin, and DeiT backbones on extracted face crops using HF Trainer.

Usage:
    python scripts/train.py --arch vit --data-dir data/processed --output-dir checkpoints
    python scripts/train.py --arch all --data-dir data/processed --epochs 5 --batch-size 16
"""

from __future__ import annotations

import argparse
import io
import logging
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train")

ARCH_TO_HF_ID = {
    "vit": "google/vit-base-patch16-224-in21k",
    "swin": "microsoft/swin-tiny-patch4-window7-224",
    "deit": "facebook/deit-base-distilled-patch16-224",
}

ID2LABEL = {0: "real", 1: "fake"}
LABEL2ID = {"real": 0, "fake": 1}


class RandomJPEGCompression:
    """Apply random JPEG re-compression to simulate social-media compression artifacts."""

    def __init__(self, p: float = 0.5, quality_range: tuple[int, int] = (40, 95)) -> None:
        self.p = p
        self.quality_range = quality_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        quality = random.randint(self.quality_range[0], self.quality_range[1])
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class FaceImageDataset(Dataset):
    """Wrap ImageFolder with explicit real=0, fake=1 mapping and HF image processor."""

    def __init__(
        self,
        root: Path,
        processor: AutoImageProcessor,
        augment: bool = False,
    ) -> None:
        if not root.is_dir():
            raise FileNotFoundError(f"Dataset split directory not found: {root}")
        self.folder = ImageFolder(str(root))
        self.processor = processor

        # Enforce explicit {0: real, 1: fake} regardless of folder alphabetical quirks
        self.remapped_samples: list[tuple[str, int]] = []
        for path, orig_idx in self.folder.samples:
            cls_name = self.folder.classes[orig_idx].strip().lower()
            if cls_name not in LABEL2ID:
                raise ValueError(
                    f"Unexpected class folder '{cls_name}' in {root}. Expected 'real' and 'fake'."
                )
            self.remapped_samples.append((path, LABEL2ID[cls_name]))

        if not self.remapped_samples:
            raise ValueError(f"No images found in {root}.")

        self.aug = (
            transforms.Compose(
                [
                    transforms.RandomHorizontalFlip(p=0.5),
                    RandomJPEGCompression(p=0.5, quality_range=(40, 95)),
                    transforms.RandomApply(
                        [transforms.GaussianBlur(kernel_size=(3, 5), sigma=(0.1, 1.5))],
                        p=0.3,
                    ),
                    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
                ]
            )
            if augment
            else None
        )

    def __len__(self) -> int:
        return len(self.remapped_samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        path, label = self.remapped_samples[idx]
        img = Image.open(path).convert("RGB")
        if self.aug is not None:
            img = self.aug(img)
        encoded = self.processor(images=img, return_tensors="pt")
        return {
            "pixel_values": encoded["pixel_values"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
        }


class DeepfakeTrainer(Trainer):
    """Custom Trainer handling models like DeiTWithTeacher whose forward omits 'labels'."""

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        labels = inputs.get("labels")
        forward_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        outputs = model(**forward_inputs)
        logits = getattr(outputs, "logits", outputs)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]

        loss_fct = torch.nn.CrossEntropyLoss()
        loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
    logits, labels = eval_pred
    if isinstance(logits, (tuple, list)):
        logits = logits[0]
    exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    p_fake = probs[:, LABEL2ID["fake"]]
    preds = np.argmax(probs, axis=1)

    metrics = {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
    }
    try:
        metrics["roc_auc"] = float(roc_auc_score(labels, p_fake))
    except ValueError:
        metrics["roc_auc"] = 0.5
    return metrics


def train_single_model(
    arch: str,
    data_dir: Path,
    output_dir: Path,
    model_id: str | None = None,
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 2e-5,
    patience: int = 2,
    seed: int = 42,
) -> Path:
    """Fine-tune one backbone (vit, swin, or deit) and save best checkpoint."""
    set_seed(seed)
    hf_id = model_id or ARCH_TO_HF_ID[arch]
    save_dir = output_dir / arch
    log_dir = save_dir / "logs"
    save_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting training for arch='%s' (%s) -> %s", arch, hf_id, save_dir)
    processor = AutoImageProcessor.from_pretrained(hf_id)
    model = AutoModelForImageClassification.from_pretrained(
        hf_id,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )

    train_ds = FaceImageDataset(data_dir / "train", processor=processor, augment=True)
    val_ds = FaceImageDataset(data_dir / "val", processor=processor, augment=False)

    use_fp16 = torch.cuda.is_available()
    training_args = TrainingArguments(
        output_dir=str(save_dir / "_runs"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.01,
        fp16=use_fp16,
        load_best_model_at_end=True,
        metric_for_best_model="roc_auc",
        greater_is_better=True,
        save_total_limit=2,
        logging_dir=str(log_dir),
        logging_steps=10,
        report_to=["tensorboard"],
        seed=seed,
        data_seed=seed,
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )

    trainer = DeepfakeTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=patience)],
    )

    trainer.train()
    eval_metrics = trainer.evaluate()
    logger.info("Best validation metrics for %s: %s", arch, eval_metrics)

    trainer.save_model(str(save_dir))
    processor.save_pretrained(str(save_dir))
    logger.info("Saved best '%s' checkpoint and processor to %s", arch, save_dir)
    return save_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune ViT / Swin / DeiT deepfake detectors.")
    parser.add_argument("--arch", choices=["vit", "swin", "deit", "all"], default="vit")
    parser.add_argument("--model-id", type=str, default=None, help="Optional HF model ID override (single arch only).")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    arches = ["vit", "swin", "deit"] if args.arch == "all" else [args.arch]
    for arch_name in arches:
        train_single_model(
            arch=arch_name,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            model_id=args.model_id if args.arch != "all" else None,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            seed=args.seed,
        )
