"""Tests for Phase 5 scripts: video-level split extraction, training trainer, stacking, and evaluation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import DeiTConfig, DeiTForImageClassificationWithTeacher

from scripts.evaluate import compute_binary_metrics, evaluate_dataset
from scripts.extract_faces import process_dataset, split_by_video
from scripts.fit_stacking import fit_stacking_meta
from scripts.train import DeepfakeTrainer, FaceImageDataset, ID2LABEL, LABEL2ID
from src.models.registry import load_app_config


def test_split_by_video_no_leakage() -> None:
    videos = [Path(f"vid_{i}.mp4") for i in range(10)]
    splits = split_by_video(videos, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42)
    train_set = set(splits["train"])
    val_set = set(splits["val"])
    test_set = set(splits["test"])
    assert len(train_set) + len(val_set) + len(test_set) == 10
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)


def test_extract_faces_script_video_split(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    for cls in ("real", "fake"):
        (raw_dir / cls).mkdir(parents=True)
        for v in range(3):
            vid_path = raw_dir / cls / f"{cls}_{v}.mp4"
            writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64))
            frame = np.full((64, 64, 3), 120 if cls == "real" else 200, dtype=np.uint8)
            for _ in range(4):
                writer.write(frame)
            writer.release()

    out_dir = tmp_path / "processed"
    counts = process_dataset(
        input_dir=raw_dir,
        output_dir=out_dir,
        frames_per_video=2,
        allow_full_frame=True,
        seed=42,
    )
    assert counts["train"] > 0 and counts["val"] > 0 and counts["test"] > 0

    # Ensure video stems never cross splits
    split_stems: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        stems = {p.name.rsplit("_f", 1)[0] for p in (out_dir / split).rglob("*.jpg")}
        split_stems[split] = stems
    assert split_stems["train"].isdisjoint(split_stems["val"])
    assert split_stems["train"].isdisjoint(split_stems["test"])
    assert split_stems["val"].isdisjoint(split_stems["test"])


def test_deepfake_trainer_handles_distilled_deit(tmp_path: Path) -> None:
    # Build tiny ImageFolder
    for split in ("train", "val"):
        for cls, val in (("real", 80), ("fake", 200)):
            d = tmp_path / "data" / split / cls
            d.mkdir(parents=True)
            for i in range(2):
                Image.new("RGB", (64, 64), (val, val, val)).save(d / f"{i}.jpg")

    class _Proc:
        def __call__(self, images, return_tensors="pt"):
            arr = np.asarray(images.convert("RGB").resize((224, 224)), dtype=np.float32) / 255.0
            return {"pixel_values": torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)}

    ds = FaceImageDataset(tmp_path / "data" / "train", processor=_Proc(), augment=True)
    assert len(ds) == 4
    labels = {ds[i]["labels"].item() for i in range(len(ds))}
    assert labels == {0, 1}

    cfg = DeiTConfig(
        image_size=224, patch_size=16, hidden_size=32, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=64, num_labels=2,
        id2label=ID2LABEL, label2id=LABEL2ID,
    )
    model = DeiTForImageClassificationWithTeacher(cfg)
    batch = {
        "pixel_values": torch.stack([ds[i]["pixel_values"] for i in range(2)]),
        "labels": torch.stack([ds[i]["labels"] for i in range(2)]),
    }
    loss = DeepfakeTrainer.compute_loss(None, model, batch)  # type: ignore[arg-type]
    assert loss.ndim == 0 and float(loss.item()) > 0.0


def test_auto_enable_local_checkpoint_and_eval_metrics(tmp_path: Path) -> None:
    # Verify registry auto-enables checkpoints/vit when config.json + weights exist
    ckpt_vit = tmp_path / "checkpoints" / "vit"
    ckpt_vit.mkdir(parents=True)
    (ckpt_vit / "config.json").write_text('{"id2label":{"0":"real","1":"fake"}}', encoding="utf-8")
    (ckpt_vit / "model.safetensors").write_bytes(b"stub")

    cfg_file = tmp_path / "config" / "models.yaml"
    cfg_file.parent.mkdir(parents=True)
    cfg_file.write_text(
        """
models:
  - name: "Fine-tuned ViT (Local)"
    source: "checkpoints/vit"
    architecture: "vit"
    enabled: false
    auto_enable_if_exists: true
    weight: 1.2
    fake_labels: ["fake"]
    real_labels: ["real"]
""",
        encoding="utf-8",
    )
    app_cfg = load_app_config(config_path=cfg_file, base_dir=tmp_path)
    assert app_cfg.models[0].enabled is True
    assert app_cfg.models[0].auto_enabled is True

    m = compute_binary_metrics("test", np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["accuracy"] == 1.0
    assert m["roc_auc"] == 1.0
