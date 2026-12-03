"""Model registry loader for config/models.yaml with local checkpoint auto-detection."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "models.yaml"


@dataclass(frozen=True)
class ModelSpec:
    """Configuration for a single model in the ensemble."""

    name: str
    source: str
    architecture: str
    enabled: bool
    weight: float
    fake_labels: tuple[str, ...]
    real_labels: tuple[str, ...]
    auto_enable_if_exists: bool = False
    auto_enabled: bool = False
    is_local: bool = False
    replacements: tuple[str, ...] = field(default_factory=tuple)
    revision: str | None = None
    description: str = ""
    paper_url: str = ""


@dataclass(frozen=True)
class FusionConfig:
    default_method: str = "weighted_vote"
    stacking_model_path: str = "checkpoints/meta.pkl"


@dataclass(frozen=True)
class ThresholdConfig:
    decision_threshold: float = 0.50
    uncertain_low: float = 0.40
    uncertain_high: float = 0.60


@dataclass(frozen=True)
class VideoConfig:
    default_num_frames: int = 16
    max_file_size_mb: int = 100
    max_duration_sec: int = 60
    default_aggregation: str = "mean"
    topk_ratio: float = 0.25


@dataclass(frozen=True)
class FaceDetectionConfig:
    min_confidence: float = 0.85
    margin_ratio: float = 0.25
    min_face_size: int = 20


@dataclass(frozen=True)
class AppConfig:
    models: tuple[ModelSpec, ...]
    fusion: FusionConfig
    thresholds: ThresholdConfig
    video: VideoConfig
    face_detection: FaceDetectionConfig


def local_weights(path: Path) -> list[Path]:
    """Require a usable single tensor file or all shards referenced by a local index."""
    if not (path / "config.json").is_file():
        return []
    single = path / "model.safetensors"
    if single.is_file() and single.stat().st_size:
        return [single]
    try:
        index = json.loads((path / "model.safetensors.index.json").read_text(encoding="utf8"))
        shards = set(index["weight_map"].values())
        if not all(isinstance(n, str) and Path(n).name == n and n.endswith(".safetensors") and
                   (path / n).is_file() and (path / n).stat().st_size for n in shards):
            return []
        return [path / name for name in sorted(shards)]
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        return []


def is_valid_local_checkpoint(path: Path) -> bool:
    return bool(local_weights(path))


def resolve_project_path(raw_path: str, base_dir: Path | None = None) -> Path:
    """Resolve a relative project path against ``base_dir`` (defaults to repo root)."""
    root = base_dir or PROJECT_ROOT
    candidate = Path(raw_path)
    return candidate if candidate.is_absolute() else (root / candidate)


def stacking_checkpoint_exists(
    stacking_model_path: str = "checkpoints/meta.pkl",
    base_dir: Path | None = None,
) -> bool:
    """Check whether the stacking meta-classifier file exists."""
    return resolve_project_path(stacking_model_path, base_dir=base_dir).is_file()


def load_app_config(
    config_path: Path | str | None = None,
    base_dir: Path | None = None,
) -> AppConfig:
    """Load and validate ``config/models.yaml``, auto-enabling present local checkpoints."""
    root = base_dir or PROJECT_ROOT
    cfg_path = Path(config_path) if config_path else (root / "config" / "models.yaml")
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Model registry config not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}

    model_specs: list[ModelSpec] = []
    for entry in raw.get("models", []):
        source = str(entry["source"]).strip()
        auto_if_exists = bool(entry.get("auto_enable_if_exists", False))
        local_candidate = resolve_project_path(source, base_dir=root)
        is_local = auto_if_exists or source.startswith(("checkpoints/", "./", "../")) or local_candidate.exists()

        enabled = bool(entry.get("enabled", True))
        auto_enabled = False
        if auto_if_exists and is_valid_local_checkpoint(local_candidate):
            enabled = True
            auto_enabled = True
            logger.info("Auto-enabled local fine-tuned checkpoint: %s (%s)", entry["name"], local_candidate)

        model_specs.append(
            ModelSpec(
                name=str(entry["name"]).strip(),
                source=source,
                architecture=str(entry.get("architecture", "vit")).strip().lower(),
                enabled=enabled,
                weight=float(entry.get("weight", 1.0)),
                fake_labels=tuple(str(x) for x in entry.get("fake_labels", [])),
                real_labels=tuple(str(x) for x in entry.get("real_labels", [])),
                auto_enable_if_exists=auto_if_exists,
                auto_enabled=auto_enabled,
                is_local=is_local,
                replacements=tuple(str(x) for x in entry.get("replacements", [])),
                revision=entry.get("revision"),
                description=str(entry.get("description", "")),
                paper_url=str(entry.get("paper_url", "")),
            )
        )

    fusion_raw = raw.get("fusion", {})
    fusion = FusionConfig(
        default_method=str(fusion_raw.get("default_method", "weighted_vote")),
        stacking_model_path=str(fusion_raw.get("stacking_model_path", "checkpoints/meta.pkl")),
    )

    thresh_raw = raw.get("thresholds", {})
    thresholds = ThresholdConfig(
        decision_threshold=float(thresh_raw.get("decision_threshold", 0.50)),
        uncertain_low=float(thresh_raw.get("uncertain_low", 0.40)),
        uncertain_high=float(thresh_raw.get("uncertain_high", 0.60)),
    )

    vid_raw = raw.get("video", {})
    video = VideoConfig(
        default_num_frames=int(vid_raw.get("default_num_frames", 16)),
        max_file_size_mb=int(vid_raw.get("max_file_size_mb", 100)),
        max_duration_sec=int(vid_raw.get("max_duration_sec", 60)),
        default_aggregation=str(vid_raw.get("default_aggregation", "mean")),
        topk_ratio=float(vid_raw.get("topk_ratio", 0.25)),
    )

    face_raw = raw.get("face_detection", {})
    face_detection = FaceDetectionConfig(
        min_confidence=float(face_raw.get("min_confidence", 0.85)),
        margin_ratio=float(face_raw.get("margin_ratio", 0.25)),
        min_face_size=int(face_raw.get("min_face_size", 20)),
    )

    return AppConfig(
        models=tuple(model_specs),
        fusion=fusion,
        thresholds=thresholds,
        video=video,
        face_detection=face_detection,
    )
