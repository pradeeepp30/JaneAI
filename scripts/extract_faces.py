"""Extract face crops from real/ and fake/ videos into train/val/test splits by video.

Usage:
    python scripts/extract_faces.py --input-dir data/raw --output-dir data/processed
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.faces import FaceDetector
from src.data.video import VideoProcessingError, extract_sampled_frames_from_path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("extract_faces")

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def split_by_video(
    video_paths: list[Path],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[Path]]:
    """Deterministically split video files into train/val/test without frame leakage."""
    total = train_ratio + val_ratio + test_ratio
    if total <= 0:
        raise ValueError("Split ratios must sum to a positive number.")
    tr = train_ratio / total
    va = val_ratio / total

    shuffled = list(video_paths)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    n = len(shuffled)
    if n == 0:
        return {"train": [], "val": [], "test": []}
    if n == 1:
        return {"train": shuffled, "val": [], "test": []}
    if n == 2:
        return {"train": [shuffled[0]], "val": [shuffled[1]], "test": []}

    n_train = max(1, int(round(n * tr)))
    n_val = max(1, int(round(n * va)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1
    n_test = n - n_train - n_val

    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val : n_train + n_val + n_test],
    }


def _collect_videos(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )


def process_dataset(
    input_dir: Path,
    output_dir: Path,
    frames_per_video: int = 12,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    min_confidence: float = 0.85,
    margin_ratio: float = 0.25,
    allow_full_frame: bool = False,
    seed: int = 42,
) -> dict[str, int]:
    """Extract MTCNN face crops from ``real/`` and ``fake/`` videos into split folders."""
    detector = FaceDetector(min_confidence=min_confidence, margin_ratio=margin_ratio)
    counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}

    for label in ("real", "fake"):
        videos = _collect_videos(input_dir / label)
        if not videos:
            logger.warning("No videos found under %s", input_dir / label)
            continue

        splits = split_by_video(videos, train_ratio, val_ratio, test_ratio, seed=seed)
        logger.info(
            "Class '%s': %d videos -> train=%d, val=%d, test=%d",
            label,
            len(videos),
            len(splits["train"]),
            len(splits["val"]),
            len(splits["test"]),
        )

        for split_name, split_videos in splits.items():
            out_cls_dir = output_dir / split_name / label
            out_cls_dir.mkdir(parents=True, exist_ok=True)

            for vid_path in split_videos:
                try:
                    sampled = extract_sampled_frames_from_path(
                        vid_path,
                        num_frames=frames_per_video,
                        max_duration_sec=None,
                    )
                except VideoProcessingError as exc:
                    logger.warning("Skipping video %s: %s", vid_path, exc)
                    continue

                vid_stem = vid_path.stem.replace(" ", "_")
                for f_idx, frame in zip(sampled.frame_indices, sampled.frames):
                    faces = detector.detect_faces(frame)
                    if faces:
                        crop = faces[0].crop
                    elif allow_full_frame:
                        crop = frame
                    else:
                        continue
                    out_file = out_cls_dir / f"{vid_stem}_f{f_idx:05d}.jpg"
                    crop.save(out_file, format="JPEG", quality=95)
                    counts[split_name] += 1

    logger.info("Extraction complete. Saved face crops: %s", counts)
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract MTCNN face crops from real/fake videos split by video.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Root folder containing real/ and fake/ video dirs.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"), help="Output processed ImageFolder root.")
    parser.add_argument("--frames-per-video", type=int, default=12)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--min-confidence", type=float, default=0.85)
    parser.add_argument("--margin-ratio", type=float, default=0.25)
    parser.add_argument("--allow-full-frame", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    process_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        frames_per_video=args.frames_per_video,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        min_confidence=args.min_confidence,
        margin_ratio=args.margin_ratio,
        allow_full_frame=args.allow_full_frame,
        seed=args.seed,
    )
