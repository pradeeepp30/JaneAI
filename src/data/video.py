"""Video frame uniform sampling, validation, temporary-file-safe loading, and aggregation."""

from __future__ import annotations

import logging
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


class VideoProcessingError(RuntimeError):
    """Raised when an uploaded video exceeds limits or cannot be decoded."""


@dataclass(frozen=True)
class SampledVideoFrames:
    """Frames uniformly sampled from a video along with timing metadata."""

    frames: list[Image.Image]
    frame_indices: list[int]
    timestamps_sec: list[float]
    fps: float
    total_frames: int
    duration_sec: float


def sample_frame_indices(total_frames: int, num_frames: int) -> list[int]:
    """Uniformly sample up to ``num_frames`` unique sorted frame indices in ``[0, total_frames - 1]``."""
    if total_frames <= 0:
        raise ValueError(f"total_frames must be positive, got {total_frames}.")
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}.")

    target_count = min(int(num_frames), int(total_frames))
    raw = np.linspace(0, total_frames - 1, num=target_count, dtype=int)
    seen: set[int] = set()
    indices: list[int] = []
    for idx in raw.tolist():
        if idx not in seen:
            seen.add(idx)
            indices.append(idx)
    return indices


def aggregate_frame_scores(
    scores: Sequence[float],
    method: str = "mean",
    topk_ratio: float = 0.25,
) -> float:
    """Aggregate per-frame ``p_fake`` scores by ``mean`` or ``topk_mean``."""
    if not scores:
        raise ValueError("Cannot aggregate empty frame score list.")
    arr = np.asarray(scores, dtype=np.float64)
    norm_method = method.strip().lower()

    if norm_method == "mean":
        return float(np.clip(np.mean(arr), 0.0, 1.0))
    if norm_method in {"topk_mean", "top-k mean", "top_k_mean"}:
        ratio = float(np.clip(topk_ratio, 0.05, 1.0))
        k = max(1, int(math.ceil(len(arr) * ratio)))
        top_scores = np.sort(arr)[-k:]
        return float(np.clip(np.mean(top_scores), 0.0, 1.0))
    raise ValueError(f"Unknown video aggregation method '{method}'. Expected 'mean' or 'topk_mean'.")


def extract_sampled_frames_from_path(
    video_path: Path | str,
    num_frames: int = 16,
    max_duration_sec: int | None = 60,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> SampledVideoFrames:
    """Read uniformly sampled RGB frames from a video file path."""
    path = Path(video_path)
    if not path.is_file():
        raise VideoProcessingError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise VideoProcessingError("Could not open video file. The format may be unsupported or corrupt.")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(fps) or fps <= 0.0:
            fps = 25.0

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames <= 0:
            # Fallback: scan frames if container metadata omitted frame count
            scanned: list[np.ndarray] = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                scanned.append(frame)
                if max_duration_sec and len(scanned) / fps > max_duration_sec + 1:
                    raise VideoProcessingError(
                        f"Video exceeds maximum allowed duration of {max_duration_sec}s."
                    )
            if not scanned:
                raise VideoProcessingError("Video contains no readable frames (corrupt or empty file).")
            total_frames = len(scanned)
            duration_sec = total_frames / fps
            indices = sample_frame_indices(total_frames, num_frames)
            frames = []
            timestamps = []
            for i, f_idx in enumerate(indices):
                rgb = cv2.cvtColor(scanned[f_idx], cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(rgb))
                timestamps.append(round(f_idx / fps, 3))
                if progress_callback:
                    progress_callback(i + 1, len(indices), f"Sampling frame {i + 1}/{len(indices)}")
            return SampledVideoFrames(
                frames=frames,
                frame_indices=indices,
                timestamps_sec=timestamps,
                fps=fps,
                total_frames=total_frames,
                duration_sec=duration_sec,
            )

        duration_sec = total_frames / fps
        if max_duration_sec is not None and duration_sec > max_duration_sec:
            raise VideoProcessingError(
                f"Video duration ({duration_sec:.1f}s) exceeds the {max_duration_sec}s limit."
            )

        indices = sample_frame_indices(total_frames, num_frames)
        frames: list[Image.Image] = []
        valid_indices: list[int] = []
        timestamps: list[float] = []

        for step, frame_idx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                logger.warning("Failed to decode frame %d from %s; skipping.", frame_idx, path.name)
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb))
            valid_indices.append(int(frame_idx))
            timestamps.append(round(frame_idx / fps, 3))
            if progress_callback:
                progress_callback(step + 1, len(indices), f"Sampling frame {step + 1}/{len(indices)}")

        if not frames:
            raise VideoProcessingError("No frames could be decoded from this video (file may be corrupt).")

        return SampledVideoFrames(
            frames=frames,
            frame_indices=valid_indices,
            timestamps_sec=timestamps,
            fps=fps,
            total_frames=total_frames,
            duration_sec=duration_sec,
        )
    finally:
        cap.release()


def extract_sampled_frames_from_bytes(
    video_bytes: bytes,
    suffix: str = ".mp4",
    num_frames: int = 16,
    max_file_size_mb: int = 100,
    max_duration_sec: int = 60,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> SampledVideoFrames:
    """Validate uploaded video bytes, sample frames via a temporary file, and delete the temp file."""
    if not video_bytes:
        raise VideoProcessingError("Uploaded video file is empty.")

    size_mb = len(video_bytes) / (1024 * 1024)
    if size_mb > max_file_size_mb:
        raise VideoProcessingError(
            f"Video size ({size_mb:.1f} MB) exceeds the {max_file_size_mb} MB limit."
        )

    clean_suffix = suffix if suffix.startswith(".") else f".{suffix}"
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=clean_suffix) as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name

        return extract_sampled_frames_from_path(
            video_path=tmp_path,
            num_frames=num_frames,
            max_duration_sec=max_duration_sec,
            progress_callback=progress_callback,
        )
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError as exc:
                logger.warning("Could not remove temp video file %s: %s", tmp_path, exc)
