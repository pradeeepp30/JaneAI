"""Unit tests for video frame sampling, error handling, and score aggregation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.data.video import (
    VideoProcessingError,
    aggregate_frame_scores,
    extract_sampled_frames_from_bytes,
    extract_sampled_frames_from_path,
    sample_frame_indices,
)


def test_sample_frame_indices_uniform() -> None:
    indices = sample_frame_indices(total_frames=100, num_frames=16)
    assert len(indices) == 16
    assert indices[0] == 0
    assert indices[-1] == 99
    assert indices == sorted(set(indices))


def test_sample_frame_indices_fewer_frames_than_requested() -> None:
    indices = sample_frame_indices(total_frames=5, num_frames=16)
    assert indices == [0, 1, 2, 3, 4]


def test_aggregate_frame_scores() -> None:
    scores = [0.1, 0.2, 0.8, 0.9]
    assert aggregate_frame_scores(scores, method="mean") == pytest.approx(0.5)
    # topk_ratio=0.5 -> top 2 scores (0.8, 0.9) -> mean 0.85
    assert aggregate_frame_scores(scores, method="topk_mean", topk_ratio=0.5) == pytest.approx(0.85)


def test_corrupt_video_bytes_raises_gracefully() -> None:
    with pytest.raises(VideoProcessingError):
        extract_sampled_frames_from_bytes(b"not a real mp4 file", suffix=".mp4", num_frames=4)


def test_synthetic_mp4_sampling(tmp_path: Path) -> None:
    vid_path = tmp_path / "synthetic.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(vid_path), fourcc, 10.0, (128, 128))
    assert writer.isOpened()
    for i in range(20):
        frame = np.full((128, 128, 3), fill_value=i * 10, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    sampled = extract_sampled_frames_from_path(vid_path, num_frames=8, max_duration_sec=30)
    assert len(sampled.frames) == 8
    assert sampled.total_frames == 20
    assert sampled.frames[0].size == (128, 128)
