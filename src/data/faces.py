"""Face detection and margin-padded cropping using facenet-pytorch MTCNN."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from facenet_pytorch import MTCNN
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DetectedFace:
    """Single detected face crop with bounding box and detection confidence."""

    face_index: int
    crop: Image.Image
    box: tuple[int, int, int, int]  # (x1, y1, x2, y2) in original image coords (with margin)
    raw_box: tuple[int, int, int, int]
    confidence: float


class FaceDetector:
    """MTCNN face detector wrapper returning margin-padded RGB face crops."""

    def __init__(
        self,
        min_confidence: float = 0.85,
        margin_ratio: float = 0.25,
        min_face_size: int = 20,
        device: torch.device | None = None,
    ) -> None:
        self.min_confidence = min_confidence
        self.margin_ratio = margin_ratio
        self.min_face_size = min_face_size
        # MTCNN on CUDA can occasionally fail on tiny/odd-sized crops; default to CPU if unsure,
        # or CUDA when explicitly available with safe fallback.
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._mtcnn: MTCNN | None = None

    def _get_mtcnn(self) -> MTCNN:
        if self._mtcnn is None:
            try:
                self._mtcnn = MTCNN(
                    keep_all=True,
                    min_face_size=self.min_face_size,
                    thresholds=[0.6, 0.7, 0.7],
                    post_process=False,
                    device=self.device,
                )
            except Exception as exc:
                logger.warning("MTCNN init failed on %s (%s); falling back to CPU.", self.device, exc)
                self.device = torch.device("cpu")
                self._mtcnn = MTCNN(
                    keep_all=True,
                    min_face_size=self.min_face_size,
                    thresholds=[0.6, 0.7, 0.7],
                    post_process=False,
                    device=self.device,
                )
        return self._mtcnn

    def detect_faces(
        self,
        image: Image.Image,
        min_confidence: float | None = None,
        margin_ratio: float | None = None,
    ) -> list[DetectedFace]:
        """Detect all faces in ``image`` and return cropped faces ordered by confidence."""
        rgb = image.convert("RGB")
        width, height = rgb.size
        if width < 16 or height < 16:
            return []

        conf_thresh = self.min_confidence if min_confidence is None else min_confidence
        margin = self.margin_ratio if margin_ratio is None else margin_ratio

        mtcnn = self._get_mtcnn()
        try:
            boxes, probs = mtcnn.detect(rgb)
        except RuntimeError as exc:
            # Known facenet-pytorch edge case on some CUDA tensors / degenerate inputs
            if self.device.type != "cpu":
                logger.warning("MTCNN detect error on %s (%s); retrying on CPU.", self.device, exc)
                self.device = torch.device("cpu")
                self._mtcnn = None
                boxes, probs = self._get_mtcnn().detect(rgb)
            else:
                logger.warning("MTCNN detect error: %s", exc)
                return []
        except Exception as exc:
            logger.warning("MTCNN failed during face detection: %s", exc)
            return []

        if boxes is None or probs is None:
            return []

        candidates: list[tuple[float, tuple[int, int, int, int], tuple[int, int, int, int]]] = []
        for raw_box, prob in zip(boxes, probs):
            if prob is None or float(prob) < conf_thresh:
                continue
            x1, y1, x2, y2 = [float(v) for v in raw_box]
            bw = x2 - x1
            bh = y2 - y1
            if bw <= 4 or bh <= 4:
                continue

            pad_x = bw * margin
            pad_y = bh * margin
            mx1 = max(0, int(np.floor(x1 - pad_x)))
            my1 = max(0, int(np.floor(y1 - pad_y)))
            mx2 = min(width, int(np.ceil(x2 + pad_x)))
            my2 = min(height, int(np.ceil(y2 + pad_y)))
            if mx2 <= mx1 or my2 <= my1:
                continue

            rx1 = max(0, int(round(x1)))
            ry1 = max(0, int(round(y1)))
            rx2 = min(width, int(round(x2)))
            ry2 = min(height, int(round(y2)))
            candidates.append((float(prob), (mx1, my1, mx2, my2), (rx1, ry1, rx2, ry2)))

        candidates.sort(key=lambda item: item[0], reverse=True)

        detected: list[DetectedFace] = []
        for idx, (prob, padded_box, raw_box_int) in enumerate(candidates):
            crop = rgb.crop(padded_box)
            detected.append(
                DetectedFace(
                    face_index=idx,
                    crop=crop,
                    box=padded_box,
                    raw_box=raw_box_int,
                    confidence=prob,
                )
            )
        return detected


def draw_face_boxes(
    image: Image.Image,
    faces: list[DetectedFace],
    labels: list[str] | None = None,
) -> Image.Image:
    """Return a copy of ``image`` annotated with bounding boxes for detected faces."""
    from PIL import ImageDraw

    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    for i, face in enumerate(faces):
        x1, y1, x2, y2 = face.box
        draw.rectangle([x1, y1, x2, y2], outline=(37, 99, 235), width=3)
        tag = labels[i] if labels and i < len(labels) else f"Face #{i + 1} ({face.confidence:.0%})"
        draw.text((x1 + 4, max(0, y1 - 14)), tag, fill=(37, 99, 235))
    return annotated
