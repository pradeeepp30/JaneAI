"""Label mapping utilities for Hugging Face image classification models.

Never hardcode class index meanings (e.g., 0=real, 1=fake). Every model's
``config.id2label`` is dynamically resolved against the configured
``fake_labels`` and ``real_labels`` lists from ``config/models.yaml``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


class LabelMappingError(ValueError):
    """Raised when a model's id2label cannot be unambiguously mapped."""


@dataclass(frozen=True)
class LabelMapping:
    """Resolved mapping between model output indices and canonical classes."""

    id2label: dict[int, str]
    fake_indices: tuple[int, ...]
    real_indices: tuple[int, ...]
    index_to_canonical: dict[int, str]

    @property
    def primary_fake_index(self) -> int:
        """Primary class index representing the 'fake' class (used by XAI targets)."""
        return self.fake_indices[0]

    @property
    def primary_real_index(self) -> int:
        """Primary class index representing the 'real' class."""
        return self.real_indices[0]

    def summary(self) -> str:
        """Human-readable summary of how model indices map to REAL / FAKE."""
        parts = [
            f"{idx}: '{self.id2label[idx]}' -> {self.index_to_canonical[idx]}"
            for idx in sorted(self.id2label)
        ]
        return " | ".join(parts)


def resolve_label_mapping(
    id2label: Mapping[int | str, str],
    fake_labels: Sequence[str],
    real_labels: Sequence[str],
) -> LabelMapping:
    """Map a model's ``id2label`` dictionary to canonical FAKE / REAL indices.

    Args:
        id2label: Mapping from class index (int or numeric str) to label text.
        fake_labels: Configured label strings corresponding to fake/manipulated.
        real_labels: Configured label strings corresponding to real/authentic.

    Returns:
        A validated :class:`LabelMapping`.

    Raises:
        LabelMappingError: If ``id2label`` is empty, contains ambiguous or
            unrecognized labels, or lacks either a fake or real class.
    """
    if not id2label:
        raise LabelMappingError("Model config.id2label is empty; cannot interpret outputs.")

    fake_set = {lbl.strip().lower() for lbl in fake_labels if lbl and lbl.strip()}
    real_set = {lbl.strip().lower() for lbl in real_labels if lbl and lbl.strip()}

    overlap = fake_set & real_set
    if overlap:
        raise LabelMappingError(
            f"Configuration error: labels {sorted(overlap)} appear in both fake_labels and real_labels."
        )

    normalized_id2label: dict[int, str] = {}
    for raw_idx, raw_label in id2label.items():
        try:
            idx = int(raw_idx)
        except (TypeError, ValueError) as exc:
            raise LabelMappingError(f"Non-integer class index in id2label: {raw_idx!r}") from exc
        normalized_id2label[idx] = str(raw_label).strip()

    fake_indices: list[int] = []
    real_indices: list[int] = []
    index_to_canonical: dict[int, str] = {}
    unmapped: dict[int, str] = {}

    for idx in sorted(normalized_id2label):
        label_text = normalized_id2label[idx]
        key = label_text.lower()
        if key in fake_set:
            fake_indices.append(idx)
            index_to_canonical[idx] = "FAKE"
        elif key in real_set:
            real_indices.append(idx)
            index_to_canonical[idx] = "REAL"
        else:
            unmapped[idx] = label_text

    if unmapped:
        raise LabelMappingError(
            f"Unmapped labels in id2label {normalized_id2label}: {unmapped}. "
            f"Configured fake_labels={list(fake_labels)}, real_labels={list(real_labels)}."
        )

    if not fake_indices or not real_indices:
        raise LabelMappingError(
            f"Both FAKE and REAL classes must be mapped. Got id2label={normalized_id2label}, "
            f"fake_indices={fake_indices}, real_indices={real_indices}."
        )

    return LabelMapping(
        id2label=normalized_id2label,
        fake_indices=tuple(fake_indices),
        real_indices=tuple(real_indices),
        index_to_canonical=index_to_canonical,
    )


def extract_p_fake(probs: np.ndarray, mapping: LabelMapping) -> np.ndarray:
    """Extract probability of the fake class from model softmax probabilities.

    Args:
        probs: Softmax probability array of shape ``(N, C)`` or ``(C,)``.
        mapping: Resolved :class:`LabelMapping`.

    Returns:
        1-D array of ``p_fake`` values in ``[0.0, 1.0]`` with shape ``(N,)``
        (or scalar float array if input was 1-D, squeezed to ``(1,)``? No: returns
        ``np.ndarray`` matching batch or scalar-friendly 1-D if 2-D).
    """
    arr = np.asarray(probs, dtype=np.float64)
    squeeze_back = False
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
        squeeze_back = True
    if arr.ndim != 2:
        raise ValueError(f"Expected 1-D or 2-D probability array, got shape {arr.shape}.")

    num_classes = arr.shape[1]
    max_idx = max(max(mapping.fake_indices), max(mapping.real_indices))
    if max_idx >= num_classes:
        raise LabelMappingError(
            f"Label index {max_idx} exceeds model output dimension {num_classes}."
        )

    fake_sum = arr[:, list(mapping.fake_indices)].sum(axis=1)
    real_sum = arr[:, list(mapping.real_indices)].sum(axis=1)
    denom = np.clip(fake_sum + real_sum, 1e-12, None)
    p_fake = np.clip(fake_sum / denom, 0.0, 1.0)
    return p_fake[0] if squeeze_back else p_fake
