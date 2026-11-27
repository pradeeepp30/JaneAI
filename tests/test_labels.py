"""Unit tests for config-driven id2label resolution and probability extraction."""

from __future__ import annotations

import numpy as np
import pytest

from src.utils.labels import LabelMappingError, extract_p_fake, resolve_label_mapping


def test_resolve_realism_deepfake() -> None:
    mapping = resolve_label_mapping(
        id2label={0: "Realism", 1: "Deepfake"},
        fake_labels=["Deepfake", "fake"],
        real_labels=["Realism", "real"],
    )
    assert mapping.fake_indices == (1,)
    assert mapping.real_indices == (0,)
    assert mapping.primary_fake_index == 1

    probs = np.array([[0.2, 0.8], [0.9, 0.1]])
    p_fake = extract_p_fake(probs, mapping)
    np.testing.assert_allclose(p_fake, [0.8, 0.1])


def test_resolve_inverted_label0_fake_label1_real() -> None:
    mapping = resolve_label_mapping(
        id2label={"0": "LABEL_0", "1": "LABEL_1"},
        fake_labels=["LABEL_0", "Fake"],
        real_labels=["LABEL_1", "Real"],
    )
    assert mapping.fake_indices == (0,)
    assert mapping.real_indices == (1,)

    probs = np.array([[0.85, 0.15]])
    p_fake = extract_p_fake(probs, mapping)
    np.testing.assert_allclose(p_fake, [0.85])


def test_unmapped_label_raises() -> None:
    with pytest.raises(LabelMappingError):
        resolve_label_mapping(
            id2label={0: "Authentic", 1: "Synthetic"},
            fake_labels=["Fake"],
            real_labels=["Real"],
        )


def test_overlapping_config_raises() -> None:
    with pytest.raises(LabelMappingError):
        resolve_label_mapping(
            id2label={0: "Fake", 1: "Real"},
            fake_labels=["Fake", "Real"],
            real_labels=["Real"],
        )
