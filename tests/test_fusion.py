"""Unit tests for ensemble fusion, disagreement, and verdict classification."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.models.fusion import (
    classify_verdict,
    compute_disagreement,
    fuse_predictions,
    soft_vote,
    stacking_vote,
    weighted_vote,
)


def test_soft_vote_mean() -> None:
    probs = {"m1": 0.2, "m2": 0.8, "m3": 0.5}
    assert soft_vote(probs) == pytest.approx(0.5)


def test_weighted_vote() -> None:
    probs = {"m1": 0.1, "m2": 0.9}
    weights = {"m1": 1.0, "m2": 3.0}
    # (0.1*1 + 0.9*3) / 4 = 2.8 / 4 = 0.7
    assert weighted_vote(probs, weights) == pytest.approx(0.7)


def test_weighted_vote_invalid_weights() -> None:
    with pytest.raises(ValueError):
        weighted_vote({"m1": 0.5}, {"m1": 0.0})
    with pytest.raises(ValueError):
        weighted_vote({"m1": 0.5}, {"m1": -1.0})


def test_disagreement_std() -> None:
    assert compute_disagreement({"m1": 0.7}) == 0.0
    assert compute_disagreement({"m1": 0.2, "m2": 0.8}) == pytest.approx(0.3)


def test_classify_verdict_bands() -> None:
    assert classify_verdict(0.25, threshold=0.5, uncertain_low=0.4, uncertain_high=0.6) == "Likely Real"
    assert classify_verdict(0.50, threshold=0.5, uncertain_low=0.4, uncertain_high=0.6) == "Uncertain"
    assert classify_verdict(0.40, threshold=0.5, uncertain_low=0.4, uncertain_high=0.6) == "Uncertain"
    assert classify_verdict(0.60, threshold=0.5, uncertain_low=0.4, uncertain_high=0.6) == "Uncertain"
    assert classify_verdict(0.75, threshold=0.5, uncertain_low=0.4, uncertain_high=0.6) == "Likely Fake"


def test_stacking_vote(tmp_path: Path) -> None:
    X = np.array([[0.05, 0.10], [0.10, 0.20], [0.85, 0.90], [0.95, 0.92]])
    y = np.array([0, 0, 1, 1])
    clf = LogisticRegression().fit(X, y)

    meta_path = tmp_path / "meta.pkl"
    with meta_path.open("wb") as fh:
        pickle.dump({"model": clf, "feature_names": ["ModelA", "ModelB"]}, fh)

    p_high = stacking_vote({"ModelB": 0.95, "ModelA": 0.90}, meta_path)
    p_low = stacking_vote({"ModelA": 0.05, "ModelB": 0.05}, meta_path)
    assert 0.5 < p_high <= 1.0
    assert 0.0 <= p_low < 0.5

    res = fuse_predictions(
        {"ModelA": 0.9, "ModelB": 0.95},
        method="stacking",
        meta_path=meta_path,
    )
    assert res.verdict == "Likely Fake"
    assert res.fusion_method == "stacking"
