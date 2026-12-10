"""CPU-only unit tests for Phase 5B.2 policy, spatial, GPU transform, and routing modules."""
from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from scripts.phase5b2_gpu import region_features, transform
from scripts.phase5b2_policies import calibration, interval, metrics, rank
from scripts.phase5b2_routing import simulate_routing
from scripts.phase5b2_spatial import components


def test_transform_is_deterministic_and_strips_metadata() -> None:
    src = Image.new("RGB", (120, 80), (140, 90, 60))
    buf = io.BytesIO()
    src.save(buf, format="PNG")
    raw = buf.getvalue()

    jpg_a = transform(raw, 60, 85, 2, False)
    jpg_b = transform(raw, 60, 85, 2, False)
    assert jpg_a == jpg_b
    with Image.open(io.BytesIO(jpg_a)) as im:
        assert im.format == "JPEG"
        assert im.size == (60, 40)
        assert not im.info.get("exif")

    dbl = transform(raw, 60, 75, 2, True)
    with Image.open(io.BytesIO(dbl)) as im:
        assert im.format == "JPEG"
        assert im.size == (60, 40)

    png_out = transform(raw, 60, None, 0, False)
    with Image.open(io.BytesIO(png_out)) as im:
        assert im.format == "PNG"
        assert im.size == (60, 40)


def test_region_features_and_validation() -> None:
    field = np.zeros((10, 10), dtype=np.float32)
    field[2:5, 2:5] = 0.8
    rel = np.ones((10, 10), dtype=np.float32)
    feats = region_features(field, rel)
    assert feats["components"] == 1
    assert feats["area"] == pytest.approx(0.09)
    assert feats["max"] == pytest.approx(0.8)
    assert feats["reliable_mean"] == pytest.approx(field.mean())

    with pytest.raises(ValueError):
        region_features(np.array([[1.2, 0.0]], dtype=np.float32))
    with pytest.raises(ValueError):
        region_features(field, np.ones((5, 5), dtype=np.float32))


def test_components_pixel_support_rules() -> None:
    # Component A (size 4, 2 overlap with support) and Component B (size 10, 1 overlap with support)
    mask = np.zeros((10, 10), dtype=bool)
    mask[0:2, 0:2] = True  # 4 px
    mask[5, 0:10] = True   # 10 px

    support = np.zeros((10, 10), dtype=bool)
    support[0, 0:2] = True  # 2 px overlap in A (50%)
    support[5, 0] = True    # 1 px overlap in B (10%)

    kept_4_0 = components(mask, support, minimum=2, fraction=0.0)
    assert kept_4_0[0, 0] and not kept_4_0[5, 0]

    kept_frac = components(mask, support, minimum=1, fraction=0.25)
    assert kept_frac[0, 0] and not kept_frac[5, 0]

    with pytest.raises(ValueError):
        components(mask, np.zeros((5, 5), dtype=bool), 1, 0.0)


def test_rank_metrics_and_calibration_guards() -> None:
    ref = np.array([0.1, 0.2, 0.3, 0.4])
    assert rank(ref, 0.25) == pytest.approx(0.5)
    lo, hi = interval(0, 59)
    assert lo == 0.0 and 0.04 < hi < 0.065

    rows = [
        {"y": 1, "score": 0.9, "decision": True},
        {"y": 1, "score": 0.2, "decision": False},
        {"y": 0, "score": 0.1, "decision": False},
        {"y": 0, "score": 0.3, "decision": None},
    ]
    m = metrics(rows)
    assert m["tp"] == 1 and m["fp"] == 0 and m["abstain"] == 1
    assert m["coverage"] == pytest.approx(0.75)

    bad = [{"partition": "calibration", "cleared": False, "family": "f1", "y": 0, "score": 0.1}]
    with pytest.raises(ValueError, match="Uncleared"):
        calibration(bad, bad)


def test_routing_simulation_selects_uncertain_cases() -> None:
    cv_rows = []
    for fam, tf_score, tp_score, y in [
        ("f1", 0.95, 0.95, 1),  # confident fake -> stays on trufor
        ("f2", 0.52, 0.85, 1),  # uncertain -> escalated to two_plus_jpeg
        ("f3", 0.05, 0.05, 0),  # confident real -> stays on trufor
    ]:
        cv_rows.append({"policy": "trufor_fitted", "family": fam, "arm": "500_jpeg", "y": y, "score": tf_score, "decision": tf_score > 0.5, "cutoff": 0.5})
        cv_rows.append({"policy": "two_plus_jpeg", "family": fam, "arm": "500_jpeg", "y": y, "score": tp_score, "decision": tp_score > 0.5, "cutoff": 0.5})
        cv_rows.append({"policy": "frozen", "family": fam, "arm": "500_jpeg", "y": y, "score": 0.2, "decision": False, "cutoff": 0.5})

    res = simulate_routing(cv_rows, {"trufor": 0.2, "fused_sofake": 0.9, "fused_opensdi": 0.4, "sota_top": 0.2}, margins=(0.10,))
    strat = next(s for s in res["strategies"] if s["arm"] == "500_jpeg" and s["strategy"] == "escalate_margin_0.10")
    assert strat["escalation_rate"] == pytest.approx(1 / 3)
    assert strat["recall_per_eligible"] == pytest.approx(1.0)
    assert strat["fpr_per_eligible"] == pytest.approx(0.0)
