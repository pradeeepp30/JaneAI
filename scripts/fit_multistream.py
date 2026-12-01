"""Fit a versioned fusion profile from group-disjoint JSONL evidence exports."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, precision_recall_fscore_support, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.multistream import CLASSES, EDIT_METHODS, PIXEL_LOCAL, VERSION, feature_vector, stream_signature

SPLITS = ("fit", "validation", "test")


def fit_classifier(rows, streams, max_error, minimum_groups, classes, label_key):
    if not 0 <= max_error < 1 or minimum_groups < 1 or not rows:
        raise ValueError("Provide evidence, a valid error target and a positive minimum group count.")
    if "agreement" in streams and not {"trufor", "catnet"} <= set(streams):
        raise ValueError("Agreement requires both the TruFor and CAT-Net streams.")
    groups, hashes = {}, {}
    partitions = {split: [] for split in SPLITS}
    signature = None
    for row in rows:
        split, group, digest = row["split"], row["source_group"], row["sha256"]
        if (split not in partitions or not isinstance(group, str) or not group.strip()
                or not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)):
            raise ValueError("Invalid split, source group or file SHA-256.")
        if groups.setdefault(group, split) != split or hashes.setdefault(digest, split) != split:
            raise ValueError("Source groups and exact files cannot cross splits.")
        label = classes.index(row[label_key])
        sources = row["streams"]
        current = stream_signature(sources, streams)
        signature = current if signature is None else signature
        if signature != current:
            raise ValueError("All samples must use the same stream protocols and feature schema.")
        partitions[split].append((feature_vector(sources, streams), label, group))
    data = {}
    for split, partition in partitions.items():
        if {item[1] for item in partition} != set(range(len(classes))):
            raise ValueError(f"The {split} split needs examples of every class: {', '.join(classes)}.")
        features, labels, source_groups = zip(*partition)
        counts = Counter(source_groups)
        weights = np.array([1 / counts[group] for group in source_groups])
        data[split] = (np.asarray(features), np.asarray(labels), np.asarray(source_groups), weights / weights.mean())
    fit_x, fit_y, _, fit_weights = data["fit"]
    model = LogisticRegression(max_iter=1000).fit(fit_x, fit_y, sample_weight=fit_weights)
    coefficients, intercept = model.coef_, model.intercept_
    if len(classes) == 2:
        # Center the binary logit so softmax reproduces logistic probability.
        coefficients = np.vstack((-coefficients, coefficients)) / 2
        intercept = np.r_[-intercept, intercept] / 2
    val_x, val_y, val_groups, val_weights = data["validation"]
    val_logits = val_x @ coefficients.T + intercept
    labels = np.arange(len(classes))
    optimum = minimize_scalar(lambda t: log_loss(
        val_y, softmax(val_logits / t, axis=1), labels=labels, sample_weight=val_weights),
        bounds=(0.05, 20), method="bounded")
    if not optimum.success:
        raise ValueError("Temperature fitting did not converge.")
    temperature = float(optimum.x)
    val = softmax(val_logits / temperature, axis=1)
    confidence, choices = val.max(axis=1), val.argmax(axis=1)
    val_weighted_error = None
    for cutoff in sorted(set(confidence)):
        accepted = confidence >= cutoff
        if len(set(val_groups[accepted])) < minimum_groups:
            break
        error = float(np.average(choices[accepted] != val_y[accepted], weights=val_weights[accepted]))
        if error <= max_error:
            val_weighted_error = error
            break
    if val_weighted_error is None:
        raise ValueError("No validation cutoff meets the requested error and group count.")
    test_x, test_y, _, test_weights = data["test"]
    test_logits = test_x @ coefficients.T + intercept
    raw_test = softmax(test_logits, axis=1)
    test = softmax(test_logits / temperature, axis=1)
    decided = test.max(axis=1) >= cutoff
    predictions = np.where(decided, test.argmax(axis=1), -1)
    precision, recall, f1, support = precision_recall_fscore_support(
        test_y, predictions, labels=labels, zero_division=0)
    auc = (roc_auc_score(test_y, test[:, 1]) if len(classes) == 2
           else roc_auc_score(test_y, test, multi_class="ovr"))
    return {
        "version": VERSION, "classes": list(classes), "streams": streams, "signature": signature,
        "temperature": temperature, "cutoff": float(cutoff),
        "coefficients": coefficients.tolist(), "intercept": intercept.tolist(),
        "split_counts": {name: len(items) for name, items in partitions.items()},
        "validation": {"accepted_rows": int(accepted.sum()), "accepted_groups": len(set(val_groups[accepted])),
                       "max_error": max_error, "observed_group_weighted_error": val_weighted_error},
        "test": {"coverage": float(decided.mean()), "accepted_error": (
            float((predictions[decided] != test_y[decided]).mean()) if decided.any() else None),
                 "macro_auroc": float(auc),
                 "calibrated_log_loss": float(log_loss(test_y, test, sample_weight=test_weights, labels=labels)),
                 "uncalibrated_log_loss": float(log_loss(test_y, raw_test, sample_weight=test_weights, labels=labels)),
                 "per_class": {label: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
                               for label, p, r, f, n in zip(classes, precision, recall, f1, support)}},
    }


def fit_profile(rows: list[dict], streams: list[str], max_error: float, minimum_groups: int) -> dict:
    """Fit weights and use held-out groups for temperature calibration and policy evaluation."""
    if "global" not in streams or not PIXEL_LOCAL.intersection(streams):
        raise ValueError("Fusion requires global and local pixel evidence.")
    profile = fit_classifier(rows, streams, max_error, minimum_groups, CLASSES, "label")
    methods = [row for row in rows if row["label"] == "Locally manipulated" and row.get("edit_method")]
    if methods:
        pixel_streams = [name for name in streams if name != "provenance"]
        try:
            profile["editing_method_profile"] = fit_classifier(
                methods, pixel_streams, max_error, minimum_groups, EDIT_METHODS, "edit_method")
        except ValueError as exc:
            profile["editing_method_profile"] = {"status": "rejected", "reason": str(exc)}
    profile["profile_id"] = hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()[:16]
    return profile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--streams", nargs="+", required=True)
    parser.add_argument("--max-validation-error", type=float, required=True)
    parser.add_argument("--minimum-validation-groups", type=int, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.evidence.read_text(encoding="utf-8").splitlines() if line.strip()]
    profile = fit_profile(rows, args.streams, args.max_validation_error, args.minimum_validation_groups)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(profile, output, indent=2)


if __name__ == "__main__":
    main()
