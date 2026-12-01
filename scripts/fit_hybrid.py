"""Fit five-way classification on labeled, source-grouped API result exports.

Input JSONL rows contain source_group, split (fit/validation/test), label (one of
the five taxonomy buckets), and result (the original API analysis object).
Use connected source groups for all donors, originals, edited and benign variants.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, precision_recall_fscore_support, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.hybrid import CLASSES, FEATURES, feature_vector, profile_signature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-validation-error", type=float, required=True)
    args = parser.parse_args()
    if not 0 <= args.max_validation_error < 1:
        parser.error("--max-validation-error must be in [0,1)")
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    groups, hashes = {}, {}
    signature = profile_signature(rows[0]["result"])
    if not all(signature.values()) or signature["fusion"] != "combined_vote":
        raise ValueError("Exports must come from the fitted combined image ensemble.")
    data = {name: [] for name in ("fit", "validation", "test")}
    for row in rows:
        split, group, result = row["split"], row["source_group"], row["result"]
        digest = result.get("file_properties", {}).get("sha256")
        if not group or not digest or groups.setdefault(group, split) != split or hashes.setdefault(digest, split) != split:
            raise ValueError("Sources and exact file hashes must belong to only one split.")
        if result.get("media_type") != "image" or profile_signature(result) != signature:
            raise ValueError("All still-image exports must use the same fitted detectors.")
        data[split].append((feature_vector(result), CLASSES.index(row["label"])))
    for name, samples in data.items():
        if {label for _, label in samples} != set(range(len(CLASSES))):
            raise ValueError(f"{name} must contain examples of every class.")
    fit_x, fit_y = zip(*data["fit"])
    val_x, val_y = zip(*data["validation"])
    test_x, test_y = zip(*data["test"])
    model = LogisticRegression(max_iter=1000).fit(np.asarray(fit_x), fit_y)
    val_logits = model.decision_function(np.asarray(val_x))
    labels = list(range(len(CLASSES)))
    optimum = minimize_scalar(lambda t: log_loss(val_y, softmax(val_logits / t, axis=1), labels=labels),
                              bounds=(.05, 20), method="bounded")
    temperature = float(optimum.x)
    validation = softmax(val_logits / temperature, axis=1)
    confidence, choices = validation.max(axis=1), validation.argmax(axis=1)
    cutoff = None
    for candidate in sorted(set(confidence)):
        accept = confidence >= candidate
        if accept.sum() >= 20 and np.mean(choices[accept] != np.asarray(val_y)[accept]) <= args.max_validation_error:
            cutoff = float(candidate)
            break
    if cutoff is None:
        raise ValueError("No cutoff meets the requested validation error with at least 20 accepted validation images.")
    test = softmax(model.decision_function(np.asarray(test_x)) / temperature, axis=1)
    decided = test.max(axis=1) >= cutoff
    predictions = np.where(decided, test.argmax(axis=1), -1)
    p, r, f, support = precision_recall_fscore_support(test_y, predictions, labels=labels, zero_division=0)
    profile = {"classes": CLASSES, "features": FEATURES, "signature": signature,
               "temperature": temperature, "cutoff": cutoff,
               "coefficients": model.coef_.tolist(), "intercept": model.intercept_.tolist(),
               "split_counts": {key: len(value) for key, value in data.items()},
               "validation": {"accepted": int(accept.sum()), "max_error": args.max_validation_error,
                              "observed_error": float(np.mean(choices[accept] != np.asarray(val_y)[accept]))},
               "test": {"coverage": float(decided.mean()),
                        "macro_auroc": roc_auc_score(test_y, test, multi_class="ovr"),
                        "per_class": dict(zip(CLASSES, [
                            {"precision": float(a), "recall": float(b), "f1": float(c), "support": int(d)}
                            for a, b, c, d in zip(p, r, f, support)]))}}
    args.output.write_text(json.dumps(profile, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
