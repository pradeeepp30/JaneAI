"""Build the shipped scorecard from existing local benchmark outputs."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def binary_rows(predictions, metrics, cohort, column):
    for variant in dict.fromkeys(row[column] for row in metrics):
        rows = []
        for metric in metrics:
            if metric[column] != variant:
                continue
            model = metric["model"]
            samples = [row for row in predictions if row[column] == variant and row["split"] == "test" and row.get(model)]
            if len(samples) != int(metric["n"]):
                raise ValueError(f"Prediction count differs from measured metrics for {model} in {variant}")
            pairs = [(int(row["label"]), float(row[model])) for row in samples]
            rows.append(dict(model=model, positives=sum(label == 1 for label, _ in pairs),
                             negatives=sum(label == 0 for label, _ in pairs),
                             missed=sum(label == 1 and score < .5 for label, score in pairs),
                             false_alarms=sum(label == 0 and score >= .5 for label, score in pairs),
                             cutoff=.5))
        yield dict(name=cohort[variant], protocol="Test split, forced binary decision at 0.5.", rows=rows)


def read_csv(study, file):
    with (ROOT / "results" / study / file).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    study = "combined_evaluation"
    generated = list(binary_rows(read_csv(study, "predictions.csv"),
        [row for row in read_csv(study, "metrics.csv") if row["domain"] == "synthetic_probe"],
        {"synthetic_probe": "Generated images · Firefly / Midjourney"}, "domain"))
    study = "gpu_candidates"
    compression = list(binary_rows(read_csv(study, "predictions.csv"),
        [row for row in read_csv(study, "metrics.csv") if row["variant"] in {"jpeg_quality_50", "resize_128_jpeg_50"}],
        {"jpeg_quality_50": "Face edits · JPEG quality 50",
         "resize_128_jpeg_50": "Face edits · 128 px + JPEG quality 50"}, "variant"))
    measured = json.loads((ROOT / "config/advanced_edits.json").read_text())["test"]
    names = {"trufor": "TruFor", "sota_top": "DetectiveSAM", "fused_opensdi": "FUSED OpenSDID",
             "fused_sofake": "FUSED So-Fake", "local_stack": "Local stack", "specialist_union": "Specialist + local stack"}
    edits = []
    for key, label in [("cocoglide", "Partial edits · GLIDE"), ("gptimage1_audit", "Partial edits · GPT-Image-1")]:
        rows = []
        for model, values in measured.items():
            test = values[key]
            rows.append(dict(model=names[model], positives=test["total"], negatives=values["real"],
                missed=test["total"] - test["flagged"], false_alarms=values["real_false_alarms"],
                cutoff=values.get("threshold")))
        edits.append(dict(name=label, protocol="Development probe. False alarms use 122 shared genuine controls. Each detector uses its fitted review rule.", rows=rows))
    (ROOT / "frontend/src/lib/detector_scorecard.json").write_text(
        json.dumps(generated + edits + compression, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
