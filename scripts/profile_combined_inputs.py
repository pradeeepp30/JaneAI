"""Attach observed JPEG bounds from fitting inputs only; never change model coefficients."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from PIL import Image
from src.models.input_scope import jpeg_quantization_mean


def main() -> None:
    root = Path("results/combined_evaluation")
    data = pd.read_csv(root/"predictions.csv")
    values = []
    for path in data[data.split == "calibration"].path:
        with Image.open(path) as image:
            value = jpeg_quantization_mean(image)
        if value is not None:values.append(value)
    path = root/"combined.json"
    artifact = json.loads(path.read_text())
    artifact["maximum_jpeg_quantization"] = max(values) if values else None
    artifact["input_scope_note"] = "Observed fitting-input bounds are scope checks, not correctness guarantees; PNGs may retain invisible prior compression."
    artifact["artifact_id"] = hashlib.sha256(json.dumps({k:v for k,v in artifact.items() if k!='artifact_id'},sort_keys=True).encode()).hexdigest()[:16]
    path.write_text(json.dumps(artifact,indent=2))
    report = json.loads((root/"report.json").read_text())
    report["artifact"] = artifact
    (root/"report.json").write_text(json.dumps(report,indent=2))
    print(artifact["artifact_id"], "observed JPEG bound",artifact["maximum_jpeg_quantization"])


if __name__ == "__main__":main()
