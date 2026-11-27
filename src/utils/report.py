"""In-memory report serialization (JSON and CSV) for downloadable results."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from typing import Any


def build_report_payload(
    filename: str,
    media_type: str,
    verdict: str,
    fused_p_fake: float,
    disagreement_std: float,
    fusion_method: str,
    threshold: float,
    uncertain_band: tuple[float, float],
    per_model_probs: dict[str, float],
    label_summaries: dict[str, str],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a structured, privacy-safe analysis report dictionary (no raw media)."""
    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "filename": filename,
        "media_type": media_type,
        "verdict": verdict,
        "fused_p_fake": round(float(fused_p_fake), 6),
        "disagreement_std": round(float(disagreement_std), 6),
        "fusion_method": fusion_method,
        "threshold": float(threshold),
        "uncertain_band": [float(uncertain_band[0]), float(uncertain_band[1])],
        "per_model_p_fake": {k: round(float(v), 6) for k, v in per_model_probs.items()},
        "label_mappings": dict(label_summaries),
        "disclaimer": (
            "This score is a model probability estimate, not proof of manipulation. "
            "Do not use alone for legal or high-stakes decisions."
        ),
    }
    if extra:
        payload["details"] = extra
    return payload


def report_to_json_bytes(payload: dict[str, Any]) -> bytes:
    """Serialize report dictionary to UTF-8 JSON bytes."""
    return json.dumps(payload, indent=2).encode("utf-8")


def report_to_csv_bytes(payload: dict[str, Any]) -> bytes:
    """Serialize report summary and per-model scores to UTF-8 CSV bytes."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "generated_at_utc",
            "filename",
            "media_type",
            "verdict",
            "fused_p_fake",
            "disagreement_std",
            "fusion_method",
            "model_name",
            "model_p_fake",
            "label_mapping",
        ]
    )
    per_model = payload.get("per_model_p_fake", {})
    mappings = payload.get("label_mappings", {})
    if not per_model:
        writer.writerow(
            [
                payload.get("generated_at_utc", ""),
                payload.get("filename", ""),
                payload.get("media_type", ""),
                payload.get("verdict", ""),
                payload.get("fused_p_fake", ""),
                payload.get("disagreement_std", ""),
                payload.get("fusion_method", ""),
                "",
                "",
                "",
            ]
        )
    else:
        for model_name, p_fake in per_model.items():
            writer.writerow(
                [
                    payload.get("generated_at_utc", ""),
                    payload.get("filename", ""),
                    payload.get("media_type", ""),
                    payload.get("verdict", ""),
                    payload.get("fused_p_fake", ""),
                    payload.get("disagreement_std", ""),
                    payload.get("fusion_method", ""),
                    model_name,
                    p_fake,
                    mappings.get(model_name, ""),
                ]
            )
    return buf.getvalue().encode("utf-8")
