
"""Generate an evidence report from existing measured results and case events."""
from __future__ import annotations

import base64
import io
from datetime import datetime, timezone
from xml.sax.saxutils import escape

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as PdfImage, Paragraph, SimpleDocTemplate, Spacer

from src.data.investigation import validate_image


def stamp(value):
    return datetime.fromtimestamp(float(value), timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def build_report(case: dict) -> bytes:
    output = io.BytesIO()
    styles = getSampleStyleSheet()
    styles["Heading1"].textColor = colors.HexColor("#145a52")
    story = []

    def line(value, style="BodyText"):
        story.append(Paragraph(escape(str(value)[:8000]).replace("\n", "<br/>"), styles[style]))

    def preview(url, label):
        if not isinstance(url, str) or not url.startswith(("data:image/png;base64,", "data:image/jpeg;base64,")):
            return
        try:
            raw = base64.b64decode(url.split(",", 1)[1], validate=True)
            if len(raw) > 4 * 1024 * 1024:
                return
            validate_image(raw)
            image = PdfImage(io.BytesIO(raw))
            image._restrictSize(5.1 * inch, 2.9 * inch)
            line(label, "Heading3")
            story.extend([image, Spacer(1, 6)])
        except (OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
            return

    line("JANE AI", "Title")
    line("Image authenticity and digital forensics report", "Heading2")
    line(f"Investigation ID {case['case_id']}")
    line(f"Exported {stamp(datetime.now(timezone.utc).timestamp())}")
    line("Model and forensic indicators are probabilistic. The report records local evidence and does not certify chain of custody.")
    for event in case["events"]:
        payload, kind = event["payload"], event["kind"]
        timestamp = stamp(event["timestamp"])
        if kind == "created":
            line(payload["title"], "Heading1")
        elif kind == "note":
            line(f"Investigator note · {timestamp}", "Heading2")
            line(payload["text"])
        elif kind == "region":
            line(f"Tagged region · {timestamp}", "Heading2")
            line(f"{payload['text']} | Oriented coordinates {payload['box']} | Evidence {payload['evidence_digest']}")
        elif kind == "analysis":
            result = payload["result"]
            line(result["filename"], "Heading1")
            line(f"Submitted {timestamp}")
            line(f"Recorded verdict: {result['verdict']} | Legacy ensemble response: {result['p_fake']:.6f}")
            properties = result.get("file_properties") or {}
            for key in ("format", "width", "height", "size_bytes", "sha256", "phash"):
                if key in properties:
                    label = {"sha256": "SHA-256", "phash": "pHash"}.get(key, key.replace("_", " ").upper())
                    line(f"{label} {properties[key]}")
            for name in ("exif", "iptc", "xmp"):
                for key, value in properties.get(name, {}).items():
                    line(f"{name.upper()} {key}: {value} (declared)")
            credentials = properties.get("credentials") or {}
            line(f"Content Credentials: {credentials.get('status', 'unavailable')}")
            for action in credentials.get("actions", []):
                line(f"Recorded action: {action.get('action')} | {action.get('when') or 'time unavailable'}")
            region = next((face for face in result["faces"] if face.get("full_image")), None)
            local = result.get("local_edits") or {}
            preview(local.get("original") or (region or {}).get("image"), "Analyzed preview")
            line("Individual detectors", "Heading2")
            for name, score in result["models"].items():
                info = result.get("model_metadata", {}).get(name, {})
                timing = result.get("detector_telemetry", {}).get(name, {})
                calibrated = (result.get("calibration") or {}).get("calibrated_probabilities", {}).get(name)
                line(f"{name} | raw {score:.6f} | calibrated {calibrated if calibrated is not None else 'unavailable'}"
                     f" | revision {info.get('revision') or 'local/unreported'} | {timing.get('device', 'device unreported')}")
            for detector in local.get("detectors", []):
                line(f"{detector['name']} | local response {detector['score']:.6f}")
            fusion = result.get("multistream_assessment") or {}
            if fusion:
                line(f"Multi-stream assessment: {fusion['classification']} · {fusion['reason']}")
            for name, evidence in fusion.get("localizations", {}).items():
                preview(evidence.get("overlay"), f"{name} localization response")
                for item in evidence.get("regions", [])[:8]:
                    line(f"Connected response region (oriented pixels): {item['box']}")
            line("Settings and limitations", "Heading2")
            line(result["options"])
            for note in [*(result.get("warnings") or []), *(result.get("review_reasons") or [])]:
                line(note)
            for step in payload.get("events", [])[:100]:
                line(f"{stamp(step['time'])} · {step['message']}")
    def footer(canvas, document):
        canvas.setFont("Helvetica", 9)
        canvas.drawString(42, 30, "JANE AI · Local investigation report")
        canvas.drawRightString(document.pagesize[0] - 42, 30, str(canvas.getPageNumber()))

    SimpleDocTemplate(output, title="JANE AI — Investigation report", author="JANE AI",
                      leftMargin=42, rightMargin=42, topMargin=38, bottomMargin=45).build(story, onFirstPage=footer, onLaterPages=footer)
    return output.getvalue()

