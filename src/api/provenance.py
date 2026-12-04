"""Build additive, local forensic evidence for completed still-image jobs."""
from datetime import datetime, timezone
from time import perf_counter, time
from typing import Literal

from PIL import Image, ImageOps
from pydantic import BaseModel

from src.data.credentials import verify_credentials
from src.data.metadata_evidence import timestamp
from src.data.properties import inspect_image


class TimelineEvent(BaseModel):
    type: str
    timestamp: str | None
    timestamp_source: str
    evidence_source: str
    verification: Literal["unverified_declaration", "trusted_signed_claim", "untrusted_signed_claim", "local_record"]
    evidence_id: str | None
    details: dict


class ForensicEvidence(BaseModel):
    schema_version: int = 1
    evidence_id: str | None
    fingerprints: dict[str, str]
    metadata: dict
    credentials: dict
    timeline: list[TimelineEvent]
    gps: dict[str,float] | None = None


def inspect_original(content: bytes, source: Image.Image, job: dict):
    """Share the oriented raster with inference and reuse the ingestion digest."""
    started = perf_counter()
    oriented = ImageOps.exif_transpose(source)
    properties = inspect_image(content, job["filename"], source=source, oriented=oriented,
                               digest=(job.get("evidence") or {}).get("sha256"))
    properties["credentials"] = verify_credentials(content, properties["mime_type"])
    job["_provenance_check"] = time()
    job["_forensics_seconds"] = perf_counter() - started
    return properties, oriented if oriented.mode=="RGB" else oriented.convert("RGB")


def complete_evidence(job, result, completed_at):
    properties = result.get("file_properties")
    if not properties:
        return
    evidence_id = (job.get("evidence") or {}).get("id")
    metadata = {**properties["metadata_assessment"], "declarations": {
        key:properties[key] for key in ("exif","iptc","xmp","xmp_history","embedded_thumbnail","gps_present") if key in properties}}
    credentials = properties["credentials"]
    timeline = []

    def append(kind, stamp, timestamp_source, source, verification, **details):
        timeline.append(TimelineEvent(type=kind, timestamp=stamp, timestamp_source=timestamp_source,
                                      evidence_source=source, verification=verification,
                                      evidence_id=evidence_id, details=details))

    def local(kind, stamp, **details):
        date = datetime.fromtimestamp(stamp, timezone.utc).isoformat() if stamp is not None else None
        append(kind,date,"JANE AI system clock","JANE AI","local_record",**details)

    def declared(kind, source, classification, date, **details):
        parsed = timestamp(date)
        append(kind,parsed.isoformat() if parsed else None,source,source,classification,**details)

    for row in metadata["timestamps"]:
        declared(row["kind"],row["source"],"unverified_declaration",row["timestamp"],field=row["field"])
    for action in properties.get("xmp_history",[]):
        declared("edit","XMP","unverified_declaration",action.get("when"),action=action)
    classification = {"trusted":"trusted_signed_claim","valid":"untrusted_signed_claim"}.get(
        credentials["status"],"unverified_declaration")
    for action in credentials.get("actions",[]):
        declared("c2pa_action","C2PA",classification,action.get("when"),action=action)
    if evidence_id:
        local("ingestion",job.get("created"))
        local("evidence_hashing",job.get("_ingested_at"),sha256=properties["sha256"])
    local("provenance_verification",job.get("_provenance_check"),status=credentials["status"])
    for record in result.get("detector_results", []):
        if record.get("finished_at") is not None:
            local("detector_execution",record["finished_at"],name=record["name"],status=record["status"])
    local("analysis_completion",completed_at)
    result["forensic_evidence"] = ForensicEvidence(evidence_id=evidence_id,
        fingerprints={key:properties[key] for key in ("sha256","phash","dhash")},
        metadata=metadata,credentials=credentials,timeline=timeline).model_dump()
    result["assessment"]["metadata"] = metadata["status"]
