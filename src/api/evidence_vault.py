"""Managed content-addressed storage for explicitly retained case evidence."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from src.api import cases
from src.data.credentials import verify_credentials
from src.data.fingerprints import compare_fingerprints, fingerprints
from src.data.properties import inspect_image


def root():
    from src.api.identity import current
    user = current.get()
    path = cases.database_path().with_suffix(".vault")
    if user is None or user.tenant == "legacy":
        path = Path(os.getenv("JANE_VAULT_DIR", str(path)))
    if path.is_symlink() or (path.exists() and getattr(path.stat(), "st_file_attributes", 0) & 0x400):
        raise ValueError("Unsafe vault root.")
    return path.resolve()


def asset_path(digest):
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("Invalid asset identifier.")
    path = root() / digest
    if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_nlink != 1)):
        raise ValueError("Managed asset path is unsafe.")
    return path


def verify_asset(digest):
    try:
        with asset_path(digest).open("rb") as stream:
            return "verified" if hashlib.file_digest(stream, "sha256").hexdigest() == digest else "digest_mismatch"
    except FileNotFoundError:
        return "missing"
    except (OSError, ValueError):
        return "verification_unavailable"


def put(db, content, digest=None):
    actual = hashlib.sha256(content).hexdigest()
    if digest is not None and digest != actual:
        raise ValueError("Asset does not match its recorded digest.")
    digest = actual
    target = asset_path(digest)
    if target.exists():
        if verify_asset(digest) != "verified":
            raise ValueError("Existing asset failed integrity verification.")
    else:
        used = sum(path.stat().st_size for path in root().iterdir() if path.is_file()) if root().exists() else 0
        if used + len(content) > int(os.getenv("JANE_VAULT_MIB", "2048")) * 1024**2:
            raise ValueError("The local evidence vault reached its storage limit.")
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=target.parent, prefix=".pending-")
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.link(temporary, target)
        finally:
            Path(temporary).unlink(missing_ok=True)
    db.execute("INSERT OR IGNORE INTO assets VALUES(?,?,?)", (digest, len(content), time.time()))
    return digest


def read_verified(digest, size):
    try:
        with asset_path(digest).open("rb") as stream:
            if os.fstat(stream.fileno()).st_size != size:
                raise ValueError("Stored asset size failed integrity verification.")
            data = stream.read(size+1)
    except FileNotFoundError as exc:
        raise KeyError("Stored asset is missing.") from exc
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Stored asset failed integrity verification.")
    return data


def editable(db, case_id):
    row, _ = cases.verified_case(db, case_id)
    if row["status"] == "archived":
        raise ValueError("Restore the investigation before adding or modifying evidence.")


def evidence_row(db, case_id, evidence_id):
    row = db.execute("SELECT * FROM evidence WHERE id=? AND case_id=?",(evidence_id,case_id)).fetchone()
    if not row:
        raise KeyError("Evidence is unavailable in this case.")
    return row


def store_evidence(db, case_id, original, properties=None, ingested_at=None):
    put(db, original.original, original.sha256)
    with Image.open(io.BytesIO(original.original)) as source:
        oriented = ImageOps.exif_transpose(source)
        if properties is None:
            properties = inspect_image(original.original,original.filename,source=source,
                                       oriented=oriented,digest=original.sha256)
            properties["credentials"] = verify_credentials(original.original,properties["mime_type"])
        details = {
            **original.summary(False), "encoded_size": list(source.size), "display_size": list(oriented.size),
            "exif_orientation": source.getexif().get(274,1), "display_orientation": 1,
            "fingerprints": fingerprints(original.original, oriented, original.sha256),
            "ingested_at": ingested_at or time.time(),
            "properties": properties,
        }
    identifier = original.id
    if db.execute("SELECT 1 FROM evidence WHERE id=?",(identifier,)).fetchone():
        identifier = uuid.uuid4().hex
    details["id"] = identifier
    details["duplicate"] = bool(db.execute("SELECT 1 FROM evidence WHERE digest=?", (original.sha256,)).fetchone())
    db.execute("INSERT INTO evidence VALUES(?,?,?,?,?)",(identifier,case_id,original.sha256,cases.encode(details),time.time()))
    cases.insert(db,case_id,"evidence_ingested",{"evidence_id":identifier,"sha256":original.sha256,
        "filename":original.filename,"metadata_sha256":hashlib.sha256(cases.encode(details).encode()).hexdigest()})
    return identifier


def store_run(db, case_id, evidence_id, job):
    run_id = uuid.uuid4().hex
    created = time.time()
    result = job.get("result")
    snapshot = {key:job.get(key) for key in ("id","status","phase","options","created","finished","performance","error","failure","events","detector_runs")}
    from src.api.server import app
    snapshot["application"] = {"product":"JANE AI","api_version":app.version,
                               "build_revision":os.getenv("JANE_BUILD_REVISION")}
    snapshot["result"] = None
    db.execute("INSERT INTO runs VALUES(?,?,?,?)",(run_id,evidence_id,cases.encode(snapshot),created))

    def attach(content, kind, path, mime, parameters=None):
        identifier = uuid.uuid4().hex
        digest = put(db, content)
        details = dict(type=kind, field=path, mime=mime, parameters=parameters or {},
                       coordinate_space="See field and model preprocessing in the run metadata")
        if parameters:
            details["coordinate_space"] = parameters.get("coordinates") or parameters.get("coordinate_space") or details["coordinate_space"]
        db.execute("INSERT INTO artifacts VALUES(?,?,?,?,?)",(identifier,run_id,digest,cases.encode(details),created))
        return {"artifact_id":identifier,"sha256":digest}

    def scrub(value, path="result"):
        if isinstance(value, dict):
            return {key:scrub(item,f"{path}/{key}") for key,item in value.items() if key != "artifacts"}
        if isinstance(value,list):
            return [scrub(item,f"{path}/{index}") for index,item in enumerate(value)]
        if isinstance(value,str) and value.startswith(("data:image/png;base64,","data:image/jpeg;base64,")):
            header, encoded = value.split(",",1)
            return attach(base64.b64decode(encoded,validate=True),"visualization",path,header[5:].split(";")[0])
        return value

    snapshot["result"] = scrub(result)
    snapshot["explanations"] = []
    for index, explanation in enumerate(job.get("_saved_explanations",[])[:]):
        details = {key:value for key,value in explanation.items() if key!="overlay"}
        header, encoded = explanation["overlay"].split(",",1)
        reference = attach(base64.b64decode(encoded,validate=True),"explanatory_saliency",
                           f"explanation/{index}",header[5:].split(";")[0],details)
        snapshot["explanations"].append({**details,"artifact":reference})
    snapshot["continuous_arrays"] = {}
    for (model,kind), array in job.get("_localization_arrays", {}).items():
        stream = io.BytesIO()
        np.save(stream,array,allow_pickle=False)
        localization = ((result or {}).get("multistream_assessment") or {}).get("localizations",{}).get(model,{})
        snapshot["continuous_arrays"][f"{model}/{kind}"] = attach(
            stream.getvalue(),kind,f"{model}/{kind}","application/octet-stream",
            {"model":model,"shape":list(array.shape),"coordinates":localization.get("coordinates")})
    snapshot["checkpoint_digests"] = checkpoint_digests(result)
    snapshot["artifact_manifest"] = [dict(item) for item in db.execute(
        "SELECT id,digest,details FROM artifacts WHERE run_id=? ORDER BY id",(run_id,))]
    db.execute("UPDATE runs SET snapshot=? WHERE id=?",(cases.encode(snapshot),run_id))
    for detector in (result or {}).get("detector_results",[]):
        cases.insert(db,case_id,"detector_completed",{"evidence_id":evidence_id,"run_id":run_id,
            "model":detector["name"],"status":detector["status"]})
    cases.insert(db,case_id,"analysis_finished",{"evidence_id":evidence_id,"run_id":run_id,
        "status":job.get("phase") or job.get("status"),
        "snapshot_sha256":hashlib.sha256(cases.encode(snapshot).encode()).hexdigest()})
    return run_id


def checkpoint_digests(result):
    from src.models.localization import CATALOG
    from src.models.checkpoints import manifest
    from src.models.registry import load_app_config
    selected = set(((result or {}).get("options") or {}).get("models", [])) | set((result or {}).get("models",{}))
    sources = manifest()
    pinned = {spec.name: sources[spec.source] for spec in load_app_config().models
              if spec.name in selected and spec.source in sources}
    return {"localization_catalog":{key:entry["digest"] for key,entry in CATALOG.items()},
            "classifier_artifacts":pinned}


def attach_job(case_id, job, evidence_id=None):
    original = job.get("_original")
    if original is None:
        raise ValueError("Original evidence has expired or this job used a video.")
    with cases.database() as db:
        editable(db,case_id)
        if evidence_id:
            row = evidence_row(db,case_id,evidence_id)
            if row["digest"] != original.sha256:
                raise ValueError("The submitted job used different original bytes.")
        else:
            evidence_id = store_evidence(db,case_id,original,(job.get("result") or {}).get("file_properties"),job.get("_ingested_at"))
        run_id = store_run(db,case_id,evidence_id,job)
    return {"id":evidence_id,"run_id":run_id}


def list_evidence(case_id):
    with cases.database() as db:
        cases.case_row(db,case_id)
        entries = []
        checks = {}
        for event in db.execute("SELECT payload,timestamp FROM case_events WHERE case_id=? AND kind='verified' ORDER BY seq",(case_id,)):
            for result in json.loads(event["payload"]).get("states",[]):
                checks[result["id"]] = {"state":result["state"],"checked_at":event["timestamp"]}
        for row in db.execute("SELECT * FROM evidence WHERE case_id=? ORDER BY created",(case_id,)):
            runs = [dict(item) for item in db.execute("SELECT id,created FROM runs WHERE evidence_id=? ORDER BY created",(row["id"],))]
            integrity = checks.get(row["id"],{"state":"not_yet_verified","checked_at":None})
            entries.append({**json.loads(row["details"]), "runs":runs,"last_integrity_check":integrity})
        return entries


def original(case_id, evidence_id):
    with cases.database() as db:
        row = evidence_row(db,case_id,evidence_id)
        details = json.loads(row["details"])
        return read_verified(row["digest"],details["size_bytes"]),details


def run_details(case_id, evidence_id, run_id):
    with cases.database() as db:
        evidence_row(db,case_id,evidence_id)
        row = db.execute("SELECT * FROM runs WHERE id=? AND evidence_id=?",(run_id,evidence_id)).fetchone()
        if not row:
            raise KeyError("Analysis run is unavailable for this evidence.")
        artifacts = [{**dict(a), **json.loads(a["details"])} for a in
                     db.execute("SELECT * FROM artifacts WHERE run_id=? ORDER BY id",(run_id,))]
        snapshot = json.loads(row["snapshot"])
        return {**snapshot,"source_job_id":snapshot.get("id"),"id":run_id,"saved_at":row["created"],"artifacts":artifacts}


def artifact(case_id, identifier):
    with cases.database() as db:
        row = db.execute("""SELECT a.*,assets.size FROM artifacts a JOIN runs r ON a.run_id=r.id JOIN evidence e
                            ON e.id=r.evidence_id JOIN assets ON assets.digest=a.digest
                            WHERE a.id=? AND e.case_id=?""",(identifier,case_id)).fetchone()
        if not row:
            raise KeyError("Artifact is unavailable in this case.")
        return read_verified(row["digest"],row["size"]),json.loads(row["details"])


def verify_projections(db, case_id, events):
    """Compare materialized run and evidence records with their audit receipts."""
    receipts = {event["payload"].get("evidence_id"):event["payload"] for event in events
                if event["kind"] == "evidence_ingested"}
    run_receipts = {event["payload"].get("run_id"):event["payload"] for event in events
                    if event["kind"] == "analysis_finished" and event["payload"].get("run_id")}
    removed = {event["payload"].get("evidence_id") for event in events if event["kind"]=="evidence_removed"}
    seen = set()
    for row in db.execute("SELECT id,digest,details FROM evidence WHERE case_id=?",(case_id,)):
        seen.add(row["id"])
        receipt = receipts.get(row["id"],{})
        if row["digest"]!=receipt.get("sha256") or hashlib.sha256(row["details"].encode()).hexdigest()!=receipt.get("metadata_sha256"):
            raise ValueError("Evidence index differs from its audit receipt.")
    if seen != set(receipts)-removed:
        raise ValueError("Evidence records are missing or have been removed without an audit event.")
    found_runs = set()
    for row in db.execute("""SELECT r.* FROM runs r JOIN evidence e ON e.id=r.evidence_id WHERE e.case_id=?""",(case_id,)):
        found_runs.add(row["id"])
        receipt = run_receipts.get(row["id"],{})
        if (row["evidence_id"]!=receipt.get("evidence_id") or
                hashlib.sha256(row["snapshot"].encode()).hexdigest()!=receipt.get("snapshot_sha256")):
            raise ValueError("Saved analysis differs from its audit receipt.")
        artifacts = [dict(item) for item in db.execute(
            "SELECT id,digest,details FROM artifacts WHERE run_id=? ORDER BY id",(row["id"],))]
        if artifacts != json.loads(row["snapshot"]).get("artifact_manifest"):
            raise ValueError("The derived artifact index differs from its saved analysis.")
    if found_runs != {run for run,receipt in run_receipts.items() if receipt["evidence_id"] not in removed}:
        raise ValueError("Saved runs are missing from the evidence index.")


def verify(case_id, evidence_id=None, artifact_id=None, audit=True):
    with cases.database() as db:
        _, events = cases.verified_case(db,case_id)
        verify_projections(db,case_id,events)
        if evidence_id:
            evidence_row(db,case_id,evidence_id)
        rows = db.execute("""SELECT id,digest,'original' AS type FROM evidence WHERE case_id=:case
                     AND (:evidence IS NULL OR id=:evidence) AND :artifact IS NULL
            UNION ALL SELECT a.id,a.digest,'derived' FROM artifacts a JOIN runs r ON a.run_id=r.id
            JOIN evidence e ON e.id=r.evidence_id WHERE e.case_id=:case
            AND (:evidence IS NULL OR e.id=:evidence) AND (:artifact IS NULL OR a.id=:artifact)""",
            dict(case=case_id,evidence=evidence_id,artifact=artifact_id)).fetchall()
        if artifact_id and not rows:
            raise KeyError("Artifact is unavailable in this case.")
        checked = [{**dict(row),"state":verify_asset(row["digest"])} for row in rows]
        if audit:
            cases.insert(db,case_id,"verified",{"evidence_id":evidence_id,"artifact_id":artifact_id,
                "assets":len(checked),"failed":sum(r["state"]!="verified" for r in checked),"states":checked})
    return {"audit_chain":"verified","assets":checked,"checked_at":time.time()}


def search(case_id, identifier, threshold, cross_case=False):
    with cases.database() as db:
        anchor = json.loads(evidence_row(db,case_id,identifier)["details"])["fingerprints"]
        candidates = db.execute("""SELECT * FROM evidence WHERE id<>? AND (? OR case_id=?) ORDER BY id LIMIT 5001""",
                                (identifier,cross_case,case_id)).fetchall()
    if len(candidates)>5000:
        raise ValueError("Search exceeds 5,000 candidates. Limit it to the current case.")
    results = []
    for row in candidates:
        details=json.loads(row["details"])
        match=compare_fingerprints(anchor,details["fingerprints"],threshold)
        if match["relationship"]!="low_hash_similarity":
            results.append({**match,"id":row["id"],"case_id":row["case_id"],"filename":details["filename"]})
    return sorted(results,key=lambda row:(row["relationship"]!="exact_duplicate",sum(row["distances"].values())))[:100]


def remove(case_id, evidence_id):
    with cases.database() as db:
        editable(db,case_id)
        evidence_row(db,case_id,evidence_id)
        if db.execute("""SELECT 1 FROM batch_items i JOIN batches b ON b.id=i.batch_id
            WHERE b.case_id=? AND i.status IN ('queued','running')
            AND (i.evidence_id=? OR json_extract(b.profile,'$.reference_evidence_id')=?)""",
            (case_id,evidence_id,evidence_id)).fetchone():
            raise ValueError("Finish or cancel the batch before removing this evidence.")
        cases.insert(db,case_id,"evidence_removed",{"evidence_id":evidence_id})
        db.execute("DELETE FROM evidence WHERE id=?",(evidence_id,))


def collect_orphans():
    """Explicit maintenance. Serialize with writers using the same SQLite database."""
    count = 0
    with cases.database() as db:
        keep = {row[0] for row in db.execute("SELECT digest FROM evidence UNION SELECT digest FROM artifacts")}
        if root().exists():
            for path in root().iterdir():
                if path.is_file() and not path.is_symlink() and path.name not in keep and (
                   re.fullmatch(r"[a-f0-9]{64}",path.name) or path.name.startswith(".pending-")):
                    path.unlink()
                    count += 1
        db.execute("DELETE FROM assets WHERE digest NOT IN (SELECT digest FROM evidence UNION SELECT digest FROM artifacts)")
    return count



if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Local evidence vault maintenance.")
    parser.add_argument("--collect-orphans",action="store_true",required=True)
    parser.parse_args()
    print(f"Removed {collect_orphans()} unreferenced files.")
