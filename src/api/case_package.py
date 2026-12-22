"""Portable, bounded case packages. Assets are verified before promotion."""
from __future__ import annotations

import base64
import hashlib
import io
import math
import numpy as np
import json
import re
import sqlite3
from contextlib import closing
from src.api.case_schema import migrate

from src.api import cases, evidence_vault as vault
from src.data.ingestion import validate_image, safe_name


def parse(payload):
    """Fail closed on ambiguous archives before dispatching to either importer."""
    def unique(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError("Duplicate archive field.")
        return result

    def invalid(_):
        raise ValueError("Nonfinite archive number.")

    if len(payload) > cases.MAX_ARCHIVE:
        raise ValueError("Archive exceeds the size limit.")
    try:
        data = json.loads(payload, object_pairs_hook=unique, parse_constant=invalid)
        if not isinstance(data, dict):
            raise ValueError("Expected an archive object.")
        cases.encode(data).encode("utf8")
        return data
    except (RecursionError, UnicodeError, ValueError) as exc:
        raise ValueError("Invalid or ambiguous case archive.") from exc


def validate_array(content, shape):
    """Inspect the native NPY header without unpickling or allocating its requested shape."""
    stream = io.BytesIO(content)
    try:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError("Unexpected array version.")
        dimensions, _, dtype = np.lib.format.read_array_header_1_0(stream, max_header_size=512)
    except (ValueError, EOFError, SyntaxError, TypeError) as exc:
        raise ValueError("Invalid localization array.") from exc
    if (len(dimensions) != 2 or list(dimensions) != shape or min(dimensions) < 1
            or dtype.kind not in "fiu" or dtype.itemsize > 8
            or math.prod(dimensions) * dtype.itemsize != len(content) - stream.tell()):
        raise ValueError("Invalid localization geometry or payload.")


def insert_records(db, body):
    for name, columns in (
        ("evidence", ("id","case_id","digest","details","created")),
        ("runs", ("id","evidence_id","snapshot","created")),
        ("artifacts", ("id","run_id","digest","details","created")),
    ):
        db.executemany(f"INSERT INTO {name} VALUES({','.join('?' for _ in columns)})",
                       [tuple(row[key] for key in columns) for row in body[name]])



def package_hash(body):
    return hashlib.sha256(cases.encode(body).encode()).hexdigest()


def export(case_id):
    with cases.database() as db:
        row, events = cases.verified_case(db,case_id)
        vault.verify_projections(db,case_id,events)
        evidence = [dict(item) for item in db.execute("SELECT * FROM evidence WHERE case_id=? ORDER BY id",(case_id,))]
        runs = [dict(item) for item in db.execute("""SELECT r.* FROM runs r JOIN evidence e ON e.id=r.evidence_id
                        WHERE e.case_id=? ORDER BY r.id""",(case_id,))]
        artifacts = [dict(item) for item in db.execute("""SELECT a.* FROM artifacts a JOIN runs r ON r.id=a.run_id
                      JOIN evidence e ON e.id=r.evidence_id WHERE e.case_id=? ORDER BY a.id""",(case_id,))]
        blobs = {}
        size = 0
        for digest in sorted({item["digest"] for item in evidence+artifacts}):
            asset = db.execute("SELECT size FROM assets WHERE digest=?",(digest,)).fetchone()
            size += asset["size"]
            if size > cases.MAX_ARCHIVE * 3 // 4:
                raise ValueError("This investigation exceeds the portable package size limit.")
            blobs[digest] = base64.b64encode(vault.read_verified(digest,asset["size"])).decode("ascii")
        cases.insert(db,case_id,"exported",{"asset_count":len(blobs),"format":"jane-case-package-v1"})
        row = cases.case_row(db,case_id)
        history = {"product":"JANE AI","schema":1,"case_id":case_id,"events":cases.events_for(db,case_id),
                   "audit_head":row["head"],"event_count":row["event_count"]}
        body = dict(format="jane-case-package-v1",history=history,evidence=evidence,runs=runs,artifacts=artifacts,assets=blobs)
        output = cases.encode(dict(body=body,sha256=package_hash(body))).encode()
        if len(output)>cases.MAX_ARCHIVE:
            raise ValueError("The portable package exceeds 48 MiB.")
        return output


def verify(package):
    if set(package) != {"body", "sha256"}:
        raise ValueError("Unexpected package fields.")
    body = package["body"]
    if body.get("format")!="jane-case-package-v1" or package_hash(body)!=package.get("sha256"):
        raise ValueError("Package manifest digest does not match.")
    history = body["history"]
    case_id = history["case_id"]
    cases.verify_records(case_id,history["events"],history["audit_head"],history["event_count"])
    blobs = {}
    for digest, value in body["assets"].items():
        content=base64.b64decode(value,validate=True)
        if hashlib.sha256(content).hexdigest()!=digest:
            raise ValueError("A package asset failed its digest check.")
        blobs[digest]=content
    tables = {name:body[name] for name in ("evidence","runs","artifacts")}
    ids = {}
    for table, rows in tables.items():
        ids[table]={row["id"] for row in rows}
        if len(ids[table])!=len(rows) or any(not re.fullmatch(r"[a-f0-9]{32}",item) for item in ids[table]):
            raise ValueError("Package has invalid or conflicting record identifiers.")
    if {row["digest"] for row in tables["evidence"]+tables["artifacts"]} != set(blobs):
        raise ValueError("Package asset references are incomplete.")
    for row in tables["evidence"]:
        if row["case_id"]!=case_id:
            raise ValueError("Evidence refers to another investigation.")
        details=parse(row["details"])
        if safe_name(details["filename"]) != details["filename"]:
            raise ValueError("Unsafe evidence filename.")
        content=blobs[row["digest"]]
        if details["sha256"]!=row["digest"] or details["size_bytes"]!=len(content) or details["id"]!=row["id"]:
            raise ValueError("Package evidence metadata differs from its asset.")
        if validate_image(content,details["filename"]) != details["format"]:
            raise ValueError("Package evidence format disagrees with its bytes.")
    if any(row["evidence_id"] not in ids["evidence"] for row in tables["runs"]):
        raise ValueError("Analysis run refers to missing evidence.")
    if any(row["run_id"] not in ids["runs"] for row in tables["artifacts"]):
        raise ValueError("Artifact refers to a missing analysis run.")
    for row in tables["artifacts"]:
        details = parse(row["details"])
        mime = details["mime"]
        if mime not in {"image/jpeg","image/png","application/octet-stream"}:
            raise ValueError("Unexpected package artifact type.")
        if mime.startswith("image/"):
            validate_image(blobs[row["digest"]], mime=mime)
        else:
            validate_array(blobs[row["digest"]], details["parameters"]["shape"])
    for row in tables["runs"]:
        parse(row["snapshot"])
    # Verify receipts before creating any vault files, even for verify-only requests.
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        migrate(db)
        cases.import_history(db, history)
        insert_records(db, body)
        vault.verify_projections(db, case_id, history["events"])
    return body,blobs


def restore(package):
    body, blobs = verify(package)
    with cases.database() as db:
        case_id, created = cases.import_history(db,body["history"])
        if not created:
            for table in ("evidence","runs","artifacts"):
                for record in body[table]:
                    saved = db.execute(f"SELECT * FROM {table} WHERE id=?",(record["id"],)).fetchone()
                    if saved is None or dict(saved)!=record:
                        raise ValueError("The existing investigation differs from the portable package.")
            return case_id
        for digest, content in blobs.items():
            vault.put(db,content,digest)
        insert_records(db, body)
        vault.verify_projections(db,case_id,cases.events_for(db,case_id))
        cases.insert(db,case_id,"imported",{"package_sha256":package["sha256"]})
    return case_id
