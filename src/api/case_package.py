"""Portable, bounded case packages. Assets are verified before promotion."""
from __future__ import annotations

import base64
import hashlib
import json
import re

from src.api import cases, evidence_vault as vault
from src.data.ingestion import validate_image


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
        details=json.loads(row["details"])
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
        if json.loads(row["details"])["mime"] not in {"image/jpeg","image/png","application/octet-stream"}:
            raise ValueError("Unexpected package artifact type.")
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
        for name,columns in (
            ("evidence",("id","case_id","digest","details","created")),
            ("runs",("id","evidence_id","snapshot","created")),
            ("artifacts",("id","run_id","digest","details","created")),
        ):
            db.executemany(f"INSERT INTO {name} VALUES({','.join('?' for _ in columns)})",
                           [tuple(row[key] for key in columns) for row in body[name]])
        vault.verify_projections(db,case_id,cases.events_for(db,case_id))
        cases.insert(db,case_id,"imported",{"package_sha256":package["sha256"]})
    return case_id
