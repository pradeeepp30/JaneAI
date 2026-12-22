"""Case lifecycle and deterministic, transactionally chained investigation events."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from src.api.case_schema import migrate
from src.api.identity import owner
from src.models.registry import PROJECT_ROOT

MAX_ARCHIVE = 48 * 1024 * 1024
EVENT_KINDS = {
    "created", "analysis", "note", "region", "updated", "evidence_ingested", "verified",
    "evidence_removed", "relationship", "analysis_submitted", "detector_completed", "analysis_finished",
    "batch_created", "batch_cancelled", "report_generated", "exported", "imported", "deletion_requested",
}


def database_path():
    from src.api.identity import case_path
    return case_path()


@contextmanager
def database():
    path = database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("Unsafe case database path.")
    if not path.exists():
        path.touch(mode=0o600, exist_ok=True)
    connection = sqlite3.connect(path, timeout=20)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA secure_delete=ON")
            # Take a write reservation before migration or any read/modify/write operation.
            connection.execute("BEGIN IMMEDIATE")
            migrate(connection)
            yield connection
    finally:
        connection.close()


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest_event(case_id, seq, kind, timestamp, payload, previous):
    return hashlib.sha256(encode([case_id, seq, kind, timestamp, payload, previous]).encode()).hexdigest()


def unpack(row):
    return {**dict(row), "payload": json.loads(row["payload"])}


def events_for(db, case_id):
    return [unpack(row) for row in db.execute("SELECT * FROM case_events WHERE case_id=? ORDER BY seq", (case_id,))]


def metadata_for(title, **values):
    return {**dict(title=title, description="", investigator="", status="open", priority="normal", tags=[]), **values}


def case_row(db, case_id):
    row = db.execute("SELECT * FROM investigations WHERE id=?", (case_id,)).fetchone()
    if row is None:
        raise KeyError("Case not found.")
    return row


def verify_records(case_id, events, head=None, count=None):
    if not events or events[0].get("kind") != "created":
        raise ValueError("Case archive has no creation record.")
    previous = ""
    for index, event in enumerate(events):
        if (event["seq"] != index or event["previous"] != previous
                or event["case_id"] != case_id or event["kind"] not in EVENT_KINDS
                or (index > 0 and event["kind"] == "created")
                or event["digest"] != digest_event(case_id, index, event["kind"], event["timestamp"],
                                                   event["payload"], previous)):
            raise ValueError("Case event chain does not verify.")
        previous = event["digest"]
    if (head is not None and head != previous) or (count is not None and count != len(events)):
        raise ValueError("Case event chain differs from its stored head or event count.")


def verified_case(db, case_id):
    row = case_row(db, case_id)
    events = events_for(db, case_id)
    verify_records(case_id, events, row["head"], row["event_count"])
    metadata = metadata_for(events[0]["payload"]["title"])
    metadata.update({key:events[0]["payload"][key] for key in metadata if key in events[0]["payload"]})
    for event in events:
        if event["kind"] == "updated":
            metadata.update(event["payload"]["changes"])
    if metadata != json.loads(row["metadata"]) or metadata["status"] != row["status"]:
        raise ValueError("Investigation metadata differs from its audit history.")
    return row, events


def insert(db, case_id, kind, payload):
    row = case_row(db, case_id)
    seq, previous = row["event_count"], row["head"]
    timestamp = time.time()
    if kind != "created":
        payload = {**payload, "audit_version": 1, "event_id": uuid.uuid4().hex,
                   "actor": owner() or json.loads(row["metadata"]).get("investigator") or "local"}
    digest = digest_event(case_id, seq, kind, timestamp, payload, previous)
    db.execute("INSERT INTO case_events VALUES (?,?,?,?,?,?,?)",
               (case_id, seq, kind, timestamp, encode(payload), previous, digest))
    db.execute("UPDATE investigations SET head=?,event_count=?,modified=? WHERE id=?",
               (digest, seq+1, timestamp, case_id))


def create(title, **values):
    case_id = uuid.uuid4().hex
    metadata = metadata_for(title, **values)
    with database() as db:
        now = time.time()
        db.execute("INSERT INTO investigations VALUES (?,?,?,?,?,?,?)",
                   (case_id, encode(metadata), now, now, metadata["status"], "", 0))
        insert(db, case_id, "created", {**metadata, "event_id":uuid.uuid4().hex,
                                       "audit_version":1, "actor":owner() or metadata["investigator"] or "local"})
    return read(case_id)


def update(case_id, changes):
    with database() as db:
        row, _ = verified_case(db, case_id)
        metadata = {**json.loads(row["metadata"]), **changes}
        if changes:
            insert(db, case_id, "updated", {"changes": changes})
            db.execute("UPDATE investigations SET metadata=?,status=? WHERE id=?",
                       (encode(metadata), metadata["status"], case_id))
    return read(case_id)


def list_cases(query="", status=None, sort="modified"):
    order = "created DESC" if sort == "created" else "modified DESC"
    with database() as db:
        rows = db.execute(f"SELECT * FROM investigations ORDER BY {order}, id").fetchall()
    entries = []
    for row in rows:
        details = json.loads(row["metadata"])
        haystack = " ".join((details["title"], details["description"], details["investigator"], *details["tags"]))
        if (not status or status == row["status"]) and query.casefold() in haystack.casefold():
            entries.append({"case_id": row["id"], "created": row["created"], "modified": row["modified"], **details})
    return entries


def read(case_id):
    with database() as db:
        row, events = verified_case(db, case_id)
        return {"product": "JANE AI", "schema": 1, "case_id": case_id, "events": events,
                "metadata": json.loads(row["metadata"]), "created": row["created"], "modified": row["modified"],
                "audit_head": row["head"], "event_count": row["event_count"]}


def append(case_id, kind, payload):
    with database() as db:
        row, _ = verified_case(db, case_id)
        if row["status"] == "archived":
            raise ValueError("Restore the archived investigation before editing it.")
        size = db.execute("SELECT COALESCE(SUM(LENGTH(CAST(payload AS BLOB))),0) FROM case_events WHERE case_id=?",
                          (case_id,)).fetchone()[0]
        if size + len(encode(payload).encode()) > MAX_ARCHIVE - 1024*1024:
            raise ValueError("This case reached the archive size limit.")
        insert(db, case_id, kind, payload)
    return read(case_id)


def import_history(db, archive):
    case_id, events = archive["case_id"], archive["events"]
    if archive.get("schema") != 1 or archive.get("product") != "JANE AI" or uuid.UUID(case_id).hex != case_id:
        raise ValueError("Unsupported case archive.")
    from src.api.investigations import CaseTitle
    if not isinstance(events, list) or len(events) > 50000:
        raise ValueError("Invalid case history size.")
    for event in events:
        if not isinstance(event["payload"], dict) or type(event["timestamp"]) not in (float, int):
            raise ValueError("Invalid case event.")
        if event["kind"] == "created":
            CaseTitle.model_validate(event["payload"])
        elif event["kind"] == "updated":
            changes = event["payload"]["changes"]
            if set(changes) - CaseTitle.model_fields.keys():
                raise ValueError("Unexpected case metadata.")
            CaseTitle.model_validate({"title": "unchanged", **changes})
    verify_records(case_id, events, archive.get("audit_head"), archive.get("event_count"))
    first = events[0]["payload"]
    if not isinstance(first.get("title"), str) or not first["title"].strip():
        raise ValueError("Case title is missing.")
    saved = events_for(db, case_id)
    if saved and saved != events:
        raise ValueError("A different version of this case is already stored locally.")
    if not saved:
        if db.execute("SELECT 1 FROM case_deletions WHERE id=?", (case_id,)).fetchone():
            raise ValueError("The case ID has a local deletion record.")
        details = metadata_for(first["title"])
        for key in details:
            if key in first:
                details[key] = first[key]
        for event in events:
            if event["kind"] == "updated":
                details.update(event["payload"]["changes"])
        db.execute("INSERT INTO investigations VALUES(?,?,?,?,?,?,?)",
                   (case_id,encode(details),events[0]["timestamp"],events[-1]["timestamp"],
                    details["status"],events[-1]["digest"],len(events)))
        db.executemany("INSERT INTO case_events VALUES (?,?,?,?,?,?,?)",
            [(case_id,e["seq"],e["kind"],e["timestamp"],encode(e["payload"]),e["previous"],e["digest"]) for e in events])
    return case_id, not saved


def reopen(archive):
    if any(event.get("kind")=="evidence_ingested" for event in archive.get("events",[])):
        raise ValueError("This history describes retained evidence. Import the portable package to restore its files.")
    with database() as db:
        case_id, _ = import_history(db, archive)
    return read(case_id)


def delete(case_id):
    with database() as db:
        verified_case(db, case_id)
        if db.execute("""SELECT 1 FROM batch_items i JOIN batches b ON b.id=i.batch_id
                         WHERE b.case_id=? AND i.status IN ('queued','running')""",(case_id,)).fetchone():
            raise ValueError("Cancel or finish active batch work before deleting the case.")
        insert(db, case_id, "deletion_requested", {})
        row = case_row(db, case_id)
        db.execute("INSERT INTO case_deletions VALUES(?,?,?,?)", (case_id,row["head"],row["event_count"],time.time()))
        db.execute("DELETE FROM case_events WHERE case_id=?", (case_id,))
        db.execute("DELETE FROM investigations WHERE id=?", (case_id,))
