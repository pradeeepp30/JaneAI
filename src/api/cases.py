"""Local append-only case records. The hash chain is not externally anchored."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from src.models.registry import PROJECT_ROOT

MAX_ARCHIVE = 48 * 1024 * 1024
EVENT_KINDS = {"created", "analysis", "note", "region"}


@contextmanager
def database():
    path = Path(os.environ.get("JANE_CASE_DB", str(PROJECT_ROOT / "data/jane-cases.sqlite3")))
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS case_events (
                case_id TEXT NOT NULL, seq INTEGER NOT NULL, kind TEXT NOT NULL, timestamp REAL NOT NULL,
                payload TEXT NOT NULL, previous TEXT NOT NULL, digest TEXT NOT NULL,
                PRIMARY KEY (case_id,seq))""")
            yield connection
    finally:
        connection.close()


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest_event(case_id, seq, kind, timestamp, payload, previous):
    return hashlib.sha256(encode([case_id, seq, kind, timestamp, payload, previous]).encode()).hexdigest()


def unpack(row):
    return {**dict(row), "payload": json.loads(row["payload"])}


def insert(connection, case_id, kind, payload):
    last = connection.execute("SELECT seq,digest FROM case_events WHERE case_id=? ORDER BY seq DESC LIMIT 1",
                              (case_id,)).fetchone()
    if last is None and kind != "created":
        raise KeyError("Case not found.")
    seq, previous = (last["seq"]+1, last["digest"]) if last else (0, "")
    timestamp = time.time()
    digest = digest_event(case_id, seq, kind, timestamp, payload, previous)
    connection.execute("INSERT INTO case_events VALUES (?,?,?,?,?,?,?)",
                       (case_id, seq, kind, timestamp, encode(payload), previous, digest))


def create(title):
    case_id = uuid.uuid4().hex
    with database() as connection:
        insert(connection, case_id, "created", {"title": title})
    return read(case_id)


def list_cases():
    with database() as connection:
        rows = connection.execute("SELECT * FROM case_events WHERE seq=0 ORDER BY timestamp DESC")
        return [{"case_id": row["case_id"], "created": row["timestamp"],
                 "title": json.loads(row["payload"])["title"]} for row in rows]


def verify_records(case_id, events):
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


def read(case_id):
    with database() as connection:
        events = [unpack(row) for row in connection.execute(
            "SELECT * FROM case_events WHERE case_id=? ORDER BY seq", (case_id,))]
    if not events:
        raise KeyError("Case not found.")
    verify_records(case_id, events)
    return {"product": "JANE AI", "schema": 1, "case_id": case_id, "events": events}


def append(case_id, kind, payload):
    with database() as connection:
        connection.execute("BEGIN IMMEDIATE")
        size = connection.execute("SELECT COALESCE(SUM(LENGTH(CAST(payload AS BLOB))),0) FROM case_events WHERE case_id=?",
                                  (case_id,)).fetchone()[0]
        if size + len(encode(payload).encode()) > MAX_ARCHIVE - 1024*1024:
            raise ValueError("This case reached the archive size limit.")
        insert(connection, case_id, kind, payload)
    return read(case_id)


def reopen(archive):
    case_id, events = archive["case_id"], archive["events"]
    if archive.get("schema") != 1 or archive.get("product") != "JANE AI" or uuid.UUID(case_id).hex != case_id:
        raise ValueError("Unsupported case archive.")
    verify_records(case_id, events)
    if not isinstance(events[0]["payload"].get("title"), str) or not events[0]["payload"]["title"].strip():
        raise ValueError("Case title is missing.")
    with database() as connection:
        connection.execute("BEGIN IMMEDIATE")
        saved = [unpack(row) for row in connection.execute(
            "SELECT * FROM case_events WHERE case_id=? ORDER BY seq", (case_id,))]
        if saved and saved != events:
            raise ValueError("A different version of this case is already stored locally.")
        if not saved:
            connection.executemany("INSERT INTO case_events VALUES (?,?,?,?,?,?,?)",
                [(case_id, e["seq"], e["kind"], e["timestamp"], encode(e["payload"]), e["previous"], e["digest"])
                 for e in events])
    return read(case_id)
