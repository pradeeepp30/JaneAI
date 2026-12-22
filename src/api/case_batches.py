"""Persistent batch progress on the same single-worker detector executor."""
from __future__ import annotations

import json
import os
import time
import uuid
from threading import Event, Lock

from src.api import cases, evidence_vault as vault


_active_lock = Lock()
_active: dict[str, Event] = {}


def recover_all():
    from src.api.identity import current, database, Identity
    with database() as db:
        tenants = {row[0] for row in db.execute("SELECT DISTINCT tenant FROM users")}
    for tenant in tenants | {"legacy"}:
        key = current.set(Identity("system", tenant, "admin"))
        try:
            if cases.database_path().exists():
                recover()
        finally:
            current.reset(key)


def recover():
    with cases.database() as db:
        rows = db.execute("""SELECT i.*,b.case_id FROM batch_items i JOIN batches b ON b.id=i.batch_id
                             WHERE i.status IN ('running','queued')""").fetchall()
        for row in rows:
            db.execute("UPDATE batch_items SET status='failed',error=? WHERE batch_id=? AND evidence_id=?",
                       ("Worker restarted before this item finished.",row["batch_id"],row["evidence_id"]))
            cases.insert(db,row["case_id"],"analysis_finished",
                         {"batch_id":row["batch_id"],"evidence_id":row["evidence_id"],"status":"interrupted"})


def shutdown():
    with _active_lock:
        for flag in _active.values():
            flag.set()


def batch_row(db, case_id, batch_id):
    row = db.execute("SELECT * FROM batches WHERE id=? AND case_id=?",(batch_id,case_id)).fetchone()
    if row is None:
        raise KeyError("Batch is unavailable in this investigation.")
    return row


def detail(case_id, batch_id):
    with cases.database() as db:
        batch = dict(batch_row(db,case_id,batch_id))
        batch["profile"] = json.loads(batch["profile"])
        items = [dict(item) for item in db.execute(
            "SELECT * FROM batch_items WHERE batch_id=? ORDER BY position",(batch_id,))]
    counts = {status:sum(item["status"]==status for item in items)
              for status in ("queued","running","completed","partially_completed","failed","cancelled")}
    return {**batch,"items":items,"total":len(items),"counts":counts,"finished":not (counts["queued"] or counts["running"])}


def list_batches(case_id):
    with cases.database() as db:
        cases.case_row(db,case_id)
        ids = [row[0] for row in db.execute("SELECT id FROM batches WHERE case_id=? ORDER BY created DESC LIMIT 100",(case_id,))]
    return [detail(case_id,identifier) for identifier in ids]


class BatchJob(dict):
    """Expose the cancellation flag at existing model-safe cancellation checks."""
    def __init__(self, flag, **fields):
        super().__init__(**fields)
        self.flag = flag

    def __getitem__(self, key):
        return self.flag.is_set() if key == "cancelled" else super().__getitem__(key)


def run_batch(case_id,batch_id,flag):
    from src.api.server import Options, run_analysis
    try:
        batch = detail(case_id,batch_id)
        options = Options.model_validate(batch["profile"])
        for item in batch["items"]:
            identifier = item["evidence_id"]
            with cases.database() as db:
                if flag.is_set() or batch_row(db,case_id,batch_id)["cancelled"]:
                    break
                db.execute("UPDATE batch_items SET status='running' WHERE batch_id=? AND evidence_id=?",(batch_id,identifier))
                cases.insert(db,case_id,"analysis_submitted",{"evidence_id":identifier,"batch_id":batch_id})
            job = BatchJob(flag,id=uuid.uuid4().hex,progress=0,events=[],created=time.time(),options=options.model_dump())
            content = reference = None
            try:
                content, metadata = vault.original(case_id,identifier)
                suffix = os.path.splitext(metadata["filename"])[1].lower()
                job.update(filename=metadata["filename"],evidence={"id":identifier,"sha256":metadata["sha256"]},
                           _ingested_at=metadata["ingested_at"])
                run_analysis(job,content,suffix,options)
                reference_id = batch["profile"].get("reference_evidence_id")
                if reference_id and job.get("result") and not flag.is_set():
                    from src.data.investigation import compare
                    try:
                        reference,_ = vault.original(case_id,reference_id)
                        job["result"]["reference_comparison"] = {"reference_evidence_id":reference_id,**compare(reference,content)}
                    except (KeyError, OSError, ValueError) as exc:
                        from src.utils.privacy import safe_error
                        job["result"]["reference_comparison"] = {"reference_evidence_id":reference_id,"error":safe_error(exc)}
                state = job["phase"] if job["status"]=="completed" else job["status"]
                if state not in {"completed","partially_completed","failed","cancelled"}:
                    state = "failed"
                with cases.database() as db:
                    run_id=vault.store_run(db,case_id,identifier,job)
                    db.execute("""UPDATE batch_items SET status=?,run_id=?,error=? WHERE batch_id=? AND evidence_id=?""",
                               (state,run_id,job.get("error"),batch_id,identifier))
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                from src.utils.privacy import safe_error
                with cases.database() as db:
                    db.execute("UPDATE batch_items SET status='failed',error=? WHERE batch_id=? AND evidence_id=?",
                               (safe_error(exc),batch_id,identifier))
                    cases.insert(db,case_id,"analysis_finished",
                                 {"evidence_id":identifier,"batch_id":batch_id,"status":"failed","error":safe_error(exc)})
            finally:
                # Drop originals and native maps before reading the next vault item.
                del content, reference, job
    finally:
        try:
            with cases.database() as db:
                if flag.is_set():
                    db.execute("UPDATE batch_items SET status='cancelled' WHERE batch_id=? AND status='queued'",(batch_id,))
                db.execute("""UPDATE batch_items SET status='failed',error='Batch worker stopped unexpectedly.'
                              WHERE batch_id=? AND status IN ('queued','running')""",(batch_id,))
        finally:
            with _active_lock:
                _active.pop(batch_id,None)


def submit(case_id, identifiers, options, reference_id=None):
    from src.api.server import pool, validate_analysis_settings
    validate_analysis_settings(options)
    from src.api.identity import owner
    limit = min(4, max(1,int(os.getenv("JANE_BATCH_MAX_IMAGES","24"))))
    bytes_limit = int(os.getenv("JANE_BATCH_MAX_MIB","96")) * 1024**2
    if not 1<=len(identifiers)<=limit or len(identifiers)!=len(set(identifiers)):
        raise ValueError(f"Choose up to {limit} distinct evidence records.")
    batch_id, flag = uuid.uuid4().hex, Event()
    flag.submitter = owner()
    with _active_lock:
        if any(item.submitter == owner() for item in _active.values()):
            raise ValueError("A batch is already queued or running.")
        with cases.database() as db:
            vault.editable(db,case_id)
            evidence = [vault.evidence_row(db,case_id,key) for key in identifiers]
            if sum(json.loads(row["details"])["size_bytes"] for row in evidence)>bytes_limit:
                raise ValueError("This batch exceeds the total input byte limit.")
            profile = options.model_dump()
            if reference_id is not None:
                if options.scan_mode!="forensic":
                    raise ValueError("Reference comparison is available in Forensic Investigation mode.")
                vault.evidence_row(db,case_id,reference_id)
                profile["reference_evidence_id"] = reference_id
            db.execute("INSERT INTO batches VALUES(?,?,?,?,0)",(batch_id,case_id,cases.encode(profile),time.time()))
            db.executemany("INSERT INTO batch_items VALUES(?,?,?,'queued',NULL,NULL)",
                           [(batch_id,evidence_id,index) for index,evidence_id in enumerate(identifiers)])
            cases.insert(db,case_id,"batch_created",{"batch_id":batch_id,"evidence_ids":identifiers})
        _active[batch_id] = flag
        try:
            future = pool.submit(run_batch,case_id,batch_id,flag)
        except Exception:
            _active.pop(batch_id,None)
            with cases.database() as db:
                db.execute("UPDATE batch_items SET status='failed',error='Worker queue rejected the batch.' WHERE batch_id=?",(batch_id,))
                cases.insert(db,case_id,"analysis_finished",{"batch_id":batch_id,"status":"admission_failed"})
            raise
    def finish_queued_cancel(completed):
        if completed.cancelled():
            try:
                cancel(case_id,batch_id)
            finally:
                with _active_lock:
                    _active.pop(batch_id,None)
    future.add_done_callback(finish_queued_cancel)
    return detail(case_id,batch_id)


def cancel(case_id,batch_id):
    with _active_lock:
        with cases.database() as db:
            batch_row(db,case_id,batch_id)
            if db.execute("SELECT 1 FROM batch_items WHERE batch_id=? AND status IN ('queued','running')",(batch_id,)).fetchone():
                db.execute("UPDATE batches SET cancelled=1 WHERE id=?",(batch_id,))
                db.execute("UPDATE batch_items SET status='cancelled' WHERE batch_id=? AND status='queued'",(batch_id,))
                cases.insert(db,case_id,"batch_cancelled",{"batch_id":batch_id})
        if batch_id in _active:
            _active[batch_id].set()
    return detail(case_id,batch_id)
