"""SQLite migrations for local investigations."""
import json


def migrate(db):
    db.execute("""CREATE TABLE IF NOT EXISTS case_events (
        case_id TEXT NOT NULL, seq INTEGER NOT NULL, kind TEXT NOT NULL, timestamp REAL NOT NULL,
        payload TEXT NOT NULL, previous TEXT NOT NULL, digest TEXT NOT NULL,
        PRIMARY KEY (case_id,seq))""")
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version > 1:
        raise ValueError("This case database was created by a newer version of JANE AI.")
    if version == 1:
        return
    for statement in (
        """CREATE TABLE investigations (
            id TEXT PRIMARY KEY, metadata TEXT NOT NULL, created REAL NOT NULL, modified REAL NOT NULL,
            status TEXT NOT NULL, head TEXT NOT NULL, event_count INTEGER NOT NULL)""",
        "CREATE INDEX case_state ON investigations(status,modified)",
        "CREATE TABLE assets (digest TEXT PRIMARY KEY, size INTEGER NOT NULL, created REAL NOT NULL)",
        """CREATE TABLE evidence (id TEXT PRIMARY KEY, case_id TEXT NOT NULL REFERENCES investigations(id) ON DELETE CASCADE,
            digest TEXT NOT NULL REFERENCES assets(digest), details TEXT NOT NULL, created REAL NOT NULL)""",
        "CREATE INDEX evidence_case ON evidence(case_id)",
        "CREATE INDEX evidence_digest ON evidence(digest)",
        """CREATE TABLE runs (id TEXT PRIMARY KEY, evidence_id TEXT NOT NULL REFERENCES evidence(id) ON DELETE CASCADE,
            snapshot TEXT NOT NULL, created REAL NOT NULL)""",
        "CREATE INDEX run_evidence ON runs(evidence_id,created)",
        """CREATE TABLE artifacts (id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
            digest TEXT NOT NULL REFERENCES assets(digest), details TEXT NOT NULL, created REAL NOT NULL)""",
        "CREATE INDEX artifact_run ON artifacts(run_id)",
        "CREATE INDEX artifact_digest ON artifacts(digest)",
        """CREATE TABLE batches (id TEXT PRIMARY KEY, case_id TEXT NOT NULL REFERENCES investigations(id) ON DELETE CASCADE,
            profile TEXT NOT NULL, created REAL NOT NULL, cancelled INTEGER NOT NULL DEFAULT 0)""",
        """CREATE TABLE batch_items (batch_id TEXT NOT NULL REFERENCES batches(id) ON DELETE CASCADE,
            evidence_id TEXT NOT NULL REFERENCES evidence(id) ON DELETE CASCADE, position INTEGER NOT NULL,
            status TEXT NOT NULL, run_id TEXT REFERENCES runs(id) ON DELETE SET NULL, error TEXT,
            PRIMARY KEY(batch_id,evidence_id))""",
        """CREATE TABLE case_deletions (id TEXT PRIMARY KEY, last_digest TEXT NOT NULL,
            event_count INTEGER NOT NULL, requested REAL NOT NULL)""",
    ):
        db.execute(statement)
    for row in db.execute("""SELECT first.*, tail.digest AS head, tail.seq+1 AS event_count, tail.timestamp AS modified
        FROM case_events first JOIN case_events tail ON tail.case_id=first.case_id
        WHERE first.seq=0 AND tail.seq=(SELECT MAX(seq) FROM case_events WHERE case_id=first.case_id)""").fetchall():
        metadata = dict(title=json.loads(row["payload"])["title"], status="open", priority="normal",
                        description="", investigator="", tags=[])
        db.execute("INSERT INTO investigations VALUES(?,?,?,?,?,?,?)",
                   (row["case_id"],json.dumps(metadata),row["timestamp"],row["modified"],"open",row["head"],row["event_count"]))
    db.execute("PRAGMA user_version=1")
