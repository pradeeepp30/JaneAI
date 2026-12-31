"""SQLite journal. A single transaction serializes validation, append and head update."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3

from .rules import apply, require, snapshot, summary

APP = 0x4A354531
ZERO = "0"*64
V1 = (
    """CREATE TABLE journal (
        seq INTEGER PRIMARY KEY, body TEXT NOT NULL CHECK(json_valid(body)),
        previous TEXT NOT NULL, digest TEXT UNIQUE NOT NULL CHECK(length(digest)=64)
    )""",
    """CREATE TRIGGER immutable_update BEFORE UPDATE ON journal
       BEGIN SELECT RAISE(ABORT,'immutable event'); END""",
    """CREATE TRIGGER immutable_delete BEFORE DELETE ON journal
       BEGIN SELECT RAISE(ABORT,'immutable event'); END""",
    """CREATE TRIGGER ordered_insert BEFORE INSERT ON journal
       WHEN NEW.seq != (SELECT coalesce(max(seq),0)+1 FROM journal)
       BEGIN SELECT RAISE(ABORT,'invalid sequence'); END""",
)
V2 = (
    """CREATE TABLE head (id INTEGER PRIMARY KEY CHECK(id=1), seq INTEGER NOT NULL, digest TEXT NOT NULL)""",
    f"""INSERT INTO head SELECT 1, coalesce(max(seq),0),
        coalesce((SELECT digest FROM journal ORDER BY seq DESC LIMIT 1),'{ZERO}') FROM journal""",
    """CREATE TRIGGER advance AFTER INSERT ON journal
       BEGIN UPDATE head SET seq=NEW.seq,digest=NEW.digest WHERE id=1; END""",
)
MIGRATIONS = (V1, V2)


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",",":"), allow_nan=False)


def fingerprint(seq, previous, body):
    return hashlib.sha256(encode([seq,previous,body]).encode()).hexdigest()


def replay(db, version):
    expected = {stmt.split()[2]:stmt for migration in MIGRATIONS[:version]
                for stmt in migration if stmt.startswith("CREATE")}
    actual = dict(db.execute("SELECT name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"))
    require(actual == expected, "unexpected schema")
    records, previous, count = {}, ZERO, 0
    for seq, body, parent, digest in db.execute("SELECT * FROM journal ORDER BY seq"):
        count += 1
        require(seq == count and parent == previous and digest == fingerprint(seq,parent,body),
                "broken event chain")
        event = json.loads(body)
        require(encode(event) == body, "noncanonical event")
        apply(records,event)
        previous = digest
    if version >= 2:
        require(db.execute("SELECT seq,digest FROM head").fetchall()==[(count,previous)],"head mismatch")
    return records,count,previous


def upgrade(db, target=len(MIGRATIONS)):
    version = db.execute("PRAGMA user_version").fetchone()[0]
    app = db.execute("PRAGMA application_id").fetchone()[0]
    if not version and not app and not db.execute("SELECT 1 FROM sqlite_master").fetchone():
        db.execute(f"PRAGMA application_id={APP}")
    else:
        require(app == APP and 1 <= version <= target, "foreign or unsupported database")
        replay(db,version)
    for number in range(version+1,target+1):
        for stmt in MIGRATIONS[number-1]:
            db.execute(stmt)
        db.execute(f"PRAGMA user_version={number}")
    replay(db,target)


class Lab:
    def __init__(self, home):
        self.home = Path(home).expanduser().resolve()
        require(not self.home.is_relative_to(Path(__file__).resolve().parents[1]),
                "choose a private directory outside the project")
        require(not any((p/".git").exists() for p in (self.home,*self.home.parents)),
                "choose a private directory outside Git")
        self.path = self.home/"dataset-lab.sqlite3"

    @contextmanager
    def transaction(self, *, init=False, write=False):
        if init:
            self.home.mkdir(parents=True, exist_ok=True, mode=0o700)
        if self.path.exists():
            require(self.path.is_file() and self.path.resolve()==self.path and
                    self.path.stat().st_nlink==1, "unsafe database path")
            with self.path.open("rb") as stream:
                header=stream.read(100)
            require(header[:16]==b"SQLite format 3\0" and int.from_bytes(header[68:72],"big")==APP,
                    "foreign database")
        else:
            require(init and not self.path.is_symlink(), "initialize the lab first")
        mode = "rwc" if init else "rw" if write else "ro"
        db = sqlite3.connect(self.path.as_uri()+"?mode="+mode,uri=True,isolation_level=None)
        try:
            db.execute("PRAGMA recursive_triggers=ON")
            db.execute("BEGIN IMMEDIATE" if write or init else "BEGIN")
            if init:
                upgrade(db)
            else:
                require(db.execute("PRAGMA user_version").fetchone()[0]==len(MIGRATIONS),
                        "run init to migrate")
            yield db
            db.commit()
        finally:
            db.close()  # rolls back any unfinished transaction

    def initialize(self):
        with self.transaction(init=True):
            pass
        return self.manifest()["schema"]

    def append(self, action, key, actor, data):
        event=dict(action=action,id=key,actor=actor,data=data,at=datetime.now(timezone.utc).isoformat())
        body=encode(event)
        with self.transaction(write=True) as db:
            records, count, previous = replay(db,len(MIGRATIONS))
            apply(records,json.loads(body))
            digest=fingerprint(count+1,previous,body)
            db.execute("INSERT INTO journal VALUES (?,?,?,?)",(count+1,body,previous,digest))
        return digest

    def manifest(self):
        with self.transaction() as db:
            require(db.execute("PRAGMA integrity_check").fetchall()==[("ok",)],"SQLite integrity failed")
            records,count,head=replay(db,len(MIGRATIONS))
            rows=snapshot(records)
            return dict(schema=len(MIGRATIONS),manifest_version=1,role="development",
                        events=count,head=head,summary=summary(rows),records=rows)

    def export(self):
        doc=self.manifest()
        path=self.home/f"manifest-v1-{doc['head']}.json"
        with path.open("x",encoding="utf8",newline="\n") as stream:
            stream.write(encode(doc)+"\n")
        return path
