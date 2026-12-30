"""Offline cold copy only. Source and destination must be dedicated state directories."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
from contextlib import closing

BASE = "jane-cases.sqlite3"
PREFIX = r"jane-cases\.sqlite3\.tenants/tenant-[a-z][a-z0-9_-]{1,39}/cases"
VALID = re.compile(r"(?:jane-cases\.sqlite3(?:\.accounts)?|" + PREFIX +
                   r"\.sqlite3|(?:jane-cases|" + PREFIX + r")\.vault/[a-f0-9]{64})")


def inventory(root, manifest=False):
    records = {}
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Unsafe or missing state root")
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
            raise ValueError("Linked state paths are forbidden")
        if path.is_dir() or (manifest and name == "manifest.json"):
            continue
        if not VALID.fullmatch(name) or not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError("Unrecognized state file or live SQLite journal. Stop services first.")
        with path.open("rb") as f:
            records[name] = hashlib.file_digest(f,"sha256").hexdigest()
        if ".vault/" in name:
            if records[name] != path.name:
                raise ValueError("Corrupt vault asset")
        else:
            with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
                if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                    raise ValueError("Database integrity error")
                if name.endswith(".sqlite3"):
                    for digest, in db.execute("SELECT digest FROM evidence UNION SELECT digest FROM artifacts"):
                        if not (path.with_suffix(".vault")/digest).is_file():
                            raise ValueError("Missing referenced asset")
    if not records:
        raise ValueError("Empty source")
    return records


def transfer(source, target, restore=False):
    if source.resolve() in target.resolve().parents or target.is_symlink():
        raise ValueError("Use a separate empty destination")
    if target.exists() and any(target.iterdir()):
        raise ValueError("Refusing to overwrite existing state")
    expected = inventory(source,restore)
    if restore and json.loads((source/"manifest.json").read_text()) != expected:
        raise ValueError("Backup digest mismatch")
    target.mkdir(mode=0o700,parents=True,exist_ok=True)
    for name in expected:
        dest = target/name
        dest.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        with (source/name).open("rb") as src, dest.open("xb") as dst:
            shutil.copyfileobj(src,dst)
    if inventory(target) != expected:
        raise ValueError("Incomplete copy. Discard target and retry.")
    if not restore:
        (target/"manifest.json").write_text(json.dumps(expected,sort_keys=True,indent=2))
    elif (target/(BASE+".accounts")).exists():
        with closing(sqlite3.connect(target/(BASE+".accounts"))) as db, db:
            db.execute("DELETE FROM sessions")
    return len(expected)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["backup","restore"])
    parser.add_argument("source",type=Path)
    parser.add_argument("dest",type=Path)
    args=parser.parse_args()
    os.umask(0o077)
    print(transfer(args.source,args.dest,args.action=="restore"),"verified files")
