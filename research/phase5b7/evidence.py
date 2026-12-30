"""Read-only verified sources and common cohort/constraint contracts."""
from pathlib import Path
from functools import lru_cache
import json
import hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).parent/"v1"
LIMITS=(.01,.02,.05)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf8")


@lru_cache(None)
def upstream(stage,name):
    root=ROOT/f"research/phase5b{stage}/v1"
    path=root/name
    if stage==6:
        expected=read(root/"integrity.json")[path.relative_to(ROOT).as_posix()]
    else:
        manifest=read(root/"verification.json")
        expected=manifest.get("artifacts",manifest.get("files"))[name]
    if sha(path)!=expected:
        raise ValueError(f"upstream digest mismatch: {path}")
    return path


def require_match(reference,other,columns):
    """One-to-one equality, including label, source family and representation."""
    def signature(rows):
        if rows[columns].isna().any().any() or rows.duplicated(columns).any():
            raise ValueError("missing or repeated cohort identity")
        return set(rows[columns].itertuples(index=False,name=None))
    if signature(reference)!=signature(other):
        raise ValueError("unmatched evaluation cohort")


def eligible(observed,limit,complete):
    return bool(complete and np.isfinite(observed) and 0<=observed<=limit)


def frontier(values):
    """All columns are maximization objectives. Unknown costs cannot dominate."""
    x=np.asarray(values,dtype=float)
    good=np.isfinite(x).all(axis=1)
    return [bool(ok and not (good & np.all(x>=v,axis=1) & np.any(x>v,axis=1)).any())
            for ok,v in zip(good,x)]


def check_roles(roles):
    if set(roles)!={"fit","threshold","validation","final"}:
        raise ValueError("four distinct roles required")
    seen=set()
    for ids in roles.values():
        if not ids or any(not x for x in ids) or len(ids)!=len(set(ids)) or seen.intersection(ids):
            raise ValueError("empty or overlapping connected family IDs")
        seen.update(ids)


def audit_allocation(records):
    """A shared asset, source, donor, identity or derivative cannot cross roles."""
    roles={k:set() for k in ("fit","threshold","validation","final")}
    owner={}
    for r in records:
        role=r["role"]
        if role not in roles or not r["source"] or not r["sha256"] or r["donors"] is None:
            raise ValueError("unresolved lineage or role")
        # Source and donor occupy the same namespace so a donor reused as a source is caught.
        identities=[r["source"],*r["donors"],*r.get("subjects",[])]
        if any(not i for i in identities):
            raise ValueError("unresolved family identifier")
        links=[("entity",i) for i in identities]+[("content",r["sha256"])]
        for link in links:
            if owner.setdefault(link,role)!=role:
                raise ValueError("connected family crosses partitions")
        roles[role].add(r["source"])
    check_roles(roles)
