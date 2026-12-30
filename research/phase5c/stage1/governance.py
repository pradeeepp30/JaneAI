"""Metadata-only family accounting. The custodian allocates before release."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import re

TARGETS = {"fit": (120,120), "threshold": (120,120), "validation": (171,153), "final": (171,153)}


def staging_path(root, record):
    if record.get("role") != "intake":
        raise PermissionError("only unassigned public intake is readable")
    path = (root / record["path"]).resolve()
    allowed = [root / "data/phase5c1" / d for d in ("camera", "cg/members", "coco")]
    legacy = root / "data/phase5b7-intake"
    if path.parent == legacy.resolve() and re.fullmatch(r"[0-9a-f]{64}\.png", path.name):
        return path
    if not any(path.parent == p.resolve() for p in allowed):
        raise PermissionError("outside intake roots")
    return path


def validate(rows):
    ids = set()
    for r in rows:
        if r["id"] in ids or not r["source"] or not re.fullmatch("[0-9a-f]{64}", r["sha256"]):
            raise ValueError("duplicate asset identity, absent source or invalid SHA")
        ids.add(r["id"])
        if r["kind"] not in {"source","edit","mask"} or not r["rights"]:
            raise ValueError("invalid kind or missing rights record")


def families(rows):
    """Namespace donor and source together. Missing links never connect scenes."""
    parent = {}
    def find(x):
        parent.setdefault(x,x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for r in rows:
        tokens = ["asset:"+r["id"], "source:"+r["source"]]
        tokens += ["source:"+v for v in r.get("donors",[])]
        tokens += ["content:"+v for v in r.get("parent_digests",[])]
        for field in ("scene_ids","subject_ids","external_device_group","external_editor_group"):
            tokens += [field+":"+v for v in r.get(field,[])]
        if r["kind"] != "mask":
            tokens.append("content:"+r["sha256"])
        for token in tokens[1:]:
            a,b = find(tokens[0]),find(token)
            parent[max(a,b)] = min(a,b)
    members = defaultdict(list)
    for r in rows:
        members[find("asset:"+r["id"])].append(r["id"])
    return {v:sha256("\n".join(sorted(group)).encode()).hexdigest() for group in members.values() for v in group}


def disposition(r, approved):
    """approved is the custodian's independently authenticated dossier index."""
    if r.get("known_overlap") or r.get("rights_denied"):
        return "rejected"
    if (r["kind"] == "mask" or r.get("spatial")) and r.get("mask_eligible") is False:
        return "quarantine"
    dossier = approved.get(r["id"], {})
    required = ["rights","attribution","lineage","historical_screen","training_screen","label","identity"]
    if r["kind"] == "mask" or r.get("spatial"):
        required += ["aligned_geometry","changed_pixel_reference","independent_mask_review"]
        if r.get("tiny_or_disputed",True):
            required += ["blinded_second_review"]
    if (r.get("rights") in (None,"unknown") or dossier.get("asset_sha256") != r["sha256"]
            or any(dossier.get(k) is not True for k in required)):
        return "quarantine"
    return "admitted"


def near(a,b):
    return bool(a and b and (int(a,16)^int(b,16)).bit_count() <= 6)


def allocate(records):
    """Custodian-side, one task at a time. Input contains only approved family metadata."""
    groups = defaultdict(list)
    for r in records:
        if r["status"] != "admitted" or r["label"] not in ("positive","negative"):
            raise ValueError("ineligible allocation input")
        groups[r["family"]].append(r)
    if len({r["task"] for r in records}) > 1:
        raise ValueError("allocate a single primary task, propagate its roles across tracks")
    assignment = {}
    totals = Counter()
    strata = Counter()
    for family in sorted(groups,key=lambda f:sha256(("2028/"+f).encode()).digest()):
        rows = groups[family]
        labels = {r["label"] for r in rows}
        cells = {(r["dataset"],r["mechanism"],r["format"]) for r in rows}
        def rank(role):
            targets = dict(zip(("positive","negative"),TARGETS[role]))
            deficit = sum(max(0,1-totals[role,l]/targets[l]) for l in labels)
            imbalance = sum(strata[role,c]/sum(TARGETS[role]) for c in cells)
            return (-deficit,imbalance,role)
        eligible_roles = list(TARGETS)
        if any(r.get("research_team_inspected", False) for r in rows):
            eligible_roles.remove("final")
        role = min(eligible_roles,key=rank)
        assignment[family] = role
        totals.update((role,l) for l in labels)
        strata.update((role,c) for c in cells)
    return assignment


def enroll(records, assignments):
    if set(assignments) != {r["family"] for r in records} or any(v not in TARGETS for v in assignments.values()):
        raise ValueError("partition inventory mismatch")
    for r in records:
        if r.get("research_team_inspected",False) and assignments[r["family"]]=="final":
            raise ValueError("inspected family in withheld partition")
        if r["status"]!="admitted" or r["label"] not in ("positive","negative"):
            raise ValueError("invalid enrollment entry")
    out = {}
    for role,(p,n) in TARGETS.items():
        groups = {label:{r["family"] for r in records if r["status"]=="admitted" and
                  assignments[r["family"]]==role and r["label"]==label} for label in ("positive","negative")}
        a,b = groups.values()
        out[role] = dict(positive=len(a),negative=len(b),unique=len(a|b),
                         positive_deficit=max(0,p-len(a)),negative_deficit=max(0,n-len(b)))
    return out
