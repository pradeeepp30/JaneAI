"""Metadata rules and deterministic projection of the lab audit journal."""
from collections import Counter
from datetime import datetime
import re

from research.phase5c.stage1.governance import families

CATEGORIES = ("authentic", "fully_generated", "conventional_local", "generative_local")
NEXT = {
    "Quarantined": {"Pending Review", "Rejected"},
    "Pending Review": {"Reviewed", "Rejected", "Quarantined"},
    "Reviewed": {"Frozen", "Rejected", "Quarantined"},
    "Rejected": set(),
    "Frozen": set(),
}
FIELDS = {"dataset_id", "category", "sha256", "phash", "width", "height", "encoding",
          "source_id", "donor_ids", "parent_id", "scene_ids", "subject_ids", "regions",
          "editor", "editor_version", "generator", "generator_version", "camera",
          "licence", "attribution", "consent", "mask_kind", "mask_sha256", "mask_provenance",
          "source_reference", "training_overlap"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def text(value):
    require(isinstance(value, str) and value.strip() == value and 0 < len(value) <= 1024
            and value.isprintable(), "invalid metadata text")


def identifier(value):
    text(value)
    require(re.fullmatch(r"[a-z0-9][a-z0-9_.:-]{0,95}", value), "invalid identifier")


def check_asset(data, records):
    require(data.keys() <= FIELDS, "unexpected asset field")
    required = {"dataset_id", "category", "sha256", "width", "height", "encoding"}
    require(required <= data.keys(), "missing asset field")
    for key, value in data.items():
        if key in ("width", "height"):
            require(type(value) is int and 0 < value <= 2**31-1, "invalid geometry")
        elif key in ("regions", "scene_ids", "subject_ids", "donor_ids"):
            require(isinstance(value, list) and len(value) <= 256, "invalid metadata list")
            for item in value:
                (text if key == "regions" else identifier)(item)
            require(len(set(value)) == len(value), "duplicate list entry")
        else:
            text(value)
    require(data["category"] in CATEGORIES, "invalid category")
    require(re.fullmatch(r"[A-Z0-9_-]{2,16}", data["encoding"]), "invalid encoding")
    for key in ("sha256", "mask_sha256", "phash"):
        if key in data:
            size = 16 if key == "phash" else 64
            require(re.fullmatch("[a-f0-9]{%d}" % size, data[key]), "invalid "+key)
    require(data.get("training_overlap","unknown") in ("unknown","known","screened"), "invalid overlap")
    require(data.get("consent","unknown") in ("unknown","granted","denied","not_required"), "invalid consent")
    kind = data.get("mask_kind","none")
    require(kind in ("none","prompt","proposed","reviewed"), "invalid mask kind")
    for key in ("mask_sha256","mask_provenance"):
        require((kind != "none") == (key in data), "mask requires digest and provenance")
    for tool in ("editor","generator"):
        require((tool in data) == (tool+"_version" in data), "tool and version must be paired")
    dataset = records.get(data["dataset_id"])
    require(dataset and dataset["kind"] == "dataset" and dataset["state"] == "Quarantined",
            "unknown or closed dataset")
    links = list(data.get("donor_ids", []))
    links.extend(data[k] for k in ("source_id","parent_id") if k in data)
    for link in links:
        require(link in records and records[link]["kind"] == "asset", "unknown lineage asset")


def components(records):
    rows = []
    for key, r in records.items():
        if r["kind"] != "asset":
            continue
        data = r["metadata"]
        links = list(data.get("donor_ids", []))
        links.extend(data[k] for k in ("source_id","parent_id") if k in data)
        rows.append(dict(id=key, kind="source", source=key, donors=links, sha256=data["sha256"],
                         subject_ids=data.get("subject_ids", []), scene_ids=data.get("scene_ids", [])))
    return families(rows)


def apply(records, event):
    """Replay exactly the same constraints on writes and validation."""
    require(isinstance(event, dict) and set(event) == {"id","actor","at","action","data"}, "invalid event")
    key, action, data = event["id"], event["action"], event["data"]
    identifier(key)
    identifier(event["actor"])
    text(event["at"])
    require(datetime.fromisoformat(event["at"]).tzinfo is not None, "missing timezone")
    require(isinstance(data, dict), "invalid payload")
    if action in ("dataset","asset"):
        require(key not in records, "duplicate identifier")
        if action == "dataset":
            require(set(data) == {"name","role"} and data["role"] == "development", "development only")
            text(data["name"])
        else:
            check_asset(data, records)
        records[key] = dict(id=key, kind=action, state="Quarantined", role="development",
                            eligibility="not_admitted", created=event["at"], modified=event["at"],
                            metadata=data, reviews=[])
        if action == "asset" and any(r["state"] == "Frozen" for r in records.values()):
            groups = components(records)
            for other, family in groups.items():
                if other != key and family == groups[key]:
                    r = records[other]
                    require(r["state"] != "Frozen" and
                            records[r["metadata"]["dataset_id"]]["state"] != "Frozen",
                            "cannot extend a frozen family")
        return
    require(action == "review" and key in records and set(data) == {"state","reason"}, "invalid review")
    text(data["reason"])
    text(data["state"])
    r = records[key]
    target = data["state"]
    require(target in NEXT[r["state"]], "invalid transition or terminal record")
    if r["kind"] == "asset":
        m = r["metadata"]
        require(records[m["dataset_id"]]["state"] not in ("Frozen","Rejected"), "closed dataset")
        if target == "Reviewed" and m["category"].endswith("_local"):
            require("source_id" in m, "local edit requires linked source for review")
    elif target == "Frozen":
        require(all(v["state"] in ("Frozen","Rejected") for v in records.values()
                    if v["metadata"].get("dataset_id") == key), "unfinished dataset members")
    r["reviews"].append(dict(actor=event["actor"], at=event["at"], **data))
    r.update(state=target, modified=event["at"])


def snapshot(records):
    groups = components(records)
    for key, family in groups.items():
        records[key]["family_id"] = family
    return [records[k] for k in sorted(records)]


def summary(rows):
    assets = [r for r in rows if r["kind"] == "asset"]
    return dict(datasets=len(rows)-len(assets), assets=len(assets),
                families=len({r["family_id"] for r in assets}),
                categories=dict(Counter(r["metadata"]["category"] for r in assets)),
                asset_states=dict(Counter(r["state"] for r in assets)),
                dataset_states=dict(Counter(r["state"] for r in rows if r["kind"]=="dataset")),
                repeated_sha256=len(assets)-len({r["metadata"]["sha256"] for r in assets}),
                eligibility=dict(Counter(r["eligibility"] for r in assets)))
