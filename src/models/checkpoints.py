"""Pinned files for reviewed detector loaders. Catalog reads never initiate network I/O."""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from huggingface_hub import hf_hub_download, try_to_load_from_cache

from src.models.registry import PROJECT_ROOT, resolve_project_path

CLIP = "openai/clip-vit-large-patch14"


@lru_cache(maxsize=1)
def manifest():
    return json.loads((PROJECT_ROOT / "config/checkpoint_manifest.json").read_text())


def artifacts(spec):
    entry = manifest().get(spec.source)
    if not entry or entry["revision"] != spec.revision:
        raise ValueError("Checkpoint revision lacks a matching reviewed artifact manifest.")
    for repo in ([spec.source, CLIP] if spec.architecture == "gend_clip" else [spec.source]):
        data = manifest()[repo]
        for name, expected in data["files"].items():
            yield repo, data["revision"], name, expected


@lru_cache(maxsize=128)
def _digest(path: Path, size: int, modified_ns: int, changed_ns: int, git_blob: bool):
    h = hashlib.sha1(f"blob {size}\0".encode()) if git_blob else hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path, expected):
    path = Path(path)
    stat = path.stat()
    return stat.st_size == expected["size"] and _digest(path, stat.st_size, stat.st_mtime_ns,
        stat.st_ctime_ns, len(expected["digest"]) == 40) == expected["digest"]


def cached_file(repo, revision, name):
    value = try_to_load_from_cache(repo, name, revision=revision)
    return Path(value) if isinstance(value, str) else None


def prepare(spec, update=None, repair=False):
    """Verify every required byte before a loader consumes it. Return the pinned snapshot."""
    files = list(artifacts(spec))
    root = None
    offline = os.environ.get("HF_HUB_OFFLINE", "").upper() in {"1","YES","ON","TRUE"}
    for index, (repo, revision, name, expected) in enumerate(files):
        path = cached_file(repo, revision, name)
        if path is None or not verify(path, expected):
            if offline or (path is not None and not repair):
                raise ValueError(f"Missing or invalid pinned checkpoint file: {repo}/{name}")
            path = Path(hf_hub_download(repo, name, revision=revision, force_download=path is not None))
            if not verify(path, expected):
                raise ValueError(f"Checkpoint integrity verification failed: {repo}/{name}")
        if repo == spec.source:
            root = path.parent
        if update:
            update(index + 1, len(files))
    return root


def local_revision(spec, root):
    """Identify local trained weights. Check reviewed digest when a release is registered."""
    from src.models.registry import local_weights
    files = local_weights(root)
    if not files:
        raise ValueError("Required safe tensor checkpoint is missing or incomplete.")
    entry = manifest().get(spec.source, {})
    for name, expected in entry.get("files", {}).items():
        if not verify(root / name, expected):
            raise ValueError(f"Local checkpoint failed integrity verification: {name}")
    digests = []
    for path in files:
        st = path.stat()
        digests.append(_digest(path, st.st_size, st.st_mtime_ns, st.st_ctime_ns, False))
    digest = digests[0] if len(digests) == 1 else hashlib.sha256("".join(digests).encode()).hexdigest()
    return "sha256:" + digest


def inventory(spec):
    if spec.is_local:
        root = resolve_project_path(spec.source)
        from src.models.registry import local_weights
        weights = local_weights(root)
        cached = bool(weights)
        return dict(cached=cached, available=cached, checkpoint_state="installed" if cached else "missing",
                    license="Nonprofit informational/research" if spec.architecture=="bfree" else None,
                    source_url=spec.paper_url or None, weight_bytes=sum(p.stat().st_size for p in weights) if cached else None)
    try:
        files = list(artifacts(spec))
    except ValueError:
        return dict(cached=False, available=False, checkpoint_state="unreviewed", license=None,
                    source_url=None, weight_bytes=None)
    cached = True
    for repo, revision, name, expected in files:
        path = cached_file(repo, revision, name)
        if not path or not path.is_file() or path.stat().st_size != expected["size"]:
            cached = False
            break
    return dict(cached=cached, available=cached, checkpoint_state="cached" if cached else "download_required",
                license=manifest()[spec.source]["license"], source_url=f"https://huggingface.co/{spec.source}/tree/{spec.revision}",
                weight_bytes=sum(e["size"] for _,_,n,e in files if n.endswith((".safetensors",".pth"))))
