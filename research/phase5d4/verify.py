"""Verify the consolidation against archived inputs without opening any images."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"research/phase5d4/v1"


def verify():
    registry=json.loads((OUT/"registry.json").read_text())
    for path,digest in registry["pins"].items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=digest:
            raise ValueError("Changed research dependency: "+path)
    for candidate in registry["candidates"]:
        if not set(candidate["dependencies"])<=registry["pins"].keys():
            raise ValueError("Unpinned candidate: "+candidate["id"])
    return len(registry["pins"])


if __name__=="__main__": print(verify(),"verified research dependencies")
