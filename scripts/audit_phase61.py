"""Check installed distributions against public PyPI version metadata. No files uploaded."""
import concurrent.futures
import importlib.metadata
import json
from pathlib import Path
from urllib.parse import quote

import requests


def audit(item):
    name, version = item
    url = f"https://pypi.org/pypi/{quote(name, safe='')}/{quote(version.split('+')[0], safe='')}/json"
    try:
        response = requests.get(url, timeout=12)
        response.raise_for_status()
        return {v["id"]: v["fixed_in"] for v in response.json()["vulnerabilities"] if not v.get("withdrawn")}
    except (requests.RequestException, ValueError, KeyError):
        return None


if __name__ == "__main__":
    packages = sorted({(p.name, p.version) for p in importlib.metadata.distributions()})
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        findings = {f"{n}=={v}": a for (n, v), a in zip(packages, pool.map(audit, packages))}
    out = Path("results/phase61/dependencies.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(findings, indent=2))
    print(len(packages), "checked", [k for k,v in findings.items() if v is None], "unresolved")
    print({k: len(v) for k,v in findings.items() if v})
