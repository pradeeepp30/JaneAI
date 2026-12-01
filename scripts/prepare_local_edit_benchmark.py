"""Fetch the official paired CocoGlide benchmark, with checksum and safe paths."""
from __future__ import annotations
import hashlib
import sys
import zipfile
from pathlib import Path
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.registry import PROJECT_ROOT


def main() -> None:
    root = PROJECT_ROOT/"data/local_edit_benchmark"
    root.mkdir(parents=True,exist_ok=True)
    archive = root/"CocoGlide.zip"
    if not archive.exists():
        with requests.get("https://www.grip.unina.it/download/prog/TruFor/CocoGlide.zip",stream=True,timeout=60) as response:
            response.raise_for_status()
            with archive.open("wb") as target:
                for chunk in response.iter_content(1024*1024):
                    target.write(chunk)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != "fc848643ad0a81010ba2a6ab8c055762782f54e4fb9e407210dbfe1c3b538af9":
        raise ValueError("CocoGlide download differs from the evaluated official archive")
    with zipfile.ZipFile(archive) as release:
        for name in release.namelist():
            if not (root/name).resolve().is_relative_to(root.resolve()):
                raise ValueError("Unsafe dataset path")
        release.extractall(root)
    print("CocoGlide ready. Preserve README.txt and licenses.json; images retain their source licenses.")


if __name__ == "__main__":
    main()
