"""Download the official architecture and CASIA weights for optional local use."""
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.mvssnet import ROOT, SOURCE_SHA, WEIGHTS_SHA, sha256

FILES = (
    ("mvssnet.py", "https://raw.githubusercontent.com/dong03/MVSS-Net/cc2aed77a823723015f95e4a6a3e344f3ddb7ccc/models/mvssnet.py", SOURCE_SHA),
    ("mvssnet_casia.pt", "https://drive.usercontent.google.com/download?id=1MHoe91a24GiBMG2JYoghPRDd4Ro6RIVq&export=download&confirm=t", WEIGHTS_SHA),
)


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    for name, url, digest in FILES:
        target = ROOT / name
        if target.exists() and sha256(target) == digest:
            print(f"Verified {name}")
            continue
        partial = target.with_suffix(".partial")
        try:
            with requests.get(url, stream=True, timeout=60) as response:
                response.raise_for_status()
                with partial.open("wb") as stream:
                    for chunk in response.iter_content(1024 * 1024):
                        stream.write(chunk)
            if sha256(partial) != digest:
                raise ValueError(f"Unexpected checksum for {name}")
            partial.replace(target)
            print(f"Installed {name}")
        finally:
            partial.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
