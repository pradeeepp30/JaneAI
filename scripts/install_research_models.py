"""Install the official B-Free research checkpoint after verifying its published checksum.

License: nonprofit informational/research use only. See third_party/BFree_LICENSE.txt.
DDA downloads its revision-pinned official weights lazily through Hugging Face.
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import requests
import torch
from safetensors.torch import save_file
from src.models.registry import PROJECT_ROOT


def main() -> None:
    root = PROJECT_ROOT / "checkpoints/bfree"
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "release.zip"
    if not archive.exists():
        with requests.get("https://www.grip.unina.it/download/prog/B-Free/weights/BFREE_dino2reg4.zip", stream=True, timeout=60) as response:
            response.raise_for_status()
            with archive.open("wb") as target:
                for chunk in response.iter_content(1024*1024):target.write(chunk)
    if hashlib.md5(archive.read_bytes()).hexdigest() != "f3f53fa647848b16cf81c913f148a198":
        raise ValueError("B-Free archive does not match the checksum published by its authors")
    with zipfile.ZipFile(archive) as release:
        for member in release.infolist():
            if not (root/member.filename).resolve().is_relative_to(root.resolve()):
                raise ValueError("Unsafe archive member")
        release.extractall(root)
    target = root / "BFREE_dino2reg4"
    state = torch.load(target/"model_epoch_best.pth", map_location="cpu", weights_only=True)["model"]
    save_file(state, str(target/"model.safetensors"))
    metadata = json.loads((PROJECT_ROOT/"config/model_configs/bfree.json").read_text())
    (target/"config.json").write_text(json.dumps(metadata, indent=2))
    print("Installed strict tensor-only B-Free weights:", target)


if __name__ == "__main__":main()
