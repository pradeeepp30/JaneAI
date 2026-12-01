"""Install checksum-verified official TruFor weights as tensor-only safetensors.

The release includes a NumPy scalar in training metadata. Torch 2.2 cannot
allowlist it for weights_only; use a restricted unpickler with the exact seven
global symbols present in this checksum-pinned archive, then discard metadata.
"""
from __future__ import annotations

import codecs
import collections
import hashlib
import json
import pickle
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import requests
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.registry import PROJECT_ROOT


class ReleaseUnpickler(pickle.Unpickler):
    """Reject all executable globals except the pinned release's tensor primitives."""

    def find_class(self, module: str, name: str):
        allowed = {
            ("_codecs", "encode"): codecs.encode,
            ("collections", "OrderedDict"): collections.OrderedDict,
            ("numpy", "dtype"): np.dtype,
            ("numpy.core.multiarray", "scalar"): np.core.multiarray.scalar,
            ("torch", "FloatStorage"): torch.FloatStorage,
            ("torch", "LongStorage"): torch.LongStorage,
            ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Disallowed release global: {module}.{name}")
        return allowed[module, name]


def main() -> None:
    root = PROJECT_ROOT / "checkpoints/trufor"
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "release.zip"
    if not archive.exists():
        with requests.get("https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip", stream=True, timeout=60) as response:
            response.raise_for_status()
            with archive.open("wb") as target:
                for chunk in response.iter_content(1024*1024):
                    target.write(chunk)
    if hashlib.md5(archive.read_bytes()).hexdigest() != "7bee48f3476c75616c3c5721ab256ff8":
        raise ValueError("TruFor release checksum differs from the author's published MD5")
    with zipfile.ZipFile(archive) as release:
        for member in release.infolist():
            if not (root/member.filename).resolve().is_relative_to(root.resolve()):
                raise ValueError("Unsafe archive member")
        release.extractall(root)
    restricted = types.ModuleType("trufor_restricted_pickle")
    restricted.Unpickler = ReleaseUnpickler
    restricted.load = pickle.load
    state = torch.load(root/"weights/trufor.pth.tar", map_location="cpu", pickle_module=restricted)["state_dict"]
    if not isinstance(state, dict) or not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()):
        raise ValueError("Release state_dict is not tensor-only")
    save_file({k:v.contiguous() for k,v in state.items()}, str(root/"model.safetensors"))
    metadata = json.loads((PROJECT_ROOT/"config/model_configs/trufor.json").read_text())
    metadata["weights_sha256"] = hashlib.sha256((root/"model.safetensors").read_bytes()).hexdigest()
    (root/"config.json").write_text(json.dumps(metadata, indent=2))
    print("Installed TruFor", metadata["weights_sha256"])


if __name__ == "__main__":
    main()
