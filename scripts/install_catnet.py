"""Install pinned CAT-Net v2 inference artifacts into the local checkpoint cache."""
import sys
import pickle
import types
from pathlib import Path
from urllib.request import urlopen

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.catnet import FILES, REVISION, ROOT, file_digest
from scripts.install_trufor import ReleaseUnpickler

SOURCES = {
    "network_CAT.py": "lib/models/network_CAT.py",
    "CAT_full.yaml": "experiments/CAT_full.yaml",
}
ARCHIVE_SHA256 = "f82aaafdd1142775231feedcea0bb7027f7370561d9e8d107465454001865989"


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, path in SOURCES.items():
        target = ROOT / name
        if not target.is_file() or file_digest(target) != FILES[name]:
            url = f"https://raw.githubusercontent.com/mjkwon2021/CAT-Net/{REVISION}/{path}"
            with urlopen(url, timeout=30) as response:
                target.write_bytes(response.read())
        if file_digest(target) != FILES[name]:
            raise ValueError(f"Unexpected source digest for {name}.")
    name = "CAT_full_v2.pth.tar"
    weights = Path(hf_hub_download("jtz18/CAT-NET", name, local_dir=ROOT,
                                  revision="2ced5df408b6e74ee83aa7f95c0792045fae4efc"))
    if file_digest(weights) != ARCHIVE_SHA256:
        raise ValueError("Unexpected CAT-Net checkpoint digest.")
    restricted = types.ModuleType("catnet_restricted_pickle")
    restricted.Unpickler = ReleaseUnpickler
    restricted.load = pickle.load  # Required by torch's legacy archive header parser.
    state = torch.load(weights, map_location="cpu", pickle_module=restricted)["state_dict"]
    if not isinstance(state, dict) or not all(isinstance(k, str) and isinstance(v, torch.Tensor)
                                             for k, v in state.items()):
        raise ValueError("The CAT-Net state dictionary contains non-tensor data.")
    tensors = ROOT / "model.safetensors"
    temporary = ROOT / "model.safetensors.tmp"
    save_file({key: value.contiguous() for key, value in state.items()}, str(temporary))
    if file_digest(temporary) != FILES[tensors.name]:
        temporary.unlink()
        raise ValueError("Converted CAT-Net tensor digest differed.")
    temporary.replace(tensors)
    print(f"CAT-Net v2 artifacts verified in {ROOT}")


if __name__ == "__main__":
    main()
