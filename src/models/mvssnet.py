"""Optional adapter for the authors' original CASIA MVSS-Net release."""
import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from src.models.registry import PROJECT_ROOT

ROOT = PROJECT_ROOT / "checkpoints/mvssnet"
SOURCE_SHA = "c05ef94536b27c46f138e0c1241b850df519fb605e5530307061b32e5f063350"
WEIGHTS_SHA = "080bc6c3aae59f748b547dbf090786fe9d31a6e50749daaa40871e298d6a7e50"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


class MVSSNet:
    def __init__(self, device: str, root: Path = ROOT):
        source = root / "mvssnet.py"
        if sha256(source) != SOURCE_SHA:
            raise ValueError("MVSS-Net architecture differs from the pinned official revision.")
        weights = root / "mvssnet_casia.pt"
        if sha256(weights) != WEIGHTS_SHA:
            raise ValueError("MVSS-Net weights differ from the pinned CASIA checkpoint.")
        spec = importlib.util.spec_from_file_location("jane_mvssnet_official", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # Upstream always loads ImageNet initialization. The complete task state
        # below supplies every parameter, so disable the redundant download.
        module.model_zoo = SimpleNamespace(load_url=lambda _: {})
        self.model = module.get_mvss(backbone="resnet50", pretrained_base=False,
                                     nclass=1, sobel=True, constrain=True, n_input=3)
        state = torch.load(weights, weights_only=True, map_location="cpu")
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        self.device = torch.device(device)

    @torch.inference_mode()
    def predict(self, image):
        # The official inference driver uses cv2 BGR input and 512-square resize.
        bgr = cv2.resize(np.asarray(image.convert("RGB"))[:, :, ::-1], (512, 512))
        x = torch.from_numpy(bgr.copy()).permute(2, 0, 1).float() / 255
        mean = torch.tensor([.485, .456, .406])[:, None, None]
        std = torch.tensor([.229, .224, .225])[:, None, None]
        self.model.to(self.device)
        _, logits = self.model(((x - mean) / std).unsqueeze(0).to(self.device))
        mask = logits.float().sigmoid()[0, 0]
        if not torch.isfinite(mask).all():
            raise ValueError("MVSS-Net returned a non-finite localization map.")
        return {"score": mask.max().item(), "anomaly": mask.cpu().numpy(), "analyzed_size": [512, 512]}

    def offload(self):
        self.model.cpu()
