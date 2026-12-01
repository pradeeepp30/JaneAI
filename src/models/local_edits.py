"""Independent, native-resolution local manipulation evidence from TruFor.

No contribution to the synthesis/face ensemble probability. Release license:
informational/nonprofit only. See third_party/TruFor_LICENSE.txt.
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from src.models.registry import PROJECT_ROOT
from src.utils.labels import resolve_label_mapping


class _Config(dict):
    """Minimal attribute configuration; avoids an additional yacs dependency."""

    __getattr__ = dict.__getitem__


def build_trufor() -> torch.nn.Module:
    from src.models._trufor.cmx.builder_np_conf import myEncoderDecoder
    extra = _Config(BACKBONE="mit_b2", DECODER="MLPDecoder", DECODER_EMBED_DIM=512,
                    PREPRC="imagenet", BN_EPS=.001, BN_MOMENTUM=.1, DETECTION="confpool", CONF=True)
    cfg = _Config(MODEL=_Config(EXTRA=extra, MODS=("RGB", "NP++"), PRETRAINED=""),
                  DATASET=_Config(NUM_CLASSES=2))
    return myEncoderDecoder(cfg).eval()


class LocalEditDetector:
    """Tensor-only strict loading and explicit output semantics from config."""

    def __init__(self, device: str = "cuda", root: Path | None = None):
        self.root = root or PROJECT_ROOT/"checkpoints/trufor"
        self.device = torch.device(device)
        self.metadata = json.loads((self.root/"config.json").read_text())
        actual_hash = hashlib.sha256((self.root/"model.safetensors").read_bytes()).hexdigest()
        if actual_hash != self.metadata["weights_sha256"]:
            raise ValueError("TruFor weights do not match the installed checksum")
        import yaml
        registry = yaml.safe_load((PROJECT_ROOT/"config/models.yaml").read_text())
        labels = registry["local_edits"]
        self.mapping = resolve_label_mapping(self.metadata["id2label"], labels["fake_labels"], labels["real_labels"])
        self.positive_index = int(self.metadata["positive_logit_index"])
        if self.positive_index not in self.mapping.id2label:
            raise ValueError("TruFor positive logit index is missing from config.id2label")
        self.model = build_trufor()
        self.model.load_state_dict(load_file(str(self.root/"model.safetensors")), strict=True)

    @torch.inference_mode()
    def predict(self, image: Image.Image, max_side: int = 1024) -> dict:
        """Return actual anomaly/reliability maps and raw integrity detector score.

        /256 is intentional: matches the author's inference, including for PNG.
        Max-side resizing is bounded for the 4 GB GPU and recorded in the result.
        """
        image = image.convert("RGB").copy()
        original = image.size
        if min(original) < 64:
            raise ValueError("Local edit detection requires both image sides to be at least 64 pixels")
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        if min(image.size) < 64:
            raise ValueError("Image aspect ratio leaves less than 64 pixels on one side after the evaluated memory bound")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        tensor = torch.from_numpy(np.asarray(image).copy().transpose(2,0,1)).float().unsqueeze(0)/256.0
        self.model.to(self.device)
        out, confidence, detection, _ = self.model(tensor.to(self.device))
        anomaly = out.softmax(1)[:,list(self.mapping.fake_indices)].sum(1)[0]
        raw = detection.sigmoid().item()
        score = raw if self.positive_index in self.mapping.fake_indices else 1-raw
        reliability = confidence.sigmoid()[0,0]
        if not all(torch.isfinite(t).all() for t in (anomaly, reliability, detection)):
            raise ValueError("TruFor returned non-finite evidence")
        return {"score": float(score), "anomaly": anomaly.cpu().numpy(), "reliability": reliability.cpu().numpy(),
                "original_size": list(original), "analyzed_size": list(image.size), "resized": original != image.size}

    def offload(self) -> None:
        self.model.cpu()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def read_local_profile(path: Path | None = None) -> dict:
    """Reject stale or malformed policy artifacts rather than inventing a cutoff."""
    profile = json.loads((path or PROJECT_ROOT/"config/local_edits.json").read_text())
    expected = profile["profile_id"]
    payload = {k:v for k,v in profile.items() if k != "profile_id"}
    actual = hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()[:16]
    if expected != actual:
        raise ValueError("Local edit profile fingerprint differs; rerun the benchmark")
    threshold = profile["review_threshold"]
    if not isinstance(threshold,(int,float)) or not np.isfinite(threshold) or not .5 <= threshold <= 1:
        raise ValueError("Invalid local edit review threshold")
    if profile["max_side"] != 1024:
        raise ValueError("Unsupported local edit preprocessing protocol")
    return profile


def needs_local_review(score: float, threshold: float) -> bool:
    """Strict boundary matches the calibration-real quantile policy."""
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Invalid local manipulation score")
    return score > threshold
