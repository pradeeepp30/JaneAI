"""Pinned DetectiveSAM image-only inference with deterministic pixel-only noise.

Unlike a classifier, this model outputs a pixel mask and has no integrity head.
The image statistic is mean of the strongest 1% of pixels, independently fitted
against real controls; it is not a calibrated probability. No filenames or mask
labels enter prediction. No original/reference image is required.
"""
from __future__ import annotations
import hashlib
import math
import json
from pathlib import Path
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

from src.models.registry import PROJECT_ROOT
from src.utils.labels import resolve_label_mapping
from src.models._detectivesam.models.forgerylocalizer import ForgeryLocalizer
from src.models._detectivesam.perturbations import apply_blur_to_image_tensor, add_gaussian_noise_deterministic

RELEASES = {
    "baseline":("model_epoch22_batch999_score1.1114.pth","898e64f831f6e7e4e8486c0f27b139cbaa44119c449fad2570ab4f6b331ef421"),
    "sota":("detective_sam_sota.pth","0c7c33c4c4ddb82459bc2b6bbfdfd1003561e2714d02163b3daffb25ede4e1cf"),
}
SAM_SHA = "a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5"
HF_REVISION = "a90e147e985ef8f532d3b38d9319e494275201a9"


class DetectiveSAM:
    def __init__(self, variant: str = "sota", device: str = "cuda"):
        self.variant, self.device = variant,torch.device(device)
        root = PROJECT_ROOT/"checkpoints/detectivesam"
        import yaml
        self.metadata = json.loads((PROJECT_ROOT/"config/model_configs/detectivesam.json").read_text())
        labels = yaml.safe_load((PROJECT_ROOT/"config/models.yaml").read_text())["local_edits"]
        self.mapping = resolve_label_mapping(self.metadata["id2label"],labels["fake_labels"],labels["real_labels"])
        self.positive_index = int(self.metadata["positive_logit_index"])
        filename, self.weights_sha256 = RELEASES[variant]
        path = root/"checkpoints"/filename
        sam_path = root/"sam2configs/sam2.1_hiera_base_plus.pt"
        for checkpoint, expected in [(path,self.weights_sha256),(sam_path,SAM_SHA)]:
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != expected:
                raise ValueError(f"DetectiveSAM release checksum mismatch: {checkpoint.name}")
        # Match native aliases: only dropout differs and is disabled for eval.
        self.model = ForgeryLocalizer("sam2.1_hiera_b+.yaml", str(sam_path),prompt_dim=64,
            output_resolution=(512,512),downscale=16,dropout_rate=.2 if variant=="sota" else .15,max_streams=2,device="cpu")
        checkpoint = torch.load(path,map_location="cpu",weights_only=True)
        self.model.load_state_dict(checkpoint["model"] if "model" in checkpoint else checkpoint,strict=True)
        self.model.eval()
        self.offload()

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> dict:
        original_size = image.size
        if min(original_size)<64:
            raise ValueError("DetectiveSAM requires both sides to be at least 64 pixels")
        # Native preprocessing: bilinear PIL resize then SAM2 tensor normalization.
        image = image.convert("RGB").resize((512,512),Image.Resampling.BILINEAR)
        pixels = np.asarray(image).copy()
        seed = int.from_bytes(hashlib.sha256(pixels.tobytes()).digest()[:8],"big") % (2**31)
        raw = TF.to_tensor(image)
        streams = [apply_blur_to_image_tensor(raw,sigma=1.5),
                   add_gaussian_noise_deterministic(raw,std=.15,seed=seed+1)]
        transform = self.model.transforms.transforms
        orig = transform(raw).unsqueeze(0).to(self.device)
        streams = [transform(s).unsqueeze(0).to(self.device) for s in streams]
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.model.to(self.device)
        # Author's runner uses CUDA float16 autocast. The same precision is used
        # for calibration and serving. CPU remains supported in float32.
        with torch.autocast(device_type=self.device.type,enabled=self.device.type=="cuda",dtype=torch.float16):
            logits = self.model(orig,streams)
        anomaly = logits.float().sigmoid().squeeze()
        if self.positive_index not in self.mapping.fake_indices:
            anomaly = 1-anomaly
        if not torch.isfinite(anomaly).all():
            raise ValueError("DetectiveSAM returned non-finite localization")
        score = anomaly.flatten().topk(max(1,math.ceil(anomaly.numel()*.01))).values.mean().item()
        return {"score":float(score),"mean":float(anomaly.mean().item()),"anomaly":anomaly.cpu().numpy(),"original_size":list(original_size),
                "analyzed_size":[512,512],"resized":original_size!=(512,512),"variant":self.variant}

    def offload(self) -> None:
        self.model.cpu()
        # The native adapter caches tiny positional tensors outside state_dict.
        for module in self.model.modules():
            if hasattr(module,"cached_pos_encodings"):
                module.cached_pos_encodings.clear()
            if isinstance(getattr(module,"cache",None),dict):
                module.cache.clear()
        if self.device.type=="cuda":
            torch.cuda.empty_cache()
