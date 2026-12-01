"""Image-only SAM2 factory using the pinned committed YAML and safe tensors.

Equivalent image-model settings to the official builder's default postprocessing.
No Hydra global initialization, runtime downloads, or training/video entry points.
"""
from pathlib import Path
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf


def build_sam2(config_file: str, ckpt_path: str, device: str = "cpu"):
    config = OmegaConf.load(Path(__file__).with_name("sam2_config.yaml"))
    config.model.sam_mask_decoder_extra_args = {
        "dynamic_multimask_via_stability":True,
        "dynamic_multimask_stability_delta":.05,
        "dynamic_multimask_stability_thresh":.98,
    }
    model = instantiate(config.model, _recursive_=True)
    model.load_state_dict(torch.load(ckpt_path,map_location="cpu",weights_only=True)["model"],strict=True)
    return model.to(device).eval()
