"""Compare the local adapter to pinned, unmodified official source modules.

Pass --source results/detectivesam_research after fetching the documented pinned
source. Identical target/perturbation tensors are supplied to both models. This
verifies import/builder compatibility; it does not estimate detector accuracy.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from hydra import initialize_config_dir
from src.models.detectivesam import DetectiveSAM
from src.models._detectivesam.perturbations import apply_blur_to_image_tensor, add_gaussian_noise_deterministic


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(4)
    image=Image.open('data/local_edit_benchmark/fake/glide_inpainting_val2017_199681_up.png').convert('RGB').resize((512,512),Image.Resampling.BILINEAR)
    local=DetectiveSAM('sota')
    prediction=local.predict(image)['anomaly']
    local.offload();del local
    sys.path.insert(0,str(args.source.resolve()))
    sys.path.insert(0,str((args.source/'sam2_source').resolve()))
    with initialize_config_dir(config_dir=str((args.source/'sam2configs').resolve()),version_base=None):
        from detectivesam_inference.models.forgerylocalizer import ForgeryLocalizer
        native=ForgeryLocalizer('sam2.1_hiera_b+.yaml','checkpoints/detectivesam/sam2configs/sam2.1_hiera_base_plus.pt',prompt_dim=64,
            output_resolution=(512,512),downscale=16,dropout_rate=.2,max_streams=2,device='cpu')
    native.load_state_dict(torch.load('checkpoints/detectivesam/checkpoints/detective_sam_sota.pth',map_location='cpu',weights_only=True),strict=True)
    native.eval().cuda()
    raw=TF.to_tensor(image)
    seed=int.from_bytes(hashlib.sha256(np.asarray(image).tobytes()).digest()[:8],'big')%(2**31)
    streams=[apply_blur_to_image_tensor(raw,sigma=1.5),add_gaussian_noise_deterministic(raw,std=.15,seed=seed+1)]
    transform=native.transforms.transforms
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
        result=native(transform(raw).unsqueeze(0).cuda(),[transform(s).unsqueeze(0).cuda() for s in streams])
    actual=result.float().sigmoid().squeeze().cpu().numpy()
    difference=float(np.abs(prediction-actual).max())
    assert difference<1e-6,difference
    report={'max_absolute_probability_map_difference':difference,'pixels':int(actual.size),'strict_weights':True,'same_pixel_only_perturbations':True}
    Path('results/advanced_edits/native_parity.json').write_text(json.dumps(report,indent=2))
    print(report)


if __name__=='__main__':main()
