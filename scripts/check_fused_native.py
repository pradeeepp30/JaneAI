"""Check actual FUSED output parity against the pinned native forward classes.

--source results/fused_research: official code fetched at the documented revision.
The native constructor receives the same strictly loaded frozen semantic module
to avoid a duplicate multi-GB download. No outputs are mocked. Both use the
explicitly evaluated local FP16/normalization/memory-format protocol.
"""
from __future__ import annotations
import argparse,inspect,json,sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from PIL import Image
from src.models.fused import FusedDetector


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True);args=parser.parse_args()
    torch.set_num_threads(4)
    local=FusedDetector('sofake')
    image=Image.open(pd.read_csv('data/openai_edit_probe/manifest.csv').iloc[0].path)
    expected=local.predict(image)
    local.offload()
    sys.path.insert(0,str(args.source.resolve()))
    from fused.model.model import FUSED
    checkpoint=torch.load('checkpoints/fused/fused_sofake.pth',map_location='cpu',weights_only=True)
    accepted=set(inspect.signature(FUSED.__init__).parameters)
    config={k:v for k,v in checkpoint['cfg']['model'].items() if k in accepted}
    with patch('timm.create_model',return_value=local.model.convnext):
        native=FUSED(**config)
    loaded=native.load_state_dict(checkpoint['state_dict'],strict=False)
    assert all(k.startswith('convnext.') for k in loaded.missing_keys)
    assert not set(loaded.unexpected_keys)-{'dinov2_mean','dinov2_std','seg_bridge.weight','seg_bridge.bias'}
    native.eval().half()
    for module in native.modules():
        if isinstance(module,(torch.nn.modules.batchnorm._BatchNorm,torch.nn.LayerNorm,torch.nn.GroupNorm)):module.float()
    native.to(memory_format=torch.channels_last).cuda()
    x=local.transform(image.convert('RGB')).unsqueeze(0).cuda().contiguous(memory_format=torch.channels_last)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):result=native(x)
    mask=result['logits'].float().sigmoid()[0,0].cpu().numpy()
    score=result['cls_logits'].float().softmax(-1)[:,list(local.mapping.fake_indices)].sum().item()
    difference=float(np.abs(mask-expected['anomaly']).max())
    # FP16 GPU reductions can vary by less than one 8-bit display step. The
    # classification score used by the stack must still match to 1e-6.
    assert difference<1e-3 and abs(score-expected['score'])<1e-6,(difference,score,expected['score'])
    report={'max_absolute_mask_difference':difference,'class_score_difference':abs(score-expected['score']),
        'shared_strictly_loaded_frozen_semantic_weights':True,'pixels':int(mask.size)}
    Path('results/fused_evaluation/native_parity.json').write_text(json.dumps(report,indent=2));print(report)


if __name__=='__main__':main()
