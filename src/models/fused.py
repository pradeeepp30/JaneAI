"""Strict, pinned FUSED detector + localizer with FP16 weights for a 4 GB GPU."""
from __future__ import annotations
import hashlib
import inspect
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from torchvision import transforms
from src.models.registry import PROJECT_ROOT
from src.utils.labels import resolve_label_mapping

RELEASES={
    'opensdi':('fused_opensdi.pth','7e527d49080a773641cf96915b4b3fa12d571c5b87f35c527f13ab82f148364c'),
    'sofake':('fused_sofake.pth','0f9273ba9d48b1a6de0d2b602c7a26cdd3624967f465ff0683668ef9c4359ad3'),
}
SEMANTIC_SHA='1ddf6dbc7f0753fc4dfec5db5fa474acfd1ac6f67f466d6a976780c30b3a1b23'


def sha256_file(path:Path)->str:
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        while chunk:=stream.read(8*1024*1024):digest.update(chunk)
    return digest.hexdigest()


class FusedDetector:
    def __init__(self,variant:str='sofake',device:str='cuda'):
        from src.models._fused.model.model import FUSED
        import yaml
        self.variant,self.device=variant,torch.device(device)
        self.metadata=json.loads((PROJECT_ROOT/'config/model_configs/fused.json').read_text())
        labels=yaml.safe_load((PROJECT_ROOT/'config/models.yaml').read_text())['local_edits']
        self.mapping=resolve_label_mapping(self.metadata['id2label'],labels['fake_labels'],labels['real_labels'])
        root=PROJECT_ROOT/'checkpoints/fused'
        filename,self.weights_sha256=RELEASES[variant]
        for path,expected in [(root/filename,self.weights_sha256),(root/'model.safetensors',SEMANTIC_SHA)]:
            if sha256_file(path)!=expected:raise ValueError(f'FUSED release checksum differs: {path.name}')
        checkpoint=torch.load(root/filename,map_location='cpu',weights_only=True)
        accepted=set(inspect.signature(FUSED.__init__).parameters)
        kwargs={k:v for k,v in checkpoint['cfg']['model'].items() if k in accepted}
        if kwargs.get('pretrained_path') is not None:raise ValueError('Unexpected pretrained path in release')
        self.model=FUSED(**kwargs)
        semantic=load_file(str(root/'model.safetensors'))
        expected=set(self.model.convnext.state_dict())
        extras=set(semantic)-expected
        if any(not k.startswith('head.fc.') for k in extras):raise ValueError(f'Unexpected ConvNeXt release keys: {extras}')
        self.model.convnext.load_state_dict({k:v for k,v in semantic.items() if k in expected},strict=True)
        del semantic
        task=checkpoint['state_dict']
        result=self.model.load_state_dict(task,strict=False)
        # Official loader ignores extra legacy tensors. Permit only the exact
        # four obsolete fields observed in the pinned release; all live task
        # parameters must be present. ConvNeXt was already loaded strictly.
        legacy={'dinov2_mean','dinov2_std','seg_bridge.weight','seg_bridge.bias'}
        if set(result.unexpected_keys)-legacy or any(not k.startswith('convnext.') for k in result.missing_keys):
            raise ValueError(f'Incomplete FUSED task checkpoint: {result}')
        del checkpoint,task
        self.model.eval().half()
        # Preserve native AMP normalization in float32. In particular the first
        # SparseViT BatchNorm receives float32 input before any autocast conv.
        for module in self.model.modules():
            if isinstance(module,(torch.nn.modules.batchnorm._BatchNorm,torch.nn.LayerNorm,torch.nn.GroupNorm)):
                module.float()
        self.memory_format=torch.channels_last if variant=='sofake' else torch.contiguous_format
        self.model.to(memory_format=self.memory_format)
        self.transform=transforms.Compose([transforms.Resize([512,512]),transforms.ToTensor(),
            transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

    @torch.inference_mode()
    def predict(self,image:Image.Image)->dict:
        if min(image.size)<64:raise ValueError('FUSED needs both image sides >=64 pixels')
        original=image.size
        x=self.transform(image.convert('RGB')).unsqueeze(0).to(self.device,memory_format=self.memory_format)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        self.model.to(self.device)
        with torch.autocast(self.device.type,enabled=self.device.type=='cuda',dtype=torch.float16):
            result=self.model(x if self.device.type=='cuda' else x.half())
        probabilities=result['cls_logits'].float().softmax(-1)
        score=probabilities[:,list(self.mapping.fake_indices)].sum().item()
        anomaly=result['logits'].float().sigmoid()[0,0]
        if int(self.metadata['mask_positive_index']) not in self.mapping.fake_indices:anomaly=1-anomaly
        if not torch.isfinite(anomaly).all() or not np.isfinite(score):raise ValueError('FUSED returned non-finite evidence')
        return {'score':float(score),'anomaly':anomaly.cpu().numpy(),'original_size':list(original),'analyzed_size':[512,512],
                'resized':original!=(512,512),'variant':self.variant}

    def offload(self)->None:
        self.model.cpu()
        if self.device.type=='cuda':torch.cuda.empty_cache()
