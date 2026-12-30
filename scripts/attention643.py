"""Replay only the first SAM attention, checking both ends against the detector trace."""
import json, sys, hashlib
from pathlib import Path
import numpy as np
import torch
from PIL import Image

root=Path(sys.argv[1])
side=sys.argv[2]
trace=json.loads((root/f"{side}-sota_top.json").read_text())
if side=="native":
    from src.models.detectivesam import DetectiveSAM
    class Captured(Exception):pass
    detector=DetectiveSAM()
    attn=detector.model.get_submodule("encoder.trunk.blocks.0.attn")
    def capture(m,a,out):
        assert attn.q_pool is None
        np.save(root/"qkv.npy",out.detach().cpu().numpy())
        (root/"heads").write_text(str(attn.num_heads))
        raise Captured
    attn.qkv.register_forward_hook(capture)
    try:detector.predict(Image.open(root/"image"))
    except Captured:pass
    detector.offload()

def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
raw=np.load(root/"qkv.npy")
assert digest(raw)==trace[5][3]
b,h,w,_=raw.shape
q,k,v=[t.transpose(1,2) for t in torch.from_numpy(raw).cuda().reshape(b,h*w,3,int((root/"heads").read_text()),-1).unbind(2)]
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
rows={}
with torch.inference_mode(),torch.autocast("cuda"):
    for policy,flags in dict(default=(True,True,True),efficient=(False,False,True),math=(False,True,False)).items():
        with torch.backends.cuda.sdp_kernel(*flags):
            with torch.autograd.profiler.profile() as prof:
                x=torch.nn.functional.scaled_dot_product_attention(q,k,v)
            y=x.transpose(1,2).reshape(b,h,w,-1).cpu().numpy()
            rows[policy]=dict(ops=sorted({e.name for e in prof.function_events if "attention" in e.name}),
                              digest=digest(y),matches_trace=digest(y)==trace[6][3])
            np.save(root/f"{side}-{policy}.npy",y)
assert rows["default"]["matches_trace"]
(root/f"{side}-attention.json").write_text(json.dumps(rows))
