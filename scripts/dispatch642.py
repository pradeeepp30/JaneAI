"""Standalone fc1 replay on transient native operands. No inference policy change."""
import sys,json,hashlib
import numpy as np
import torch
from torch.nn.functional import linear

with np.load(sys.argv[1]) as saved:
    x,w,b=[torch.from_numpy(saved[k]).cuda() for k in ("x","w","b")]
    expected=saved["actual"]
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
rows={}
with torch.inference_mode():
    for flag in (True,False):
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=flag
        with torch.autocast("cuda"):
            actual=linear(x,w,b)
        torch.cuda.synchronize()
        with torch.autograd.profiler.profile(use_cuda=True) as profile:
            with torch.autocast("cuda"):
                repeat=linear(x,w,b)
        delta=np.abs(actual.cpu().numpy().astype(float)-expected)
        rows[str(flag)]=dict(repeat=torch.equal(actual,repeat),different=int(np.count_nonzero(delta)),
            max=float(delta.max()),mean=float(delta.mean()),
            operators=sorted({e.name for e in profile.function_events if e.name.startswith("aten::")}),
            kernels=sorted({e.name[:240] for e in profile.function_events if e.device_type==torch.autograd.DeviceType.CUDA})[:15])
print(json.dumps(rows))
