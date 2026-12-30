"""Stop at first mismatch against full native So-Fake leaf trace. No classification."""
import hashlib,inspect,json
from pathlib import Path
import torch
from PIL import Image,ImageOps
from torchvision import transforms
from src.models.fused import RELEASES,sha256_file,PROJECT_ROOT
from src.models._fused.model.model import FUSED

root=Path("/work")
expected=json.loads((root/"native-fused_sofake.json").read_text())
name,checksum=RELEASES["sofake"]
file=PROJECT_ROOT/"checkpoints/fused"/name
assert sha256_file(file)==checksum
ckpt=torch.load(file,map_location="cpu",weights_only=True)
params={k:v for k,v in ckpt["cfg"]["model"].items() if k in inspect.signature(FUSED.__init__).parameters}
params["enable_convnext_branch"]=False
encoder=FUSED(**params).encoder
encoder.load_state_dict({k[8:]:v for k,v in ckpt["state_dict"].items() if k.startswith("encoder.")},strict=True)
encoder.eval().half()
for m in encoder.modules():
    if isinstance(m,(torch.nn.modules.batchnorm._BatchNorm,torch.nn.LayerNorm,torch.nn.GroupNorm)):m.float()
encoder.to("cuda",memory_format=torch.channels_last)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
x=transforms.Compose([transforms.Resize([512,512]),transforms.ToTensor(),
    transforms.Normalize([.485,.456,.406],[.229,.224,.225])])(ImageOps.exif_transpose(Image.open(root/"image")).convert("RGB"))
x=x.unsqueeze(0).to("cuda",memory_format=torch.channels_last)
class Stop(Exception):pass
trace=[]
def save_tensor(label,x):
    z=x.contiguous().cpu().numpy()
    row=[label,str(z.dtype),list(z.shape),hashlib.sha256(z.tobytes()).hexdigest(),torch.is_autocast_enabled()]
    old=expected[len(trace)]
    assert old[:3]==row[:3] and old[-1]==row[-1]
    trace.append(row)
    if row!=old:
        (root/"prefix.json").write_text(json.dumps(dict(index=len(trace)-1,previous=trace[-2:-1],native=old,linux=row)))
        raise Stop
for name,m in encoder.named_modules():
    if not list(m.children()):
        def hook(m,a,y,label="encoder."+name+" "+type(m).__name__):
            for i,t in enumerate(a):
                if torch.is_tensor(t):save_tensor(label+".in/"+str(i),t)
            try:
                if torch.is_tensor(y):save_tensor(label+".out",y)
            except Stop:
                if label=="encoder.blocks3.0.mlp.fc1 Linear":
                    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
                    reduced=torch.nn.functional.linear(a[0],m.weight,m.bias)
                    with torch.autocast("cuda",enabled=False):
                        ref=torch.nn.functional.linear(a[0].float(),m.weight.float(),m.bias.float())
                    result=json.loads((root/"prefix.json").read_text())
                    result["no_reduction"]=hashlib.sha256(reduced.cpu().numpy().tobytes()).hexdigest()
                    result["fp32"]=hashlib.sha256(ref.cpu().numpy().tobytes()).hexdigest()
                    (root/"prefix.json").write_text(json.dumps(result))
                raise
        m.register_forward_hook(hook)
with torch.inference_mode(),torch.autocast("cuda"):
    try:encoder(x)
    except Stop:
        print("First mismatch",len(trace)-1)

