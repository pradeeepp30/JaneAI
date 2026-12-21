"""Class-agnostic proposal check. CPU only, resume by image digest."""
import json,time
import numpy as np
import torch
from PIL import Image
from src.models._sam2.build_sam import build_sam2
from src.models._sam2.utils.transforms import SAM2Transforms
from research.phase5d5.regions import OUT,PAIRS,read,checked


@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    net=build_sam2("", "checkpoints/detectivesam/sam2configs/sam2.1_hiera_base_plus.pt")
    prepare=SAM2Transforms(net.image_size,0)
    dest=OUT/"sam.json"
    rows=read(dest) if dest.exists() else {}
    for pair in read(PAIRS).values():
        for role in ("edit","matched_source_control"):
            asset=pair[role];key=asset["sha256"]
            if key in rows:continue
            checked(asset["path"],key)
            im=Image.open(asset["path"]).convert("RGB")
            start=time.perf_counter()
            feats=net.forward_image(prepare(im)[None])["backbone_fpn"]
            last=feats[-1]+net.no_mem_embed.reshape(1,-1,1,1)
            proposals=[]
            for x,y in [(256,256),(768,256),(256,768),(768,768)]:
                points=dict(point_coords=torch.tensor([[[x,y]]],dtype=torch.float32),point_labels=torch.ones((1,1),dtype=torch.int32))
                out=net._forward_sam_heads(last,point_inputs=points,high_res_features=feats[:-1],multimask_output=True)
                mask=torch.nn.functional.interpolate(out[4],size=im.size[::-1],mode="bilinear",align_corners=False)[0,0]>0
                frac=float(mask.float().mean())
                if .02<=frac<=.85:proposals.append(dict(x=x,y=y,fraction=frac))
            rows[key]=dict(proposals=proposals,seconds=time.perf_counter()-start)
            tmp=dest.with_suffix(".tmp");tmp.write_text(json.dumps(rows,indent=2));tmp.replace(dest)
    print(sum(bool(v["proposals"]) for v in rows.values()),len(rows))


if __name__=="__main__":run()
