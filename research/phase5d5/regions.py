"""CPU semantic selection using pre-existing native tiles. Never uses edit masks for selection."""
import json
import time
import numpy as np
import torch
from PIL import Image
from transformers import SegformerForSemanticSegmentation,SegformerImageProcessor
from research.phase5d5.study import OUT
from scripts.phase5b4_score import arrays,restore,read,checked
from research.phase5d2.study import PAIRS
from pathlib import Path


def run():
    torch.set_num_threads(4)
    path="results/phase5d5/semantic"
    model=SegformerForSemanticSegmentation.from_pretrained(path,local_files_only=True).eval()
    processor=SegformerImageProcessor.from_pretrained(path,local_files_only=True)
    logs=list(read(Path("research/phase5b4/v1/trufor-index.json")).values())
    full=read(Path("research/phase5b3/v1/trufor-maps.json"))
    rows=[]
    for family,group in read(PAIRS).items():
        for role in ["matched_source_control","edit"]:
            asset=group[role];key=asset["sha256"]
            checked(asset["path"],key)
            im=Image.open(asset["path"]).convert("RGB")
            start=time.perf_counter()
            with torch.inference_mode():
                out=model(**processor(images=im,return_tensors="pt"))
                seg=processor.post_process_semantic_segmentation(out,target_sizes=[im.size[::-1]])[0].numpy()
            elapsed=time.perf_counter()-start
            tiles=[r for r in logs if r["key"]==key and r["scale"]=="tiles"]
            base=full.get(key) or next(r for r in logs if r["key"]==key and r["scale"]=="full")
            native=restore(arrays(base)["anomaly"],im.size)
            row=dict(key=key,family=family,role=role,seconds=elapsed,full_p99=float(np.quantile(native,.99)),supported=False)
            candidates=[]
            for tile in tiles:
                x,y,r,b=tile["box"]
                core=seg[y+24:b-24,x+24:r-24]
                ids,counts=np.unique(core,return_counts=True)
                if len(ids)>=2 and counts.max()/core.size<.95:
                    candidates.append((1-(counts/core.size@ (counts/core.size)),tile,ids))
            if candidates:
                _,tile,ids=max(candidates,key=lambda t:t[0])
                x,y,r,b=tile["box"]
                patch=restore(arrays(tile)["anomaly"],(r-x,b-y))[24:-24,24:-24]
                core=native[y+24:b-24,x+24:r-24]
                row.update(supported=True,box=tile["box"],classes=[model.config.id2label[int(i)] for i in ids],
                           patch_p99=float(np.quantile(patch,.99)),full_core_p99=float(np.quantile(core,.99)),
                           coverage=patch.size/native.size)
            rows.append(row)
    (OUT/"regions.json").write_text(json.dumps(rows,indent=2))
    print(sum(r["supported"] for r in rows),len(rows))


if __name__=="__main__":run()
