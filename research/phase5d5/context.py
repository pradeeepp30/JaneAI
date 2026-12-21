"""Hold out whole families. Fuse native map statistics with padded tile evidence."""
import json
import numpy as np
from PIL import Image
import torch
from transformers import SegformerForSemanticSegmentation,SegformerImageProcessor
from research.phase5d5.regions import OUT,PAIRS,read,checked
from research.phase5d5.study import model,measure


def main():
    torch.set_num_threads(4)
    path="results/phase5d5/human"
    net=SegformerForSemanticSegmentation.from_pretrained(path,local_files_only=True).eval()
    processor=SegformerImageProcessor.from_pretrained(path,local_files_only=True)
    rows=read(OUT/"regions.json")
    sam=read(OUT/"sam.json")
    pairs=read(PAIRS)
    x=[]
    for row in rows:
        asset=pairs[row["family"]][row["role"]]
        checked(asset["path"],row["key"])
        im=Image.open(asset["path"]).convert("RGB")
        with torch.inference_mode():
            out=net(**processor(images=im,return_tensors="pt"))
            seg=processor.post_process_semantic_segmentation(out,target_sizes=[im.size[::-1]])[0].numpy()
        classes,count=np.unique(seg,return_counts=True)
        row["human_proposals"]=[net.config.id2label[int(k)] for k,n in zip(classes,count) if k and n>=.02*seg.size]
        row["sam_available"]=bool(sam[row["key"]]["proposals"])
        # Only forensic values enter the learner. Unsupported patches have zero incremental contrast.
        contrast=row["patch_p99"]-row["full_core_p99"] if row["supported"] else 0.
        x.append([row["full_p99"],contrast])
    x=np.array(x)
    y=np.array([r["role"]=="edit" for r in rows])
    g=np.array([r["family"] for r in rows])
    for n in (1,2):
        pred=np.zeros(len(y))
        for f in sorted(set(g)):
            tr=g!=f
            pred[~tr]=model().fit(x[tr,:n],y[tr]).predict_proba(x[~tr,:n])[:,1]
        for r,v in zip(rows,pred):r["full_only" if n==1 else "with_context"]=float(v)
        print(n,measure(y,pred,pred>.5))
    (OUT/"context.json").write_text(json.dumps(rows,indent=2))
    print("human proposal support",sum(bool(r["human_proposals"]) for r in rows))


if __name__=="__main__":main()
