"""Expanded native-coordinate registration controls using consumed, authorized sources."""
import hashlib
import json
import time
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
from src.data.investigation import align
from research.phase5d2.registration import WEIGHT,validate
from scripts.phase5b3_maps import checked

OUT=Path("research/phase5d3/v1")


def error_px(matrix, forward, size):
    """Mean transfer error on visible points in the original source pixel grid."""
    w,h=size
    points=np.array([(x,y) for x in np.linspace(0,w-1,17) for y in np.linspace(0,h-1,17)],np.float64)
    warped=cv2.transform(points[None],forward)[0]
    valid=((warped>=0)&(warped<[w,h])).all(axis=1)
    mat=np.asarray(matrix)
    if mat.shape==(2,3): mat=np.vstack([mat,[0,0,1]])
    recovered=cv2.perspectiveTransform(warped[valid][None],mat)[0]
    return float(np.linalg.norm(recovered-points[valid],axis=1).mean())


def run():
    if hashlib.sha256(WEIGHT.read_bytes()).hexdigest()!="228994cea8c010146fa2aef933baa3ffaa4bcdc522bc8aa560087fcff8134526": raise ValueError("Unpinned matcher")
    opts=ort.SessionOptions();opts.intra_op_num_threads=2
    net=ort.InferenceSession(str(WEIGHT),opts,providers=["CPUExecutionProvider"])
    pairs=json.loads(Path("research/phase5d1/v1/development-pairs.json").read_text())
    imgs=[]
    for fam,p in sorted(pairs.items()):
        a=p["matched_source_control"];checked(a["path"],a["sha256"])
        imgs.append((fam,np.array(Image.open(a["path"]).convert("RGB"))))
    dest=OUT/"alignment.json"
    rows=json.loads(dest.read_text()) if dest.exists() else []
    for i,(fam,a) in enumerate(imgs):
        h,w=a.shape[:2]
        for angle,factor,aspect in [(8,.92,1.),(-14,1.18,.9),(0,1.,1.)]:
            M=cv2.getRotationMatrix2D((w/2,h/2),angle,factor);M[0]*=aspect;M[:,2]+=[9,-6]
            neg=angle==0
            b=imgs[(i+1)%len(imgs)][1] if neg else cv2.warpAffine(a,M,(w,h))
            for method in ("orb","lightglue"):
                if any((r["family"],r["angle"],r["method"])==(fam,angle,method) for r in rows):continue
                start=time.perf_counter()
                if method=="orb": r=align(a,b)[2]
                else:
                    t=np.stack([cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in [b,a]])[:,None].astype(np.float32)/255
                    kp,m,_=net.run(None,{"images":t});r=validate(a,b,kp[0,m[:,1]],kp[1,m[:,2]])
                accepted=r["status"] in ("aligned","accepted","identical")
                rows.append(dict(family=fam,other=imgs[(i+1)%len(imgs)][0] if neg else fam,angle=angle,method=method,
                                 unrelated=neg,accepted=accepted,seconds=time.perf_counter()-start,
                                 native_error_px=error_px(r["matrix"],M,(w,h)) if accepted and not neg else None))
                tmp=dest.with_suffix(".tmp");tmp.write_text(json.dumps(rows,indent=2));tmp.replace(dest)


if __name__=="__main__":run()
