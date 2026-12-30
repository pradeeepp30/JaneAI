"""CPU diagnostic registration in a common 320-square comparison coordinate system."""
import hashlib
import json
from pathlib import Path
import sys
import time
import cv2
import numpy as np
import torch
from PIL import Image
from facenet_pytorch import MTCNN
from src.data.investigation import open_image,align

OUT=Path("research/phase5d2/v1")
WEIGHT=Path("results/phase5d2/superpoint_lightglue_pipeline.onnx")


def validate(a,b,P,Q,face=False):
    P,Q=np.asarray(P,np.float32),np.asarray(Q,np.float32)
    if len(P)<(5 if face else 12):
        return dict(status="rejected",matches=len(P))
    M,inliers=cv2.estimateAffine2D(P,Q,method=cv2.RANSAC,ransacReprojThreshold=2.5)
    if M is None: return dict(status="rejected")
    ok=inliers.ravel().astype(bool)
    area=cv2.contourArea(cv2.convexHull(Q[ok].astype("float32")))/a.shape[0]/a.shape[1]
    warped=cv2.warpAffine(b,M,a.shape[1::-1])
    mask=cv2.warpAffine(np.ones(b.shape[:2],np.uint8),M,a.shape[1::-1])>0
    # Require actual local texture agreement across distributed overlapping cells.
    good=0
    for ys in np.array_split(np.arange(a.shape[0]),4):
        for xs in np.array_split(np.arange(a.shape[1]),4):
            ix=np.ix_(ys,xs);m=mask[ix]
            if m.mean()<.6: continue
            u=a[ix][m].mean(axis=1);v=warped[ix][m].mean(axis=1)
            if min(u.std(),v.std())>8 and np.corrcoef(u,v)[0,1]>.8: good+=1
    accepted=(ok.sum()>=(5 if face else 12) and ok.mean()>=.5 and area>=(.006 if face else .04)
              and mask.mean()>=.3 and good>=5 and np.linalg.det(M[:,:2])>0)
    return dict(status="accepted" if accepted else "rejected",matches=len(P),inliers=int(ok.sum()),support=area,
                overlap=mask.mean(),corroborating_cells=good,matrix=M.tolist())


def main(paths):
    torch.set_num_threads(2)
    images=[open_image(p.read_bytes()) for p in paths]
    hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    case=json.loads(Path("research/phase5d1/v1/reference-comparison.json").read_text())
    if hashes!=[case[k]["sha256"] for k in ["edited","reference"]]: raise ValueError("Unexpected pair")
    a,b=[np.array(im.resize((320,320),Image.Resampling.LANCZOS)) for im in images]
    M=cv2.getRotationMatrix2D((160,160),9,.93);M[0]*=1.12;M[0,2]-=23
    control=cv2.warpAffine(a,M,(320,320))
    face=MTCNN(keep_all=True,device="cpu")
    session=None
    if WEIGHT.exists():
        if hashlib.sha256(WEIGHT.read_bytes()).hexdigest()!="228994cea8c010146fa2aef933baa3ffaa4bcdc522bc8aa560087fcff8134526": raise ValueError("Unexpected ONNX checkpoint")
        import onnxruntime as ort
        opts=ort.SessionOptions();opts.intra_op_num_threads=2
        session=ort.InferenceSession(str(WEIGHT),opts,providers=["CPUExecutionProvider"])
    rows=[]
    for tag,c in [("known affine crop",control),("unverified reference",b)]:
        for method in ["ORB","landmarks","superpoint_lightglue"]:
            start=time.perf_counter()
            if method=="ORB": rec=align(a,c)[2]
            elif method=="landmarks":
                marks=[face.detect(Image.fromarray(v),landmarks=True)[2] for v in (c,a)]
                rec=validate(a,c,*[m[0] for m in marks],face=True) if all(m is not None and len(m)==1 for m in marks) else dict(status="unsupported")
            elif session:
                tensor=np.stack([cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in (c,a)])[:,None].astype(np.float32)/255
                kp,match,*_=session.run(None,{session.get_inputs()[0].name:tensor})
                rec=validate(a,c,kp[0,match[:,1]].astype("float32"),kp[1,match[:,2]].astype("float32"))
            else: rec=dict(status="unavailable")
            rows.append({**rec,"case":tag,"method":method,"seconds":time.perf_counter()-start})
            (OUT/"registration.json").write_text(json.dumps(rows,indent=2))
    print([(r["case"],r["method"],r["status"]) for r in rows])


if __name__=="__main__": main(list(map(Path,sys.argv[1:])))


