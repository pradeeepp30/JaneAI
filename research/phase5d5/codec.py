"""Secondary four-family compression ablation; never infer history from filenames."""
import io,json
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
from research.phase5d5.study import OUT,B,matrix,model,read5b1
from scripts.phase5b2_gpu import transform,sha


def table(q):
    f=io.BytesIO()
    Image.new("L",(8,8)).save(f,"JPEG",quality=q)
    return np.array(Image.open(f).quantization[0])


TABLES=np.stack([table(q) for q in range(1,101)])


def evidence(raw):
    im=Image.open(io.BytesIO(raw))
    if im.format!="JPEG":return [0.,0.]
    q=int(np.abs(TABLES-im.quantization[0]).sum(axis=1).argmin()+1)
    pixels=np.asarray(im.convert("L"),np.float32)-128
    h,w=pixels.shape
    blocks=pixels[:h//8*8,:w//8*8].reshape(h//8,8,w//8,8).transpose(0,2,1,3).reshape(-1,8,8)
    basis=cv2.dct(np.eye(8,dtype=np.float32),flags=cv2.DCT_ROWS).T
    coeff=(basis@blocks@basis.T)[:,0,1]
    bins=np.rint(coeff/im.quantization[0][1]).astype(int)
    hist=np.histogram(bins,bins=np.arange(-16.5,17))[0]
    ripple=np.abs(np.diff(hist,2)).sum()/max(hist.sum(),1)
    return [q,float(ripple)]


def run():
    rawrows=read5b1("controls.json")["rows"]
    src={r["sha256"]:r for r in rawrows if r["arm"]=="native"}
    tables=[json.loads((B/(k+".json")).read_text()) for k in ["trufor","fused_sofake"]]
    data=[]
    for r in json.loads((B/"gpu-manifest.json").read_text())["cases"]:
        raw=transform(Path(src[r["parent"]]["path"]).read_bytes(),r["side"],r["quality"],r["subsampling"] or 0,r["condition"].endswith("-1"))
        if sha(raw)!=r["sha256"]:raise ValueError("Variant changed")
        a,b=[t[r["sha256"]]["score"] for t in tables]
        j=int(r["format"]=="JPEG")
        data.append([r["family"],r["condition"],int(r["role"]=="edit"),a,b,j,a*j,b*j,*evidence(raw),r["side"]])
    df=pd.DataFrame(data,columns="family arm y trufor fused jpeg tj fj estimated_q ac_ripple side".split())
    for name,stop in [("reference",8),("codec",11)]:
        x=df.iloc[:,3:stop].values
        for fam in df.family.unique():
            tr=df.family!=fam
            s=model().fit(x[tr],df.y[tr]).predict_proba(x)[:,1]
            df.loc[~tr,name]=s[~tr]
            df.loc[~tr,name+"_flag"]=s[~tr]>s[tr&(df.y==0)].max()
    df.to_csv(OUT/"codec.csv",index=False)
    print(df.groupby("y")[["reference_flag","codec_flag"]].mean())


if __name__=="__main__":run()
