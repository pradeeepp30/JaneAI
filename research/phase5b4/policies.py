"""Fixed mask selection on same-detector scales; cross-detector support is explicit."""
import cv2
import numpy as np


def regions(full,fine,seam,reg,reliability=None,other=None):
    valid=np.isfinite(fine)
    coarse=full>=reg["threshold"]
    fine_mask=valid & (fine>=reg["threshold"])
    n,labels,stats,_=cv2.connectedComponentsWithStats(fine_mask.astype("uint8"),connectivity=8)
    accepted={k:np.zeros(n,bool) for k in ["scale_support","rescue","rescue_no_reliability","rescue_cross_detector"]}
    rows=[]
    for i in range(1,n):
        x,y,w,h,area=map(int,stats[i])
        cut=np.s_[y:y+h,x:x+w]
        pixels=labels[cut]==i
        vals=fine[cut][pixels]
        border=float(seam[cut][pixels].mean())
        overlap=int(coarse[cut][pixels].sum())
        rel=float(reliability[cut][pixels].mean()) if reliability is not None else None
        other_count=int((other[cut][pixels]>=.5).sum()) if other is not None else None
        strong=(reg["fine_min_pixels"]<=area<=reg["fine_max_fraction"]*full.size and
                vals.max()>=reg["fine_peak"] and vals.mean()>=reg["fine_mean"] and border<reg["edge_only_fraction"])
        approved=bool(strong and (rel is None or rel>=reg["fine_reliability"]))
        accepted["scale_support"][i]=overlap>=4 and overlap/area>=.15
        accepted["rescue_no_reliability"][i]=strong
        accepted["rescue"][i]=approved
        accepted["rescue_cross_detector"][i]=approved and other_count is not None and other_count>=4
        rows.append(dict(index=i,bbox=[x,y,x+w,y+h],area=area,peak=float(vals.max()),mean=float(vals.mean()),
                         seam_fraction=border,coarse_overlap=overlap,other_overlap=other_count,
                         reliability=rel,retained={k:bool(v[i]) for k,v in accepted.items()}))
    masks={k:v[labels] for k,v in accepted.items()}
    for k in ["rescue","rescue_no_reliability","rescue_cross_detector"]:
        masks[k]|=coarse
    if other is None:
        masks.pop("rescue_cross_detector")
    return masks,rows


def seam_metrics(mask,truth,seam):
    n,labels=cv2.connectedComponents(mask.astype("uint8"),connectivity=8)
    touched=set(np.unique(labels[mask & seam]))-{0}
    real=set(np.unique(labels[mask & truth]))-{0}
    return dict(false_regions_touching_seam=len(touched-real),components=n-1)

