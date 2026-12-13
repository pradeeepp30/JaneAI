"""Research geometry in oriented source coordinates. Boxes have exclusive right/bottom edges."""
import cv2
import numpy as np


def windows(size, side, overlap, limit=36):
    if min(size) < 1 or side < 1 or not 0 <= overlap < 1 or limit < 1:
        raise ValueError("Invalid geometry")
    step = max(1, round(side * (1-overlap)))
    def axis(length):
        last = max(0, length-side)
        return list(range(0,last,step)) + [last]
    xs, ys = map(axis,size)
    if len(xs)*len(ys)>limit:
        raise ValueError("Tile budget exceeded")
    w,h=size
    return [(x,y,min(w,x+side),min(h,y+side)) for y in ys for x in xs]


def restore(field, size):
    arr=np.asarray(field, np.float32)
    if arr.ndim!=2 or not arr.size or not np.isfinite(arr).all() or arr.min()<0 or arr.max()>1:
        raise ValueError("Invalid native response")
    return cv2.resize(arr, tuple(size), interpolation=cv2.INTER_LINEAR)


def mosaic(size, tiles, method="hann"):
    if method not in {"hann","uniform","maximum"}:
        raise ValueError("Unknown aggregation")
    w,h=size
    num=np.zeros((h,w),np.float64)
    den=np.zeros_like(num)
    count=np.zeros((h,w),np.uint16)
    seam=np.zeros((h,w),bool)
    for (x,y,r,b),field in tiles:
        if not (0<=x<r<=w and 0<=y<b<=h):
            raise ValueError("Invalid source box")
        sub=np.s_[y:b,x:r]
        value=restore(field,(r-x,b-y))
        weight=np.maximum(.05,np.outer(np.hanning(b-y),np.hanning(r-x))) if method=="hann" else 1.
        if method=="maximum":
            np.maximum(num[sub],value,out=num[sub])
        else:
            num[sub]+=value*weight
        den[sub]+=weight
        count[sub]+=1
        for edge in (x,r):
            if 0<edge<w:
                seam[y:b,max(0,edge-4):min(w,edge+4)]=True
        for edge in (y,b):
            if 0<edge<h:
                seam[max(0,edge-4):min(h,edge+4),x:r]=True
    valid=count>0
    result=np.full((h,w),np.nan,np.float32)
    result[valid]=num[valid] if method=="maximum" else num[valid]/den[valid]
    return result,count,seam


def focused(boxes, coarse):
    """Rank using only a measured coarse response; row-major order breaks ties."""
    return max(range(len(boxes)),key=lambda i:box_mean(boxes[i],coarse))


def box_mean(box,field):
    x,y,r,b=box
    return float(field[y:b,x:r].mean())

