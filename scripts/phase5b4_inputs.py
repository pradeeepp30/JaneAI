"""Build the bounded development manifest and the CC0 software fixture."""
import io
from pathlib import Path
import requests
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from scripts.phase5b3_maps import OUT as PRIOR, ROOT, checked, read, save, sha

OUT=ROOT/"research/phase5b4/v1"
CACHE=ROOT/"results/phase5b4"
MEDIA=ROOT/"data/phase5b4"


def put(data, suffix):
    key=sha(data)
    path=MEDIA/(key+suffix)
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        temp=path.with_suffix(".tmp")
        temp.write_bytes(data)
        temp.replace(path)
    checked(path,key)
    return path.relative_to(ROOT).as_posix(),key


def png(image):
    buf=io.BytesIO()
    image.save(buf,"PNG")
    return put(buf.getvalue(),".png")


def main():
    old=read(PRIOR/"cases.json")
    selected=[r for r in old if r["cohort"]=="CocoGlide" or r["group"]=="fixture"]
    selected.append(next(r for r in old if r["cohort"]=="IMD2020 mirror"))
    for label in ["0","1"]:
        parent=next(r["parent"] for r in old if r["group"]=="compression" and r["label"]==label)
        selected.extend(r for r in old if r["group"]=="compression" and r["parent"]==parent and
                        r["condition"] in {"original","q50_sub2","q85_sub2"})
    sources={}
    for name in ["camera","brick"]:
        url=f"https://raw.githubusercontent.com/scikit-image/scikit-image/v0.22.0/skimage/data/{name}.png"
        response=requests.get(url,timeout=30)
        response.raise_for_status()
        path,key=put(response.content,".png")
        sources[name]=dict(path=path,sha256=key,url=url,license="CC0",partition="development")
    save(OUT/"acquisition.json",sources)
    a=Image.open(sources["camera"]["path"]).convert("RGB")
    b=Image.open(sources["brick"]["path"]).convert("RGB")
    def add(img,name,mask=None):
        path,key=png(img)
        selected.append(dict(cohort=name,path=path,sha256=key,family="camera-brick",
            group="constructed",condition=name,mask=png(mask)[0] if mask is not None else "",
            label=int(mask is not None),parent=sources["camera"]["sha256"],donor=sources["brick"]["sha256"]))
    add(a,"camera-source")
    add(ImageEnhance.Contrast(a).enhance(1.12),"contrast-1.12")
    add(a.filter(ImageFilter.UnsharpMask(2,100,3)),"unsharp-2-100-3")
    for width in [16,32,64,128]:
        edit=a.copy()
        edit.paste(b.crop((32,32,32+width,32+width)),(117,133))
        mask=np.any(np.asarray(edit)!=np.asarray(a),axis=-1)
        add(edit,"splice-"+str(width),Image.fromarray(mask.astype("uint8")*255))
    for r in selected:
        checked(r["path"],r["sha256"])
        r["mask_sha256"]=sha(Path(r["mask"]).read_bytes()) if r["mask"] else None
        r["split"]="development"
    save(OUT/"cases.json",selected)
    print(len(selected),"study inputs")


if __name__=="__main__":
    main()

