"""CPU-only public-source intake. Cache bounded responses and pin their contents."""
import hashlib
import json
import re
from pathlib import Path
import requests
from research.phase5b7.evidence import ROOT,sha,read
from research.phase5b7.intake import REPO

OUT=Path(__file__).parent/"v1"
DATA=ROOT/"data/phase5c1"
TARGET={135561,173008}
S3="https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip"
PIXLS="https://raw.pixls.us/json/getrepository.php"


def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(path)


def fetch(name,url,cap,expected=None,span=None):
    path=(DATA/name).resolve()
    if not path.is_relative_to(DATA.resolve()):
        raise ValueError("acquisition path escapes staging")
    path.parent.mkdir(parents=True,exist_ok=True)
    receipt=path.with_suffix(path.suffix+".receipt")
    if path.exists() and receipt.exists():
        old=read(receipt)
        if old["url"]!=url or old["span"]!=(list(span) if span else None) or old["sha256"]!=sha(path) or (expected and old["sha256"]!=expected):
            raise ValueError("cached source mismatch: "+name)
        return path
    headers={"X-Requested-With":"XMLHttpRequest"}
    if span:headers["Range"]=f"bytes={span[0]}-{span[1]}"
    tmp=path.with_suffix(path.suffix+".partial")
    with requests.get(url,headers=headers,timeout=(15,45),stream=True) as r:
        r.raise_for_status()
        if span and (r.status_code!=206 or not r.headers.get("Content-Range","").startswith(f"bytes {span[0]}-{span[1]}/")):
            raise ValueError("range identity mismatch")
        with tmp.open("wb") as f:
            for chunk in r.iter_content(131072):
                if f.tell()+len(chunk)>cap:raise ValueError("bounded file exceeds cap")
                f.write(chunk)
        if span and tmp.stat().st_size!=span[1]-span[0]+1:raise ValueError("truncated range")
        d=sha(tmp)
        if expected and d!=expected:raise ValueError("publisher SHA mismatch")
        tmp.replace(path)
        save(receipt,dict(url=url,span=span,sha256=d,etag=r.headers.get("ETag"),last_modified=r.headers.get("Last-Modified")))
    return path


def cameras():
    catalog=fetch("camera/catalog.json",PIXLS,15*1024**2)
    selected=[]; attempted=[];makes=set()
    for row in read(catalog)["data"]:
        make,model=row[:2]
        if make in makes or "creativecommons.org/publicdomain/zero/1.0/" not in row[5]:continue
        u=re.search("href='([^']+)'",row[7]); h=re.search(r"([0-9a-f]{64})",row[7]); mb=re.search(r"\(([\d.]+)MB\)",row[7])
        if not (u and h and mb) or float(mb[1])>12 or not u[1].startswith("https://raw.pixls.us/getfile.php/"):continue
        expected=h[1];url=u[1]
        try:
            p=fetch("camera/"+expected+Path(url).suffix,url,16*1024**2,expected)
            exif_url=re.search("href='([^']+)'",row[8])[1]
            exif=fetch("camera/"+expected+".txt",exif_url,512*1024)
        except (requests.RequestException,ValueError,OSError) as e:
            attempted.append(dict(url=url,error=str(e)))
            if len(attempted)>=8:break
            continue
        selected.append(dict(path=p.relative_to(ROOT).as_posix(),sha256=expected,make=make,model=model,
            source_url=url,license="CC0-1.0",license_url="https://creativecommons.org/publicdomain/zero/1.0/",
            upstream_row=row,catalog_sha256=sha(catalog),exif_path=exif.relative_to(ROOT).as_posix(),exif_sha256=sha(exif)))
        makes.add(make)
        if len(selected)==4:break
    save(OUT/"camera-intake.json",dict(assets=selected,errors=attempted))
    print("camera negatives staged",len(selected),flush=True)


def restore():
    """Recover the pinned public transfer cache, including original range boundaries."""
    manifest=OUT/"transfers.json"
    key=manifest.relative_to(ROOT).as_posix()
    if sha(manifest)!=read(OUT/"integrity.json")[key]:
        raise ValueError("untrusted transfer manifest")
    for name,r in read(manifest).items():
        relative=Path(name).relative_to(DATA.relative_to(ROOT))
        fetch(relative.as_posix(),r["url"],r["bytes"],r["sha256"],r["span"])


if __name__=="__main__":
    import sys
    {"cameras":cameras,"restore":restore}[sys.argv[1]]()
