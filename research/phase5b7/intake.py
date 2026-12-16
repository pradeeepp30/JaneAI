"""Bounded training-only intake from the publisher. Never extract archive paths to disk."""
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path
import requests
import pandas as pd
from PIL import Image
from src.data.fingerprints import perceptual_hash
from research.phase5b6.study import BASE, pinned, read, sha

OUT=Path(__file__).parent/"v1"
DEST=BASE/"data/phase5b7-intake"
REV="fc5c557bd1a2d49a5dabc3676a54cfc44798f4ea"
REPO=f"https://raw.githubusercontent.com/IDLabMedia/tgif-dataset/{REV}/"
SHARE="https://cloud.ilabt.imec.be/public.php/dav/files/xEeAzrY7ES9KA8o/"
LIMIT=12*1024**2


def fetch(url,path,limit,partial=False):
    if path.exists():
        return path.read_bytes()
    headers={"Range":f"bytes=0-{limit-1}"} if partial else {}
    with requests.get(url,headers=headers,timeout=(15,45),stream=True) as r:
        r.raise_for_status()
        data=bytearray()
        for chunk in r.iter_content(65536):
            data.extend(chunk)
            if partial and len(data)>=limit:
                break
            if len(data)>limit:
                raise ValueError("download limit exceeded")
    path.write_bytes(bytes(data[:limit]))
    return path.read_bytes()


def main():
    DEST.mkdir(exist_ok=True)
    meta={}
    for name in ("orig_training","sd2_training"):
        path=DEST/(name+".csv")
        fetch(REPO+"metadata/"+path.name,path,3*1024**2)
        meta[name]=dict(sha256=sha(path),source=REPO+"metadata/"+path.name,
                        rows=len(pd.read_csv(path)),path=path.relative_to(BASE).as_posix())
    prior=(read(pinned("phase5b1","controls.json"))["rows"]+read(pinned("phase5b3","cases.json"))
           +read(pinned("phase5b4","cases.json"))+read(pinned("phase5b5","admission.json"))
           +read(BASE/"research/phase5b6/v1/intake.json"))
    history={}
    for row in prior:
        if row["sha256"] not in history:
            with Image.open(BASE/row["path"]) as im:
                history[row["sha256"]]=int(perceptual_hash(im),16)
    groups={r.get("family","") for r in prior}
    seen={int(m.group(1)) for family in groups if (m:=re.fullmatch(r"(?:coco|cocoglide):(\d+)",family))}
    catalog=pd.read_csv(DEST/"orig_training.csv")
    assets=[]; failures=[]
    for category in ("orig","sd2-sp","masks"):
        url=SHARE+f"{category}/{category}_training.tar.gz"
        try:
            raw=fetch(url,DEST/(category+".prefix"),LIMIT,True)
            with tarfile.open(fileobj=io.BytesIO(raw),mode="r|gz") as archive:
                count=0
                for entry in archive:
                    name=Path(entry.name).name
                    m=re.fullmatch(r"(\d+)_(.*)\.png",name)
                    if not entry.isfile() or not m or entry.size>5*1024**2:
                        continue
                    data=archive.extractfile(entry).read()
                    key=hashlib.sha256(data).hexdigest()
                    with Image.open(io.BytesIO(data)) as im:
                        size=im.size
                        ph=int(perceptual_hash(im),16)
                    path=DEST/(key+".png")
                    path.write_bytes(data)
                    source=int(m.group(1))
                    assets.append(dict(source_id=source,category=category,member=entry.name,archive=url,
                                       key=key,size=size,path=path.relative_to(BASE).as_posix(),phash=f"{ph:016x}",
                                       catalog_match=bool((catalog.image_id==source).any()),prior_id=source in seen,
                                       prior_hash_candidates=[k for k,v in history.items() if k==key or (v^ph).bit_count()<=6]))
                    count+=1
                    if count==8:break
        except (requests.RequestException,tarfile.TarError,EOFError,OSError) as e:
            failures.append(dict(category=category,error=str(e)))
    # The mask archive is small per member. Look up actual edit masks by publisher filename.
    pairs=[]
    required={Path(a["member"]).name.rsplit("_sd2_",1)[0] for a in assets if a["category"]=="sd2-sp"}
    masks={}
    try:
        with tarfile.open(DEST/"masks.prefix",mode="r|gz") as archive:
            for entry in archive:
                name=Path(entry.name).name
                if name not in required or not entry.isfile() or entry.size>5*1024**2:
                    continue
                data=archive.extractfile(entry).read()
                digest=hashlib.sha256(data).hexdigest()
                (DEST/(digest+".png")).write_bytes(data)
                with Image.open(io.BytesIO(data)) as im:
                    masks[name]=(digest,im.size,entry.name)
                if required==set(masks):break
    except (EOFError,tarfile.TarError):
        pass
    for edit in (a for a in assets if a["category"]=="sd2-sp"):
        name=Path(edit["member"]).name.rsplit("_sd2_",1)[0]
        if name in masks:
            digest,size,member=masks[name]
            pairs.append(dict(edit=edit["key"],mask=digest,mask_member=member,source_id=edit["source_id"],
                              same_dimensions=tuple(edit["size"])==size,mask_size=size))
    result=dict(source_revision=REV,publisher="IDLabMedia TGIF",publisher_license="CC BY-SA 4.0",
                catalog=meta,known_source_families=len(seen),prior_hashes=len(history),
                training_catalog_families=int(catalog.image_id.nunique()),
                catalog_known_id_overlaps=sorted(set(map(int,catalog.image_id))&seen),
                assets=assets,edit_mask_links=pairs,bounded_read_errors=failures,partition="quarantine",admitted=0,
                blockers=["per-original attribution and camera lineage","aligned image/mask review",
                          "donor-connected grouping and upstream training overlap","independent role allocation"])
    (OUT/"intake.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(len(assets),"quarantined assets;",result["training_catalog_families"],"training source IDs;",len(failures),"bounded read stops")


if __name__=="__main__":
    main()
