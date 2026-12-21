"""Bounded training-only expansion, using the Stage 1 hash-checked transfer cache."""
import io
import json
import re
import struct
import tarfile
import zipfile
import zlib
from hashlib import sha256
from pathlib import Path

import pyarrow.parquet as pq

from research.phase5c.stage1.acquire import DATA, ROOT, S3, fetch, read, save, sha
from research.phase5c.stage1.archives import RangeReader

OUT = Path(__file__).parent / "v1"
BASE = DATA / "expansion"
CM = "9d77efb01a19f6746422049bb2474e0f11a6677e"
MB = "6c254560879df7851233ea0fd2ae2a62764d0ef2"
HF = "https://huggingface.co/datasets/"
CM_URL = f"{HF}harshitajainn/coco-cmfd/resolve/{CM}/wds/by/cmfd-train-0000.tar"
MB_URL = f"{HF}osunlp/MagicBrush/resolve/{MB}/data/train-00000-of-00051-9fd9f23e2b1cb397.parquet"


def photo_catalog():
    """Read only image/rights tables in the previously verified COCO annotation cache."""
    with zipfile.ZipFile(RangeReader(S3,252907541,"coco/zip")) as archive:
        val = json.loads(archive.read("annotations/instances_val2017.json"))
    data = b"".join((DATA/"coco"/f"train-{i*1048576}.bin").read_bytes() for i in range(5))
    n,e = struct.unpack_from("<HH",data,26)
    if data[30:30+n] != b"annotations/instances_train2017.json":
        raise ValueError("unexpected COCO member")
    prefix = zlib.decompressobj(-15).decompress(data[30+n+e:],64*1024**2).decode(errors="ignore")
    train,_ = json.JSONDecoder().raw_decode(prefix.split('"images":',1)[1].lstrip())
    return {r["id"]:r for r in val["images"]+train}, {r["id"]:r for r in val["licenses"]}


def keep(content):
    digest = sha256(content).hexdigest()
    path = BASE/"members"/digest
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():path.write_bytes(content)
    if sha(path)!=digest:raise ValueError("stored media mismatch")
    return dict(path=path.relative_to(ROOT).as_posix(),sha256=digest)


def source(photo):
    name = photo["file_name"]
    split = photo["coco_url"].split("/")[-2]
    if split not in {"train2017","val2017"} or not re.fullmatch(r"\d{12}\.jpg",name):
        raise ValueError("unexpected public COCO source")
    p=fetch("expansion/coco/"+name,"https://s3.amazonaws.com/images.cocodataset.org/"+split+"/"+name,2*1024**2)
    return dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p))


def traditional(photos,licenses):
    p=fetch("expansion/cm.tar.prefix",CM_URL,8*1024**2,span=(0,8*1024**2-1))
    records=[]
    pending={}
    with tarfile.open(p,"r:") as tar:
        for member in tar:
            if member.offset_data+member.size>p.stat().st_size:break
            key,ext=member.name.split(".",1)
            if ext in {"png","trimap.png","json"}:
                pending.setdefault(key,{})[ext]=tar.extractfile(member).read()
            if ext!="json":continue
            files=pending.pop(key)
            meta=json.loads(files["json"])
            photo=photos[meta["coco_image_id"]]
            if any(r["source_id"]==photo["id"] for r in records):continue
            if photo["license"]!=meta["coco_license_id"] or photo["license"]!=4:continue
            records.append(dict(dataset="COCO-CMFD",revision=CM,source_id=photo["id"],photo=photo,
                rights=licenses[4],annotation=meta,original=source(photo),edit=keep(files["png"]),
                mask=keep(files["trimap.png"]),mask_semantics="publisher trimap; 255 target, 128 source",
                archive_member=member.name,editor="copy-move"))
            if len(records)==4:break
    return records


def modern(photos,licenses):
    class ChunkedReader(RangeReader):
        def readable(self):return True
        def read(self,n=-1):
            if n<0 or n>48*1024**2:raise ValueError("unexpected parquet read")
            start=self.pos
            stop=min(start+n,self.size)
            parts=[]
            for pos in range(start,stop,4*1024**2):
                last=min(pos+4*1024**2,stop)-1
                parts.append(fetch(f"expansion/mb-first/{pos}-{last}.range",self.url,last-pos+1,span=(pos,last)).read_bytes())
            self.pos=stop
            return b"".join(parts)
    shard=pq.ParquetFile(ChunkedReader(MB_URL,506325698,"expansion/mb-first"))
    group=0
    records=[]
    for offset,row in enumerate(shard.read_row_group(group).to_pylist()):
        key=int(row["img_id"])
        if any(r["source_id"]==key for r in records) or row["turn_index"]!=1:continue
        photo=photos.get(key)
        if len(records)>=3:break
        if not photo or photo["license"] not in {4,5}:continue
        records.append(dict(dataset="MagicBrush",revision=MB,source_id=key,photo=photo,rights=licenses[photo["license"]],
            original=source(photo),working_source=keep(row["source_img"]["bytes"]),edit=keep(row["target_img"]["bytes"]),
            mask=keep(row["mask_img"]["bytes"]),mask_semantics="publisher input mask; polarity and actual changed region require review",
            editor="DALL-E 2",turn=row["turn_index"],instruction=row["instruction"],row_group=group,offset=offset))
    return records


def main():
    photos,licenses=photo_catalog()
    for name,reader in (("traditional",traditional),("modern",modern)):
        rows=reader(photos,licenses)
        save(OUT/(name+".json"),rows)
        print(name,len(rows),"source groups",flush=True)


if __name__=="__main__":main()
