"""Access named ZIP members using content-checked bounded HTTP ranges."""
import io
import json
import re
import zipfile
import requests
from pathlib import Path
from .acquire import DATA,OUT,fetch,read,save,sha,S3,TARGET,ROOT


class RangeReader(io.RawIOBase):
    def __init__(self,url,size,folder):
        self.url,self.size,self.folder=url,size,folder
        self.pos=0
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=(0,self.pos,self.size)[whence]+offset
        if self.pos<0:raise OSError("invalid offset")
        return self.pos
    def read(self,n=-1):
        end=min(self.size,self.size if n<0 else self.pos+n)
        if end<=self.pos:return b""
        size=end-self.pos
        if size>12*1024**2:raise ValueError("member exceeds bounded read")
        start=self.pos
        path=fetch(f"{self.folder}/{start}-{end-1}.range",self.url,size,span=(start,end-1))
        self.pos=end
        return path.read_bytes()


def coco_metadata():
    with zipfile.ZipFile(RangeReader(S3,252907541,"coco/zip")) as z:
        data=json.loads(z.read("annotations/instances_val2017.json"))
    results=[]
    for r in data["images"]:
        if r["id"] not in TARGET:continue
        lic=next(l for l in data["licenses"] if l["id"]==r["license"])
        url=r["flickr_url"].replace("http:","https:").replace("_z.","_b.")
        row=dict(source_id=r["id"],coco_metadata=r,license=lic,photo_url=url)
        try:
            p=fetch(f"coco/{r['id']}-large.jpg",url,12*1024**2)
            row.update(path=p.relative_to(ROOT).as_posix(),sha256=sha(p))
        except (ValueError,requests.RequestException,OSError) as e:row["error"]=str(e)
        rendition=fetch(f"coco/{r['id']}-coco.jpg","https://s3.amazonaws.com/images.cocodataset.org/val2017/"+r["file_name"],2*1024**2)
        row.update(rendition_path=rendition.relative_to(ROOT).as_posix(),rendition_sha256=sha(rendition))
        results.append(row)
        save(OUT/"coco-lineage.json",results)
    print("TGIF training IDs linked to COCO public metadata:",len(results),flush=True)


API="https://data.mendeley.com/public-api/datasets/dk84bmnyw9/"
def cg_catalog():
    folder=read(fetch("cg/folders.json",API+"folders/2",65536))
    archives={}; names={}
    for d in folder:
        url=API+"files?folder_id="+d["id"]+"&version=2"
        f=read(fetch("cg/"+d["name"]+".json",url,65536))[0]
        details=f["content_details"]
        archives[d["name"]]=dict(url=details["download_url"],bytes=f["size"],sha256=details["sha256_hash"])
        if d["name"]=="DESCRIPTION":
            p=fetch("cg/description.xlsx",details["download_url"],1024**2,details["sha256_hash"])
            continue
        with zipfile.ZipFile(RangeReader(details["download_url"],f["size"],"cg/"+d["name"])) as z:
            names[d["name"]]=[i.filename for i in z.infolist() if not i.is_dir()]
    save(DATA/"cg/catalog.json",dict(archives=archives,names=names))
    print({k:v[:3] for k,v in names.items()},flush=True)


if __name__=="__main__":
    import sys
    {"metadata":coco_metadata,"catalog":cg_catalog}[sys.argv[1]]()
