"""Collect a bounded CC0 donor-connected splice fixture for software checks."""
import io
from pathlib import Path
import numpy as np
import requests
from PIL import Image
from scripts.phase5b2_policies import ROOT,OUT,save,sha,read5b1
from scripts.phase5b_governance import inspect
from src.data.fingerprints import perceptual_hash


def main():
    base=ROOT/"data/phase5b2-intake"
    base.mkdir(exist_ok=True)
    assets={}
    for name,author in [("coffee","Rachel Michetti"),("chelsea","Stefan van der Walt")]:
        url=f"https://raw.githubusercontent.com/scikit-image/scikit-image/v0.22.0/skimage/data/{name}.png"
        with requests.get(url,timeout=20,stream=True) as response:
            response.raise_for_status()
            buf=bytearray()
            for chunk in response.iter_content(65536):
                buf.extend(chunk)
                if len(buf)>2*1024**2:raise ValueError("Research intake cap")
        path=base/(sha(buf)+".png")
        if not path.exists():path.write_bytes(buf)
        if sha(path.read_bytes())!=sha(buf):raise ValueError("Damaged original")
        assets[name]=dict(path=path.relative_to(ROOT).as_posix(),sha256=sha(buf),source=url,photographer=author,
                          license="CC0-1.0",bytes=len(buf),family="coffee-chelsea-connected",split="development",parent=sha(buf))
    with Image.open(ROOT/assets["coffee"]["path"]) as im:source=im.convert("RGB")
    with Image.open(ROOT/assets["chelsea"]["path"]) as im:donor=im.convert("RGB")
    for width in (24,96):
        edit=source.copy();edit.paste(donor.crop((25,25,25+width,25+width)),(100,100))
        truth=(np.asarray(edit)!=np.asarray(source)).any(axis=2).astype("uint8")*255
        for suffix,img in [("splice",edit),("change",Image.fromarray(truth))]:
            buf=io.BytesIO();img.save(buf,"PNG");data=buf.getvalue();path=base/(sha(data)+".png")
            if not path.exists():path.write_bytes(data)
            assets[f"{suffix}{width}"]=dict(path=path.relative_to(ROOT).as_posix(),sha256=sha(data),parent=assets["coffee"]["sha256"],
                donor=assets["chelsea"]["sha256"],family="coffee-chelsea-connected",split="development",width=width)
    images=[r for k,r in assets.items() if not k.startswith("change")]
    historical=inspect(images)
    stage1=read5b1("controls.json")["rows"]
    fingerprints={}
    for r in images+stage1:
        if r["sha256"] not in fingerprints:
            with Image.open(ROOT/r["path"]) as im:fingerprints[r["sha256"]]=int(perceptual_hash(im),16)
    hits=[(a["sha256"],b["sha256"]) for a in images for b in stage1 if (fingerprints[a["sha256"]]^fingerprints[b["sha256"]]).bit_count()<=6]
    save(OUT/"acquisition.json",dict(assets=assets,historical=historical,stage1_candidates=hits,
         status="development only; published demo photos, unknown pretrained membership; constructed pixel differences"))
if __name__=="__main__":main()
