"""Bounded acquisition of two publisher-documented benign textures for quarantine."""
import io
import requests
from PIL import Image
from scripts.phase5b5_study import OUT,ROOT,save,read,sha
from src.data.fingerprints import perceptual_hash


def main():
    history=read(ROOT/"research/phase5b3/v1/cases.json")+read(ROOT/"research/phase5b4/v1/cases.json")+read(ROOT/"research/phase5b1/v1/controls.json")["rows"]
    seen={}
    for r in history:
        if r["sha256"] not in seen:
            with Image.open(r["path"]) as im:
                seen[r["sha256"]]=int(perceptual_hash(im),16)
    rows=[]
    for name in ["grass","gravel"]:
        url=f"https://raw.githubusercontent.com/scikit-image/scikit-image/v0.22.0/skimage/data/{name}.png"
        path=ROOT/"data/phase5b5-intake"/(name+".png")
        if path.exists():
            raw=path.read_bytes()
        else:
            response=requests.get(url,timeout=20);response.raise_for_status()
            raw=response.content
            Image.open(io.BytesIO(raw)).verify()
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(raw)
        with Image.open(io.BytesIO(raw)) as im:
            ph=perceptual_hash(im)
        upstream="linolafett / DeviantArt Grass-01-434853879" if name=="grass" else "CC0Textures Gravel04"
        rows.append(dict(source=url,publisher="scikit-image",upstream=upstream,license="CC0",family=name,donor=None,
            sha256=sha(raw),phash=ph,path=path.relative_to(ROOT).as_posix(),category="benign processed texture",
            upstream_original_digest=None,mask=None,label_provenance="publisher texture description; no independently reviewed edit labels",
            upstream_training="unknown",partition="quarantine",history_screened=len(seen),
            candidates=[k for k,v in seen.items() if k==sha(raw) or (int(ph,16)^v).bit_count()<=6]))
    save(OUT/"admission.json",rows)


if __name__=="__main__":
    main()

