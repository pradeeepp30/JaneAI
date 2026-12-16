"""Quarantine a rights-cleared source and screen it against prior development images."""
import io
from pathlib import Path
import requests
from PIL import Image
from src.data.fingerprints import perceptual_hash
from .study import BASE, pinned, read, save, sha


def acquire(name, rights):
    url=f"https://raw.githubusercontent.com/scikit-image/scikit-image/v0.22.0/skimage/data/{name}.png"
    path=BASE/f"data/phase5b6-intake/{name}.png"
    if not path.exists():
        result=requests.get(url,timeout=30)
        result.raise_for_status()
        Image.open(io.BytesIO(result.content)).verify()
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(result.content)
    with Image.open(path) as im:
        ph=int(perceptual_hash(im),16)
    candidates=[]; seen=set()
    previous=(read(pinned("phase5b1","controls.json"))["rows"]+read(pinned("phase5b3","cases.json"))
              +read(pinned("phase5b4","cases.json"))+read(pinned("phase5b5","admission.json")))
    for r in previous:
        key=r["sha256"]
        if key in seen:
            continue
        seen.add(key)
        with Image.open(BASE/Path(r["path"])) as im:
            distance=(ph^int(perceptual_hash(im),16)).bit_count()
        if distance<=6 or key==sha(path):
            candidates.append(dict(key=key,distance=distance))
    return dict(source=url,license=rights,publisher="scikit-image",
                            rights="https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data."+name.split("_")[0],
                            path=path.relative_to(BASE).as_posix(),sha256=sha(path),phash=f"{ph:016x}",
                            screened=len(seen),candidates=candidates,partition="quarantine",
                            reason="unverified edit history, absent matched edited family and unknown training overlap")


def main():
    save("intake.json",[acquire("coffee","CC0 by Rachel Michetti"),
                        acquire("clock_motion","public domain by Stefan van der Walt")])


if __name__=="__main__":
    main()
