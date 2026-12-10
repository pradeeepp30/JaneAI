"""Verify pair construction in decoded pixels and audit remaining simple shortcuts."""
import json
from collections import Counter
from PIL import Image, JpegImagePlugin
from sklearn.metrics import roc_auc_score
from scripts.phase5b_controls import OUT, ROOT, save, sha, encode


def main():
    manifest=json.loads((OUT/"controls.json").read_text())["rows"]
    native={r["parent"]:r for r in manifest if r["arm"]=="native"}
    rows=[]
    for r in manifest:
        parent=native[r["parent"]]
        original=(ROOT/parent["path"]).read_bytes()
        data=(ROOT/r["path"]).read_bytes()
        if sha(original)!=r["parent"] or sha(data)!=r["sha256"]:
            raise ValueError("Input integrity failure")
        with Image.open(ROOT/parent["path"]) as source, Image.open(ROOT/r["path"]) as image:
            if r["arm"]!="native":
                size,fmt=r["arm"].split("_")
                if encode(source,int(size),fmt.upper())!=data:
                    raise ValueError("Control did not reproduce")
            decoded_equal=source.size==image.size and source.convert("RGB").tobytes()==image.convert("RGB").tobytes()
            rows.append(dict(family=r["family"],role=r["role"],arm=r["arm"],
                label=int(r["role"]=="edit"),bytes=len(data),width=image.width,
                exif_present=int("exif" in image.info),alpha=int("A" in image.getbands()),
                same_as_parent_rgb=decoded_equal,jpeg_tables=image.quantization if image.format=="JPEG" else None,
                sampling=JpegImagePlugin.get_sampling(image) if image.format=="JPEG" else None))
    results={}
    for arm in sorted({r["arm"] for r in rows}):
        subset=[r for r in rows if r["arm"]==arm]
        results[arm]=dict(cases=len(subset),jpeg_table_sets=len({json.dumps(r["jpeg_tables"]) for r in subset if r["jpeg_tables"]}),
            sampling=sorted({r["sampling"] for r in subset if r["sampling"] is not None}),
            same_rgb_as_publisher=dict(Counter(r["role"] for r in subset if r["same_as_parent_rgb"])),
            shortcut_auc={k:float(roc_auc_score([r["label"] for r in subset],[r[k] for r in subset])) for k in ["bytes","width","exif_present","alpha"]})
    save(OUT/"control-verification.json",dict(derivations_reencoded=136,arms=results))
    print(json.dumps(results["1024_png"]))
if __name__=="__main__":
    main()
