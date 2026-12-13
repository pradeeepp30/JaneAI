"""Opt-in local research viewer. Run with streamlit run scripts/phase5b4_viewer.py."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image,ImageOps
import streamlit as st
from scripts.phase5b4_inputs import OUT,CACHE,PRIOR,read,checked

st.set_page_config(page_title="JANE AI · Scale review",layout="wide")
st.title("Multi-scale evidence review")
st.caption("Development evidence. Agreement across scales describes repeated observations from the same detector.")
cases=read(OUT/"cases.json")
case=st.selectbox("Image",cases,format_func=lambda c:f"{c['cohort']} · {c['condition']} · {c['sha256'][:8]}")
key=case["sha256"]
g=read(OUT/"geometry"/(key+".json"))
model=st.selectbox("Detector",["trufor","fused_sofake","catnet","sota_top","fused_opensdi"])
left,right=st.columns(2)
with Image.open(case["path"]) as im:
    left.image(ImageOps.exif_transpose(im).convert("RGB"),caption="Oriented original")
st.write(g["baseline"][model])
if g["baseline"][model]["status"]=="completed":
    with st.expander("Full-frame response on the detector's output grid"):
        baseline=read(PRIOR/(model+"-maps.json")).get(key)
        if baseline is None:
            baseline=next(r for r in read(OUT/(model+"-index.json")).values()
                          if r["key"]==key and r["scale"]=="full" and r["status"]=="completed")
        checked(baseline["path"],baseline["sha256"])
        with np.load(baseline["path"],allow_pickle=False) as native:
            height,width=native["anomaly"].shape
            st.image(native["anomaly"],caption=f"Full-frame response before display restoration · {width} × {height}")
path=CACHE/"display"/(key+".npz")
checked(path,g["display_sha256"])
with np.load(path,allow_pickle=False) as f:
    names=[k for k in f.files if k.startswith(model+"_")]
    if names:
        choice=st.selectbox("Display-space evidence",names)
        val=f[choice]
        if val.dtype==bool:
            val=val.astype("uint8")*255
        elif "coverage" in choice:
            st.caption(f"Coverage count ranges from {val.min()} to {val.max()}. Black denotes zero contributing tiles.")
            val=val.astype("float32")/max(1,val.max())
        right.image(val,caption=choice)
        if model+"_tiles" in f:
            st.image(np.abs(f[model+"_full"]-f[model+"_tiles"]),caption="Absolute full-frame / tiled disagreement")
    else:
        st.info("No completed full-frame map for this detector and input.")
scales=[s for s in g["scales"] if s["model"]==model]
if scales:
    scale=st.selectbox("Executed scale",scales,format_func=lambda s:s["arm"])
    st.write({k:v for k,v in scale.items() if k not in ("regions","box_ids")})
    index=read(OUT/(model+"-index.json"))
    tiles=[r for r in index.values() if r["key"]==key and r["scale"]==scale["arm"]]
    if tiles:
        tile=st.selectbox("Native prediction",tiles,format_func=lambda r:f"{r['box']} · {r['status']}")
        st.write({k:tile.get(k) for k in ("box","padding","input_size","response_size","orientation","status","reason")})
        if tile.get("path"):
            checked(tile["path"],tile["sha256"])
            with np.load(tile["path"],allow_pickle=False) as f:
                st.image(f["anomaly"],caption="Native detector response before display restoration")
    with st.expander("Region support and selection decisions"):
        st.json(scale.get("regions",[]))

