"""Launch on demand with python -m streamlit run scripts/phase5b3_viewer.py."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from scripts.phase5b3_maps import OUT, MODELS, read, checked
from research.phase5b3.spatial_fusion import SpatialEvidenceRecord, run_spatial_policy
from scripts.phase5b3_evaluate import prepare

st.set_page_config(page_title="JANE AI · Spatial research",layout="wide")
st.title("Spatial evidence review")
st.caption("Development images and experimental region support. Detector agreement cannot establish authenticity.")
cases=[r for r in read(OUT/"cases.json") if r["group"]=="probe"]
case=st.selectbox("Development image",cases,format_func=lambda r:f"{r['cohort']} · {r['sha256'][:12]}")
key=case["sha256"]
policy=st.selectbox("Fusion policy",[r["id"] for r in read(OUT/"candidate-registry.json")["candidates"]])
members=st.multiselect("Detectors",MODELS,default=["trufor","catnet"])
if not members:
    st.stop()
records={}
specs={s["id"]:s for s in read(OUT/"detector-inventory.json")["detectors"]}
for name in members:
    log=read(OUT/(name+"-maps.json"))[key]
    size=tuple(log["size"])
    arr=rel=None
    if log["status"]=="completed":
        checked(log["path"],log["sha256"])
        with np.load(log["path"],allow_pickle=False) as f:
            arr,rel=f["anomaly"],f.get("reliability")
    det=specs[name]
    records[name]=SpatialEvidenceRecord(name,key,name,det["model_revision"],det["checkpoint_digest"],
        tuple(log["encoded"]),size,log.get("native_input_size"),arr.shape[::-1] if arr is not None else None,
        arr,det["continuous_semantics"],reliability=rel,status=log["status"],unsupported_reason=log.get("reason"))
pre,_=prepare(records,size,8)
result=run_spatial_policy(policy,records,size,source_digest=key,precomputed=pre)
left,right=st.columns(2)
with Image.open(case["path"]) as im:
    left.image(ImageOps.exif_transpose(im).convert("RGB"),caption="Oriented source")
if result["mask"] is not None:
    right.image(result["mask"].astype("uint8")*255,caption="Selected display pixels")
st.write(result["rationale"])
for name,r in records.items():
    with st.expander(f"{name} · {r.status}"):
        if r.raw_response is None:
            st.write(r.unsupported_reason)
        else:
            st.image(r.raw_response,caption=f"Native response · {r.native_output_size}")
            st.image(pre["masks"][name].astype("uint8")*255,caption="Individual regions at threshold 0.5")
            if r.reliability is not None:
                st.image(r.reliability,caption="Native learned reliability")
if len(pre["masks"])>=2:
    stack=np.stack(list(pre["masks"].values()))
    st.image((stack.any(axis=0)&~stack.all(axis=0)).astype("uint8")*255,caption="Detector disagreement")
with st.expander("Region provenance and direct overlap"):
    st.json(dict(selected_supported=result.get("selected_multi"),selected_single=result.get("selected_single"),
                 graph=pre["graph"]))
