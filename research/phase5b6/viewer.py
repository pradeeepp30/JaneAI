"""Opt-in Streamlit viewer for sealed experimental traces."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st

root=Path(__file__).parent/"v1"
st.title("Experimental routing evidence")
st.caption("Previously consumed development families. Independent validation is pending.")
view=st.selectbox("Evidence",["Image integrity","Spatial localization","GPU measurements"])
if view=="GPU measurements":
    st.dataframe(pd.read_csv(root/"cost-comparison.csv"),hide_index=True)
else:
    spatial=view=="Spatial localization"
    st.dataframe(pd.read_csv(root/("spatial-metrics.csv" if spatial else "risk-coverage-cost.csv")),hide_index=True)
    traces=json.loads((root/("spatial-traces.json" if spatial else "traces.json")).read_bytes())
    policy=st.selectbox("Policy",sorted({r["policy"] for r in traces}))
    rows=[r for r in traces if r["policy"]==policy]
    idx=st.selectbox("Observation",range(len(rows)),format_func=lambda i: rows[i]["key"][:12]+" "+rows[i].get("arm",rows[i]["format"]))
    st.json(rows[idx])
