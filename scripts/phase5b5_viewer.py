"""Offline, opt-in calibration study browser."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
import streamlit as st
from scripts.phase5b5_study import OUT,read
st.title("Calibration evidence")
st.caption("Consumed development families · independent calibration and validation pending")
task=st.selectbox("Task",["Image integrity","Origin and facial integrity","Spatial localization","Provenance"])
if task=="Image integrity":
    data=pd.DataFrame(read(OUT/"decisions.json"))
    signal=st.selectbox("Signal",sorted(data.signal.unique()))
    sub=data[data.signal==signal]
    method=st.selectbox("Calibration method",sorted(sub.method.unique()))
    domain=st.selectbox("Fit domain",sorted(sub[sub.method==method].domain.unique()))
    st.dataframe(sub[(sub.method==method)&(sub.domain==domain)][["family","arm","raw","forecast","decision","entropy","disagreement","conformal","profile"]],hide_index=True)
    st.image(str(OUT/"development-calibration.png"),caption="Fusion comparison on held families, balanced case-control sampling")
elif task=="Spatial localization":
    st.dataframe(pd.read_csv(OUT/"spatial-operating-points.csv"),hide_index=True)
elif task=="Origin and facial integrity":
    st.dataframe(pd.read_csv(OUT/"origin-face-metrics.csv"),hide_index=True)
else:
    st.write("Report credential verification and metadata observations. No probabilistic provenance endpoint was registered.")

