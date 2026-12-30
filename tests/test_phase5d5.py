from pathlib import Path
import json
import pandas as pd
import numpy as np
from research.phase5d5.study import OUT,measure


def test_reference_parity_and_denominators():
    rows=pd.read_csv(OUT/"predictions.csv")
    ref=rows[rows.policy=="reference"]
    assert len(ref)==136 and ref.family.nunique()==17
    assert ref.groupby("family").size().eq(8).all()
    assert ref[ref.edit].flag.sum()==58
    assert ref[~ref.edit].flag.sum()==1
    assert rows.groupby(["policy","arm","family","edit"]).size().eq(1).all()


def test_ties_are_conservative():
    y=np.array([False,False,True,True])
    s=np.array([.3,.6,.6,.7])
    assert measure(y,s,s>.6)[-1]==.5


def test_compression_replay_held_out_families():
    frame=pd.read_csv(OUT/"compression.csv")
    assert frame.groupby(["policy","arm","edit"]).family.nunique().eq(4).all()


def test_catnet_ineligible_on_png():
    from research.phase5d5.detectors import detect
    raw=Path("results/ui-smoke.png").read_bytes()
    entry=detect("catnet",raw)
    assert entry["status"]=="unsupported" and entry["score"] is None and entry["mask"] is None
