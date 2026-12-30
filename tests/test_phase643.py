"""Numerical checks independent of GPU availability."""
import pytest
from scripts.compare643 import first,sensitivity,read_edit_ensemble


def test_matching_prefix():
    a=[["input","float",[2],"a",True],["output","half",[2],"b",True]]
    assert first(a,a) is None
    b=[a[0],["output","half",[2],"c",True]]
    assert first(a,b)["index"]==1
    with pytest.raises(ValueError):
        first(a,a[:1])
    with pytest.raises(ValueError):
        first(a,[a[1],a[0]])


def test_sensitivity_probes():
    s=sensitivity(read_edit_ensemble())
    probes=s["synthetic"]
    assert probes["specialist"]["flip"] and probes["stack"]["flip"]
    assert probes["saturated"]["delta"]>probes["middle"]["delta"]
    assert len(s["cached_single_stream_deltas"])==10
