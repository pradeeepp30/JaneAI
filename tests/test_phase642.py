"""Regression gates for the Phase 6.4.2 local-stack comparison."""
import numpy as np
import pytest
from scripts.compare642 import diff,gate


def test_projection_float16():
    a=np.array([-65504,1],dtype=np.float16)
    b=np.array([65504,1],dtype=np.float16)
    assert diff(a,b)==dict(n=2,different=1,maximum=131008,mean=65504)
    for bad in (b[:1],np.array([1,np.nan])):
        with pytest.raises(ValueError):
            diff(a,bad)


def test_registered_limit():
    row=dict(same_review=True,drift=dict(fusion=1e-4))
    assert gate(row)
    assert not gate(dict(row,same_review=False))
    for value in (np.nextafter(1e-4,1),float("nan"),-1):
        assert not gate(dict(row,drift=dict(fusion=0,detector=value)))
