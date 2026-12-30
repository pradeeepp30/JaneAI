import numpy as np
import pytest
from research.phase5d1.intake import index
from research.phase5d1.fusion import family_splits


def test_all_reencodings_held_out_together():
    families=np.array(["a","b","a","c","b","c"])
    seen=np.zeros(len(families),dtype=int)
    for train,test in family_splits(families):
        assert not set(families[train]) & set(families[test])
        seen+=test
    assert list(seen)==[1]*6


@pytest.mark.parametrize("role",["final","calibration","validation",None])
def test_non_development_refused_before_asset_io(role,tmp_path):
    with pytest.raises(ValueError,match="development"):
        index({"role":role},tmp_path)


def test_prompt_mask_quarantined(tmp_path):
    record=dict(role="development",connected_family="f",editor="e",edit_regions=["clothing"],
                control_history="native",reviewer="r",mask_provenance="prompt")
    with pytest.raises(ValueError,match="mask"):
        index(record,tmp_path)
