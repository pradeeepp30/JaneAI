"""Do not silently fabricate local evidence or average incompatible task scores."""
import numpy as np
import pytest
from scipy.special import expit,logit
from src.models.edit_ensemble import apply_edit_ensemble,apply_edit_review


def profile():
    return {'intercept':-.3,'coefficients':{'trufor':.6,'fused_sofake':.9,'sota_top':0}}


def test_local_stack_matches_its_published_contributions():
    score,contributions=apply_edit_ensemble({'trufor':.2,'fused_sofake':.9},profile())
    assert score==pytest.approx(expit(-.3+.6*logit(.2)+.9*logit(.9)))
    assert 'sota_top' not in contributions  # zero-weight model isn't a fake neutral prediction


def test_missing_active_detector_cannot_produce_a_fitted_probability():
    with pytest.raises(ValueError,match='Required local detector missing'):
        apply_edit_ensemble({'trufor':.2},profile())


@pytest.mark.parametrize('invalid',[np.nan,np.inf,-.1,1.1])
def test_invalid_local_scores_are_not_fused(invalid):
    with pytest.raises(ValueError,match='Invalid edit feature'):
        apply_edit_ensemble({'trufor':invalid,'fused_sofake':.6},profile())


def test_nonnegative_stack_is_monotonic_and_handles_extreme_probabilities():
    low,_=apply_edit_ensemble({'trufor':0.,'fused_sofake':.9},profile())
    high,_=apply_edit_ensemble({'trufor':1.,'fused_sofake':.9},profile())
    assert 0<low<high<1


def test_specialist_is_not_diluted_by_other_tasks_and_strength_is_not_probability():
    p={**profile(),'stack_review_threshold':.99,'specialist_cutoffs':{'fused_sofake':.8}}
    strength,branches,_=apply_edit_review({'trufor':.01,'fused_sofake':.9},p)
    assert branches['local_stack']['score']<.99
    assert branches['fused_sofake']['review_required']
    assert strength>.5
    boundary,_,_=apply_edit_review({'trufor':.01,'fused_sofake':.8},p)
    assert boundary==pytest.approx(.5)
