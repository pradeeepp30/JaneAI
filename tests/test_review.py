"""Review policy regression tests, independent of model predictions."""
from src.models.review import assess_review_reasons


def test_in_scope_confident_score_can_pass_but_low_weight_model_cannot_veto():
    assert assess_review_reasons(.95, (.4, .6), [{"a": .95, "b": .01}], {"a": .98, "b": .02}, [(224, 224)]) == []


def test_scope_and_missing_model_reasons_are_preserved():
    reasons = assess_review_reasons(.99, (.4, .6), [{"a": .99}], {"a": 1}, [(224, 224)],
                                    full_image=True, missing_models=True, video_without_validation=True)
    assert len(reasons) == 3
    assert any("labeled videos" in reason for reason in reasons)


def test_boundary_disagreement_and_small_faces_require_review():
    reasons = assess_review_reasons(.5, (.4, .6), [{"a": .95, "b": .05}], {"a": .5, "b": .5}, [(40, 80)])
    assert len(reasons) == 3
