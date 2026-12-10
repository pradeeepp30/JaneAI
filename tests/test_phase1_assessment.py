from src.models.assessment import dimensions


def test_independent_axes_and_disagreement():
    result = {"options":dict(threshold=.5, uncertain_low=.4, uncertain_high=.6),
              "detector_results":[dict(name=n, specialization="generation", status="completed") for n in ["a","b"]],
              "faces":[dict(full_image=True, models={"a":.01, "b":.99})],
              "local_edits":dict(status="completed", review_required=True)}
    dims = dimensions(result)
    assert dims["origin"] == "Uncertain" and "disagree" in dims["reasons"][0]
    assert dims["integrity"] == "Suspected manipulation" and dims["provenance"] == "Unavailable"
    result["faces"][0]["models"]["b"] = .05
    assert dimensions(result)["origin"] == "Photographic"
    result["detector_results"][0]["status"] = "failed"
    assert dimensions(result)["origin"] == "Uncertain"
    result["options"]["scan_mode"] = "quick"
    assert dimensions(result)["facial_integrity"] == "Inconclusive"

def test_missing_required_generation_detector_abstains():
    result = {"options": dict(threshold=.5, uncertain_low=.4, uncertain_high=.6),
              "detector_results": [dict(name="one", specialization="generation", status="completed")],
              "faces": [dict(full_image=True, models={"one":.99})],
              "input_scope": {"missing_tasks":["image"]}}
    assert dimensions(result)["origin"] == "Uncertain"
