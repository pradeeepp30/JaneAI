"""Independent task-specific findings from the checks that actually ran."""
from __future__ import annotations


def dimensions(result: dict) -> dict:
    opt = result["options"]
    low, high = opt["uncertain_low"], opt["uncertain_high"]
    threshold = opt["threshold"]
    rows = result["detector_results"]
    reasons = []
    def region_votes(role, whole):
        selected = {r["name"] for r in rows if r["specialization"] == role}
        failures = [r for r in rows if r["name"] in selected and r["status"] == "failed"]
        votes = []
        for face in result["faces"]:
            if face["full_image"] != whole:
                continue
            scores = [v for k, v in face["models"].items() if k in selected]
            if not scores:
                continue
            sides = {1 if v > high and v >= threshold else -1 if v < low and v < threshold else 0 for v in scores}
            if len(sides) > 1:
                reasons.append(f"{role.capitalize()} detectors disagree within the same region.")
            votes.append(next(iter(sides)) if len(sides) == 1 and not failures else 0)
        return votes

    global_votes = region_votes("generation", True)
    face_votes = region_votes("facial", False)
    origin = "Uncertain"
    facial = "Inconclusive"
    quality = result.get("review_reasons", [])
    scope = result.get("input_scope") or {}
    usable_image = result.get("media_type") != "video" and not scope.get("quality_issue")
    generation_ok = all(not r.get("fallback") for r in rows if r["specialization"] == "generation")
    missing_tasks = scope.get("missing_tasks", [])
    if "image" not in missing_tasks and global_votes and len(set(global_votes)) == 1 and usable_image and generation_ok:
        origin = {1: "AI-generated", -1: "Photographic", 0: "Uncertain"}[global_votes[0]]
    if not face_votes and opt.get("scan_mode") != "quick" and not any(
            not face["full_image"] for face in result["faces"]) and not result.get("input_scope", {}).get("detected_faces"):
        facial = "Not applicable"
    elif "face" not in missing_tasks and face_votes and usable_image and not any(r.get('fallback') for r in rows if r['specialization'] == 'facial') and all(
            min(r['box'][2]-r['box'][0], r['box'][3]-r['box'][1]) >= 64 for r in result['faces'] if r.get('box')):
        if 1 in face_votes:
            facial = "Suspected facial manipulation"
        elif all(v == -1 for v in face_votes):
            facial = "No facial manipulation detected"
    local = result.get("local_edits") or {}
    integrity = "Inconclusive"
    if local.get("review_required"):
        integrity = "Suspected manipulation"
    elif local.get("status") == "completed" and local.get("review_required") is False:
        integrity = "No manipulation detected"
    cred = (result.get("file_properties") or {}).get("credentials") or {}
    provenance = {"trusted":"Verified", "invalid":"Invalid", "unsupported":"Unsupported",
                  "valid":"Inconclusive","unverified":"Inconclusive"}.get(
        cred.get("status"), "Unavailable")
    streams = (result.get("multistream_assessment") or {}).get("streams", {})
    spatial = {name:streams[name]["status"] for name in ("trufor","catnet") if name in streams}
    return dict(localization={"streams":spatial,"status":"Maps available" if "available" in spatial.values() else "Inconclusive"}, origin=origin, integrity=integrity, facial_integrity=facial, provenance=provenance,
                reasons=list(dict.fromkeys(reasons + quality)), credential_status=cred.get("status"))
