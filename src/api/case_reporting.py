"""Prepare a forensic report from integrity-checked saved records."""
import base64

from src.api import cases, evidence_vault as vault


def report_case(case_id):
    integrity = vault.verify(case_id,audit=False)
    if any(row["state"]!="verified" for row in integrity["assets"]):
        raise ValueError("Stored evidence failed integrity checks. Review the verification results before exporting.")
    case = cases.read(case_id)
    case["retained_evidence"] = vault.list_evidence(case_id)
    for evidence in case["retained_evidence"]:
        for summary in evidence["runs"]:
            run=vault.run_details(case_id,evidence["id"],summary["id"])
            result=run["result"]
            if not result:
                continue
            fields={a["id"]:a for a in run["artifacts"]}
            def restore(reference):
                if not isinstance(reference,dict) or "artifact_id" not in reference:
                    return reference
                artifact=fields[reference["artifact_id"]]
                raw,details=vault.artifact(case_id,artifact["id"])
                return f"data:{details['mime']};base64,"+base64.b64encode(raw).decode("ascii")
            local=result.get("local_edits") or {}
            if local.get("original"):
                local["original"]=restore(local["original"])
            else:
                full=next((face for face in result.get("faces",[]) if face.get("full_image")),None)
                if full:
                    full["image"]=restore(full["image"])
            for localization in ((result.get("multistream_assessment") or {}).get("localizations") or {}).values():
                localization["overlay"]=restore(localization.get("overlay"))
            case["events"].append({"kind":"analysis","timestamp":run["created"] or run["saved_at"],
                                   "payload":{"result":result,"events":run["events"] or [],"run_id":run["id"]}})
    case["integrity"]=integrity
    return case
