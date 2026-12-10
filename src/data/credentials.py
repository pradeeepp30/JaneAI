"""Verify embedded C2PA credentials on immutable bytes with network access disabled."""
import io
import os
import re

MAX_ASSET_BYTES = int(os.getenv("JANE_C2PA_MAX_BYTES", str(32 * 1024**2)))
MIMES = {"image/jpeg", "image/png", "image/webp"}
SETTINGS = {"verify": {"remote_manifest_fetch": False, "ocsp_fetch": False,
                       "verify_after_reading": True, "verify_trust": True}}
MESSAGES = {
    "trusted": "The SDK validated the credential and trusts the signing certificate.",
    "valid": "The credential validated, but signer trust was not established.",
    "invalid": "The embedded credential failed validation.",
    "not_present": "No embedded Content Credentials were found.",
    "unavailable": "Content Credentials verification could not run.",
    "unverified": "The credential could not be verified offline.",
    "unsupported": "Embedded verification supports JPEG, PNG and WebP images.",
}
BINDINGS = ("assertion.dataHash.", "assertion.bmffHash.", "assertion.boxesHash.", "assertion.collectionHash.")


def display_text(value, limit=240):
    return re.sub(r"[\x00-\x1f\x7f]", "", value[:limit]) if isinstance(value, str) else None


def selected(data, keys):
    return {key: display_text(data[key]) for key in keys if isinstance(data.get(key), str)}


def _names(value):
    items = value[:10] if isinstance(value,list) else [value]
    return [name for item in items if (name := display_text(item.get("name") if isinstance(item,dict) else item))]


def state(status, **extra):
    return {"status":status,"message":MESSAGES[status],"manifest_presence":"unknown","asset_integrity":"unknown",
            "signature_validity":"unknown","signer_trust":"unknown","network_policy":"embedded_only",**extra}


def summarize(active, validation, sdk_state, embedded):
    def codes(level):
        return [item["code"] for item in validation.get(level, [])[:500]
                if isinstance(item,dict) and isinstance(item.get("code"),str)]
    success, failure, info = map(codes, ("success","failure","informational"))
    binding = ("invalid" if any(c.startswith(BINDINGS) for c in failure) else
               "valid" if any(c.startswith(BINDINGS) and c.endswith(".match") for c in success) else "unknown")
    signature = ("invalid" if "claimSignature.mismatch" in failure else
                 "valid" if "claimSignature.validated" in success else "unknown")
    trust = ("untrusted" if "signingCredential.untrusted" in failure else
             "trusted" if "signingCredential.trusted" in success or sdk_state=="trusted" else "unknown")
    status = sdk_state if sdk_state in MESSAGES else "unverified"
    if status in {"trusted","valid"} and (binding!="valid" or signature!="valid"):
        status = "unverified"
    actions = []
    for assertion in active.get("assertions", [])[:500]:
        if not isinstance(assertion,dict) or not str(assertion.get("label","")).startswith("c2pa.actions"):
            continue
        data = assertion.get("data")
        entries = data.get("actions") if isinstance(data,dict) else None
        if isinstance(entries,list):
            for action in entries[:100-len(actions)]:
                if isinstance(action,dict):
                    actions.append({**selected(action, ("action","when","digitalSourceType")),
                                    "tools":_names(action.get("softwareAgent"))})
    cert = selected(active.get("signature_info") or {}, ("alg","issuer","common_name","cert_serial_number","time"))
    return state(status, manifest_presence="embedded" if embedded else "unknown", asset_integrity=binding,
                 signature_validity=signature, signer_trust=trust, sdk_state=sdk_state, certificate=cert,
                 manifest=selected(active, ("label","instance_id","format")),
                 signer=cert.get("issuer",""), signer_name=cert.get("common_name",""),
                 claim_tools=_names(active.get("claim_generator_info") or active.get("claim_generator")),
                 actions=actions, validation_codes=[display_text(code,120) for code in failure[:30]],
                 warnings=[display_text(code,120) for code in info[:30]],
                 ingredients=[selected(i, ("relationship","format","document_id","instance_id","label"))
                              for i in active.get("ingredients",[])[:40] if isinstance(i,dict)])


def verify_credentials(content: bytes, mime: str | None) -> dict:
    if mime not in MIMES:
        return state("unsupported")
    if len(content) > MAX_ASSET_BYTES:
        return state("unavailable", reason="asset_size_limit")
    try:
        import c2pa
    except (ImportError, OSError):
        return state("unavailable", reason="sdk_unavailable")
    try:
        with c2pa.Context.from_dict(SETTINGS) as context:
            with c2pa.Reader(mime, io.BytesIO(content), context=context) as reader:
                validation = (reader.get_validation_results() or {}).get("activeManifest", {})
                return summarize(reader.get_active_manifest() or {}, validation,
                                 (reader.get_validation_state() or "").lower(),reader.is_embedded())
    except c2pa.C2paError as exc:
        if isinstance(exc,c2pa.C2paError.ManifestNotFound):
            return state("not_present", manifest_presence="absent")
        remote = str(exc).startswith("Remote:")
        return state("unverified", reason="external_manifest_blocked" if remote else type(exc).__name__,
                     manifest_presence="external_reference" if remote else "unknown")
    except (OSError, ValueError, RuntimeError, TypeError, AttributeError, RecursionError):
        return state("unavailable", reason="sdk_read_failed")
