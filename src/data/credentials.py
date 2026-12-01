"""Verify embedded C2PA credentials against the exact uploaded bytes, offline."""
import io
import json
import logging

logger = logging.getLogger(__name__)

MESSAGES = {
    "trusted": "Signature and file binding validated. The SDK trusts the signing certificate.",
    "valid": "Signature and file binding validated. Signer trust could not be established.",
    "invalid": "The embedded credential failed validation. Treat its declarations as unverified.",
    "not_present": "No embedded Content Credentials were found.",
    "unavailable": "Content Credentials verification could not run.",
    "unverified": "The credential could not be verified offline.",
}


def _names(value):
    if isinstance(value, str):
        return [value[:200]]
    if isinstance(value, dict) and isinstance(value.get("name"), str):
        return [value["name"][:200]]
    if isinstance(value, list):
        return [name for item in value[:10] if isinstance(item, (str, dict)) for name in _names(item)]
    return []


def verify_credentials(content: bytes, mime: str | None) -> dict:
    """Return bounded signer and action declarations with the SDK validation state."""
    if mime not in {"image/jpeg", "image/png", "image/webp"}:
        return {"status": "unsupported", "message": "Embedded verification supports JPEG, PNG and WebP images."}
    try:
        import c2pa
    except ImportError:
        return {"status": "unavailable", "message": MESSAGES["unavailable"]}
    try:
        with c2pa.Context.from_dict({"verify": {
            "remote_manifest_fetch": False, "ocsp_fetch": False,
            "verify_after_reading": True, "verify_trust": True,
        }}) as context:
            with c2pa.Reader(mime, io.BytesIO(content), context=context) as reader:
                store = json.loads(reader.json())
    except c2pa.C2paError as exc:
        reason = type(exc).__name__
        status = "not_present" if isinstance(exc, c2pa.C2paError.ManifestNotFound) else "unverified"
        return {"status": status, "message": MESSAGES[status], "reason": reason}
    except (OSError, ValueError, RuntimeError) as exc:
        logger.warning("Content Credentials reader failed: %s", type(exc).__name__)
        return {"status": "unavailable", "message": MESSAGES["unavailable"]}
    state = str(store.get("validation_state", "")).lower()
    status = state if state in {"trusted", "valid", "invalid"} else "unverified"
    active = store.get("manifests", {}).get(store.get("active_manifest"), {})
    signature = active.get("signature_info") or {}
    actions = []
    for assertion in active.get("assertions", []):
        if not assertion.get("label", "").startswith("c2pa.actions"):
            continue
        data = assertion.get("data")
        entries = data.get("actions") if isinstance(data, dict) else None
        if not isinstance(entries, list):
            continue
        for entry in entries[:100 - len(actions)]:
            if not isinstance(entry, dict):
                continue
            actions.append({key: entry[key][:240] for key in ("action", "when", "digitalSourceType")
                            if isinstance(entry.get(key), str)})
            actions[-1]["tools"] = _names(entry.get("softwareAgent"))
    validation = store.get("validation_status") or []
    return {
        "status": status, "message": MESSAGES[status],
        "signer": str(signature.get("issuer") or "")[:240],
        "signer_name": str(signature.get("common_name") or "")[:240],
        "claim_tools": _names(active.get("claim_generator_info") or active.get("claim_generator")),
        "actions": actions,
        "validation_codes": [str(item.get("code", ""))[:100] for item in validation[:30]],
    }
