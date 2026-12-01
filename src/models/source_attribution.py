"""Experimental local generator-family attribution with pinned OpenFake weights."""
import json
import logging
from functools import lru_cache
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from transformers import AutoImageProcessor, AutoModelForImageClassification

REPO = "bendavidsteel/openfake-swinv2-base"
REVISION = "90837e19c45b9a49af435d35071114ba1448c239"
HEAD = REPO + "-attribution-head"
HEAD_REVISION = "000944122ba497638fc88eea671dbe998fe635da"
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load():
    config = json.loads(Path(hf_hub_download(HEAD, "config.json", revision=HEAD_REVISION, token=False)).read_text())
    weights = load_file(hf_hub_download(HEAD, "model.safetensors", revision=HEAD_REVISION, token=False))
    head = nn.Sequential(nn.Linear(config["in_dim"], config["emb_dim"]), nn.BatchNorm1d(config["emb_dim"]))
    head.load_state_dict({key[5:]: value for key, value in weights.items() if key.startswith("head.")})
    detector = AutoModelForImageClassification.from_pretrained(
        REPO, revision=REVISION, use_safetensors=True, trust_remote_code=False, token=False
    ).eval()
    processor = AutoImageProcessor.from_pretrained(REPO, revision=REVISION, trust_remote_code=False, token=False)
    return detector, processor, head.eval(), weights["family_prototypes"], config


@torch.inference_mode()
def attribute_source(image, evidence: dict, verdict: str, *, result: dict | None = None) -> dict:
    """Use source prototypes only after independent evidence of synthesis or edits."""
    if image is None:
        return {"status": "unknown", "message": "Source attribution is available for still images."}
    if verdict != "Likely Fake" and not evidence.get("review_required"):
        result = result or {}
        options = result.get("options", {})
        low, high = options.get("uncertain_low", .4), options.get("uncertain_high", .6)
        by_scope = {}
        for name, value in result.get("models", {}).items():
            scope = result.get("model_metadata", {}).get(name, {}).get("scope", "face")
            by_scope.setdefault(scope, []).append(value)
        if result.get("errors") or evidence.get("status") in {"error", "degraded"}:
            return {"status": "unknown", "reason": "incomplete_evidence",
                    "message": "Unknown source. One or more detectors could not complete."}
        if low < high and any(min(scores) < low and max(scores) > high for scores in by_scope.values()):
            return {"status": "unknown", "reason": "detector_disagreement",
                    "message": "Unknown source. Detectors assessing the same scope scored on opposite sides of the review band."}
        return {"status": "unknown", "reason": "weak_evidence",
                "message": "Unknown source. The image checks found insufficient evidence to name a generator."}
    try:
        detector, processor, head, prototypes, config = _load()
        pixels = processor(images=image.convert("RGB"), return_tensors="pt")["pixel_values"]
        pooled = detector.swinv2(pixel_values=pixels).pooler_output
        similarities = F.normalize(head(F.normalize(pooled))) @ prototypes.T
        score, index = similarities[0].max(dim=0)
        if not torch.isfinite(similarities).all():
            raise ValueError("Non-finite source similarity")
        result = {"checkpoint": HEAD, "revision": HEAD_REVISION, "similarity": score.item()}
        if score.item() < config["novelty_threshold"]:
            return {**result, "status": "unknown", "reason": "no_supported_match",
                    "message": "Unknown source. No supported family passed the model’s similarity threshold."}
        return {**result, "status": "possible_match", "family": config["families"][index.item()],
                "message": "Experimental pixel match to a generator family. Edited photos can match the wrong family."}
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        logger.warning("OpenFake attribution unavailable: %s", exc)
        return {"status": "unavailable", "message": "Source model unavailable. Check access to the OpenFake Hugging Face checkpoints.",
                "checkpoint": HEAD}
