"""Lazy-loading Hugging Face vision classifier wrapper with dynamic label resolution."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
from PIL import Image
from transformers import AutoConfig, AutoImageProcessor, AutoModelForImageClassification

from src.models.registry import PROJECT_ROOT, ModelSpec, resolve_project_path
from src.utils.device import get_device
from src.utils.labels import LabelMapping, LabelMappingError, extract_p_fake, resolve_label_mapping

from src.utils.privacy import safe_error

logger = logging.getLogger(__name__)

DEFAULT_HF_REPLACEMENTS = (
    "prithivMLmods/Deep-Fake-Detector-v2-Model",
    "ashish-001/deepfake-detection-using-ViT",
    "dima806/deepfake_vs_real_image_detection",
)


class ModelLoadError(RuntimeError):
    """Raised when a model fails to download, load, or map labels."""

    def __init__(self, message: str, replacements: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.replacements = replacements or DEFAULT_HF_REPLACEMENTS


@dataclass(frozen=True)
class PredictionDetail:
    """Detailed per-image prediction output including raw class probabilities."""

    p_fake: float
    raw_probs: dict[str, float]
    predicted_raw_label: str
    predicted_canonical: str


class ModelWrapper:
    """Lazy wrapper around a Hugging Face ViT/Swin/DeiT/SigLIP deepfake classifier."""

    def __init__(
        self,
        spec: ModelSpec,
        device: torch.device | None = None,
        base_dir: Path | None = None,
    ) -> None:
        self.spec = spec
        self.device = device or get_device()
        if self.device.type == "cuda":
            # Match the float32 policy used for fitting and evaluation.
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.base_dir = base_dir or PROJECT_ROOT
        self._model: torch.nn.Module | None = None
        self._processor: AutoImageProcessor | None = None
        self._label_mapping: LabelMapping | None = None
        self.checkpoint_revision = spec.revision
        self.last_used = 0.
        self.resident_weight_bytes = 0
        self.parameter_count: int | None = None
        self.load_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None and self._label_mapping is not None

    @property
    def label_mapping(self) -> LabelMapping:
        if self._label_mapping is None:
            self.load()
        assert self._label_mapping is not None
        return self._label_mapping

    @property
    def model(self) -> torch.nn.Module:
        if self._model is None:
            self.load()
        assert self._model is not None
        return self._model

    @property
    def processor(self) -> AutoImageProcessor:
        if self._processor is None:
            self.load()
        assert self._processor is not None
        return self._processor

    def _resolve_source(self) -> str:
        local_path = resolve_project_path(self.spec.source, base_dir=self.base_dir)
        if self.spec.is_local or local_path.exists():
            return str(local_path)
        return self.spec.source

    def load(self) -> None:
        """Download/load processor, config, label mapping, and weights onto ``self.device``."""
        self.last_used = time.monotonic()
        if self.is_loaded:
            self._model.to(self.device)
            return

        source = self._resolve_source()
        replacements = self.spec.replacements or DEFAULT_HF_REPLACEMENTS
        logger.info("Loading model '%s' (%s) on %s", self.spec.name, source, self.device)

        try:
            if self.spec.is_local:
                from src.models.checkpoints import local_revision
                self.checkpoint_revision = local_revision(self.spec, Path(source))
            else:
                from src.models.checkpoints import prepare
                snapshot = prepare(self.spec)
                if self.spec.architecture != "dda":
                    source = str(snapshot)
            if self.spec.is_local and not Path(source).is_dir():
                raise FileNotFoundError(f"Local checkpoint directory does not exist: {source}")

            if self.spec.architecture in {"gend_clip", "gend_pe", "community_forensics", "dda", "bfree"}:
                from src.models.gend import load_gend_clip
                from src.models.research import load_research_model

                if self.spec.architecture == "bfree":
                    from src.models.bfree import load_bfree
                    model, processor = load_bfree(source)
                elif self.spec.architecture == "dda":
                    from src.models.dda import load_dda
                    model, processor = load_dda(source, revision=self.spec.revision)
                elif self.spec.architecture == "gend_clip":
                    model, processor = load_gend_clip(source, revision=self.spec.revision)
                else:
                    model, processor = load_research_model(source, self.spec.architecture, revision=self.spec.revision)
                mapping = resolve_label_mapping(model.config.id2label,
                    self.spec.fake_labels, self.spec.real_labels)
                self._measure(model)
                model.to(self.device).eval()
                self._model, self._processor, self._label_mapping = model, processor, mapping
                self.load_error = None
                logger.info("Loaded '%s': %s", self.spec.name, mapping.summary())
                return

            hf_config = AutoConfig.from_pretrained(source, revision=self.spec.revision, trust_remote_code=False)
            if hf_config.model_type != self.spec.architecture:
                raise ValueError(f"Configured architecture {self.spec.architecture} disagrees with {hf_config.model_type}")
            label_mapping = resolve_label_mapping(
                id2label=getattr(hf_config, "id2label", {}),
                fake_labels=self.spec.fake_labels,
                real_labels=self.spec.real_labels,
            )

            processor = AutoImageProcessor.from_pretrained(source, revision=self.spec.revision, trust_remote_code=False)

            load_kwargs: dict[str, object] = {"revision": self.spec.revision, "trust_remote_code": False, "use_safetensors": True}
            if self.spec.architecture in {"vit", "deit"}:
                load_kwargs["attn_implementation"] = "eager"

            try:
                model = AutoModelForImageClassification.from_pretrained(source, **load_kwargs)
            except (TypeError, ValueError) as exc:
                if "attn_implementation" in load_kwargs:
                    logger.debug(
                        "Model '%s' did not accept attn_implementation='eager' (%s); retrying default.",
                        self.spec.name,
                        exc,
                    )
                    model = AutoModelForImageClassification.from_pretrained(source, revision=self.spec.revision, trust_remote_code=False, use_safetensors=True)
                else:
                    raise

            model.to(self.device)
            model.eval()
            self._measure(model)

            self._model = model
            self._processor = processor
            self._label_mapping = label_mapping
            self.load_error = None
            logger.info("Loaded '%s': %s", self.spec.name, label_mapping.summary())

        except LabelMappingError as exc:
            msg = f"Label mapping error for '{self.spec.name}' ({source}): {safe_error(exc)}"
            self.load_error = msg
            logger.error(msg)
            raise ModelLoadError(msg, replacements=replacements) from exc
        except (OSError, ValueError, RuntimeError, FileNotFoundError) as exc:
            sug = ", ".join(replacements)
            msg = (
                f"Failed to load '{self.spec.name}' from '{source}': {safe_error(exc)}. "
                f"Suggested Hugging Face replacements: {sug}"
            )
            self.load_error = msg
            logger.error(msg)
            raise ModelLoadError(msg, replacements=replacements) from exc

    @staticmethod
    def _extract_logits(outputs: object) -> torch.Tensor:
        logits = getattr(outputs, "logits", outputs)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        return logits

    def _measure(self, model):
        self.parameter_count = sum(p.numel() for p in model.parameters())
        self.resident_weight_bytes = sum(v.numel() * v.element_size()
                                         for v in (*model.parameters(), *model.buffers()))

    def evict(self):
        """Keep lightweight label metadata so completed results remain explainable."""
        self.offload()
        self._model = None
        self.resident_weight_bytes = 0

    def offload(self) -> None:
        """Keep cached weights in host RAM between GPU passes on small GPUs."""
        if self._model is not None:
            self._model.zero_grad(set_to_none=True)
        if self._model is not None and self.device.type == "cuda":
            self._model.to("cpu")
            torch.cuda.empty_cache()

    def preprocess_tensor(self, image: Image.Image) -> torch.Tensor:
        """Preprocess a single PIL image into a ``(1, C, H, W)`` tensor on ``self.device``."""
        rgb = image.convert("RGB")
        self.load()
        inputs = self.processor(images=rgb, return_tensors="pt")
        return inputs["pixel_values"].to(self.device)

    def _forward_probs(self, images: Sequence[Image.Image], batch_size: int = 16,
                       progress_callback: Callable[[int, int], None] | None = None) -> np.ndarray:
        if not images:
            return np.empty((0, len(self.label_mapping.id2label)), dtype=np.float64)

        self.load()
        all_probs: list[np.ndarray] = []
        if self.spec.architecture == "bfree":
            batch_size = 1  # Variable native image sizes; five internal views per image.
        if self.device.type == "cuda" and torch.cuda.get_device_properties(self.device).total_memory <= 6 * 1024**3:
            batch_size = min(batch_size, 2)
        rgb_images = images

        with torch.inference_mode():
            for start in range(0, len(rgb_images), max(1, batch_size)):
                batch = rgb_images[start : start + max(1, batch_size)]
                batch = [img if img.mode == "RGB" else img.convert("RGB") for img in batch]
                inputs = self.processor(images=batch, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                outputs = self.model(**inputs)
                logits = self._extract_logits(outputs)
                probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
                if not np.isfinite(probs).all():
                    raise ValueError(f"Non-finite predictions from '{self.spec.name}'")
                all_probs.append(probs)
                if progress_callback is not None:
                    progress_callback(min(start + max(1, batch_size), len(rgb_images)), len(rgb_images))

        return np.concatenate(all_probs, axis=0)

    def predict_proba(self, images: Sequence[Image.Image], batch_size: int = 16,
                      progress_callback: Callable[[int, int], None] | None = None) -> np.ndarray:
        """Predict probability of the fake class ``p_fake in [0, 1]`` for each image."""
        if not images:
            return np.empty((0,), dtype=np.float64)
        probs = self._forward_probs(images, batch_size=batch_size, progress_callback=progress_callback)
        return extract_p_fake(probs, self.label_mapping)

    def predict_detailed(
        self,
        images: Sequence[Image.Image],
        batch_size: int = 16,
    ) -> list[PredictionDetail]:
        """Return ``p_fake`` plus raw per-label probabilities and canonical class per image."""
        if not images:
            return []
        probs = self._forward_probs(images, batch_size=batch_size)
        p_fakes = extract_p_fake(probs, self.label_mapping)
        mapping = self.label_mapping

        details: list[PredictionDetail] = []
        for row_idx in range(probs.shape[0]):
            row = probs[row_idx]
            top_idx = int(np.argmax(row))
            raw_probs = {
                f"{idx}: {mapping.id2label[idx]}": float(row[idx])
                for idx in sorted(mapping.id2label)
            }
            details.append(
                PredictionDetail(
                    p_fake=float(p_fakes[row_idx]),
                    raw_probs=raw_probs,
                    predicted_raw_label=mapping.id2label[top_idx],
                    predicted_canonical=mapping.index_to_canonical[top_idx],
                )
            )
        return details
