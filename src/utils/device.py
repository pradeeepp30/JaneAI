"""Device selection and environment diagnostics utilities."""

from __future__ import annotations

import importlib.metadata
import logging
import os
import platform
from typing import Any

import torch

logger = logging.getLogger(__name__)


def get_device(preferred: str | None = None) -> torch.device:
    """Auto-detect the best available PyTorch compute device (cuda -> mps -> cpu).

    Args:
        preferred: Optional explicit device string (e.g., ``'cpu'``, ``'cuda'``, ``'mps'``).

    Returns:
        Selected :class:`torch.device`.
    """
    preferred = preferred or os.environ.get("JANE_DEVICE")
    if preferred:
        pref = preferred.strip().lower()
        if pref == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if pref == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        if pref == "cpu":
            return torch.device("cpu")
        logger.warning("Requested device '%s' is unavailable; falling back to auto-detect.", preferred)

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def get_environment_info(device: torch.device | None = None) -> dict[str, Any]:
    """Collect compute device and library version metadata for the Models/About tab."""
    dev = device or get_device()
    gpu_name = None
    gpu_vram_gb = None
    if dev.type == "cuda" and torch.cuda.is_available():
        try:
            idx = dev.index or 0
            props = torch.cuda.get_device_properties(idx)
            gpu_name = props.name
            gpu_vram_gb = round(props.total_memory / (1024**3), 2)
        except Exception as exc:  # pragma: no cover - defensive hardware query
            logger.debug("Could not query CUDA device properties: %s", exc)

    return {
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "device": str(dev),
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
        "versions": {
            "torch": _pkg_version("torch"),
            "transformers": _pkg_version("transformers"),
            "timm": _pkg_version("timm"),
            "facenet-pytorch": _pkg_version("facenet-pytorch"),
            "grad-cam": _pkg_version("grad-cam"),
            "shap": _pkg_version("shap"),
            "streamlit": _pkg_version("streamlit"),
            "scikit-learn": _pkg_version("scikit-learn"),
            "opencv-python-headless": _pkg_version("opencv-python-headless"),
        },
    }
