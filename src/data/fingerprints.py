"""Pixel fingerprints for local comparison. Hash proximity is a heuristic."""
import hashlib

import cv2
import numpy as np
from PIL import Image


def perceptual_hash(image: Image.Image) -> str:
    image = image.copy()
    image.thumbnail((256, 256), Image.Resampling.LANCZOS)
    gray = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    coefficients = cv2.dct(gray)[:8, :8].ravel()[1:]
    return _hex(coefficients > np.median(coefficients))


def _hex(bits):
    return f"{int(''.join('1' if bit else '0' for bit in bits), 2):016x}"


def fingerprints(data: bytes, image: Image.Image, digest: str | None = None) -> dict:
    gray = np.asarray(image.resize((9, 8), Image.Resampling.LANCZOS).convert("L"))
    return {"sha256": digest or hashlib.sha256(data).hexdigest(), "phash": perceptual_hash(image),
            "dhash": _hex((gray[:, 1:] > gray[:, :-1]).ravel())}


def compare_fingerprints(first: dict, second: dict, threshold: int = 8) -> dict:
    if not 0 <= threshold <= 64:
        raise ValueError("Fingerprint threshold must be between 0 and 64 bits.")
    distances = {key: (int(first[key],16) ^ int(second[key],16)).bit_count()
                 for key in ("phash", "dhash")}
    exact = first["sha256"] == second["sha256"]
    similar = max(distances.values()) <= threshold
    return {"relationship": "exact_duplicate" if exact else "visually_similar" if similar else "low_hash_similarity",
            "distances": distances, "threshold": threshold}
