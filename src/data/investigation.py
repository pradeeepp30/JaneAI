
"""Local image validation, fingerprints, aligned comparison and region inspection."""
from __future__ import annotations

import hashlib
import io
import warnings

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.data.forensics import png_url

FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}
MAX_PIXELS = 25_000_000


def validate_image(data: bytes) -> str:
    """Check the actual format and decoded size independently of the filename."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in FORMATS:
                raise ValueError("Unsupported image format.")
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Image exceeds the 25 megapixel limit.")
            kind = image.format
            image.verify()
    return kind


def open_image(data: bytes) -> Image.Image:
    validate_image(data)
    with Image.open(io.BytesIO(data)) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def perceptual_hash(image: Image.Image) -> str:
    image = image.copy()
    image.thumbnail((256, 256), Image.Resampling.LANCZOS)
    gray = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    coefficients = cv2.dct(gray)[:8, :8].ravel()[1:]
    bits = coefficients > np.median(coefficients)
    return f"{int(''.join(str(int(bit)) for bit in bits), 2):016x}"


def fingerprints(data: bytes, image: Image.Image) -> dict:
    return {"sha256": hashlib.sha256(data).hexdigest(), "phash": perceptual_hash(image)}


def gray_map(values: np.ndarray) -> str:
    return png_url(Image.fromarray(np.clip(values, 0, 255).astype(np.uint8)))


def align(reference: np.ndarray, candidate: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None, dict]:
    """Estimate a similarity transform with ORB and verify its spatial support."""
    if reference.shape == candidate.shape and np.array_equal(reference, candidate):
        return candidate, np.ones(reference.shape[:2], bool), {"status": "identical"}
    orb = cv2.ORB_create(1800)
    first, a = orb.detectAndCompute(cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY), None)
    second, b = orb.detectAndCompute(cv2.cvtColor(candidate, cv2.COLOR_RGB2GRAY), None)
    if a is None or b is None or len(a) < 2:
        return None, None, {"status": "unreliable", "reason": "Too few distinct matching features."}
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(b, a, k=2)
    matches = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
    if len(matches) < 12:
        return None, None, {"status": "unreliable", "matches": len(matches), "reason": "Too few consistent feature matches."}
    source = np.float32([second[m.queryIdx].pt for m in matches])
    dest = np.float32([first[m.trainIdx].pt for m in matches])
    matrix, inliers = cv2.estimateAffinePartial2D(source, dest, method=cv2.RANSAC, ransacReprojThreshold=3)
    count = int(inliers.sum()) if inliers is not None else 0
    h, w = reference.shape[:2]
    if matrix is None or count < 12 or count / len(matches) < .45:
        return None, None, {"status": "unreliable", "inliers": count, "reason": "The images did not support a stable similarity transform."}
    area = cv2.contourArea(cv2.convexHull(dest[inliers.ravel().astype(bool)]))
    if area < .04 * h * w:
        return None, None, {"status": "unreliable", "inliers": count, "reason": "Matching features cover too little of the reference."}
    mask = cv2.warpAffine(np.ones(candidate.shape[:2], np.uint8), matrix, (w, h), flags=cv2.INTER_NEAREST).astype(bool)
    if mask.mean() < .15:
        return None, None, {"status": "unreliable", "inliers": count, "reason": "Too little overlapping image area."}
    return cv2.warpAffine(candidate, matrix, (w, h)), mask, {
        "status": "aligned", "inliers": count, "matches": len(matches), "overlap": float(mask.mean()),
    }


def ssim(first: np.ndarray, second: np.ndarray, valid: np.ndarray) -> float | None:
    a, b = (cv2.cvtColor(item, cv2.COLOR_RGB2GRAY).astype(np.float32) for item in (first, second))
    blur = lambda v: cv2.GaussianBlur(v, (11, 11), 1.5)
    ax, bx = blur(a), blur(b)
    values = ((2 * ax * bx + 6.5025) * (2 * (blur(a*b)-ax*bx) + 58.5225)
              / ((ax*ax+bx*bx+6.5025) * (blur(a*a)-ax*ax+blur(b*b)-bx*bx+58.5225)))
    interior = cv2.erode(valid.astype(np.uint8), np.ones((11,11), np.uint8)).astype(bool)
    return float(np.clip(values[interior].mean(), -1, 1)) if interior.any() else None


def compare(first_bytes: bytes, second_bytes: bytes) -> dict:
    images = [open_image(first_bytes), open_image(second_bytes)]
    hashes = [fingerprints(data, image) for data, image in zip((first_bytes, second_bytes), images)]
    distance = (int(hashes[0]["phash"], 16) ^ int(hashes[1]["phash"], 16)).bit_count()
    for image in images:
        image.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
    a, b = map(np.asarray, images)
    adjusted, overlap, alignment = align(a, b)
    result = {"reference": png_url(images[0]), "candidate": png_url(images[1]), "fingerprints": hashes,
              "exact_duplicate": hashes[0]["sha256"] == hashes[1]["sha256"], "phash_distance": distance,
              "alignment": alignment, "limitations": "Differences may arise from compression, lighting, capture position or edits. pHash distance is a similarity clue."}
    if adjusted is None:
        return result
    difference = cv2.absdiff(a, adjusted).mean(axis=2)
    difference[~overlap] = 0
    binary = ((difference >= 20) & overlap).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary)
    regions = sorted((list(map(int, row)) for row in stats[1:] if row[4] >= 16), key=lambda row: -row[4])[:30]
    result.update(aligned=png_url(Image.fromarray(adjusted)), difference=gray_map(difference),
                  ssim=ssim(a, adjusted, overlap), regions=[row[:4] for row in regions],
                  map_size=list(images[0].size), region_threshold=20)
    return result


def inspect_region(data: bytes, x: int, y: int) -> dict:
    image = open_image(data)
    if not (0 <= x < image.width and 0 <= y < image.height):
        raise ValueError("Lens position lies outside the oriented image.")
    box = (max(0, x-48), max(0, y-48), min(image.width, x+49), min(image.height, y+49))
    crop = image.crop(box)
    rgb = np.array(crop)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    residual = cv2.absdiff(gray, cv2.medianBlur(gray, 3))
    spectrum = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray.astype(float)-gray.mean()))))
    maps = {"RGB": png_url(crop), "High-pass residual": gray_map(residual.astype(float)*4),
            "Edges": gray_map(cv2.Canny(gray, 40, 100)),
            "Frequency spectrum": gray_map(spectrum * (255/spectrum.max()) if spectrum.max() else spectrum),
            **{channel: gray_map(rgb[:, :, index]) for index, channel in enumerate(("Red","Green","Blue"))}}
    if data.startswith(b"\xff\xd8\xff"):
        # Recompress the full encoded raster so the original block grid is preserved.
        with Image.open(io.BytesIO(data)) as original:
            raster = original.convert("RGB")
            jpeg = io.BytesIO()
            raster.save(jpeg, "JPEG", quality=90)
            with Image.open(jpeg) as recompressed:
                recompressed.getexif()[274] = original.getexif().get(274, 1)
                oriented = ImageOps.exif_transpose(recompressed).convert("RGB").crop(box)
        maps["JPEG ELA · quality 90"] = gray_map(cv2.absdiff(rgb, np.asarray(oriented)).mean(axis=2)*4)
        channel = gray.astype(float)
        horizontal = np.zeros(gray.shape)
        vertical = np.zeros(gray.shape)
        horizontal[:,1:] = np.abs(np.diff(channel, axis=1))
        vertical[1:,:] = np.abs(np.diff(channel, axis=0))
        # Coordinates refer to the stored block grid. Rotations that exchange or
        # reflect axes are handled by projecting a full-image index grid.
        with Image.open(io.BytesIO(data)) as encoded:
            orient = encoded.getexif().get(274, 1)
        if orient == 1:
            block_x = (np.arange(box[0], box[2]) % 8 == 0)[None, :]
            block_y = (np.arange(box[1], box[3]) % 8 == 0)[:, None]
            maps["JPEG block boundary jumps"] = gray_map(np.maximum(horizontal*block_x, vertical*block_y)*2)
    return {"pixel": rgb[y-box[1], x-box[0]].tolist(), "box": list(box), "size": list(image.size),
            "maps": maps, "fingerprints": fingerprints(data, image),
            "limitations": "Residuals, edges, frequency energy and recompression error are supporting diagnostics."}

