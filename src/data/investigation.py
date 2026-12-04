
"""Local image validation, fingerprints, aligned comparison and region inspection."""
from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.data.forensics import png_url

from src.data.ingestion import validate_image
from src.data.fingerprints import compare_fingerprints, fingerprints


def open_image(data: bytes) -> Image.Image:
    validate_image(data)
    with Image.open(io.BytesIO(data)) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def gray_map(values: np.ndarray) -> str:
    return png_url(Image.fromarray(np.clip(values, 0, 255).astype(np.uint8)))


def align(reference: np.ndarray, candidate: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None, dict]:
    """Estimate a similarity transform with ORB and verify its spatial support."""
    if reference.shape == candidate.shape and np.array_equal(reference, candidate):
        return candidate, np.ones(reference.shape[:2], bool), {"status": "identical", "method":"identity", "matrix":[[1,0,0],[0,1,0]], "overlap":1.0}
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
    method = "ORB / RANSAC similarity"
    # Require extra, spatially distributed support before adding perspective degrees of freedom.
    if len(matches) >= 24 and count < .85 * len(matches):
        projective, support = cv2.findHomography(source, dest, cv2.RANSAC, 3)
        if projective is not None and support is not None and support.sum() >= max(20, count * 1.2):
            ch, cw = candidate.shape[:2]
            corners = np.float32([[0,0],[cw,0],[cw,ch],[0,ch]])[:,None,:]
            projected = cv2.perspectiveTransform(corners,projective)
            if (np.isfinite(projected).all() and cv2.isContourConvex(projected)
                    and .1*w*h <= cv2.contourArea(projected, oriented=True) <= 8*w*h):
                matrix, inliers, count = projective, support, int(support.sum())
                method = "ORB / RANSAC homography"
    if matrix is None or count < 12 or count / len(matches) < .45:
        return None, None, {"status": "unreliable", "inliers": count, "reason": "The images did not support a stable similarity transform."}
    area = cv2.contourArea(cv2.convexHull(dest[inliers.ravel().astype(bool)]))
    if area < .04 * h * w:
        return None, None, {"status": "unreliable", "inliers": count, "reason": "Matching features cover too little of the reference."}
    warp = cv2.warpPerspective if matrix.shape == (3,3) else cv2.warpAffine
    mask = warp(np.ones(candidate.shape[:2], np.float32), matrix, (w,h)) >= .999
    if mask.mean() < .15:
        return None, None, {"status": "unreliable", "inliers": count, "reason": "Too little overlapping image area."}
    return warp(candidate, matrix, (w, h)), mask, {
        "status": "aligned", "method":method, "matrix":matrix.tolist(), "inliers": count, "matches": len(matches), "overlap": float(mask.mean()),
    }


def ssim(first: np.ndarray, second: np.ndarray, valid: np.ndarray) -> float | None:
    a, b = (cv2.cvtColor(item, cv2.COLOR_RGB2GRAY).astype(np.float32) for item in (first, second))
    blur = lambda v: cv2.GaussianBlur(v, (11, 11), 1.5)
    ax, bx = blur(a), blur(b)
    values = ((2 * ax * bx + 6.5025) * (2 * (blur(a*b)-ax*bx) + 58.5225)
              / ((ax*ax+bx*bx+6.5025) * (blur(a*a)-ax*ax+blur(b*b)-bx*bx+58.5225)))
    interior = cv2.erode(valid.astype(np.uint8), np.ones((11,11), np.uint8)).astype(bool)
    return float(np.clip(values[interior].mean(), -1, 1)) if interior.any() else None


def compare(first_bytes: bytes, second_bytes: bytes, threshold: int = 8) -> dict:
    images = [open_image(first_bytes), open_image(second_bytes)]
    hashes = [fingerprints(data, image) for data, image in zip((first_bytes, second_bytes), images)]
    similarity = compare_fingerprints(*hashes, threshold)
    dimensions = [list(image.size) for image in images]
    for image in images:
        image.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
    a, b = map(np.asarray, images)
    adjusted, overlap, alignment = align(a, b)
    result = {"original_display_sizes":dimensions,"alignment_input_sizes":[list(im.size) for im in images], "reference": png_url(images[0]), "candidate": png_url(images[1]), "fingerprints": hashes,
              "exact_duplicate": hashes[0]["sha256"] == hashes[1]["sha256"], "phash_distance": similarity['distances']['phash'], "fingerprint_similarity": similarity,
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


def inspect_region(data: bytes, x: int, y: int, radius: int = 48, quality: int = 90, residual_filter: str = "median") -> dict:
    image = open_image(data)
    if not (0 <= x < image.width and 0 <= y < image.height):
        raise ValueError("Lens position lies outside the oriented image.")
    if not 4 <= radius <= 128 or not 1 <= quality <= 100 or residual_filter not in {"median","gaussian"}:
        raise ValueError("Invalid lens settings.")
    box = (max(0, x-radius), max(0, y-radius), min(image.width, x+radius+1), min(image.height, y+radius+1))
    crop = image.crop(box)
    rgb = np.array(crop)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lowpass = cv2.medianBlur(gray, 3) if residual_filter == "median" else cv2.GaussianBlur(gray, (3,3), 0)
    residual = cv2.absdiff(gray, lowpass)
    spectrum = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray.astype(float)-gray.mean()))))
    maps = {"RGB": png_url(crop), "High-pass residual": gray_map(residual.astype(float)*4),
            "Edges": gray_map(cv2.Canny(gray, 40, 100)),
            "Frequency spectrum": gray_map(spectrum * (255/spectrum.max()) if spectrum.max() else spectrum),
            **{channel: gray_map(rgb[:, :, index]) for index, channel in enumerate(("Red","Green","Blue"))}}
    ycc = np.asarray(crop.convert("YCbCr"))
    for index, name in enumerate(("Luminance","Blue chroma","Red chroma")):
        maps[name] = gray_map(ycc[:,:,index])
    maps["Local contrast"] = gray_map(cv2.dilate(gray, None)-cv2.erode(gray, None))
    jpeg_tables = None
    if data.startswith(b"\xff\xd8\xff"):
        # Recompress the full encoded raster so the original block grid is preserved.
        with Image.open(io.BytesIO(data)) as original:
            jpeg_tables = original.quantization
            raster = original.convert("RGB")
            jpeg = io.BytesIO()
            raster.save(jpeg, "JPEG", quality=quality)
            with Image.open(jpeg) as recompressed:
                recompressed.getexif()[274] = original.getexif().get(274, 1)
                oriented = ImageOps.exif_transpose(recompressed).convert("RGB").crop(box)
        maps[f"JPEG ELA · quality {quality}"] = gray_map(cv2.absdiff(rgb, np.asarray(oriented)).mean(axis=2)*4)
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
    return {"statistics":{"mean_absolute_residual":float(residual.mean()), "luminance_std":float(gray.std())},
            "residual_filter":residual_filter, "jpeg_quantization_tables":jpeg_tables, "pixel": rgb[y-box[1], x-box[0]].tolist(), "box": list(box), "size": list(image.size),
            "maps": maps, "fingerprints": fingerprints(data, image),
            "limitations": "Residuals, edges, frequency energy and recompression error are supporting diagnostics."}

