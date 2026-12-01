"""Focused checks for evidence geometry and taxonomy abstention."""
import cv2
import numpy as np
from PIL import Image

from src.data.forensics import block_statistics, copy_move, inspect_forensics
from src.models.hybrid import assess_hybrid
from src.models.tiled_edits import tile_boxes


def test_native_tiles_cover_edges_and_overlap():
    boxes = tile_boxes((1025, 765))
    coverage = np.zeros((765, 1025), dtype=np.uint8)
    for x, y, right, bottom in boxes:
        coverage[y:bottom, x:right] += 1
    assert coverage.min() == 1
    assert coverage.max() > 1


def test_residual_and_frequency_respond_to_texture():
    pixels = np.full((128, 256), 128, dtype=np.uint8)
    pixels[:, 128:] = np.random.default_rng(1).integers(0, 255, (128, 128), dtype=np.uint8)
    noise, frequency = block_statistics(pixels)
    assert noise[0, 0] == frequency[0, 0] == 0
    assert noise[0, 1] > 0 and frequency[0, 1] > 0


def test_copy_move_repeated_patch_has_supported_matches():
    rng = np.random.default_rng(38)
    image = rng.integers(0, 255, (400, 600), dtype=np.uint8)
    patch = cv2.GaussianBlur(image[40:180, 40:180], (5, 5), 1)
    image[40:180, 40:180] = patch
    image[215:355, 335:475] = patch
    mask, _, pairs = copy_move(image)
    assert pairs >= 4
    assert mask[40:180, 40:180].any() and mask[215:355, 335:475].any()


def test_jpeg_error_level_is_format_specific():
    image = Image.new("RGB", (36, 40), "gray")
    assert not inspect_forensics(image, "image/png")["jpeg_error_level_available"]
    assert any(item["name"] == "JPEG error level" for item in inspect_forensics(image, "image/jpeg")["items"])


def test_unfitted_taxonomy_never_uses_metadata_as_proof(tmp_path):
    result = {"verdict": "Likely Fake", "file_properties": {"credentials": {"status": "trusted"}}}
    output = assess_hybrid(result, tmp_path / "missing.json")
    assert output["classification"] == "Inconclusive"
    assert "probabilities" not in output
