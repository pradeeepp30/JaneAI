"""Check native JPEG coefficient preparation and the optional official model."""
import io

import numpy as np
import pytest
from PIL import Image

from src.models.catnet import FILES, ROOT, input_tensor, read_jpeg, run_catnet, tile_starts


def jpeg_bytes(orientation=1):
    image = Image.fromarray(np.random.default_rng(23).integers(0, 255, (91, 113, 3), dtype=np.uint8))
    exif = Image.Exif()
    exif[274] = orientation
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=88, exif=exif)
    return buffer.getvalue()


def test_jpeg_uses_original_quantized_blocks_and_padding():
    pytest.importorskip("jpeglib")
    rgb, coefficients, quantization, orientation, size = read_jpeg(jpeg_bytes(6))
    assert rgb.shape[:2] == coefficients.shape == (96, 120)
    assert size == (113, 91)
    assert orientation == 6
    assert np.any(coefficients)
    assert quantization.shape == (8, 8)
    tensor = input_tensor(rgb, coefficients)[0]
    assert tensor.shape == (24, 96, 120)
    assert (tensor[3:].sum(dim=0) == 1).all()
    assert all(index % 8 == 0 for index in tile_starts(808))


def test_real_checkpoint_projects_odd_rotated_jpeg_to_display_coordinates():
    pytest.importorskip("jpeglib")
    if not all((ROOT / path).is_file() for path in FILES):
        pytest.skip("Install the optional CAT-Net checkpoint")
    upright, signature = run_catnet(jpeg_bytes(), "cpu", lambda: None)
    rotated, _ = run_catnet(jpeg_bytes(6), "cpu", lambda: None)
    normal = upright["anomaly"]
    assert normal.shape == (91, 113)
    assert normal.min() < normal.max()
    assert np.isfinite(normal).all()
    np.testing.assert_allclose(rotated["anomaly"], np.rot90(normal, k=-1), atol=1e-6)
    assert signature.endswith(":cpu")
