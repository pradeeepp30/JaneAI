"""CAT-Net v2 adapter for original JPEGs using the authors' pinned network."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import tempfile
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from safetensors.torch import load_file

from src.models.registry import PROJECT_ROOT

ROOT = PROJECT_ROOT / "checkpoints/catnet"
REVISION = "5eb85900b0e72423c95a8d41bc835b86c8671f8a"
FILES = {
    "network_CAT.py": "7177d18a814d6eb55f43eee77aa652f5c9983ecbfc1d392f55a7261339ffc00f",
    "CAT_full.yaml": "81210f5f283504549d4e15a162bda453caea8b1692022d816a46bcc5427ed95d",
    "model.safetensors": "9e537fcffda40eebd366ceabbec680523d456a817753d1953dab703633a6da71",
}
ORIENTATIONS = {
    2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE, 8: Image.Transpose.ROTATE_90,
}
TILE, STRIDE, MAX_WINDOWS = 512, 384, 36


class ModelSettings(dict):
    __getattr__ = dict.__getitem__


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _hash(stream)


def _hash(stream) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def tile_starts(length: int) -> list[int]:
    # Raster has been padded to a JPEG block multiple before splitting.
    end = max(0, length - TILE)
    return sorted({*range(0, end, STRIDE), end})


def input_tensor(rgb: np.ndarray, coefficients: np.ndarray) -> torch.Tensor:
    """Match upstream RGB normalization and 21 magnitude bins."""
    rgb_tensor = (torch.from_numpy(rgb.transpose(2, 0, 1)) - 127.5) / 127.5
    magnitude = np.abs(coefficients.astype(np.int32)).clip(0, 20)
    volume = torch.from_numpy(magnitude[None] == np.arange(21)[:, None, None]).float()
    return torch.cat((rgb_tensor, volume)).unsqueeze(0)


@lru_cache(maxsize=1)
def load_catnet(stamps: tuple) -> torch.nn.Module:
    """Verify artifacts and load only trusted tensor state into the upstream network."""
    for name, digest in FILES.items():
        if file_digest(ROOT / name) != digest:
            raise ValueError(f"CAT-Net v2 file failed verification: {name}.")
    spec = importlib.util.spec_from_file_location("jane_catnet_official", ROOT / "network_CAT.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = yaml.safe_load((ROOT / "CAT_full.yaml").read_text(encoding="utf-8"))
    model = module.CAT_Net(SimpleNamespace(
        MODEL=SimpleNamespace(EXTRA=ModelSettings(config["MODEL"]["EXTRA"])),
        DATASET=SimpleNamespace(**config["DATASET"]),
    ))
    model.load_state_dict(load_file(str(ROOT / "model.safetensors")), strict=True, assign=True)
    return model.eval()


def read_jpeg(content: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, int | None, tuple[int, int]]:
    import jpeglib

    with Image.open(io.BytesIO(content)) as image:
        if image.format != "JPEG" or image.width * image.height > 25_000_000:
            raise ValueError("CAT-Net requires a JPEG within the image size limit.")
        if image.mode not in {"L", "RGB"}:
            raise ValueError("CAT-Net requires a grayscale or RGB JPEG.")
        width, height = image.size
        orientation = image.getexif().get(274)
        h = max(64, (height + 7) // 8 * 8)
        w = max(64, (width + 7) // 8 * 8)
        if len(tile_starts(h)) * len(tile_starts(w)) > MAX_WINDOWS:
            raise ValueError("CAT-Net skipped this image because it exceeds the native tile budget.")
        rgb = np.full((h, w, 3), 127.5, np.float32)
        rgb[:height, :width] = np.asarray(image.convert("RGB"))
    # jpeglib requires a path. Use an isolated, short-lived directory and never re-encode.
    with tempfile.TemporaryDirectory(prefix="jane-catnet-") as temporary:
        source = Path(temporary) / "upload.jpg"
        source.write_bytes(content)
        jpeg = jpeglib.read_dct(str(source))
        blocks = jpeg.Y
        qt = jpeg.qt[int(jpeg.quant_tbl_no[0])].astype(np.float32)
    if (blocks.shape != ((height + 7)//8, (width + 7)//8, 8, 8) or qt.shape != (8, 8)):
        raise ValueError("CAT-Net could not align luminance coefficients to the original raster.")
    coefficients = np.zeros((h, w), np.int16)
    coefficients[:blocks.shape[0]*8, :blocks.shape[1]*8] = blocks.transpose(0, 2, 1, 3).reshape(
        blocks.shape[0]*8, blocks.shape[1]*8)
    return rgb, coefficients, qt, orientation, (width, height)


@torch.inference_mode()
def run_catnet(content: bytes, device: str, check_cancel, *, full_frame: bool = False) -> tuple[dict, str]:
    if any(not (ROOT / name).is_file() for name in FILES):
        raise ValueError("CAT-Net v2 is unavailable. Install its checkpoint with scripts/install_catnet.py.")
    rgb, coefficients, qt, orientation, size = read_jpeg(content)
    stamps = tuple((p.stat().st_size, p.stat().st_mtime_ns) for p in (ROOT / name for name in FILES))
    model = load_catnet(stamps)
    check_cancel()
    height, width = coefficients.shape
    if full_frame and height * width > 1024 * 1024:
        raise ValueError("Experimental full-frame CAT-Net is bounded to one megapixel.")
    tile_height, tile_width = (height,width) if full_frame else (TILE,TILE)
    starts_y, starts_x = ([0],[0]) if full_frame else (tile_starts(height),tile_starts(width))
    windows = []
    accum, weights = np.zeros(coefficients.shape, np.float32), np.zeros(coefficients.shape, np.float32)
    try:
        model.to(device)
        table = torch.from_numpy(qt)[None, None].to(device)
        for y in starts_y:
            for x in starts_x:
                check_cancel()
                region = np.s_[y:y+tile_height, x:x+tile_width]
                tensor = input_tensor(rgb[region], coefficients[region]).to(device)
                logits = model(tensor, table)
                windows.append({"origin":[x,y], "input_size":list(reversed(tensor.shape[-2:])),
                                "logit_size":list(reversed(logits.shape[-2:]))})
                heat = F.interpolate(logits, size=coefficients[region].shape, mode="bilinear",
                                     align_corners=False).softmax(dim=1)[0, 1].cpu().numpy()
                taper = np.maximum(0.05, np.outer(np.hanning(heat.shape[0]), np.hanning(heat.shape[1])))
                accum[region] += heat * taper
                weights[region] += taper
    finally:
        model.cpu()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    signal = Image.fromarray(np.clip((accum / weights)[:size[1], :size[0]], 0, 1))
    if orientation in ORIENTATIONS:
        signal = signal.transpose(ORIENTATIONS[orientation])
    blocks = coefficients[:((size[1]+7)//8)*8, :((size[0]+7)//8)*8]
    count = blocks.size//64
    nonzero_ac = np.count_nonzero(blocks)-np.count_nonzero(blocks[::8,::8])
    compression = {"luminance_blocks":count, "quantization_table":qt.astype(int).tolist(),
                   "nonzero_quantized_ac_fraction":float(nonzero_ac/(63*count))}
    protocol = "full-frame" if full_frame else "512x384"
    return {"anomaly": np.asarray(signal),"windows":windows,"jpeg_coefficients":compression}, f"catnet-v2-jpeg-native-{protocol}-f32-v1:{FILES['model.safetensors']}:{device}"
