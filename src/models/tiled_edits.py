"""Optional overlap-blended native-scale TruFor localization."""
import cv2
import numpy as np


def tile_boxes(size, tile=512, stride=384):
    def starts(length):
        end = max(0, length - tile)
        return sorted({*range(0, end, stride), end})
    width, height = size
    return [(x, y, min(x + tile, width), min(y + tile, height))
            for y in starts(height) for x in starts(width)]


def tiled_map(detector, image, preview_size, check, tile=512, overlap=128, progress=None):
    if not 64 <= tile <= 512 or not 0 <= overlap < tile:
        raise ValueError("Invalid tile dimensions or overlap.")
    stride = tile-overlap
    window_count = np.prod([1 + (max(0, side-tile)+stride-1)//stride for side in image.size], dtype=np.int64)
    if window_count > 36:
        raise ValueError("Native tiled pass exceeds the 36-window budget.")
    boxes = tile_boxes(image.size,tile,stride)
    if len(boxes) > 36 or min(image.size) < 64:
        raise ValueError("Native tiled pass supports at most 36 windows and a 64 px minimum side.")
    width, height = image.size
    out_width, out_height = preview_size
    total, weights = np.zeros((out_height, out_width), np.float32), np.zeros((out_height, out_width), np.float32)
    for index,(x0, y0, x1, y1) in enumerate(boxes):
        check()
        values = detector.predict(image.crop((x0, y0, x1, y1)))["anomaly"]
        x, y = int(x0 * out_width / width), int(y0 * out_height / height)
        right, bottom = int(np.ceil(x1 * out_width / width)), int(np.ceil(y1 * out_height / height))
        size = (right - x, bottom - y)
        taper = np.maximum(.05, np.outer(np.hanning(size[1]), np.hanning(size[0]))).astype(np.float32)
        total[y:bottom, x:right] += cv2.resize(values, size) * taper
        weights[y:bottom, x:right] += taper
        if progress:
            progress(index+1,len(boxes))
    return total / weights, len(boxes)
