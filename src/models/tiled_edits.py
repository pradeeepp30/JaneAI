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


def tiled_map(detector, image, preview_size, check):
    boxes = tile_boxes(image.size)
    if len(boxes) > 36 or min(image.size) < 64:
        raise ValueError("Native tiled pass supports at most 36 windows and a 64 px minimum side.")
    width, height = image.size
    out_width, out_height = preview_size
    total, weights = np.zeros((out_height, out_width), np.float32), np.zeros((out_height, out_width), np.float32)
    for x0, y0, x1, y1 in boxes:
        check()
        values = detector.predict(image.crop((x0, y0, x1, y1)))["anomaly"]
        x, y = int(x0 * out_width / width), int(y0 * out_height / height)
        right, bottom = int(np.ceil(x1 * out_width / width)), int(np.ceil(y1 * out_height / height))
        size = (right - x, bottom - y)
        taper = np.maximum(.05, np.outer(np.hanning(size[1]), np.hanning(size[0]))).astype(np.float32)
        total[y:bottom, x:right] += cv2.resize(values, size) * taper
        weights[y:bottom, x:right] += taper
    return total / weights, len(boxes)
