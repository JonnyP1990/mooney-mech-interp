"""Thatcherisation of FFHQ-aligned 256x256 greyscale faces.

FFHQ faces are landmark-aligned, so the eyes and mouth sit at nearly fixed
positions (from the mean of 300 faces: eyes at x 95 and 160, y 120; mouth at
x 128, y 187). `thatcherise` rotates each region by 180 degrees in place (the classic
Thatcherisation), with a
feathered elliptical mask so that no hard edge is introduced.
"""
import cv2
import numpy as np

REGIONS = [(95, 120, 46, 30), (160, 120, 46, 30), (128, 187, 76, 38)]  # cx, cy, w, h


def _mask(w, h):
    yy, xx = np.mgrid[:h, :w]
    r = ((xx - (w - 1) / 2) / (w / 2)) ** 2 + ((yy - (h - 1) / 2) / (h / 2)) ** 2
    m = np.clip((1.0 - r) / 0.35, 0, 1)
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5)


def thatcherise(g, regions=REGIONS):
    out = g.astype(np.float32).copy()
    for cx, cy, w, h in regions:
        y0, x0 = cy - h // 2, cx - w // 2
        patch = out[y0:y0 + h, x0:x0 + w]
        m = _mask(w, h)
        out[y0:y0 + h, x0:x0 + w] = m * patch[::-1, ::-1] + (1 - m) * patch
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def blur_regions(g, sigma, regions=REGIONS):
    """Control: blur the same regions with the same masks, keeping feature orientation."""
    out = g.astype(np.float32).copy()
    blurred = cv2.GaussianBlur(out, (0, 0), sigma)
    for cx, cy, w, h in regions:
        y0, x0 = cy - h // 2, cx - w // 2
        m = _mask(w, h)
        out[y0:y0 + h, x0:x0 + w] = m * blurred[y0:y0 + h, x0:x0 + w] + (1 - m) * out[y0:y0 + h, x0:x0 + w]
    return np.clip(np.round(out), 0, 255).astype(np.uint8)
