"""Greyscale degradations for the tier-2 difficulty-matching experiment.

noise     additive Gaussian pixel noise, sd = level (0-255 scale)
contrast  contrast scaled by level about the image mean, plus fixed noise
          (sd 8) so that low contrast cannot be undone by renormalisation
blur      Gaussian blur with sigma = level pixels
All outputs are clipped to 0-255 uint8. The noise field is drawn from `rng`;
callers pass a generator seeded per source image, so the upright and
inverted versions of an image are reflections of the same degraded image.
"""
import cv2
import numpy as np


def degrade(g, family, level, rng):
    g = g.astype(np.float32)
    if family == 'noise':
        out = g + rng.normal(0, level, g.shape) if level else g
    elif family == 'contrast':
        out = g.mean() + level * (g - g.mean()) + rng.normal(0, 8, g.shape)
    elif family == 'blur':
        out = cv2.GaussianBlur(g, (0, 0), level) if level else g
    else:
        raise ValueError(family)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)
