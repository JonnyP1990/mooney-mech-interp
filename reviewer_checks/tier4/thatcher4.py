"""Landmark-placed Thatcherisation for tier 4.

Each eye patch is centred on the centroid of its six landmarks (36-41, 42-47)
and is 1.8 eye widths wide and 0.6 times as high; the mouth patch is centred on
the centroid of landmarks 48-59 and is 1.4 mouth widths wide and
max(0.55 widths, 2 mouth heights) high. Rotation by 180 degrees is about the
patch centre, so each feature stays where it was. The masks, feathering and
blur are those of tier3/thatcher.py.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tier3'))
from thatcher import thatcherise, blur_regions  # noqa: E402


def pts(row, idx):
    return np.array([[row[f'x{i}'], row[f'y{i}']] for i in idx])


def regions(row):
    out = []
    for idx in (range(36, 42), range(42, 48)):
        p = pts(row, idx)
        w = 1.8 * (p[:, 0].max() - p[:, 0].min())
        out.append((p.mean(0), w, 0.6 * w))
    p = pts(row, range(48, 60))
    # mouth
    w = 1.4 * (p[:, 0].max() - p[:, 0].min())
    h = max(0.55 * w, 2 * (p[:, 1].max() - p[:, 1].min()))
    out.append((p.mean(0), w, h))
    return [(int(round(c[0])), int(round(c[1])), int(round(w)) // 2 * 2, int(round(h)) // 2 * 2) for c, w, h in out]


def geometry(row):
    """Automatic screening quantities: yaw asymmetry, roll (degrees), patch overlap, in-bounds."""
    le, re, nose = pts(row, range(36, 42)).mean(0), pts(row, range(42, 48)).mean(0), pts(row, [30])[0]
    iod = np.linalg.norm(re - le)
    yaw = abs(np.linalg.norm(nose - pts(row, [36])[0]) - np.linalg.norm(nose - pts(row, [45])[0])) / iod
    roll = np.degrees(np.arctan2(re[1] - le[1], re[0] - le[0]))
    r = regions(row)
    (x1, _, w1, _), (x2, _, w2, _) = r[0], r[1]
    overlap = (x1 + w1 / 2) > (x2 - w2 / 2)
    eye_y = max(r[0][1] + r[0][3] / 2, r[1][1] + r[1][3] / 2)
    mouth_top = r[2][1] - r[2][3] / 2
    inb = all(cx - w // 2 >= 0 and cy - h // 2 >= 0 and cx + w // 2 <= 256 and cy + h // 2 <= 256 for cx, cy, w, h in r)
    return dict(iod=iod, yaw=yaw, roll=roll, eye_overlap=overlap, eye_mouth_overlap=eye_y > mouth_top, in_bounds=inb)
