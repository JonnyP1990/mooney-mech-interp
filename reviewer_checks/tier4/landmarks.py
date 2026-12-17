"""68-point landmarks (face_alignment, SFD detector) for unscreened tier-3 candidates.

Candidates are taken in seed order from tier3/thatcher_candidates.csv, starting
after the 500 screened for tier 3 (ranks 500 onwards), so no face overlaps the
paper, tier 2 or tier 3. Writes tier4/landmarks.csv (rank, stem, n_faces, x0..x67, y0..y67).
Usage: python reviewer_checks/tier4/landmarks.py <first_rank> <last_rank_exclusive>
"""
from pathlib import Path
import sys

import face_alignment
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main(a, b):
    cand = pd.read_csv(ROOT / 'reviewer_checks/tier3/thatcher_candidates.csv', dtype={'stem': str})
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device=dev, face_detector='sfd')
    rows = []
    for rank in tqdm(range(a, b), mininterval=30):
        stem = cand.stem[rank]
        g = np.asarray(Image.open(ROOT / f'mooney_stimuli/{stem}/gray.png').convert('RGB'))
        pts = fa.get_landmarks(g)
        row = dict(rank=rank, stem=stem, n_faces=0 if pts is None else len(pts))
        if pts:
            # keep the face nearest the image centre
            p = min(pts, key=lambda q: np.linalg.norm(q.mean(0) - 128))
            row.update({f'x{i}': p[i, 0] for i in range(68)} | {f'y{i}': p[i, 1] for i in range(68)})
        rows.append(row)
    pd.DataFrame(rows).to_csv(HERE / 'landmarks.csv', index=False)
    print('wrote', len(rows))


if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]))
