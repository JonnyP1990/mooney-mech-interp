"""Pilot: choose greyscale degradation levels on calibration images only.

Run from the project root:  python reviewer_checks/tier2/pilot_degradation.py

Uses 40 face and 40 object jittered greyscale images from the calibration
split (never used in the tier-2 analysis), upright only, and reports mean
P(correct) and accuracy for each candidate level of three degradation
families. The aim is to find levels whose upright face accuracy spans the
range from ceiling down to the Mooney level (about 85%).
"""
from pathlib import Path
import sys
import zlib

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import run_paligemma as rp
from degrade import degrade

FAMILIES = {'noise': [0, 40, 80, 120, 160],
            'contrast': [1, 0.3, 0.15, 0.08, 0.04],
            'blur': [0, 4, 8, 12, 16]}


def main():
    m = pd.read_csv(HERE.parent / 'runs/jit_meta.csv')
    m = m[(m.split == 'cal') & (m.condition == 'gray_intact')]
    rng = np.random.default_rng(0)
    pick = pd.concat([g.sample(40, random_state=0) for _, g in m.groupby('is_face_stimulus')])
    model, processor, ids = rp.load()
    out = HERE / 'pilot'
    out.mkdir(exist_ok=True)
    rows = []
    for r in pick.itertuples():
        g = np.asarray(Image.open(r.path).convert('L'))
        for fam, levels in FAMILIES.items():
            for lev in levels:
                p = out / f'{Path(r.base_name).stem}_{fam}_{lev}.png'
                Image.fromarray(degrade(g, fam, lev, np.random.default_rng(zlib.crc32(r.base_name.encode())))).save(p)
                _, _, row = rp.run_one(model, processor, ids, p)
                pc = row['p_face_norm'] if r.is_face_stimulus else 1 - row['p_face_norm']
                rows.append(dict(face=r.is_face_stimulus, family=fam, level=lev, p_correct=pc))
    d = pd.DataFrame(rows)
    d.to_csv(HERE / 'pilot_degradation.csv', index=False)
    print(d.groupby(['family', 'level', 'face']).p_correct
          .agg(mean='mean', acc=lambda x: (x > 0.5).mean()).unstack('face').round(3).to_string())


if __name__ == '__main__':
    main()
