"""Build the tier-2 stimuli and stimulus list (see PREDICTIONS.md).

Run from the project root:  python reviewer_checks/tier2/make_stimuli_tier2.py

Writes reviewer_checks/tier2/stimuli/<set>/<source>/<condition>.png and
reviewer_checks/tier2/stimuli/stimulus_list.csv. Condition names:
  <stim>_<orient>   stim in gray, mooney, noise40 ... blur8; orient in
                    up, rot (in-place 180-degree rotation of the pasted block),
                    refl (vertical reflection of the whole canvas)
  mooney_up_r2      Mooney, upright, second jitter realisation
"""
import json
from pathlib import Path
import sys
import zlib

import cv2
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from make_stimuli import mooney
from degrade import degrade

STIM = ROOT / 'mooney_stimuli'
OUT = HERE / 'stimuli'
SEED = 20261014
DEGRADATIONS = ([('noise', v) for v in [40, 90, 120, 160]] +
                [('contrast', v) for v in [0.3, 0.15, 0.11, 0.08]] +
                [('blur', v) for v in [2, 4, 6, 8]])


def tag(fam, lev):
    return f'{fam}{lev:g}'.replace('.', 'p')


def jitter_params(rng):
    s = rng.uniform(0.45, 0.8)
    n = int(round(256 * s))
    y, x = rng.integers(0, 256 - n + 1, size=2)
    return dict(scale=s, n=n, x=int(x), y=int(y))


def compose(g, p):
    small = cv2.resize(g, (p['n'], p['n']), interpolation=cv2.INTER_AREA)
    canvas = np.full_like(g, int(round(g.mean())))
    canvas[p['y']:p['y'] + p['n'], p['x']:p['x'] + p['n']] = small
    return canvas


def rot_inplace(a, p):
    a = a.copy()
    y, x, n = p['y'], p['x'], p['n']
    a[y:y + n, x:x + n] = a[y:y + n, x:x + n][::-1, ::-1]
    return a


def sources(rng):
    prov = json.loads((ROOT / 'experiment_results/tables/provenance.json').read_text())
    used = {Path(b).stem for b in prov['calibration_base_names'] + prov['analysis_base_names']}
    groups = pd.read_csv(HERE / 'orientation_groups.csv').set_index('category').group
    dirs = sorted(d.name for d in STIM.iterdir() if d.is_dir() and d.name not in used)
    faces = [d for d in dirs if d[0].isdigit()]
    objs = pd.DataFrame({'stem': [d for d in dirs if not d[0].isdigit()]})
    objs['category'] = objs.stem.str.rsplit('_', n=1).str[0]
    pick = lambda frame, k: frame.sample(k, random_state=int(rng.integers(2**31)))
    F = list(rng.choice(faces, 400, replace=False))
    O = pd.concat([pick(g, 8) for _, g in objs.groupby('category')])
    rest = objs[~objs.stem.isin(O.stem)]
    M = pd.concat([pick(g, 20) for c, g in rest.groupby('category') if groups[c] == 'mono'])
    P = pd.concat([pick(g, 20) for c, g in rest.groupby('category') if groups[c] == 'poly'])
    out = [('F', s, 'face') for s in sorted(F)]
    for name, frame in [('O', O), ('M', M), ('P', P)]:
        out += [(name, r.stem, r.category) for r in frame.itertuples()]
    assert len({s for _, s, _ in out}) == len(out) == 400 + 400 + 400 + 260
    return out


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for group, stem, category in sources(rng):
        ext = '.png' if group == 'F' else '.jpg'
        g = np.asarray(Image.open(STIM / stem / f'gray{ext}').convert('L'))
        assert g.shape == (256, 256), (stem, g.shape)
        p1, p2 = jitter_params(rng), jitter_params(rng)
        canvas = compose(g, p1)
        stims = {'gray': canvas, 'mooney': mooney(canvas)}
        conds = {}
        for k, a in stims.items():
            conds[f'{k}_up'], conds[f'{k}_rot'] = a, rot_inplace(a, p1)
        if group in 'FO':
            for fam, lev in DEGRADATIONS:
                seed = zlib.crc32(f'{stem}|{fam}|{lev}'.encode())
                a = degrade(canvas, fam, lev, np.random.default_rng(seed))
                conds[f'{tag(fam, lev)}_up'], conds[f'{tag(fam, lev)}_rot'] = a, rot_inplace(a, p1)
        if group in 'FMP':
            for k, a in stims.items():
                conds[f'{k}_refl'] = a[::-1].copy()
            conds['mooney_up_r2'] = mooney(compose(g, p2))
        for cond, a in conds.items():
            path = OUT / group / stem / f'{cond}.png'
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(a).save(path)
            rows.append(dict(key=f'{group}/{stem}/{cond}', group=group, stem=stem, category=category,
                             is_face=group == 'F', condition=cond, path=str(path),
                             scale=p1['scale'], x=p1['x'], y=p1['y'], n=p1['n']))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'stimulus_list.csv', index=False)
    print(df.groupby('group').agg(sources=('stem', 'nunique'), images=('key', 'size')))
    print(len(df), 'images')


if __name__ == '__main__':
    main()
