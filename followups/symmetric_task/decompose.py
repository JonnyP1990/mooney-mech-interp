"""EXPLORATORY (2026-12-04): per-category inversion losses with pair-specific response bias removed.

Model (log-odds = the model's own logit difference between the two answer tokens):
    C_A in pair AB = l_A + b_AB,   C_B in pair AB = l_B - b_AB
so the separation loss L_AB = C_A + C_B = l_A + l_B is bias-free. Six pairs, five losses:
    l_face (est. 1) = (L_face-car + L_face-house - L_car-house) / 2
    l_face (est. 2) = (L_face-chair + L_face-tv - L_chair-tv) / 2
The two estimates test the additivity assumption. Object losses follow from l_X = L_face-X - l_face.
Bias-free FIE = l_face - mean(l_objects). Writes outputs/decompose.txt.
"""
import numpy as np
import pandas as pd

import analyse as A
import measures as M
from config import OUT

OBJ = ['car', 'house', 'chair', 'tv']
LOG = []


def say(s=''):
    print(s)
    LOG.append(s)


def main():
    df = pd.read_csv(OUT / 'behaviour.csv')
    sources = pd.read_csv(OUT / 'manifest.csv')
    full = {k: g.stem.to_numpy() for k, g in sources.groupby('category')}
    z = M.image_z(df)
    say('EXPLORATORY. Bias-free per-category inversion losses (log-odds). 95% bootstrap CIs (2,000).')
    for stim in ['mooney', 'gray']:
        look = A.cost_lookup(M.costs(z, stim))

        def L(idx, run):
            a, b = run.split('-')
            return A.mean_cost(look, run, a, idx) + A.mean_cost(look, run, b, idx)

        def stat(idx):
            e1 = (L(idx, 'face-car') + L(idx, 'face-house') - L(idx, 'car-house')) / 2
            e2 = (L(idx, 'face-chair') + L(idx, 'face-tv') - L(idx, 'chair-tv')) / 2
            lf = (e1 + e2) / 2
            lo = [L(idx, f'face-{x}') - lf for x in OBJ]
            # the bias each pair needs, given the losses: b = C_A - l_A (positive = towards the second-named answer)
            bias = [A.mean_cost(look, f'face-{x}', 'face', idx) - lf for x in OBJ]
            return np.array([e1, e2, e1 - e2, lf, *lo, np.mean(lo), lf - np.mean(lo), *bias])

        d = M.bootstrap(sources, stat)
        est = stat(full)
        lo_, hi_ = np.quantile(d, .025, 0), np.quantile(d, .975, 0)
        f = lambda j: f'{est[j]:6.2f} [{lo_[j]:5.2f}, {hi_[j]:5.2f}]'
        p = lambda j: M.boot_p(d[:, j])
        say(f'\n=== {stim} ===')
        say(f'  l_face, estimate 1 (car/house pairs):   {f(0)}')
        say(f'  l_face, estimate 2 (chair/TV pairs):    {f(1)}')
        say(f'  difference (additivity check):          {f(2)}, p = {p(2):.4f}')
        say(f'  l_face, pooled:                         {f(3)}')
        for i, x in enumerate(OBJ):
            say(f'  l_{x:5s}                                {f(4 + i)}')
        say(f'  mean object loss:                       {f(8)}')
        say(f'  bias-free FIE (l_face - mean objects):  {f(9)}, p = {p(9):.4f}')
        for i, x in enumerate(OBJ):
            say(f'  inversion bias b, face-{x:5s} (> 0 = towards {x}):  {f(10 + i)}')
    (OUT / 'decompose.txt').write_text('\n'.join(LOG) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
