"""EXPLORATORY (2026-12-04): bias-free inversion effects via AUROC and d'.

For each run (pair or face-object prompt) and image type, the score for an image is its order-averaged log-odds
of "A" (A = face in face pairs / face-object runs). AUROC = P(score of random A image > score of random B image),
rank-based, so invariant to the probability vs log-odds choice. d' = z(H) - z(FA) from the binary responses
(score > 0), rates clipped to [0.5/n, 1 - 0.5/n]. Inversion effect = upright - inverted.

SDT FIE: inversion loss for face-X minus inversion loss for the object pair that contains X.
Writes outputs/sdt.txt.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

import measures as M
from config import OUT

REV = OUT / 'ref_reversed'
OBJ = ['car', 'house', 'chair', 'tv']
FACE_RUNS = ['face-car', 'face-house', 'face-chair', 'face-tv']
OBJ_PAIR_OF = {'car': 'car-house', 'house': 'car-house', 'chair': 'chair-tv', 'tv': 'chair-tv'}
LOG = []


def say(s=''):
    print(s)
    LOG.append(s)


def auc(a, b):
    r = rankdata(np.concatenate([a, b]))
    return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


def dprime(a, b):
    h = np.clip((a > 0).mean(), 0.5 / len(a), 1 - 0.5 / len(a))
    fa = np.clip((b > 0).mean(), 0.5 / len(b), 1 - 0.5 / len(b))
    return norm.ppf(h) - norm.ppf(fa), -(norm.ppf(h) + norm.ppf(fa)) / 2


def main():
    df = pd.read_csv(OUT / 'behaviour.csv')
    rev = pd.read_csv(REV / 'behaviour.csv')
    avg = pd.concat([df[df.run == 'ref'], rev]).assign(run='avg')
    z = pd.concat([M.image_z(df), M.image_z(rev), M.image_z(avg)], ignore_index=True)
    # score = log-odds that the image is the run's first category (face for face runs and ref runs)
    first = {r: (r.split('-')[0] if '-' in r else 'face') for r in z.run.unique()}
    z['score'] = np.where(z.category == z.run.map(first), z.z, -z.z)
    S = {(r, c, cond): g.set_index('stem').score for (r, c, cond), g in z.groupby(['run', 'category', 'condition'])}
    sources = pd.read_csv(OUT / 'manifest.csv')
    full = {k: g.stem.to_numpy() for k, g in sources.groupby('category')}

    def scores(idx, run, cat, cond):
        if cat == 'object':
            return np.concatenate([S[(run, k, cond)].loc[idx[k]].to_numpy() for k in OBJ])
        return S[(run, cat, cond)].loc[idx[cat]].to_numpy()

    def cats(run):
        return ('face', 'object') if run in ('ref', 'refrev', 'avg') else tuple(run.split('-'))

    def measures(idx, run, stim):
        a, b = cats(run)
        out = []
        for o in ['up', 'inv']:
            sa, sb = scores(idx, run, a, f'{stim}_{o}'), scores(idx, run, b, f'{stim}_{o}')
            d, c = dprime(sa, sb)
            out += [auc(sa, sb), d, c]
        return np.array(out)   # auc_up, d_up, c_up, auc_inv, d_inv, c_inv

    runs = ['ref', 'refrev', 'avg'] + FACE_RUNS + ['car-house', 'chair-tv']
    say('EXPLORATORY. AUROC and d\' by run; inversion loss = upright - inverted. 95% bootstrap CIs (2,000).')
    say('c > 0 = bias towards the second-named category (object in face-object runs).')
    for stim in ['gray', 'mooney']:
        say(f'\n=== {stim} ===')

        def stat(idx):
            v = []
            for r in runs:
                m = measures(idx, r, stim)
                v += list(m) + [m[0] - m[3], m[1] - m[4]]
            # SDT FIE per face pair: loss(face-X) - loss(object pair containing X), for AUC and d'
            per = len(v) // len(runs)
            loss = {r: (v[i * per + 6], v[i * per + 7]) for i, r in enumerate(runs)}
            for r in FACE_RUNS:
                x = r.split('-')[1]
                v += [loss[r][0] - loss[OBJ_PAIR_OF[x]][0], loss[r][1] - loss[OBJ_PAIR_OF[x]][1]]
            for sel in (['face-house', 'face-chair'], FACE_RUNS):
                v += [np.mean([loss[r][k] - loss[OBJ_PAIR_OF[r.split('-')[1]]][k] for r in sel]) for k in (0, 1)]
            return np.array(v)

        d = M.bootstrap(sources, stat)
        est = stat(full)
        lo, hi = np.quantile(d, .025, 0), np.quantile(d, .975, 0)
        f = lambda j, nd=3: f'{est[j]:.{nd}f} [{lo[j]:.{nd}f}, {hi[j]:.{nd}f}]'
        per = 8
        say(f'{"run":12s} {"AUC up":>7s} {"AUC inv":>7s} {"AUC loss":>24s}   {"d up":>5s} {"d inv":>5s} '
            f'{"d loss":>22s}   {"c up":>5s} {"c inv":>5s}')
        for i, r in enumerate(runs):
            b = i * per
            say(f'{r:12s} {est[b]:7.3f} {est[b + 3]:7.3f} {f(b + 6):>24s}   {est[b + 1]:5.2f} {est[b + 4]:5.2f} '
                f'{f(b + 7, 2):>22s}   {est[b + 2]:5.2f} {est[b + 5]:5.2f}')
        k = len(runs) * per
        say('SDT FIE = loss(face-X) - loss(object pair containing X):')
        for j, r in enumerate(FACE_RUNS):
            say(f'  {r:11s} AUC {f(k + 2 * j)}   d\' {f(k + 2 * j + 1, 2)}')
        k += 2 * len(FACE_RUNS)
        say(f'  mean, passing pairs   AUC {f(k)}   d\' {f(k + 1, 2)}')
        say(f'  mean, all four pairs  AUC {f(k + 2)}   d\' {f(k + 3, 2)}')
    (OUT / 'sdt.txt').write_text('\n'.join(LOG) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
