"""EXPLORATORY: compare "FACE or OBJECT?" (ref) with "OBJECT or FACE?" (refrev) on the same 500 sources.

Writes outputs/ref_reversed/results.txt.
"""
import numpy as np
import pandas as pd

import analyse as A
import measures as M
from config import OUT

DIR = OUT / 'ref_reversed'
OBJ = ['car', 'house', 'chair', 'tv']
LOG = []


def obj_cost(look, run, idx):
    return np.concatenate([look[run][k].loc[idx[k]].to_numpy() for k in OBJ]).mean()


def say(s=''):
    print(s)
    LOG.append(s)


def main():
    sources = pd.read_csv(OUT / 'manifest.csv')
    full = {k: g.stem.to_numpy() for k, g in sources.groupby('category')}
    ref = pd.read_csv(OUT / 'behaviour.csv').query("run == 'ref'")
    rev = pd.read_csv(DIR / 'behaviour.csv')
    assert len(rev) == 2000
    both = pd.concat([ref, rev], ignore_index=True)
    avg = both.assign(run='avg')   # image_z averages the two prompts in log-odds per image
    z = pd.concat([M.image_z(both), M.image_z(avg)], ignore_index=True)

    m = rev.merge(ref, on=['stem', 'condition'], suffixes=('_rev', '_ref'))
    say('EXPLORATORY. "FACE or OBJECT?" (ref) vs "OBJECT or FACE?" (refrev); log-odds of P(correct).')
    say(f'P(face) correlation between orders: r = {np.corrcoef(m.p_pos_rev, m.p_pos_ref)[0, 1]:.4f}; '
        f'mean P(face) ref {m.p_pos_ref.mean():.3f}, refrev {m.p_pos_rev.mean():.3f}')
    say(f'Answer mass: ref {ref.mass.mean():.3f}, refrev {rev.mass.mean():.3f}')

    for cond in ['gray_up', 'gray_inv', 'mooney_up', 'mooney_inv']:
        g = z[z.condition == cond]
        acc = (g.z > 0).groupby([g.run, g.category.where(g.category == 'face', 'object')]).mean().unstack().round(3)
        say(f'\nAccuracy {cond}:\n{acc.to_string()}')

    for stim in ['gray', 'mooney']:
        look = A.cost_lookup(M.costs(z, stim))
        say(f'\n=== {stim} ===')
        for run in ['ref', 'refrev', 'avg']:
            def f(idx, run=run):
                cf = A.mean_cost(look, run, 'face', idx)
                co = obj_cost(look, run, idx)
                return np.array([cf, co, cf - co] + [A.mean_cost(look, run, k, idx) for k in OBJ])
            d = M.bootstrap(sources, f)
            est = f(full)
            ci = lambda j: M.ci(d[:, j])
            say(f'  {run:6s} C_face {A.fmt(est[0], *ci(0))}  C_obj {A.fmt(est[1], *ci(1))}  '
                f'FIE {A.fmt(est[2], *ci(2))}, p = {M.boot_p(d[:, 2]):.4f}')
            say('         by category: ' + '  '.join(f'{k} {est[3 + i]:.2f} [{ci(3 + i)[0]:.2f}, {ci(3 + i)[1]:.2f}]'
                                                  for i, k in enumerate(OBJ)))

        def diff(idx):
            return np.array([(A.mean_cost(look, 'ref', 'face', idx) - obj_cost(look, 'ref', idx))
                             - (A.mean_cost(look, 'refrev', 'face', idx) - obj_cost(look, 'refrev', idx))])
        d = M.bootstrap(sources, diff)[:, 0]
        say(f'  FIE ref - refrev: {A.fmt(diff(full)[0], *M.ci(d))}, p = {M.boot_p(d):.4f}')

    # amplification (Mooney - greyscale FIE) per order
    lg, lm_ = A.cost_lookup(M.costs(z, 'gray')), A.cost_lookup(M.costs(z, 'mooney'))
    for run in ['ref', 'refrev', 'avg']:
        def amp(idx, run=run):
            fie = lambda L: A.mean_cost(L, run, 'face', idx) - obj_cost(L, run, idx)
            return fie(lm_) - fie(lg)
        d = M.bootstrap(sources, amp)
        say(f'Mooney amplification, {run}: {A.fmt(amp(full), *M.ci(d))}, p = {M.boot_p(d):.4f}')

    # representation on the paper axis, analysis half
    keys, lm = [], []
    for f in sorted(DIR.glob('chunk_*.npz')):
        zf = np.load(f)
        keys += zf['keys'].tolist()
        lm.append(zf['lm'].astype(np.float32))
    kidx, lm = {k: i for i, k in enumerate(keys)}, np.concatenate(lm)
    dirs, m_face, m_obj = A.paper_axis()
    rev = rev.reset_index(drop=True)
    rows = rev.key.map(kidx).to_numpy()
    pos = np.stack([M.rescale(lm[rows, l] @ dirs[l], m_face[l], m_obj[l]) for l in range(19)], 1)
    rc = A.rep_costs(pos, rev, 'face')
    ana = sources[sources.split == 'ana']
    say('\nRepresentational FIE on the paper axis (fractions of separation), refrev prompt, analysis half:')
    for stim in ['gray', 'mooney']:
        for site in ['lm0', 'lm7', 'lm13']:
            c = rc[stim][0][site]

            def f(idx, c=c):
                return c.loc[idx['face']].mean() - np.concatenate([c.loc[idx[k]].to_numpy() for k in OBJ]).mean()
            d = M.bootstrap(ana, f)
            say(f'  {stim:6s} {site:5s} {A.fmt(f({k: g.stem.to_numpy() for k, g in ana.groupby("category")}), *M.ci(d))}')
    (DIR / 'results.txt').write_text('\n'.join(LOG) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
