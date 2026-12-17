"""EXPLORATORY (written 2026-12-04, after the frozen analysis): descriptive numbers for the paper.

Not part of the preregistered analysis in analyse.py. Adds:
  1. Reference-run (paper prompt) inversion costs per category, with 95% CIs.
  2. S averaged over all four face pairs (including those failing the manipulation check).
  3. Greyscale representational FIE on the pair axes (passing pairs) and on the paper axis, with CIs,
     plus the per-site mean over passing pairs for both image types.
Writes outputs/exploratory.txt.
"""
import numpy as np
import pandas as pd

import analyse as A
import measures as M
from config import FACE_PAIRS, OUT, run_name

LOG = []


def say(s=''):
    print(s)
    LOG.append(s)


def main():
    df = pd.read_csv(OUT / 'behaviour.csv')
    sources = pd.read_csv(OUT / 'manifest.csv')
    full = {k: g.stem.to_numpy() for k, g in sources.groupby('category')}
    obj_cats = ['car', 'house', 'chair', 'tv']
    face_runs = [run_name(a, b) for a, b in FACE_PAIRS]
    passing = ['face-house', 'face-chair']   # from results.txt manipulation check

    say('EXPLORATORY: not preregistered. Log-odds inversion costs, 95% bootstrap CIs (2,000 draws).')
    z = M.image_z(df)
    for stim in ['mooney', 'gray']:
        look = A.cost_lookup(M.costs(z, stim))
        say(f'\n=== {stim} ===')
        say('Reference run (FACE or OBJECT), cost per category:')
        for k in ['face'] + obj_cats:
            d = M.bootstrap(sources, lambda idx, k=k: A.mean_cost(look, 'ref', k, idx))
            say(f'  {k:6s} {A.fmt(A.mean_cost(look, "ref", k, full), *M.ci(d))}')
        d = M.bootstrap(sources, lambda idx: A.ref_obj_cost(look, idx, obj_cats))
        say(f'  pooled objects {A.fmt(A.ref_obj_cost(look, full, obj_cats), *M.ci(d))}')

        def s_all(idx):
            return np.mean([A.pair_draw(look, r, 'face', r.split('-')[1], idx)[2] for r in face_runs])

        def cface(idx, runs):
            return np.mean([A.mean_cost(look, r, 'face', idx) for r in runs])

        d = M.bootstrap(sources, s_all)
        say(f'S over all four face pairs: {A.fmt(s_all(full), *M.ci(d))}, p = {M.boot_p(d):.4f}')
        for runs, lab in [(passing, 'passing pairs'), (face_runs, 'all four pairs')]:
            d = M.bootstrap(sources, lambda idx: cface(idx, runs))
            say(f'Face cost, symmetric task, {lab}: {A.fmt(cface(full, runs), *M.ci(d))}')

    # ------------------------------------------------------------ representation
    say('\n=== REPRESENTATION (analysis half; fractions of separation) ===')
    kidx, lm, enc = A.load_acts()
    ana = sources[sources.split == 'ana']
    ana_full = {k: g.stem.to_numpy() for k, g in ana.groupby('category')}

    dirs, m_face, m_obj = A.paper_axis()
    ref = df[df.run == 'ref'].reset_index(drop=True)
    rows = ref.key.map(kidx).to_numpy()
    pos = np.stack([M.rescale(lm[rows, l] @ dirs[l], m_face[l], m_obj[l]) for l in range(19)], 1)
    rc_ref = A.rep_costs(pos, ref, 'face')

    pair_costs = {}
    for a, b in FACE_PAIRS:
        run = run_name(a, b)
        meta = df[(df.run == run) & (df.order == 0)].reset_index(drop=True)
        mats = A.site_matrix(lm, enc, meta.key.map(kidx).to_numpy())
        cal = ((meta.split == 'cal') & (meta.condition == 'gray_up')).to_numpy()
        is_a = (meta.category == a).to_numpy()
        cols = []
        for X in mats:
            v = M.axis(X[cal & is_a], X[cal & ~is_a])
            p = X @ v
            cols.append(M.rescale(p, p[cal & is_a].mean(), p[cal & ~is_a].mean()))
        pair_costs[run] = A.rep_costs(np.stack(cols, 1), meta, a)

    def pair_fie(idx, stim, site, runs=passing):
        vals = []
        for r in runs:
            s = pair_costs[r][stim][0][site]
            vals.append(s.loc[idx['face']].mean() - s.loc[idx[r.split('-')[1]]].mean())
        return np.mean(vals)

    def pair_cost(idx, stim, site, which, runs=passing):
        vals = []
        for r in runs:
            s = pair_costs[r][stim][0][site]
            vals.append(s.loc[idx['face' if which == 'face' else r.split('-')[1]]].mean())
        return np.mean(vals)

    def ref_fie(idx, stim, site):
        c = rc_ref[stim][0][site]
        return c.loc[idx['face']].mean() - np.concatenate([c.loc[idx[k]].to_numpy() for k in obj_cats]).mean()

    def ref_cost(idx, stim, site, which):
        c = rc_ref[stim][0][site]
        if which == 'face':
            return c.loc[idx['face']].mean()
        return np.concatenate([c.loc[idx[k]].to_numpy() for k in obj_cats]).mean()

    margin = 0.25 * ref_fie(ana_full, 'mooney', 'lm13')
    say(f'Representational margin (from frozen analysis): +/-{margin:.4f}')
    for site in ['lm13', 'enc27']:
        for stim in ['mooney', 'gray']:
            d = M.bootstrap(ana, lambda idx: np.array([pair_fie(idx, stim, site),
                                                        pair_cost(idx, stim, site, 'face'),
                                                        pair_cost(idx, stim, site, 'partner')]))
            est = [pair_fie(ana_full, stim, site), pair_cost(ana_full, stim, site, 'face'),
                   pair_cost(ana_full, stim, site, 'partner')]
            say(f'{site} {stim:6s} pair-axis FIE {A.fmt(est[0], *M.ci(d[:, 0]))} '
                f'(90% CI [{M.ci(d[:, 0], .9)[0]:.3f}, {M.ci(d[:, 0], .9)[1]:.3f}], p = {M.boot_p(d[:, 0]):.4f}); '
                f'C_face {A.fmt(est[1], *M.ci(d[:, 1]))}; C_partner {A.fmt(est[2], *M.ci(d[:, 2]))}')
            if site.startswith('lm'):
                d = M.bootstrap(ana, lambda idx: np.array([ref_fie(idx, stim, site),
                                                            ref_cost(idx, stim, site, 'face'),
                                                            ref_cost(idx, stim, site, 'obj')]))
                est = [ref_fie(ana_full, stim, site), ref_cost(ana_full, stim, site, 'face'),
                       ref_cost(ana_full, stim, site, 'obj')]
                say(f'{site} {stim:6s} paper-axis FIE {A.fmt(est[0], *M.ci(d[:, 0]))}; '
                    f'C_face {A.fmt(est[1], *M.ci(d[:, 1]))}; C_obj {A.fmt(est[2], *M.ci(d[:, 2]))}')

    say('\nPer-site point estimates, mean over passing face pairs (pair axes) and paper axis (ref run):')
    tab = []
    for i, site in enumerate(A.SITES):
        row = dict(site=site)
        for stim in ['mooney', 'gray']:
            row[f'{stim}_pair'] = pair_fie(ana_full, stim, site)
            row[f'{stim}_pair_Cface'] = pair_cost(ana_full, stim, site, 'face')
            row[f'{stim}_pair_Cpartner'] = pair_cost(ana_full, stim, site, 'partner')
            row[f'{stim}_paper'] = ref_fie(ana_full, stim, site) if site.startswith('lm') else np.nan
        tab.append(row)
    tab = pd.DataFrame(tab).set_index('site')
    tab.to_csv(OUT / 'exploratory_rep_by_site.csv')
    say(tab.round(3).to_string())
    (OUT / 'exploratory.txt').write_text('\n'.join(LOG) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
