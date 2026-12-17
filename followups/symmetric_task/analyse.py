"""Analyse the symmetric-task run and apply the spec's frozen decision rules.

Usage (from the project root):  python followups/symmetric_task/analyse.py
Writes outputs/results.txt, outputs/pair_stats.csv and outputs/rep_by_layer.csv.
"""
import json
import sys

import numpy as np
import pandas as pd

import measures as M
from config import FACE_PAIRS, OBJECT_PAIRS, OUT, ROOT, run_name
from make_manifest import paper_stems
from run_symmetric import chunk_files

ACC_MIN, MASS_MIN, SESOI = 0.6, 0.3, 0.25
REP_LAYER = 13
SITES = [f'lm{l}' for l in range(19)] + [f'enc{l}' for l in (0, 9, 18, 27)]
LOG = []


def say(s=''):
    print(s)
    LOG.append(s)


def fmt(est, lo, hi):
    return f'{est:.3f} [{lo:.3f}, {hi:.3f}]'


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


# ---------------------------------------------------------------- behaviour

def cost_lookup(c):
    """{run: {category: Series of C indexed by stem}}"""
    return {r: {k: gg.set_index('stem').C for k, gg in g.groupby('category')} for r, g in c.groupby('run')}


def mean_cost(look, run, cat, idx):
    return look[run][cat].loc[idx[cat]].mean()


def ref_obj_cost(look, idx, cats):
    return np.concatenate([look['ref'][k].loc[idx[k]].to_numpy() for k in cats]).mean()


def pair_draw(look, run, a, b, idx):
    ca, cb = mean_cost(look, run, a, idx), mean_cost(look, run, b, idx)
    return np.array([ca, cb, ca - cb, ca - max(cb, 0.0), ca + cb])


def verdict(est, p_adj, ci90, r_ci90, margin, n_pass, n_flag, label):
    if n_pass < 2:
        return f'{label}: unsupported: task too hard (fewer than two pairs pass the manipulation check)'
    if n_flag > n_pass / 2:
        return f'{label}: inconclusive: most pairs show the partner acting as a fallback'
    if p_adj < .05 and est > 0:
        if r_ci90[0] >= 0.5:
            return f'{label}: holds; ratio to reference >= 0.5 -> the FIE is not mainly a product of the asymmetric question'
        if r_ci90[1] < 0.5:
            return f'{label}: holds; ratio to reference < 0.5 -> the asymmetric question inflates the effect; a face-specific part remains'
        return f'{label}: holds; ratio to reference straddles 0.5 -> face-specific effect present, relative size undetermined'
    if -margin < ci90[0] and ci90[1] < margin:
        return f'{label}: equivalent to zero -> attributed to the task format'
    return f'{label}: inconclusive'


def behaviour(df, sources):
    say('=' * 78)
    say('BEHAVIOUR')
    say('=' * 78)
    passing = {}
    say('\nManipulation check (upright Mooney accuracy, P(correct) > 0.5) and answer mass:')
    for a, b in FACE_PAIRS + OBJECT_PAIRS:
        run = run_name(a, b)
        acc = M.accuracy(df, run, 'mooney_up')
        passing[run] = min(acc.values()) >= ACC_MIN
        say(f'  {run:11s} ' + '  '.join(f'{k} {v:.2f}' for k, v in acc.items()) + ('' if passing[run] else '  FAIL'))
    acc = M.accuracy(df, 'ref', 'mooney_up')
    say('  ref         ' + '  '.join(f'{k} {v:.2f}' for k, v in acc.items()))
    mass = df.groupby(['run', 'condition']).mass.mean().unstack()
    say('\nMean answer mass:\n' + mass.round(3).to_string())
    low = mass[mass < MASS_MIN].stack()
    say('  cells below 0.3: ' + (', '.join(f'{r}/{c}' for (r, c) in low.index) if len(low) else 'none'))
    zo = M.p_correct(df).clip(M.CLIP, 1 - M.CLIP)
    zo = df.assign(z=np.log(zo / (1 - zo)))
    zo = zo[zo.run != 'ref'].groupby(['run', 'order']).z.mean().unstack()
    say('\nOrder effect (mean log-odds P(correct), order 0 = first-named category first):\n'
        + zo.assign(diff=zo[0] - zo[1]).round(3).to_string())

    z = M.image_z(df)
    obj_cats = ['car', 'house', 'chair', 'tv']
    face_runs = [run_name(a, b) for a, b in FACE_PAIRS]
    out, rows = {}, []
    for stim in ['mooney', 'gray']:
        look = cost_lookup(M.costs(z, stim))
        say(f'\n--- {stim} ---')
        pair_draws = {}
        for a, b in FACE_PAIRS + OBJECT_PAIRS:
            run = run_name(a, b)
            d = M.bootstrap(sources, lambda idx: pair_draw(look, run, a, b, idx))
            est = pair_draw(look, run, a, b, {k: g.stem.to_numpy() for k, g in sources.groupby('category')})
            pair_draws[run] = d
            flag = M.ci(d[:, 1])[1] < 0
            rows.append(dict(stim=stim, run=run, passes=passing[run], fallback_flag=flag,
                             **{f'{n}': est[i] for i, n in enumerate(['C_A', 'C_B', 'S', 'S_prime', 'L'])},
                             **{f'{n}_lo': M.ci(d[:, i])[0] for i, n in enumerate(['C_A', 'C_B', 'S', 'S_prime', 'L'])},
                             **{f'{n}_hi': M.ci(d[:, i])[1] for i, n in enumerate(['C_A', 'C_B', 'S', 'S_prime', 'L'])}))
            say(f'  {run:11s} C_{a} {fmt(est[0], *M.ci(d[:, 0]))}  C_{b} {fmt(est[1], *M.ci(d[:, 1]))}  '
                f'S {est[2]:.3f}  L {est[4]:.3f}' + ('  FALLBACK' if flag else '') + ('' if passing[run] else '  (fails check)'))
        use = [r for r in face_runs if passing[r]]
        flagged = [r['run'] for r in rows if r['stim'] == stim and r['fallback_flag'] and r['run'] in use]
        col = 3 if flagged else 2   # S' if any passing pair is flagged, else S
        full = {k: g.stem.to_numpy() for k, g in sources.groupby('category')}

        def primary(idx, runs=use):
            return np.mean([pair_draw(look, r, 'face', r.split('-')[1], idx)[col] for r in runs]) if runs else np.nan

        def ref_fie(idx):
            return mean_cost(look, 'ref', 'face', idx) - ref_obj_cost(look, idx, obj_cats)

        def both(idx):
            return np.array([primary(idx), ref_fie(idx)])

        d = M.bootstrap(sources, both)
        est = both(full)
        ratio = d[:, 0] / d[:, 1]
        res = dict(est=est[0], ci95=M.ci(d[:, 0]), ci90=M.ci(d[:, 0], .90), p=M.boot_p(d[:, 0]),
                   ref=est[1], ref_ci=M.ci(d[:, 1]), R=est[0] / est[1], R_ci90=M.ci(ratio, .90),
                   n_pass=len(use), n_flag=len(flagged), stat='S_prime' if flagged else 'S', draws=d[:, 0])
        say(f'\n  Primary ({res["stat"]}, mean over {len(use)} passing face pairs): '
            f'{fmt(res["est"], *res["ci95"])}, 90% CI [{res["ci90"][0]:.3f}, {res["ci90"][1]:.3f}], p = {res["p"]:.4f}')
        say(f'  Reference FIE (paper prompt, same faces, pooled objects): {fmt(res["ref"], *res["ref_ci"])}')
        say(f'  R = primary / reference: {res["R"]:.3f}, 90% CI [{res["R_ci90"][0]:.3f}, {res["R_ci90"][1]:.3f}]')
        if flagged:
            say(f'  Pairs flagged as fallback: {", ".join(flagged)}')

        obj_use = [run_name(a, b) for a, b in OBJECT_PAIRS if passing[run_name(a, b)]]

        def h2(idx):
            fc = np.mean([mean_cost(look, r, 'face', idx) for r in use]) if use else np.nan
            oc = np.mean([mean_cost(look, r, k, idx) for r in obj_use for k in r.split('-')]) if obj_use else np.nan
            return fc - oc

        if obj_use and use:
            d2 = M.bootstrap(sources, h2)
            res['h2'] = (h2(full), M.ci(d2), M.boot_p(d2))
            say(f'  H2 face cost - object-pair cost: {fmt(res["h2"][0], *res["h2"][1])}, p = {res["h2"][2]:.4f}')
        else:
            res['h2'] = None
            say('  H2: unsupported (no passing object pair)')

        keep = {k: np.array([s for s in v if s not in paper_stems()]) for k, v in full.items()}
        kept = sources[~sources.stem.isin(paper_stems())]
        d3 = M.bootstrap(kept, lambda idx: primary(idx))
        say(f'  Sensitivity, paper images dropped ({len(sources) - len(kept)} objects): '
            f'{fmt(primary(keep), *M.ci(d3))}')
        out[stim] = res
    # H5: amplification on S (same bootstrap seed -> same resamples in both stimulus types)
    amp = out['mooney']['draws'] - out['gray']['draws']
    out['h5'] = (out['mooney']['est'] - out['gray']['est'], M.ci(amp), M.boot_p(amp))
    say(f'\nH5 Mooney amplification (primary Mooney - primary greyscale): {fmt(out["h5"][0], *out["h5"][1])}, '
        f'p = {out["h5"][2]:.4f}')
    pd.DataFrame(rows).to_csv(OUT / 'pair_stats.csv', index=False)
    return out, passing


# ---------------------------------------------------------------- representation

def load_acts():
    keys, lm, enc = [], [], []
    for f in chunk_files():
        z = np.load(f)
        keys += z['keys'].tolist()
        lm.append(z['lm'].astype(np.float32))
        enc.append(z['enc'].astype(np.float32))
    return {k: i for i, k in enumerate(keys)}, np.concatenate(lm), np.concatenate(enc)


def site_matrix(lm, enc, rows):
    """(n, 23, d) is ragged across sites, so return a list of 23 arrays (n, d)."""
    return [lm[rows, l] for l in range(19)] + [enc[rows, j] for j in range(4)]


def paper_axis():
    cache = OUT / 'paper_axis.npz'
    if cache.exists():
        z = np.load(cache)
        return z['dirs'], z['m_face'], z['m_obj']
    sys.path.insert(0, str(ROOT))
    import analysis_utils as au
    acts, pdf, _ = au.load_activations(ROOT / 'experiment_results/activations_20260212_093919.npz')
    cal, _ = au.split_base_images(pdf, 42)
    mask = pdf.base_name.isin(cal).to_numpy()
    dirs_d = au.compute_face_directions(acts[mask], pdf[mask].reset_index(drop=True))
    dirs = np.stack([dirs_d[l] for l in range(19)])
    gi = mask & (pdf.condition == 'gray_intact').to_numpy()
    face = pdf.is_face_stimulus.to_numpy()
    m_face = np.array([(acts[gi & face, l] @ dirs[l]).mean() for l in range(19)])
    m_obj = np.array([(acts[gi & ~face, l] @ dirs[l]).mean() for l in range(19)])
    np.savez(cache, dirs=dirs, m_face=m_face, m_obj=m_obj)
    return dirs, m_face, m_obj


def rep_costs(pos, meta, a):
    """pos: (n, sites) fraction-of-separation (A = 1). Costs per stem, sign reversed for non-A categories."""
    frame = pd.DataFrame(pos, columns=SITES[:pos.shape[1]]).assign(stem=meta.stem.to_numpy(),
                                                                  category=meta.category.to_numpy(),
                                                                  condition=meta.condition.to_numpy())
    out = {}
    for stim in ['mooney', 'gray']:
        up = frame[frame.condition == f'{stim}_up'].set_index('stem')
        inv = frame[frame.condition == f'{stim}_inv'].set_index('stem').loc[up.index]
        c = up[SITES[:pos.shape[1]]] - inv[SITES[:pos.shape[1]]]
        sign = np.where(up.category == a, 1.0, -1.0)
        out[stim] = (c.mul(sign, axis=0), up.category)
    return out


def representation(df, sources, passing):
    say('\n' + '=' * 78)
    say('REPRESENTATION (analysis half; fraction of category separation, A = 1, B = 0)')
    say('=' * 78)
    kidx, lm, enc = load_acts()
    ana = sources[sources.split == 'ana']
    ana_full = {k: g.stem.to_numpy() for k, g in ana.groupby('category')}

    # reference: paper axis on the paper-prompt run
    dirs, m_face, m_obj = paper_axis()
    ref = df[(df.run == 'ref')].reset_index(drop=True)
    rows = ref.key.map(kidx).to_numpy()
    pos = np.stack([M.rescale(lm[rows, l] @ dirs[l], m_face[l], m_obj[l]) for l in range(19)], 1)
    rc = rep_costs(pos, ref, 'face')
    obj_cats = ['car', 'house', 'chair', 'tv']

    def ref_rep(stim, site):
        c = rc[stim][0][site]
        return lambda idx: c.loc[idx['face']].mean() - np.concatenate([c.loc[idx[k]].to_numpy() for k in obj_cats]).mean()

    f = ref_rep('mooney', f'lm{REP_LAYER}')
    d_ref = M.bootstrap(ana, f)
    ref_est = f(ana_full)
    margin = SESOI * ref_est
    say(f'\nReference representational FIE (paper axis, paper prompt), Mooney, layer {REP_LAYER}: '
        f'{fmt(ref_est, *M.ci(d_ref))}')
    say(f'Representational margin fixed now (0.25 x reference point estimate): +/-{margin:.4f}')

    # pair axes
    by_layer, pair_costs = [], {}
    for a, b in FACE_PAIRS + OBJECT_PAIRS:
        run = run_name(a, b)
        meta = df[(df.run == run) & (df.order == 0)].reset_index(drop=True)
        mats = site_matrix(lm, enc, meta.key.map(kidx).to_numpy())
        cal = ((meta.split == 'cal') & (meta.condition == 'gray_up')).to_numpy()
        is_a = (meta.category == a).to_numpy()
        cols = []
        for X in mats:
            v = M.axis(X[cal & is_a], X[cal & ~is_a])
            p = X @ v
            cols.append(M.rescale(p, p[cal & is_a].mean(), p[cal & ~is_a].mean()))
        rc_pair = rep_costs(np.stack(cols, 1), meta, a)
        pair_costs[run] = rc_pair
        for stim in ['mooney', 'gray']:
            c, cat = rc_pair[stim]
            c = c[c.index.isin(ana.stem)]
            cat = cat[c.index]
            ca, cb = c[cat == a].mean(), c[cat != a].mean()
            by_layer += [dict(run=run, stim=stim, site=s, C_A=ca[s], C_B=cb[s], FIE=ca[s] - cb[s]) for s in SITES]
    pd.DataFrame(by_layer).to_csv(OUT / 'rep_by_layer.csv', index=False)

    face_runs = [run_name(a, b) for a, b in FACE_PAIRS]
    use = [r for r in face_runs if passing[r]]
    res = {}
    for site, label in [(f'lm{REP_LAYER}', 'H3'), ('enc27', 'H4')]:
        def comp(idx, run, stim='mooney', site=site):
            c, cat = pair_costs[run][stim]
            s = c[site]
            b = run.split('-')[1]
            return s.loc[idx['face']].mean(), s.loc[idx[b]].mean()

        flags = []
        for r in use:
            d = M.bootstrap(ana, lambda idx, r=r: comp(idx, r)[1])
            if M.ci(d)[1] < 0:
                flags.append(r)
        bounded = bool(flags)

        def stat(idx, stim='mooney'):
            vals = []
            for r in use:
                ca, cb = comp(idx, r, stim)
                vals.append(ca - (max(cb, 0.0) if bounded else cb))
            return np.mean(vals) if vals else np.nan

        d = M.bootstrap(ana, lambda idx: np.array([stat(idx), f(idx), stat(idx, 'gray')]))
        est = stat(ana_full)
        r_ci = M.ci(d[:, 0] / d[:, 1], .90)
        res[label] = dict(est=est, ci95=M.ci(d[:, 0]), ci90=M.ci(d[:, 0], .90), p=M.boot_p(d[:, 0]),
                          R=est / ref_est, R_ci90=r_ci, n_pass=len(use), n_flag=len(flags), margin=margin,
                          amp=(est - stat(ana_full, 'gray'), M.ci(d[:, 0] - d[:, 2]), M.boot_p(d[:, 0] - d[:, 2])))
        say(f'\n{label} ({site}, Mooney, mean over {len(use)} passing face pairs'
            f'{", bounded (S′)" if bounded else ""}): {fmt(est, *res[label]["ci95"])}, '
            f'90% CI [{res[label]["ci90"][0]:.3f}, {res[label]["ci90"][1]:.3f}], p = {res[label]["p"]:.4f}')
        say(f'  R_rep = {res[label]["R"]:.3f}, 90% CI [{r_ci[0]:.3f}, {r_ci[1]:.3f}]'
            + (f'; fallback-flagged pairs: {", ".join(flags)}' if flags else ''))
        a5 = res[label]['amp']
        say(f'  Mooney amplification (Mooney - greyscale): {fmt(a5[0], *a5[1])}, p = {a5[2]:.4f}')
    lay = pd.DataFrame(by_layer)
    say('\nRepresentational FIE by site (point estimates; rows = site, columns = pair):')
    for stim in ['mooney', 'gray']:
        t = lay[lay.stim == stim].pivot(index='site', columns='run', values='FIE').loc[SITES]
        say(f'-- {stim}\n' + t.round(3).to_string())
    return res


def main():
    df = pd.read_csv(OUT / 'behaviour.csv')
    sources = pd.read_csv(OUT / 'manifest.csv')
    runs = pd.read_csv(OUT / 'runs.csv')
    assert len(df) == len(runs) and set(df.key) == set(runs.key), 'run incomplete'
    beh, passing = behaviour(df, sources)
    rep = representation(df, sources, passing)

    say('\n' + '=' * 78)
    say('CONFIRMATORY (Holm over H1 and H3)')
    say('=' * 78)
    m = beh['mooney']
    p_adj = holm(np.array([m['p'], rep['H3']['p']]))
    say(f'H1 p = {m["p"]:.4f} (Holm {p_adj[0]:.4f}); H3 p = {rep["H3"]["p"]:.4f} (Holm {p_adj[1]:.4f})')
    say(verdict(m['est'], p_adj[0], m['ci90'], m['R_ci90'], SESOI, m['n_pass'], m['n_flag'], 'H1 (behaviour)'))
    h3 = rep['H3']
    say(verdict(h3['est'], p_adj[1], h3['ci90'], h3['R_ci90'], h3['margin'], h3['n_pass'], h3['n_flag'],
                'H3 (representation, layer 13)'))
    say('Secondary: H2 ' + ('unsupported' if m['h2'] is None else f'{m["h2"][0]:.3f}, p = {m["h2"][2]:.4f}')
        + f'; H4 (SigLIP 27) {rep["H4"]["est"]:.3f}, p = {rep["H4"]["p"]:.4f}'
        + f'; H5 behaviour {beh["h5"][0]:.3f}, p = {beh["h5"][2]:.4f}')
    (OUT / 'results.txt').write_text('\n'.join(LOG) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
