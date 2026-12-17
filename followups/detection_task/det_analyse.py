"""Analyse the detection run and apply the spec's frozen decision rules.

Usage:  python followups/detection_task/det_analyse.py
Writes outputs/results.txt, outputs/category_costs.csv and outputs/rep_by_layer.csv.
"""
import numpy as np
import pandas as pd

from det_config import (AUC_MIN, CONDITIONS, MANIFEST, MASS_MIN, N_BOOT, OUT, REP_MARGIN, SESOI, SYM, TASKS)
from det_measures import auroc, costs, dprime, fie, image_z, lookup, task_costs, verdict
import measures as SM   # symmetric_task: bootstrap, ci, boot_p, rescale, image_z/costs for the comparison

OBJ = TASKS[1:]
LM_SITES = [f'lm{l}' for l in range(19)]


class Log(list):
    def __call__(self, s=''):
        print(s)
        self.append(s)


def fmt(e, lo, hi, nd=3):
    return f'{e:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]'


def summary(draws, est, margin, face_pass, n_obj):
    ci95, ci90, p = SM.ci(draws), SM.ci(draws, .90), SM.boot_p(draws)
    return dict(est=float(est), ci95=ci95, ci90=ci90, p=p, verdict=verdict(est, p, ci90, margin, face_pass, n_obj))


def load(out_dir):
    runs = pd.read_csv(OUT / 'runs.csv', dtype={'stem': str})
    df = pd.read_csv(out_dir / 'behaviour.csv', dtype={'stem': str})
    missing = len(set(runs.key) - set(df.key))
    if missing or len(df) != len(runs):
        raise SystemExit(f'incomplete: {missing} rows missing (behaviour.csv has {len(df)} of {len(runs)})')
    return df


def behaviour(df, sources, say):
    mass = df.groupby(['task', 'condition']).mass.mean().unstack()[CONDITIONS]
    say('Mean answer mass:\n' + mass.round(3).to_string())
    low = mass[mass < MASS_MIN].stack()
    say('  cells below 0.3: ' + (', '.join(f'{t}/{c}' for t, c in low.index) if len(low) else 'none'))

    z = image_z(df)
    say('\nManipulation check (AUROC, upright Mooney, targets vs the other 400 images; pass >= 0.75):')
    passing = {}
    for k in TASKS:
        g = z[(z.task == k) & (z.condition == 'mooney_up')]
        a = auroc(g[g.is_target].z.to_numpy(), g[~g.is_target].z.to_numpy())
        passing[k] = a >= AUC_MIN
        say(f'  {k:6s} {a:.3f}' + ('' if passing[k] else '  FAIL'))
    objs = [k for k in OBJ if passing[k]]
    say(f'  passing object categories: {", ".join(objs) or "none"}')

    say('\nAUROC and d\' per task (point estimates):')
    for stim in ['mooney', 'gray']:
        for k in TASKS:
            vals = []
            for o in ['up', 'inv']:
                g = z[(z.task == k) & (z.condition == f'{stim}_{o}')]
                a, b = g[g.is_target].z.to_numpy(), g[~g.is_target].z.to_numpy()
                vals.append((auroc(a, b), *dprime(a, b)))
            say(f'  {stim:6s} {k:6s} AUC {vals[0][0]:.3f} -> {vals[1][0]:.3f}   '
                f'd\' {vals[0][1]:.2f} -> {vals[1][1]:.2f}   c {vals[0][2]:.2f} -> {vals[1][2]:.2f}')

    full = {k: g.stem.to_numpy() for k, g in sources.groupby('category')}
    res, rows = {}, []
    for stim in ['mooney', 'gray']:
        look = lookup(costs(z, stim))

        def stat(idx):
            per = {k: task_costs(look, k, idx) for k in TASKS}
            hit, sep = {k: v[0] for k, v in per.items()}, {k: v[2] for k, v in per.items()}
            v = [x for k in TASKS for x in per[k]]
            v += [fie(hit, objs) if objs else np.nan, fie(sep, objs) if objs else np.nan, fie(hit, OBJ), fie(sep, OBJ)]
            return np.array(v)

        d = SM.bootstrap(sources, stat, n=N_BOOT)
        est = stat(full)
        say(f'\n=== {stim} (log-odds; hit = z_up - z_inv on targets, fa = z_inv - z_up on non-targets) ===')
        for i, k in enumerate(TASKS):
            cells = {m: (est[3 * i + j], *SM.ci(d[:, 3 * i + j])) for j, m in enumerate(['hit', 'fa', 'sep'])}
            say(f'  {k:6s} hit {fmt(*cells["hit"])}  fa {fmt(*cells["fa"])}  sep {fmt(*cells["sep"])}')
            rows += [dict(stim=stim, category=k, measure=m, est=v[0], lo=v[1], hi=v[2]) for m, v in cells.items()]
        n = 3 * len(TASKS)
        h1 = summary(d[:, n], est[n], SESOI, passing['face'], len(objs))
        h2 = summary(d[:, n + 1], est[n + 1], SESOI, passing['face'], len(objs))
        say(f'  hit-cost FIE (passing objects): {fmt(h1["est"], *h1["ci95"])}, 90% CI [{h1["ci90"][0]:.3f}, '
            f'{h1["ci90"][1]:.3f}], p = {h1["p"]:.4f} -> {h1["verdict"]}')
        say(f'  separation FIE (passing objects): {fmt(h2["est"], *h2["ci95"])}, 90% CI [{h2["ci90"][0]:.3f}, '
            f'{h2["ci90"][1]:.3f}], p = {h2["p"]:.4f} -> {h2["verdict"]}')
        say(f'  sensitivity, all four objects: hit FIE {fmt(est[n + 2], *SM.ci(d[:, n + 2]))}, '
            f'separation FIE {fmt(est[n + 3], *SM.ci(d[:, n + 3]))}')
        above = [k for k in objs if est[3 * TASKS.index(k)] > est[0]]
        say('  objects whose hit cost exceeds the face hit cost: ' + (', '.join(above) or 'none'))
        res[stim] = (h1, h2)
    return res, passing, objs, rows


def representation(out_dir, df, sources, passing, objs, say):
    keys, lm, enc = [], [], []
    for f in sorted((out_dir / 'acts').glob('chunk_*.npz')):
        zf = np.load(f)
        keys += zf['keys'].tolist()
        lm.append(zf['lm'].astype(np.float32))
        enc.append(zf['enc'].astype(np.float32))
    kidx, lm, enc = {k: i for i, k in enumerate(keys)}, np.concatenate(lm), np.concatenate(enc)
    sites = LM_SITES + ['enc27']
    ana = sources[sources.split == 'ana']
    looks, by_layer = {}, []
    for k in TASKS:
        meta = df[df.task == k].reset_index(drop=True)
        r = meta.key.map(kidx).to_numpy()
        mats = [lm[r, l] for l in range(19)] + [enc[r, 3]]
        cal = ((meta.split == 'cal') & (meta.condition == 'gray_up')).to_numpy()
        tgt = meta.is_target.to_numpy()
        cols = []
        for X in mats:
            v = SM.axis(X[cal & tgt], X[cal & ~tgt])
            p = X @ v
            cols.append(SM.rescale(p, p[cal & tgt].mean(), p[cal & ~tgt].mean()))
        pos = pd.DataFrame(np.stack(cols, 1), columns=sites).assign(stem=meta.stem, condition=meta.condition)
        pos = pos[meta.is_target.to_numpy() & meta.split.eq('ana').to_numpy()]
        for stim in ['mooney', 'gray']:
            up = pos[pos.condition == f'{stim}_up'].set_index('stem')[sites]
            inv = pos[pos.condition == f'{stim}_inv'].set_index('stem').loc[up.index, sites]
            looks[(k, stim)] = up - inv
            by_layer += [dict(task=k, stim=stim, site=s, hit=(up - inv)[s].mean()) for s in sites]
    pd.DataFrame(by_layer).to_csv(out_dir / 'rep_by_layer.csv', index=False)

    full = {k: g.stem.to_numpy() for k, g in ana.groupby('category')}
    out = {}
    say('\n=== representation (analysis half; fraction of target/non-target separation; hit = up - inv) ===')
    for stim in ['mooney', 'gray']:
        for site in ['lm13', 'enc27']:
            def stat(idx):
                hit = {k: looks[(k, stim)][site].loc[idx[k]].mean() for k in TASKS}
                return fie(hit, objs) if objs else np.nan
            d = SM.bootstrap(ana, stat, n=N_BOOT)
            s = summary(d, stat(full), REP_MARGIN, passing['face'], len(objs))
            say(f'  {stim:6s} {site:5s} FIE {fmt(s["est"], *s["ci95"])}, 90% CI [{s["ci90"][0]:.3f}, '
                f'{s["ci90"][1]:.3f}], p = {s["p"]:.4f} -> {s["verdict"]}')
            out[(stim, site)] = s
    t = pd.DataFrame(by_layer)
    say('\nRepresentational hit cost by site (point estimates, analysis half):')
    for stim in ['mooney', 'gray']:
        say(f'-- {stim}\n' + t[t.stim == stim].pivot(index='site', columns='task', values='hit')
            .loc[sites, TASKS].round(3).to_string())
    return out


def compare(z_det, say):
    """Descriptive: mean Mooney cost per category in the three tasks, on the same images."""
    sym = pd.read_csv(SYM / 'outputs' / 'behaviour.csv', dtype={'stem': str})
    rev = pd.read_csv(SYM / 'outputs' / 'ref_reversed' / 'behaviour.csv', dtype={'stem': str})
    both = pd.concat([sym[sym.run == 'ref'], rev]).assign(run='face-object (both orders)')
    c = SM.costs(pd.concat([SM.image_z(sym), SM.image_z(both)]), 'mooney')
    det = costs(z_det, 'mooney')
    rows = []
    for k in TASKS:
        r = dict(category=k, detection=det[(det.task == k) & (det.category == k)].C.mean(),
                 face_object=c[(c.run == 'face-object (both orders)') & (c.category == k)].C.mean())
        pair = [f'face-{k}'] if k != 'face' else ['face-house', 'face-chair']
        r['category_pair'] = c[c.run.isin(pair) & (c.category == k)].C.mean()
        rows.append(r)
    say('\nDescriptive: mean Mooney inversion cost (log-odds) per category in three tasks, same images.\n'
        '(face-object: object cost is 1 - P(face) correct; category-pair: face from passing pairs, object from face-X)\n'
        + pd.DataFrame(rows).set_index('category').round(3).to_string())


def main(out_dir=OUT, acts=True):
    say = Log()
    sources = pd.read_csv(MANIFEST, dtype={'stem': str})
    df = load(out_dir)
    say('DETECTION TASK (spec 2026-12-04). Confirmatory: H1 = Mooney hit-cost FIE.\n')
    beh, passing, objs, rows = behaviour(df, sources, say)
    pd.DataFrame(rows).to_csv(out_dir / 'category_costs.csv', index=False)
    rep = representation(out_dir, df, sources, passing, objs, say) if acts else {}
    if out_dir == OUT:
        compare(image_z(df), say)
    res = dict(H1=beh['mooney'][0], H2=beh['mooney'][1], gray=beh['gray'][0],
               H3=rep.get(('mooney', 'lm13')))
    say('\n' + '=' * 78)
    say(f'H1 (confirmatory, Mooney hit-cost FIE): {res["H1"]["verdict"]}  '
        f'({fmt(res["H1"]["est"], *res["H1"]["ci95"])}, p = {res["H1"]["p"]:.4f})')
    say(f'H2 (secondary, Mooney separation FIE): {res["H2"]["verdict"]}  ({res["H2"]["est"]:.3f})')
    if res['H3']:
        say(f'H3 (secondary, Mooney representational FIE, layer 13): {res["H3"]["verdict"]}  ({res["H3"]["est"]:.3f})')
        say(f'    SigLIP 27: {rep[("mooney", "enc27")]["verdict"]}  ({rep[("mooney", "enc27")]["est"]:.3f})')
    say(f'Greyscale (descriptive, hit-cost FIE): {res["gray"]["verdict"]}  ({res["gray"]["est"]:.3f})')
    (out_dir / 'results.txt').write_text('\n'.join(say) + '\n', encoding='utf-8')
    return res


if __name__ == '__main__':
    main()
