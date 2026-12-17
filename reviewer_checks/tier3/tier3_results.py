"""Tier-3 analyses, as frozen in PREDICTIONS.md (v2).

Run from the project root:
  python reviewer_checks/tier3/tier3_results.py [paligemma|qwen|both]

Decision rule: one-sided bootstrap tests (10,000 draws, sources resampled).
Within a family, tests are ordered by their bootstrap tail proportion; the
i-th (from 0) is supported if the alpha/(k - i) percentile of its bootstrap
distribution exceeds 0, stopping at the first failure (Holm with CIs).
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tier2'))
import tier2_results as t2

OUT = HERE / 'outputs'
B, ALPHA, AUC_MARGIN = 10_000, 0.05, 0.05


def logit(p):
    return t2.logit(p)


def auc_matrix(pos, neg):
    """AUC for each row of score matrices pos (B, n1) and neg (B, n0), ties counted half."""
    allv = np.concatenate([pos, neg], 1)
    ranks = np.apply_along_axis(rankdata, 1, allv)
    n1, n0 = pos.shape[1], neg.shape[1]
    return (ranks[:, :n1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc(pos, neg):
    return float(auc_matrix(np.asarray(pos)[None], np.asarray(neg)[None])[0])


def tail(boot):
    return float((boot <= 0).mean())


def holm(tests):
    """tests: {name: boot array}. Returns {name: supported?} by the Holm-with-CIs rule."""
    order = sorted(tests, key=lambda k: tail(tests[k]))
    out, ok = {}, True
    for i, k in enumerate(order):
        lower = np.percentile(tests[k], 100 * ALPHA / (len(order) - i))
        ok = ok and lower > 0
        out[k] = dict(supported=bool(ok), holm_lower=float(lower), tail=tail(tests[k]))
    return out


def row(name, point, boot, equivalence=None):
    lo, hi = np.percentile(boot, [2.5, 97.5])
    r = dict(statistic=name, estimate=point, ci_low=lo, ci_high=hi, tail=tail(boot))
    if equivalence is not None:
        e_lo, e_hi = np.percentile(boot, [5, 95])
        r['equivalent'] = bool(-equivalence < e_lo and e_hi < equivalence)
    return r


# ---------- T3a: Thatcher ----------

def thatcher(df, rng):
    rows, boots = [], {}
    for group, kinds in [('face', ['thatcher', 'blur']), ('object', ['thatcher'])]:
        d = df[df.group == group]
        w = d.pivot_table(index='source', columns=['kind', 'orient'], values='p', aggfunc='first')
        n = len(w)
        idx = rng.integers(0, n, (B, n))
        costs = {}
        for k in kinds:
            res = {}
            for o in ['up', 'inv']:
                pos, neg = w[(k, o)].to_numpy(), w[('normal', o)].to_numpy()
                res[o] = (auc(pos, neg), auc_matrix(pos[idx], neg[idx]))
                rows.append(row(f'T3a {group} {k} AUC {o}', *res[o]))
                lpos, lneg = logit(pos), logit(neg)
                rows.append(row(f'T3a {group} {k} logodds sep {o}', lpos.mean() - lneg.mean(),
                                lpos[idx].mean(1) - lneg[idx].mean(1)))
            costs[k] = (res['up'][0] - res['inv'][0], res['up'][1] - res['inv'][1])
            rows.append(row(f'T3a {group} {k} inversion cost (AUC)', *costs[k]))
        if group == 'face':
            boots['T3a-1'] = costs['thatcher'][1]
            diff = (costs['thatcher'][0] - costs['blur'][0], costs['thatcher'][1] - costs['blur'][1])
            rows.append(row('T3a face thatcher cost - blur cost', *diff))
            boots['T3a-2'] = diff[1]
    return rows, boots


# ---------- T3b: identity / category matching ----------

def identity(df, rng):
    rows, boots, costs = [], {}, {}
    for cat in ['face', 'car', 'texture']:
        d = df[df.group == cat]
        w = d.pivot_table(index=['source', 'same'], columns='orient', values='p', aggfunc='first').reset_index()
        same = w.same.to_numpy() == 1
        S, D = w[same], w[~same]
        si = rng.integers(0, len(S), (B, len(S)))
        di = rng.integers(0, len(D), (B, len(D)))
        res = {}
        for o in ['up', 'inv']:
            pos, neg = S[o].to_numpy(), D[o].to_numpy()
            res[o] = (auc(pos, neg), auc_matrix(pos[si], neg[di]))
            rows.append(row(f'T3b {cat} AUC {o}', *res[o]))
            lp, ln = logit(pos), logit(neg)
            rows.append(row(f'T3b {cat} logodds sep {o}', lp.mean() - ln.mean(), lp[si].mean(1) - ln[di].mean(1)))
        costs[cat] = (res['up'][0] - res['inv'][0], res['up'][1] - res['inv'][1])
        rows.append(row(f'T3b {cat} inversion cost (AUC)', *costs[cat]))
        sub = w.dropna(subset=['canvas']) if 'canvas' in w else w.iloc[:0]
        if len(sub):
            s2 = sub.same.to_numpy() == 1
            rows.append(dict(statistic=f'T3b {cat} layout check AUC up/inv/canvas (first 200 pairs)',
                             estimate=f"{auc(sub.up[s2], sub.up[~s2]):.3f}/{auc(sub.inv[s2], sub.inv[~s2]):.3f}/"
                                      f"{auc(sub.canvas[s2], sub.canvas[~s2]):.3f}"))
    boots['T3b-1'] = costs['face'][1]
    ft = (costs['face'][0] - costs['texture'][0], costs['face'][1] - costs['texture'][1])
    rows.append(row('T3b face cost - texture cost', *ft))
    boots['T3b-2'] = ft[1]
    fc = (costs['face'][0] - costs['car'][0], costs['face'][1] - costs['car'][1])
    r = row('T3b-3 face cost - car cost', *fc, equivalence=AUC_MARGIN)
    r['branch'] = ('face > car' if r['ci_low'] > 0 else 'car > face' if r['ci_high'] < 0
                   else 'equivalent' if r['equivalent'] else 'inconclusive')
    rows.append(r)
    ct = (costs['car'][0] - costs['texture'][0], costs['car'][1] - costs['texture'][1])
    rows.append(row('T3b car cost - texture cost', *ct))
    return rows, boots


def pixel_identity():
    """Pixel-correlation AUC per category (rotation-invariant by construction)."""
    from PIL import Image
    man = pd.read_csv(HERE / 'manifest_identity.csv')
    rows = []
    for (cat, o), d in man[man.orient.isin(['up', 'inv'])].groupby(['group', 'orient']):
        r = []
        for p in d.path:
            a = np.asarray(Image.open(p), np.float32)[56:168]
            x, y = a[:, :112].ravel(), a[:, 112:].ravel()
            r.append(np.corrcoef(x, y)[0, 1])
        d = d.assign(r=r)
        rows.append(dict(statistic=f'pixel correlation AUC {cat} {o}',
                         estimate=auc(d.r[d.same == 1], d.r[d.same == 0])))
    return rows


# ---------- T3c / tier-2 style detection tests ----------

def detection(df, rng, prefix):
    """Tier-2 L at noise sd 90 and raw Mooney C_F - C_M, with category-clustered resampling."""
    d = df.rename(columns={'source': 'stem'}).copy()
    d['z'] = logit(d.p)
    w = t2.wide(d)
    old = t2.B
    t2.B = B
    try:
        idx = t2.draws(w, rng)
    finally:
        t2.B = old
    S = t2.Stat(w, idx)
    rows, boots = [], {}
    for s in ['noise90', 'mooney', 'gray']:
        if f'{s}_up' in w and f'{s}_rot' in w:
            w[f'd_{s}'] = w[f'{s}_up'] - w[f'{s}_rot']
    S.w = w
    if 'd_noise90' in w:
        f, fb = S.mean('F', 'd_noise90')
        o, ob = S.mean('O', 'd_noise90')
        rows.append(row(f'{prefix} L noise90', f - o, fb - ob))
        boots[f'{prefix} L noise90'] = fb - ob
        rows.append(row(f'{prefix} FIE noise90', f + o, fb + ob))
        if 'd_gray' in w:
            f0, f0b = S.mean('F', 'd_gray')
            o0, o0b = S.mean('O', 'd_gray')
            rows.append(row(f'{prefix} A1 L noise90 - L gray', (f - o) - (f0 - o0), (fb - ob) - (f0b - o0b)))
            boots[f'{prefix} A1'] = (fb - ob) - (f0b - o0b)
    f, fb = S.mean('F', 'd_mooney')
    m, mb = S.mean('M', 'd_mooney')
    rows.append(row(f'{prefix} raw Mooney C_F - C_M', f + m, fb + mb))
    boots[f'{prefix} raw C_F - C_M'] = fb + mb
    if 'P' in set(w.group):
        p, pb = S.mean('P', 'd_mooney')
        rows.append(row(f'{prefix} B1 T mooney rot', (f - p) - (p - m), (fb - pb) - (pb - mb)))
        boots[f'{prefix} B1'] = (fb - pb) - (pb - mb)
    return rows, boots


def accuracy_table(df):
    d = df.copy()
    d['correct'] = np.where(d.group == 'F', d.p > 0.5, d.p < 0.5)
    return d.groupby(['prompt', 'condition', 'group']).correct.mean().unstack('group').round(3)


def analyse(model):
    rng = np.random.default_rng(0)
    runs = HERE / 'runs'
    rows, report = [], [f'==== {model}']
    th = pd.read_csv(runs / f'{model}_thatcher.csv', dtype={'source': str})
    r, b_t3a = thatcher(th, rng)
    rows += r
    idn = pd.read_csv(runs / f'{model}_identity.csv', dtype={'source': str})
    r, b_t3b = identity(idn, rng)
    rows += r
    fam = {}
    if model == 'paligemma':
        fam['T3a'] = holm(b_t3a)
        fam['T3b'] = holm(b_t3b)
        pr = pd.read_csv(runs / 'paligemma_prompts.csv', dtype={'source': str})
        b_t3c = {}
        for p, d in pr.groupby('prompt'):
            r, b = detection(d, rng, f'T3c {p}')
            rows += r
            if p != 'faceobj':
                b_t3c.update({k: v for k, v in b.items() if 'L noise90' in k or 'raw C_F' in k})
        fam['T3c'] = holm(b_t3c)
        report.append('accuracy by prompt\n' + accuracy_table(pr).to_string())
        report.append('answer mass by prompt\n' + pr.groupby('prompt').mass.mean().round(3).to_string())
    else:
        gate = pd.read_csv(runs / 'qwen_gate.csv')
        acc_f = (gate[gate.group == 'F'].p > 0.5).mean()
        acc_o = (gate[gate.group == 'O'].p < 0.5).mean()
        report.append(f'Qwen gate: balanced accuracy {(acc_f + acc_o) / 2:.3f} (faces {acc_f:.3f}, objects {acc_o:.3f}); '
                      f'{"passes" if (acc_f + acc_o) / 2 >= 0.65 else "FAILS"} the 0.65 gate')
        q2 = pd.read_csv(runs / 'qwen_tier2.csv', dtype={'stem': str})
        q2 = q2.rename(columns={'stem': 'source'})
        r, b_q = detection(q2, rng, 'T3d tier2')
        rows += r
        fam['T3d'] = holm({'A1': b_q['T3d tier2 A1'], 'B1': b_q['T3d tier2 B1'],
                           'T3a-1': b_t3a['T3a-1'], 'T3a-2': b_t3a['T3a-2'],
                           'T3b-1': b_t3b['T3b-1'], 'T3b-2': b_t3b['T3b-2']})
        q2['z'] = logit(q2.p)
        res, desc, b2, _ = t2.analyse(q2.rename(columns={'source': 'stem'}), 'qwen')
        report.append('tier-2 analysis on Qwen (2,000 draws, descriptive)\n' + desc.round(3).to_string(index=False))
        report.append('Qwen answer mass\n' + pd.concat([th, idn, q2]).groupby('prompt').mass.mean().round(3).to_string())
    for name, f in fam.items():
        report.append(f'Holm family {name}: ' + ', '.join(f"{k}: {'SUPPORTED' if v['supported'] else 'not supported'} "
                                                         f"(Holm lower {v['holm_lower']:.3f})" for k, v in f.items()))
    res = pd.DataFrame(rows)
    res.insert(0, 'model', model)
    return res, report


def main(which):
    OUT.mkdir(exist_ok=True)
    models = ['paligemma', 'qwen'] if which == 'both' else [which]
    allres, text = [], []
    for m in models:
        res, report = analyse(m)
        allres.append(res)
        text += report + [res.round(3).to_string(index=False)]
    if 'paligemma' in models:
        text.append('pixel check\n' + pd.DataFrame(pixel_identity()).round(3).to_string(index=False))
    pd.concat(allres).to_csv(OUT / f'tier3_{which}.csv', index=False)
    (OUT / f'tier3_{which}.txt').write_text('\n\n'.join(text))
    print('\n\n'.join(text))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'both')
