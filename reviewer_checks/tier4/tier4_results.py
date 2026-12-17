"""Tier-4 confirmatory and secondary analyses (rules in PREDICTIONS.md v2).

  python reviewer_checks/tier4/tier4_results.py
Needs runs/paligemma_main.csv and runs/qwen_main.csv (the Holm family is fixed at
eight tests, so both models are required). Writes outputs/tier4_*.csv and .txt.

Every confirmatory statistic is a mean of per-source differences of paired
accuracy (paired.py): one-sample one-sided t-tests for H1, H2 and H4 (per face)
and a one-sided Welch test for H3 (faces vs objects), with ordinary Holm over
the eight p-values.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paired  # noqa: E402

MODELS = ['paligemma', 'qwen']
ALPHA = 0.05
TOL = 0.05


FACE_COLS = [f'{t}_{k}_{o}' for t, k in [('afc', 'thatcher'), ('afc', 'blur'), ('single', 'thatcher'),
                                          ('single', 'blur')] for o in ['up', 'inv']]
OBJ_COLS = ['afc_object_up', 'afc_object_inv']


def per_source(r):
    """Paired accuracy per source: faces (FACE_COLS) and objects (OBJ_COLS), checked complete."""
    a, s = paired.afc(r), paired.single(r)
    a['col'] = 'afc_' + a.kind.replace({'patchrot': 'object'}) + '_' + a.orient
    s['col'] = 'single_' + s.kind + '_' + s.orient
    fa = pd.concat([a[(a.group == 'face') & a.kind.isin(['thatcher', 'blur'])], s[s.group == 'face']])
    ob = a[(a.group == 'object') & (a.kind == 'patchrot')]
    F = fa.pivot(index='source', columns='col', values='c')
    O = ob.pivot(index='source', columns='col', values='c')
    assert sorted(F.columns) == sorted(FACE_COLS) and not F.isna().any().any(), 'incomplete face table'
    assert sorted(O.columns) == sorted(OBJ_COLS) and not O.isna().any().any(), 'incomplete object table'
    return F[FACE_COLS], O[OBJ_COLS]


def contrasts(F, O):
    cost = lambda d, k: d[f'{k}_up'] - d[f'{k}_inv']
    return {
        'H1 afc thatcher cost': ('one', cost(F, 'afc_thatcher')),
        'H2 afc thatcher - blur cost': ('one', cost(F, 'afc_thatcher') - cost(F, 'afc_blur')),
        'H3 afc face thatcher - object cost': ('two', (cost(F, 'afc_thatcher'), cost(O, 'afc_object'))),
        'H4 single thatcher - blur cost': ('one', cost(F, 'single_thatcher') - cost(F, 'single_blur')),
    }


def test(kind, x, alternative='greater'):
    """Estimate, p (one-sided 'greater' or 'two-sided'), 95% and 90% t intervals.

    Degenerate case (zero standard error, e.g. every source identical at ceiling):
    the intervals collapse to the estimate, and p is 0 if the estimate is in the
    tested direction and nonzero, else 1. This is fixed in PREDICTIONS.md v2.
    """
    if kind == 'one':
        x = np.asarray(x, float)
        est, se, df = x.mean(), x.std(ddof=1) / np.sqrt(len(x)), len(x) - 1
    else:
        a, b = (np.asarray(v, float) for v in x)
        est = a.mean() - b.mean()
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        se = np.sqrt(va + vb)
        df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else np.inf
    if se == 0:
        hit = est > 0 if alternative == 'greater' else est != 0
        p, q95, q90 = (0.0 if hit else 1.0), 0.0, 0.0
    else:
        tstat = est / se
        p = stats.t.sf(tstat, df) if alternative == 'greater' else 2 * stats.t.sf(abs(tstat), df)
        q95, q90 = stats.t.ppf(0.975, df), stats.t.ppf(0.95, df)
    out = dict(estimate=est, p_one_sided=p, ci95_low=est - q95 * se, ci95_high=est + q95 * se,
               ci90_low=est - q90 * se, ci90_high=est + q90 * se)
    assert all(np.isfinite(v) for v in out.values()), out
    return out


def holm(ps):
    order = np.argsort(ps)
    k, adj, running = len(ps), np.empty(len(ps)), 0.0
    for i, j in enumerate(order):
        running = max(running, min(1.0, (k - i) * ps[j]))
        adj[j] = running
    return adj


def matches(F, O):
    """Realised upright match in the main set: 90% CI of the difference within +-TOL."""
    out = {}
    for name, kind, x in [('afc thatcher - blur (up)', 'one', F.afc_thatcher_up - F.afc_blur_up),
                          ('afc face thatcher - object (up)', 'two', (F.afc_thatcher_up, O.afc_object_up)),
                          ('single thatcher - blur (up)', 'one', F.single_thatcher_up - F.single_blur_up)]:
        t = test(kind, x, alternative='two-sided')
        t['matched'] = (t['ci90_low'] > -TOL) and (t['ci90_high'] < TOL)
        out[name] = t
    return out


def secondary(r, F, O):
    out = {f'paired acc {c}': v for c, v in F.mean().items()}
    out |= {f'paired acc {c} (objects)': v for c, v in O.mean().items()}
    f = r[r.group == 'face']
    for o in ['up', 'inv']:
        s = f[(f.task == 'single') & (f.orient == o)]
        out[f'mean P(yes) normal face {o}'] = s[s.kind == 'normal'].p.mean()
        out[f'mean P(yes) thatcher face {o}'] = s[s.kind == 'thatcher'].p.mean()
        a = f[(f.task == 'afc') & (f.orient == o)]
        out[f'mean P(left) afc faces {o}'] = a.p.mean()
        for kind in ['thatcher', 'blur']:
            d = a[a.kind == kind]
            out[f'pooled AUC afc {kind} {o}'] = roc_auc_score(d.side == 'left', d.p)
            z = np.log(d.p.clip(1e-6, 1 - 1e-6) / (1 - d.p.clip(1e-6, 1 - 1e-6)))
            zz = d.assign(z=z).pivot(index='source', columns='side', values='z')
            out[f'mean paired logodds L-R afc {kind} {o}'] = (zz.left - zz.right).mean()
        for kind in ['thatcher', 'blur']:
            d = s[s.kind.isin(['normal', kind])]
            out[f'pooled AUC single {kind} {o}'] = roc_auc_score(d.kind == kind, d.p)
        ob = r[(r.group == 'object') & (r.orient == o)]
        out[f'pooled AUC afc object {o}'] = roc_auc_score(ob.side == 'left', ob.p)
    out['answer mass median'] = r.mass.median()
    out['answer mass min'] = r.mass.min()
    return out


def main(base=HERE):
    conf, match_rows, sec_rows = [], [], []
    for m in MODELS:
        r = paired.load(base / f'runs/{m}_main.csv', base / f'manifest_main_{m}.csv')
        cal = json.loads((base / f'calibration_{m}.json').read_text())
        assert cal['final'] is True
        assert np.isclose(r[(r.kind == 'blur') & (r.task == 'afc')].level, cal['afc_blur_sigma']).all()
        assert np.isclose(r[(r.kind == 'blur') & (r.task == 'single')].level, cal['single_blur_sigma']).all()
        assert np.isclose(r[r.kind == 'patchrot'].level, cal['object_k']).all()
        assert not set(r.source) & set(pd.read_csv(base / 'manifest_calibration.csv', dtype={'source': str}).source)
        assert set(r.kind) == {'thatcher', 'blur', 'normal', 'patchrot'}
        assert r[r.group == 'face'].source.nunique() == 400 and r[r.group == 'object'].source.nunique() == 200
        assert r[r.kind == 'blur'].groupby('task')['level'].nunique().eq(1).all()
        assert r[r.kind == 'patchrot']['level'].nunique() == 1
        F, O = per_source(r)
        assert len(F) == 400 and len(O) == 200
        for name, (kind, x) in contrasts(F, O).items():
            conf.append(dict(model=m, test=name, **test(kind, x)))
        for name, t in matches(F, O).items():
            match_rows.append(dict(model=m, statistic=name, **t))
        for name, v in secondary(r, F, O).items():
            sec_rows.append(dict(model=m, statistic=name, estimate=v))
    C = pd.DataFrame(conf)
    assert len(C) == 8
    C['p_holm'] = holm(C.p_one_sided.to_numpy())
    C['decision'] = np.where(C.p_holm < ALPHA, 'SUPPORTED', 'not supported')
    M, S = pd.DataFrame(match_rows), pd.DataFrame(sec_rows)
    assert np.isfinite(C.p_holm).all()
    out = base / 'outputs'
    out.mkdir(exist_ok=True)
    C.to_csv(out / 'tier4_confirmatory.csv', index=False)
    M.to_csv(out / 'tier4_matching.csv', index=False)
    S.to_csv(out / 'tier4_secondary.csv', index=False)
    txt = '\n\n'.join(['Confirmatory (Holm over 8)', C.round(4).to_string(index=False),
                       'Realised upright match (90% CI within +-0.05 = matched)', M.round(4).to_string(index=False),
                       'Secondary', S.round(4).to_string(index=False)])
    (out / 'tier4_results.txt').write_text(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
