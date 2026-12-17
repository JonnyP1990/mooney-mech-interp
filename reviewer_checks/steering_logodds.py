"""Reviewer check: is the steering "inversion effect" a readout artefact?

Run from the project root:  python reviewer_checks/steering_logodds.py

The paper reports that steering faces towards the object end lowers P(face)
more for inverted faces (0.301) than for upright faces (0.092). Inverted faces
start closer to the decision boundary, and P(face) is a saturating function of
log-odds, so equal displacements in log-odds produce larger probability changes
near 0.5. This script repeats the contrasts on the log-odds scale, where a
fixed shift is not compressed by the starting point, and estimates each image's
dose-response slope (change in log-odds per 1x displacement along the axis).

If inverted faces have the same log-odds slope as upright faces, the steering
asymmetry is explained by starting position plus the sigmoid readout. If their
slope is larger, inverted faces are genuinely more sensitive to the shift.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis_utils import welch_test

RES = ROOT / 'experiment_results/holistic_analysis'
OUT = Path(__file__).resolve().parent / 'outputs'
EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def paired_summary(x):
    x = np.asarray(x, float)
    m, se = x.mean(), stats.sem(x)
    h = stats.t.ppf(.975, len(x) - 1) * se
    return m, m - h, m + h


def contrast_rows(per_image, value, label):
    """Inversion and Mooney contrasts on per-image steering effects (Table A9 layout)."""
    pt = per_image.pivot_table(index=['base_name', 'is_face'], columns='condition', values=value)
    defs = {
        'Inversion, greyscale': pt.gray_flipped - pt.gray_intact,
        'Inversion, Mooney': pt.mooney_flipped - pt.mooney_intact,
        'Mooney, upright': pt.mooney_intact - pt.gray_intact,
        'Mooney, inverted': pt.mooney_flipped - pt.gray_flipped,
    }
    rows = []
    for name, s in defs.items():
        f = s.xs(True, level='is_face').dropna()
        o = s.xs(False, level='is_face').dropna()
        w = welch_test(f, o)
        fm, fl, fh = paired_summary(f)
        om, ol, oh = paired_summary(o)
        rows.append(dict(scale=label, contrast=name, faces=fm, faces_ci=f'[{fl:.3f}, {fh:.3f}]',
                         objects=om, objects_ci=f'[{ol:.3f}, {oh:.3f}]',
                         t=w['t'], df=w['df'], p=w['p']))
    return rows


def alpha_sweep():
    a = pd.read_csv(RES / 'steering_alpha_sweep_layer_7_results.csv')
    a = a[a.steer == 'face'].copy()
    # Sweep runs from -2x to +2x in steps of 0.5x (paper, Table A7).
    unit = a.alpha.abs().max() / 2
    a['k'] = (a.alpha / unit).round(2)
    a['lo'] = logit(a.p_face)
    print(f'Layer 7 sweep: 1x = {unit:.2f}; multiples {sorted(a.k.unique())}; '
          f'{(a.p_face.clip(EPS, 1-EPS) != a.p_face).sum()} probabilities clipped')

    # Steering effect at the paper's 1x dose: faces pushed to -1x, objects to +1x.
    base = a[a.k == 0].set_index(['base_name', 'condition']).p_face
    dose = a[((a.k == -1) & a.is_face) | ((a.k == 1) & ~a.is_face)].copy()
    dose['p0'] = base.reindex(pd.MultiIndex.from_frame(dose[['base_name', 'condition']])).values
    sign = np.where(dose.is_face, -1, 1)  # positive = moved in the steered direction
    dose['effect_p'] = sign * (dose.p_face - dose.p0)
    dose['effect_logit'] = sign * (logit(dose.p_face) - logit(dose.p0))
    rows = contrast_rows(dose, 'effect_p', 'probability') + contrast_rows(dose, 'effect_logit', 'log-odds')

    # Dose-response slopes in log-odds, over the near-linear range |k| <= 1
    # and over the full -2x..+2x sweep. Sign-flipped for faces so positive = sensitivity.
    slopes = []
    for rng in [1.0, 2.0]:
        sub = a[a.k.abs() <= rng]
        for (b, c, f), g in sub.groupby(['base_name', 'condition', 'is_face']):
            s = np.polyfit(g.k, g.lo, 1)[0]
            slopes.append(dict(range=rng, base_name=b, condition=c, is_face=f, slope=s))
    slopes = pd.DataFrame(slopes)
    for rng in [1.0, 2.0]:
        rows += contrast_rows(slopes[slopes.range == rng], 'slope', f'log-odds slope |k|<={rng:g}')

    by_cond = (slopes.groupby(['range', 'is_face', 'condition']).slope
               .agg(['mean', 'sem']).reset_index())
    return pd.DataFrame(rows), by_cond, dose


def baseline_regression(dose):
    """Does inversion predict the log-odds steering effect beyond the starting log-odds?"""
    out = []
    for face in [True, False]:
        d = dose[dose.is_face == face]
        X = np.column_stack([np.ones(len(d)), logit(d.p0),
                             d.condition.str.contains('flipped').astype(float),
                             d.condition.str.startswith('mooney').astype(float)])
        y = d.effect_logit.values
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        # Cluster-robust SEs by source image (four rows per image).
        groups = d.base_name.values
        XtX_inv = np.linalg.inv(X.T @ X)
        meat = sum(np.outer(X[groups == g].T @ resid[groups == g], X[groups == g].T @ resid[groups == g])
                   for g in np.unique(groups))
        se = np.sqrt(np.diag(XtX_inv @ meat @ XtX_inv))
        for name, b, s in zip(['intercept', 'baseline_logodds', 'inverted', 'mooney'], beta, se):
            out.append(dict(category='faces' if face else 'objects', term=name, beta=b, se=s,
                            p=2 * stats.t.sf(abs(b / s), len(np.unique(groups)) - 1)))
    return pd.DataFrame(out)


def layer_sweep():
    l = pd.read_csv(RES / 'steering_layer_sweep_results.csv')
    l = l[((l.direction == 'negative') & l.is_face) | ((l.direction == 'positive') & ~l.is_face)].copy()
    sign = np.where(l.is_face, -1, 1)
    l['effect_p'] = sign * l.delta_p_face
    l['effect_logit'] = sign * (logit(l.p_face_steered) - logit(l.p_face_baseline))
    rows = []
    for layer, g in l.groupby('layer'):
        for r in contrast_rows(g, 'effect_p', 'probability') + contrast_rows(g, 'effect_logit', 'log-odds'):
            if r['contrast'] == 'Inversion, greyscale' or r['contrast'] == 'Inversion, Mooney':
                rows.append(dict(layer=layer, **r))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    pd.set_option('display.width', 220, 'display.max_rows', 300)
    contrasts, by_cond, dose = alpha_sweep()
    reg = baseline_regression(dose)
    layers = layer_sweep()
    contrasts.to_csv(OUT / 'steering_contrasts_logodds.csv', index=False)
    by_cond.to_csv(OUT / 'steering_slopes_by_condition.csv', index=False)
    reg.to_csv(OUT / 'steering_baseline_regression.csv', index=False)
    layers.to_csv(OUT / 'steering_layer_sweep_logodds.csv', index=False)
    print('\n== Layer 7 steering contrasts (cf. Table A9)')
    print(contrasts.round(3).to_string(index=False))
    print('\n== Mean log-odds slope per 1x, by condition')
    print(by_cond.round(3).to_string(index=False))
    print('\n== Steering effect (log-odds) ~ starting log-odds + inverted + mooney, clustered by image')
    print(reg.round(4).to_string(index=False))
    print('\n== Layer sweep: inversion contrast on steering effect, probability vs log-odds')
    print(layers[['layer', 'scale', 'contrast', 'faces', 'objects', 't', 'p']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
