"""Per-image horizontal shift between steering dose-response curves.

If the model's response depended only on an image's position on the face-object
axis at the steered stage, every condition would be read out through one curve,
and two conditions' curves would be offset horizontally by exactly the
difference in their axis positions (steering at 1x moves the pooled image tokens
by one face-object gap, the unit of axis position). This script estimates, per
source image, the steering magnitude at which the log-odds of P(face) first
reaches a given level, compares those crossing points between conditions, and
sets the offset against the same image's axis-position difference at that stage.

Run from the project root:  py -3.12 followups/steering_shift/shift_analysis.py
Reads the stage-7 alpha sweep (08) and the activations / split used by 11.
Writes crossings.csv, shift_summary.csv, slope_summary.csv and shift_table.tex next to
this script.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from analysis_utils import prepare_dataframe
from paper_inputs import check_text_hash, local_input

OUT = Path(__file__).resolve().parent
LEVELS = [0.0, 1.0, 2.0]          # log-odds levels; 0 is the decision boundary
CONTRASTS = [  # (name, reference condition, comparison condition)
    ('Inversion, greyscale', 'gray_intact', 'gray_flipped'),
    ('Inversion, Mooney', 'mooney_intact', 'mooney_flipped'),
    ('Mooney vs greyscale, upright', 'gray_intact', 'mooney_intact'),
    ('Mooney vs greyscale, inverted', 'gray_flipped', 'mooney_flipped'),
]


def logit(p):
    return np.log(p) - np.log1p(-p)


def crossing(k, y, level):
    """First magnitude, scanning from the most negative, at which y reaches `level`.

    Linear interpolation between grid points. NaN if y is already at or above the
    level at the most negative magnitude (crossing lies beyond the range) or never
    reaches it.
    """
    if y[0] >= level:
        return np.nan
    above = np.nonzero(y >= level)[0]
    if not len(above):
        return np.nan
    i = above[0]
    return k[i - 1] + (level - y[i - 1]) * (k[i] - k[i - 1]) / (y[i] - y[i - 1])


def t_summary(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n < 3:
        return dict(n=n, mean=np.nan, ci_low=np.nan, ci_high=np.nan, median=np.nan, p=np.nan)
    se = values.std(ddof=1) / np.sqrt(n)
    margin = stats.t.ppf(.975, n - 1) * se
    return dict(n=n, mean=values.mean(), ci_low=values.mean() - margin,
                ci_high=values.mean() + margin, median=np.median(values),
                p=stats.ttest_1samp(values, 0).pvalue)


def axis_positions(layer, base_names):
    """Axis position (0 = mean object, 1 = mean face; 11's definition) per stimulus."""
    provenance = json.loads((ROOT / 'experiment_results/tables/provenance.json').read_text())
    metadata = local_input(ROOT / 'experiment_results', provenance['metadata'])
    check_text_hash(metadata, provenance['metadata_sha256'])
    df = prepare_dataframe(metadata)
    keep = (~df.is_warped & ~df.is_scrambled).values
    cal = keep & df.base_name.isin(provenance['calibration_base_names']).values
    face = df.is_face_stimulus.values
    gray_upright = (df.condition == 'gray_intact').values
    archive = local_input(ROOT / 'experiment_results', provenance['activations'])
    with np.load(archive) as npz:
        x = npz['activations'][:, layer, :].copy()
    direction = x[cal & gray_upright & face].mean(0) - x[cal & gray_upright & ~face].mean(0)
    direction /= np.linalg.norm(direction)
    raw = x @ direction
    obj_mean = raw[cal & gray_upright & ~face].mean()
    pos = (raw - obj_mean) / (raw[cal & gray_upright & face].mean() - obj_mean)
    out = df.loc[keep, ['base_name', 'condition']].assign(position=pos[keep])
    out = out[out.base_name.isin(base_names)]
    assert not out.duplicated(['base_name', 'condition']).any()
    return out.pivot(index='base_name', columns='condition', values='position')


def main():
    data_dir = ROOT / 'experiment_results/holistic_analysis'
    layer = json.loads((data_dir / 'steering_provenance.json').read_text())['alpha_sweep_layer']
    dose = pd.read_csv(data_dir / f'steering_alpha_sweep_layer_{layer}_results.csv')
    dose = dose[(dose.steer == 'face') & dose.is_face].copy()
    dose['multiple'] = (dose.alpha / (dose.alpha.abs().max() / 2)).round(2)
    dose['logodds'] = logit(dose.p_face)

    # Local sensitivity: drop in log-odds between no steering and -0.5x,
    # i.e. how strongly the response gives way to the first push towards objects.
    lo = dose.pivot_table(index='base_name', columns=['condition', 'multiple'], values='logodds')
    slope = pd.DataFrame({c: lo[(c, 0.0)] - lo[(c, -0.5)]
                          for c in lo.columns.get_level_values(0).unique()})
    start = pd.DataFrame({c: lo[(c, 0.0)] for c in slope.columns})
    slope_rows = []
    for c in ['gray_intact', 'gray_flipped', 'mooney_intact', 'mooney_flipped']:
        slope_rows.append(dict(contrast=c, measure='slope', **t_summary(slope[c])))
        slope_rows.append(dict(contrast=c, measure='start', **t_summary(start[c])))
    for name, ref, comp in CONTRASTS:
        slope_rows.append(dict(contrast=name, measure='slope_difference',
                               **t_summary(slope[comp] - slope[ref])))
    slope_rows.append(dict(contrast='Inversion, Mooney minus greyscale', measure='slope_difference',
        **t_summary((slope.mooney_flipped - slope.mooney_intact)
                    - (slope.gray_flipped - slope.gray_intact))))
    slopes = pd.DataFrame(slope_rows)
    slopes.to_csv(OUT / 'slope_summary.csv', index=False)

    rows = []
    for (base, condition), g in dose.groupby(['base_name', 'condition']):
        g = g.sort_values('multiple')
        k, y = g.multiple.values, g.logodds.values
        assert len(k) == 9
        for level in LEVELS:
            rows.append(dict(base_name=base, condition=condition, level=level,
                             crossing=crossing(k, y, level), start=y[k == 0][0]))
    cross = pd.DataFrame(rows)
    pos = axis_positions(layer, cross.base_name.unique())
    assert set(pos.index) == set(cross.base_name.unique()), 'steering images missing from activations'
    cross = cross.merge(pos.stack().rename('position').reset_index(), on=['base_name', 'condition'])
    cross.to_csv(OUT / 'crossings.csv', index=False)

    summary = []
    for level in LEVELS:
        c = cross[cross.level == level].pivot(index='base_name', columns='condition', values='crossing')
        contrasts = CONTRASTS + [('Inversion, Mooney minus greyscale', None, None)]
        for name, ref, comp in contrasts:
            if ref is None:
                curve = ((c.mooney_flipped - c.mooney_intact) - (c.gray_flipped - c.gray_intact))
                rep = ((pos.mooney_intact - pos.mooney_flipped) - (pos.gray_intact - pos.gray_flipped))
                both = curve.notna()
                for measure, values in [('curve_shift', curve), ('axis_shift', rep[both]),
                                        ('curve_minus_axis', (curve - rep)[both])]:
                    summary.append(dict(level=level, contrast=name, measure=measure,
                                        n_images=len(c), **t_summary(values)))
                continue
            # Positive = comparison curve lies towards the face end of the magnitude axis,
            # i.e. it behaves as if displaced towards objects relative to the reference.
            curve = c[comp] - c[ref]
            rep = pos[ref] - pos[comp]            # positive = comparison nearer objects
            both = curve.notna()
            for measure, values in [('curve_shift', curve), ('axis_shift', rep[both]),
                                    ('curve_minus_axis', (curve - rep)[both])]:
                summary.append(dict(level=level, contrast=name, measure=measure,
                                    n_images=len(c), **t_summary(values)))
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / 'shift_summary.csv', index=False)

    print(f'Stage {layer}; {cross.base_name.nunique()} face images; magnitudes in face-object gaps.')
    print('Defined crossings per condition (of', cross.base_name.nunique(), 'images):')
    print(cross.groupby(['level', 'condition']).crossing.apply(lambda s: s.notna().sum()).unstack())
    print('\nMean axis position at stage', layer)
    print(pos.mean().round(3).to_string())
    show = summary.copy()
    for col in ['mean', 'ci_low', 'ci_high', 'median']:
        show[col] = show[col].round(3)
    print('\n' + show[show.level == 0].drop(columns='n_images').to_string(index=False))
    print('\nSensitivity (log-odds drop, 0 to -0.5x) and unsteered log-odds')
    print(slopes.round(3).to_string(index=False))
    required = -cross[cross.level == 0].pivot(index='base_name', columns='condition', values='crossing')
    write_table(start, slope, required, pos, layer)


def fmt(values, digits=2):
    r = t_summary(values)
    return rf'${r["mean"]:.{digits}f}\;[{r["ci_low"]:.{digits}f},\,{r["ci_high"]:.{digits}f}]$'


def write_table(start, sensitivity, required, position, layer):
    """One table: per-condition values, then the same columns as per-image differences.

    Steering required is positive (the push towards objects needed to reach P(face) = 0.5).
    Inversion contrasts are upright minus inverted; image-type contrasts Mooney minus
    greyscale; the last row is the Mooney minus greyscale difference in the inversion contrast. For steering required and starting
    position, a contrast uses only images whose response crossed 0.5 in both conditions,
    so that the two columns describe the same images.
    """
    names = [('Greyscale, upright', 'gray_intact'), ('Greyscale, inverted', 'gray_flipped'),
             ('Mooney, upright', 'mooney_intact'), ('Mooney, inverted', 'mooney_flipped')]
    rows = []
    for label, c in names:
        rows.append(rf'{label} & {fmt(position[c], 3)} & {fmt(required[c])} & '
                    rf'{fmt(start[c])} & {fmt(sensitivity[c])} \\')
    rows += [r'\addlinespace', r'\multicolumn{5}{@{}l}{\textit{Differences between conditions}} \\']
    inv = lambda f, t: (f[t + '_intact'] - f[t + '_flipped'])
    contrasts = [
        ('Greyscale, upright $-$ inverted', lambda f: inv(f, 'gray')),
        ('Mooney, upright $-$ inverted', lambda f: inv(f, 'mooney')),
        ('Mooney $-$ greyscale, upright', lambda f: f.mooney_intact - f.gray_intact),
        ('Mooney $-$ greyscale, inverted', lambda f: f.mooney_flipped - f.gray_flipped),
        ('U $-$ I, M $-$ G', lambda f: inv(f, 'mooney') - inv(f, 'gray')),
    ]
    for label, diff in contrasts:
        d_required = diff(required)
        both = d_required.notna()
        rows.append(rf'{label} & {fmt(diff(position)[both], 3)} & {fmt(d_required)} & '
                    rf'{fmt(diff(start))} & {fmt(diff(sensitivity))} \\')
    body = '\n'.join(rows)
    n_images = len(start)
    n_censored = int(required.gray_intact.isna().sum())
    words = {1: 'One', 2: 'Two', 3: 'Three', 4: 'Four', 5: 'Five', 6: 'Six'}
    tex = rf"""\begin{{table*}}[htbp]
\centering
\caption{{Steering faces towards objects at layer {layer}: steering required, starting position and sensitivity.}}
\label{{tab:steering_shift}}
\begingroup
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}lrrrr@{{}}}}
\toprule
& Starting position & Steering required & Unsteered response & Sensitivity: change in  \\
& on face--object axis & to change response & log-odds $P(\mathrm{{face}})$  & log-odds, $0$ to $-0.5\times$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\endgroup
\par\vspace{{0.4em}}
\begin{{minipage}}{{\linewidth}}
\footnotesize\raggedright
\textit{{Note.}} Means [unadjusted 95\% CI] across the {n_images} face images in
Table~\ref{{tab:steering_dose_response}}. Starting position is the axis position of the unsteered
image tokens at layer {layer}. Steering required to change response is the steering towards objects
at which $P(\mathrm{{face}})$ first fell to 0.5, interpolated linearly between tested magnitudes. Both
are in units of the face--object gap, so if the response depended only on axis position, differences
in the two would be equal. Sensitivity is the reduction in the log-odds of $P(\mathrm{{face}})$ from
no steering to $-0.5\times$. Differences are computed within image; U $-$ I, M $-$ G is the
Mooney minus greyscale difference in the upright minus inverted contrast, i.e.\ the amplification of
the inversion effect for Mooney faces. {words.get(n_censored, n_censored)} upright greyscale faces did
not reach 0.5 within the tested range; they are excluded from the steering required for that
condition and from the differences involving it in the first two columns.
\end{{minipage}}
\end{{table*}}
"""
    (OUT / 'shift_table.tex').write_text(tex, encoding='utf-8')


if __name__ == '__main__':
    main()
