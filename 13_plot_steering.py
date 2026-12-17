"""Publication figure summarising the activation-steering results.

Run: python 13_plot_steering.py
Reads the saved results of 08_activation_steering.py; no GPU required.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
# Share styling and panel helpers with the representational figures.
_spec = importlib.util.spec_from_file_location('fie_plots', ROOT / '12_plot_representational_fie.py')
fie_plots = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fie_plots)
TEAL, AMBER, INK, GRID = fie_plots.TEAL, fie_plots.AMBER, fie_plots.INK, fie_plots.GRID
CONTROL = '#7A848E'
CONDITIONS = [('gray_intact', 'Greyscale, upright', TEAL, False),
              ('gray_flipped', 'Greyscale, inverted', TEAL, True),
              ('mooney_intact', 'Mooney, upright', AMBER, False),
              ('mooney_flipped', 'Mooney, inverted', AMBER, True)]


def summarise(data, by, value):
    """Mean and unadjusted 95% one-sample t interval of `value` within each `by` group."""
    grouped = data.groupby(by)[value]
    out = grouped.agg(['mean', 'sem', 'count']).reset_index()
    margin = stats.t.ppf(.975, out['count'] - 1) * out['sem']
    out['ci_low'], out['ci_high'] = out['mean'] - margin, out['mean'] + margin
    return out


def logit(p):
    return np.log(p) - np.log1p(-p)


def dose_base(ax, letter, title, logodds=False, is_face=True):
    ax.set_title(title, loc='left', pad=11, fontweight='normal')
    ax.text(-.16, 1.065, letter, transform=ax.transAxes, fontsize=11,
            fontweight='bold', va='bottom', color=INK)
    ax.set_xlim(-2.15, 2.15)
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_xticklabels(['−2', '−1', '0', '+1', '+2'])
    if logodds:
        # Faces start near ceiling and objects near floor, so the ranges differ.
        ax.set_ylim(*((-2, 5.6) if is_face else (-4, 3.6)))
        ax.set_yticks(np.arange(-2, 5.1, 1) if is_face else np.arange(-4, 3.1, 1))
    else:
        ax.set_ylim(0, 1.18)
        ax.set_yticks(np.arange(0, 1.01, .2))
    ax.set_xlabel('Steering magnitude (multiples of face-object separation)', labelpad=5)
    ax.set_ylabel('Log-odds of P(face)' if logodds else 'P(face)', labelpad=7)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=GRID, linewidth=.5)
    ax.axhline(0 if logodds else .5, color='#8B959E', lw=.75, ls=(0, (3, 3)), zorder=1)
    ax.axvline(0, color='#D0D6DC', lw=.55, ls=(0, (1, 3)), zorder=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path,
        default=ROOT / 'experiment_results/holistic_analysis')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'output/pdf')
    parser.add_argument('--scale', choices=['probability', 'logodds'], default='probability',
        help='logodds plots the steering summary on the log-odds scale of P(face) '
             '(saved as steering_summary_logodds; the knockout figure is not redrawn)')
    args = parser.parse_args()
    logodds = args.scale == 'logodds'
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    # The dose-response layer was selected by 08 from the layer sweep.
    layer = json.loads((args.data_dir / 'steering_provenance.json').read_text())['alpha_sweep_layer']
    sweep = pd.read_csv(args.data_dir / 'steering_layer_sweep_results.csv')
    dose = pd.read_csv(args.data_dir / f'steering_alpha_sweep_layer_{layer}_results.csv')
    assert sorted(sweep.layer.unique()) == list(range(19)), 'Expected all 19 stages'
    dose['multiple'] = (dose.alpha / (dose.alpha.abs().max() / 2)).round(1)
    if logodds:
        # Same column names, so the plotting code below is shared by both scales.
        sweep['delta_p_face'] = logit(sweep.p_face_steered) - logit(sweep.p_face_baseline)
        dose['p_face'] = logit(dose.p_face)

    fie_plots.style()
    fig, grid = plt.subplots(2, 2, figsize=(17.8/2.54, 14.4/2.54))
    fig.subplots_adjust(left=.105, right=.98, bottom=.105, top=.92, wspace=.34, hspace=.57)

    # A, B: change in P(face) when each stage is steered at 1x the natural separation.
    panels = [('A', 'Faces steered towards objects', True, 'negative'),
              ('B', 'Objects steered towards faces', False, 'positive')]
    for ax, (letter, title, is_face, direction) in zip(grid[0], panels):
        fie_plots.base(ax, letter, title, (-3.6, 2.6) if logodds else (-.6, .34),
                       'Change in log-odds of P(face)' if logodds else 'Change in P(face)')
        ax.set_xlabel('Steered stage', labelpad=5)
        data = sweep[sweep.is_face == is_face]
        for condition, label, color, dashed in CONDITIONS:
            summary = summarise(data[(data.direction == direction) & (data.condition == condition)],
                                'layer', 'delta_p_face')
            fie_plots.curve(ax, summary, color, label, dashed=dashed, value='mean')
        # Control: one value per source image, averaged over its four conditions.
        control = (data[data.direction == 'random']
                   .groupby(['layer', 'base_name']).delta_p_face.mean().reset_index())
        summary = summarise(control, 'layer', 'delta_p_face')
        ax.fill_between(summary.layer, summary.ci_low, summary.ci_high, color=CONTROL,
                        alpha=.15, linewidth=0)
        ax.plot(summary.layer, summary['mean'], color=CONTROL, lw=1, ls=(0, (1, 1.5)),
                label='Random direction', zorder=2)
        fie_plots.legend(ax, loc='lower right', ncol=2, columnspacing=1)

    # C, D: dose-response at the stage selected from the layer sweep.
    for ax, (letter, title, is_face) in zip(grid[1], [
            ('C', f'Faces: steering at layer {layer}', True),
            ('D', f'Objects: steering at layer {layer}', False)]):
        dose_base(ax, letter, title, logodds, is_face)
        data = dose[dose.is_face == is_face]
        for condition, label, color, dashed in CONDITIONS:
            summary = summarise(data[(data.steer == 'face') & (data.condition == condition)],
                                'multiple', 'p_face')
            ax.fill_between(summary.multiple, summary.ci_low, summary.ci_high, color=color,
                            alpha=.075 if dashed else .12, linewidth=0)
            ax.plot(summary.multiple, summary['mean'], color=color, lw=1.25,
                    ls=(0, (3, 2)) if dashed else '-', marker='s' if dashed else 'o',
                    markersize=2.6, markeredgewidth=.65,
                    markerfacecolor='white' if dashed else color, label=label, zorder=3)
        # A random direction has no sign, so the control is drawn at both signs,
        # joined through the unsteered response.
        control = data[data.steer == 'random'].groupby(['multiple', 'base_name']).p_face.mean()
        unsteered = (data[(data.steer == 'face') & (data.multiple == 0)]
                     .groupby(['multiple', 'base_name']).p_face.mean())
        summary = summarise(pd.concat([unsteered, control]).reset_index(), 'multiple', 'p_face')
        mirrored = pd.concat([summary.assign(multiple=-summary.multiple), summary]) \
            .drop_duplicates('multiple').sort_values('multiple')
        ax.plot(mirrored.multiple, mirrored['mean'], color=CONTROL, lw=1, ls=(0, (1, 1.5)),
                label='Random direction', zorder=2)
        # Faces start near ceiling and objects near floor, so the free corner differs.
        # On the log-odds scale the faces' free corner is the upper left as well.
        fie_plots.legend(ax, loc='lower right' if is_face and not logodds else 'upper left',
                         ncol=2, columnspacing=1)
    if logodds:
        fie_plots.save(fig, out, 'steering_summary_logodds')
        print('Saved log-odds steering summary to', out)
        return
    fie_plots.save(fig, out, 'steering_summary')

    # Attention knockout: decoder layer j (0-indexed in the CSV) is layer j + 1 in the
    # paper's numbering. The unblocked response is drawn to the right of the last layer.
    knockout = pd.read_csv(args.data_dir / 'attention_knockout_results.csv')
    knockout['layer'] = knockout.first_blocked_layer + 1
    last = knockout.layer.max()
    fig, axes = plt.subplots(1, 2, figsize=(17.8/2.54, 7.4/2.54))
    fig.subplots_adjust(left=.105, right=.98, bottom=.21, top=.83, wspace=.34)
    for ax, (letter, title, is_face) in zip(axes, [('A', 'Faces', True), ('B', 'Objects', False)]):
        ax.set_title(title, loc='left', pad=11, fontweight='normal')
        ax.text(-.16, 1.065, letter, transform=ax.transAxes, fontsize=11,
                fontweight='bold', va='bottom', color=INK)
        ax.set_xlim(.4, last + 2.6)
        ax.set_ylim(0, 1.18)
        ax.set_yticks(np.arange(0, 1.01, .2))
        ax.set_xticks([1, 3, 6, 9, 12, 15, 18, last + 2])
        ax.set_xticklabels(['1', '3', '6', '9', '12', '15', '18', 'None'])
        ax.set_xlabel('Attention to image tokens blocked from layer', labelpad=5)
        ax.set_ylabel('P(face)', labelpad=7)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=GRID, linewidth=.5)
        ax.axhline(.5, color='#8B959E', lw=.75, ls=(0, (3, 3)), zorder=1)
        ax.axvline(last + 1, color='#D0D6DC', lw=.55, ls=(0, (1, 3)), zorder=1)
        data = knockout[knockout.is_face == is_face]
        for condition, label, color, dashed in CONDITIONS:
            rows = data[data.condition == condition]
            summary = summarise(rows, 'layer', 'p_face')
            base = summarise(rows.drop_duplicates('base_name').assign(layer=last + 2),
                             'layer', 'p_face_baseline')
            style = dict(color=color, marker='s' if dashed else 'o', markersize=2.6,
                         markeredgewidth=.65, markerfacecolor='white' if dashed else color, zorder=3)
            ax.fill_between(summary.layer, summary.ci_low, summary.ci_high, color=color,
                            alpha=.075 if dashed else .12, linewidth=0)
            ax.plot(summary.layer, summary['mean'], lw=1.25, ls=(0, (3, 2)) if dashed else '-',
                    label=label, **style)
            ax.errorbar(base.layer.values, base['mean'].values,
                        yerr=[(base['mean'] - base.ci_low).values,
                              (base.ci_high - base['mean']).values],
                        lw=0, elinewidth=.8, **style)
        fie_plots.legend(ax, loc='upper left', ncol=2, columnspacing=1)
    fie_plots.save(fig, out, 'attention_knockout')
    n_knockout = knockout.groupby('is_face').base_name.nunique()
    knockout_caption = rf'''\textbf{{The model's response depends on the image tokens mainly in early and middle layers.}}
    $P(\mathrm{{face}})$ for faces (A) and objects (B) when text tokens were prevented from
    attending to image tokens in the named layer and all later layers, for upright (solid)
    and inverted (dashed) greyscale and Mooney versions of {n_knockout[True]} face and
    {n_knockout[False]} object images. None denotes the unmodified model. Blocking from layer 1
    removes all access to the image. The dashed horizontal line marks $P(\mathrm{{face}})=0.5$.
    Shading and error bars show unadjusted 95\% confidence intervals.
    '''
    (out / 'attention_knockout_caption.tex').write_text(knockout_caption, encoding='utf-8')

    n_sweep = sweep.groupby('is_face').base_name.nunique()
    n_dose = dose.groupby('is_face').base_name.nunique()
    caption = rf'''\textbf{{Steering image-token activations along the face direction changes the model's responses.}}
    (A, B) Change in $P(\mathrm{{face}})$ when the face direction was subtracted from the
    image-token activations of faces (A) or added to those of objects (B) at each
    stage, for upright (solid) and inverted (dashed) greyscale and Mooney versions of
    {n_sweep[True]} face and {n_sweep[False]} object images. The steering magnitude at each
    stage equalled the difference between the mean projections of calibration faces and
    objects at that stage. Dotted grey lines show the effect of adding a vector of the same
    length along a random direction orthogonal to the face direction, averaged over conditions.
    (C, D) $P(\mathrm{{face}})$ for faces (C) and objects (D) as a function of steering
    magnitude at layer {layer}, in multiples of the same difference, for
    {n_dose[True]} face and {n_dose[False]} object images not used in A and B.
    Negative values steer towards the object end of the axis and positive values
    towards the face end. The random direction has no sign and is drawn at both.
    The dashed horizontal line marks the decision boundary, $P(\mathrm{{face}})=0.5$.
    Shading shows pointwise, unadjusted 95\% confidence intervals across images.
    All stimuli are from the held-out analysis set. Input denotes the image tokens
    entering the language model.
    '''
    (out / 'steering_summary_caption.tex').write_text(caption, encoding='utf-8')
    print('Saved steering summary figure to', out)


if __name__ == '__main__':
    main()
