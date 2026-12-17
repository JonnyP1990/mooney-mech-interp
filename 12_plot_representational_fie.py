"""Publication figures from the saved all-layer representational contrasts.

Run: python 12_plot_representational_fie.py
Recompute source data with experiment_results/representational_metric_comparison/recompute.py.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TEAL, AMBER, INK = '#167D8D', '#C57427', '#253344'
MUTED, GRID = '#66717D', '#E7EBEE'
COLORS = {'Greyscale': TEAL, 'Mooney': AMBER}


def style():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 9,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
        'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': '#AAB2BA',
        'xtick.color': MUTED, 'ytick.color': MUTED,
        'axes.linewidth': .55, 'xtick.major.width': .55, 'ytick.major.width': .55,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'savefig.facecolor': 'white', 'figure.facecolor': 'white',
        'axes.spines.top': False, 'axes.spines.right': False,
    })


def base(ax, letter, title, ylim, ylabel):
    ax.set_title(title, loc='left', pad=11, fontweight='normal')
    ax.text(-.16, 1.065, letter, transform=ax.transAxes, fontsize=11,
            fontweight='bold', va='bottom', color=INK)
    ax.set_xlim(-.6, 18.6)
    ax.set_ylim(*ylim)
    ax.set_xticks([0, 3, 6, 9, 12, 15, 18])
    ax.set_xticklabels(['Input', '3', '6', '9', '12', '15', '18'])
    ax.xaxis.set_minor_locator(MultipleLocator(1))
    ax.tick_params(axis='x', which='minor', length=1.3, width=.4, color='#AAB2BA')
    ax.set_xlabel('Processing stage', labelpad=5)
    ax.set_ylabel(ylabel, labelpad=7)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=GRID, linewidth=.5)
    ax.axhline(0, color='#8B959E', lw=.75, ls=(0, (3, 3)), zorder=1)
    ax.axvline(.5, color='#D0D6DC', lw=.55, ls=(0, (1, 3)), zorder=1)


def curve(ax, data, color, label=None, dashed=False, value='effect', markers=True):
    data = data.sort_values('layer')
    lower, upper = ax.get_ylim()
    assert data.ci_low.min() >= lower and data.ci_high.max() <= upper, 'Interval would be clipped'
    x, y = data.layer.to_numpy(), data[value].to_numpy()
    ax.fill_between(x, data.ci_low.to_numpy(), data.ci_high.to_numpy(),
                    color=color, alpha=.12 if not dashed else .075, linewidth=0)
    ax.plot(x, y, color=color, lw=1.25, ls=(0, (3, 2)) if dashed else '-',
            label=label, marker='s' if dashed else 'o',
            markersize=2.6 if markers else 0, markeredgewidth=.65,
            markerfacecolor='white' if dashed else color, zorder=3)


def legend(ax, **kwargs):
    return ax.legend(frameon=False, handlelength=2.1, handletextpad=.6,
                     borderaxespad=0, **kwargs)


def bonferroni_panel(ax, data):
    """Curve with markers filled where p survives correction across 19 stages."""
    curve(ax, data, INK, markers=False)
    significant = data.p < .05 / 19
    for mask, filled in [(~significant, False), (significant, True)]:
        ax.scatter(data.loc[mask, 'layer'], data.loc[mask, 'effect'], s=14,
            facecolors=INK if filled else 'white', edgecolors=INK, linewidths=.8, zorder=4)
    handles = [Line2D([], [], marker='o', color=INK, lw=0, markersize=3.5,
                      label=r'Filled: $P_{\mathrm{Bonf}} < 0.05$')]
    ax.legend(handles=handles, loc='upper left', frameon=False,
              handlelength=.8, borderaxespad=0)


def save(fig, out, stem):
    # Exact two-column width; do not crop with bbox_inches='tight'.
    for extension in ['pdf', 'svg', 'png']:
        fig.savefig(out / f'{stem}.{extension}', dpi=600)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path,
        default=ROOT / 'experiment_results/representational_metric_comparison')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'output/pdf')
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    effects = pd.read_csv(args.data_dir / 'contrasts.csv')
    costs = pd.read_csv(args.data_dir / 'category_costs.csv')
    paired = pd.read_csv(args.data_dir / 'category_cost_amplification.csv')
    face_amp = paired[paired.category == 'Faces'].sort_values('layer')
    scrambled = pd.read_csv(args.data_dir / 'scrambled_contrasts.csv')
    scrambled_costs = pd.read_csv(args.data_dir / 'scrambled_category_costs.csv')
    for condition in COLORS:
        c = scrambled_costs[scrambled_costs.condition == condition].pivot(
            index='layer', columns='category', values='cost')
        e = scrambled[scrambled.contrast == condition].set_index('layer')
        assert e.index.tolist() == list(range(19)), 'Expected all 19 stages'
        np.testing.assert_allclose(c.Faces - c.Objects, e.effect, atol=1e-7)
    assert face_amp.layer.tolist() == list(range(19)), 'Expected all 19 stages'
    for _, group in effects.groupby(['metric', 'contrast']):
        assert group.layer.tolist() == list(range(19)), 'Expected all 19 stages'
        assert np.isfinite(group[['effect', 'ci_low', 'ci_high', 'p']]).all().all()
    for _, group in costs.groupby(['condition', 'category']):
        assert group.layer.tolist() == list(range(19)), 'Expected all 19 stages'
    aligned = effects[effects.metric == 'category_aligned']
    separation = effects[effects.metric == 'separation']
    # Verify the plotted components produce the FIE and its amplification.
    for condition in COLORS:
        c = costs[costs.condition == condition].pivot(index='layer', columns='category', values='cost')
        e = aligned[aligned.contrast == condition].set_index('layer')
        np.testing.assert_allclose(c.Faces - c.Objects, e.effect, atol=1e-7)
        s = separation[separation.contrast == condition].set_index('layer')
        np.testing.assert_allclose(c.Faces + c.Objects, s.effect, atol=1e-7)
    e = aligned.pivot(index='layer', columns='contrast', values='effect')
    np.testing.assert_allclose(e.Mooney - e.Greyscale, e.Amplification, atol=1e-7)
    c = costs[costs.category == 'Faces'].pivot(index='layer', columns='condition', values='cost')
    np.testing.assert_allclose(c.Mooney - c.Greyscale, face_amp.effect, atol=1e-7)
    style()
    s = separation.pivot(index='layer', columns='contrast', values='effect')
    np.testing.assert_allclose(s.Mooney - s.Greyscale, s.Amplification, atol=1e-7)
    fig, grid = plt.subplots(2, 2, figsize=(17.8/2.54, 14.4/2.54))
    fig.subplots_adjust(left=.105, right=.98, bottom=.105, top=.92, wspace=.34, hspace=.57)
    for ax, condition, letter in zip(grid[0], COLORS, ['A', 'B']):
        base(ax, letter, f'{condition}: category-specific costs', (-.06, .25),
             'Inversion cost (fraction of gap)')
        for category in ['Faces', 'Objects']:
            data = costs[(costs.condition == condition) & (costs.category == category)]
            curve(ax, data, COLORS[condition], category, dashed=category == 'Objects', value='cost')
        legend(ax, loc='upper right', ncol=2, columnspacing=1)
    axes = grid[1]
    base(axes[0], 'C', 'Inversion cost for faces', (0, .26),
         'Face inversion cost (fraction of gap)')
    for condition, color in COLORS.items():
        data = costs[(costs.condition == condition) & (costs.category == 'Faces')]
        curve(axes[0], data, color, condition, value='cost')
    legend(axes[0], loc='upper left', ncol=2, columnspacing=1)
    base(axes[1], 'D', 'Mooney amplification of face cost', (-.07, .09),
         'Mooney - greyscale face cost (gap)')
    bonferroni_panel(axes[1], face_amp)
    save(fig, out, 'representational_fie_all_layers')

    # Companion shows the representational FIE (face cost minus object cost).
    fig, axes = plt.subplots(1, 2, figsize=(17.8/2.54, 7.4/2.54))
    fig.subplots_adjust(left=.105, right=.98, bottom=.21, top=.83, wspace=.34)
    base(axes[0], 'A', 'Representational FIE', (0, .26),
         'Face cost - object cost (gap)')
    for condition, color in COLORS.items():
        curve(axes[0], aligned[aligned.contrast == condition], color, condition)
    legend(axes[0], loc='upper left', ncol=2, columnspacing=1)
    base(axes[1], 'B', 'Mooney amplification of the FIE', (-.08, .12),
         'Mooney FIE - greyscale FIE (gap)')
    fie_amp = aligned[aligned.contrast == 'Amplification'].sort_values('layer')
    bonferroni_panel(axes[1], fie_amp)
    save(fig, out, 'representational_fie_metric_comparison')

    # Scrambled control: category costs (A, B) and the FIE against intact stimuli (C, D).
    fig, grid = plt.subplots(2, 2, figsize=(17.8/2.54, 14.4/2.54))
    fig.subplots_adjust(left=.105, right=.98, bottom=.105, top=.92, wspace=.34, hspace=.57)
    for ax, condition, letter in zip(grid[0], COLORS, ['A', 'B']):
        name = 'greyscale' if condition == 'Greyscale' else condition
        base(ax, letter, f'Scrambled {name}: category-specific costs', (-.06, .25),
             'Inversion cost (fraction of gap)')
        for category in ['Faces', 'Objects']:
            data = scrambled_costs[(scrambled_costs.condition == condition)
                                   & (scrambled_costs.category == category)]
            curve(ax, data, COLORS[condition], category, dashed=category == 'Objects', value='cost')
        legend(ax, loc='upper right', ncol=2, columnspacing=1)
    scrambled_significant = {}
    for ax, condition, letter in zip(grid[1], COLORS, ['C', 'D']):
        color = COLORS[condition]
        base(ax, letter, f'{condition}: FIE for intact and scrambled stimuli', (-.05, .25),
             'FIE (fraction of gap)')
        curve(ax, aligned[aligned.contrast == condition], color, 'Intact')
        data = scrambled[scrambled.contrast == condition].sort_values('layer')
        curve(ax, data, color, 'Scrambled', dashed=True, markers=False)
        significant = data.p < .05 / 19
        scrambled_significant[condition] = data.loc[significant, 'layer'].tolist()
        for mask, filled in [(~significant, False), (significant, True)]:
            ax.scatter(data.loc[mask, 'layer'], data.loc[mask, 'effect'], s=9, marker='s',
                facecolors=color if filled else 'white', edgecolors=color, linewidths=.65, zorder=4)
        handles, _ = ax.get_legend_handles_labels()
        handles.append(Line2D([], [], marker='s', color=color, lw=0, markersize=3,
                              label=r'Filled: $P_{\mathrm{Bonf}} < 0.05$'))
        ax.legend(handles=handles, loc='upper left', ncol=3, frameon=False, handlelength=2.1,
                  handletextpad=.6, columnspacing=1, borderaxespad=0)
    save(fig, out, 'scrambled_control_all_layers')
    scrambled_caption = r'''\textbf{Effects of inversion for scrambled stimuli across processing stages.}
    (A, B) Category-specific inversion costs for scrambled greyscale (A) and scrambled
    Mooney (B) stimuli, on the same axes as the corresponding panels for intact
    stimuli. Solid curves denote faces; dashed curves objects.
    (C, D) The representational FIE, $C_F-C_O$, for intact (solid) and scrambled
    (dashed) versions of greyscale (C) and Mooney (D) stimuli. Filled squares
    indicate scrambled FIEs surviving Bonferroni correction across 19 stages
    ($P<0.05/19$, two-sided Welch tests); open squares do not meet this threshold.
    The FIE for intact stimuli was significant at every stage.
    Scrambled stimuli were projected onto the face--object axis defined and
    rescaled using unscrambled calibration images.
    Shading shows pointwise, unadjusted 95\% confidence intervals.
    Input denotes the image tokens entering the language model.
    '''
    (out / 'scrambled_control_caption.tex').write_text(scrambled_caption, encoding='utf-8')

    caption = r'''\textbf{Effects of inversion on face--object axis projections across processing stages.}
    (A, B) Category-specific inversion costs for greyscale (A) and Mooney (B)
    stimuli. Face cost is $C_F=\overline{z_{F,U}-z_{F,I}}$ and object cost is
    $C_O=\overline{z_{O,I}-z_{O,U}}$, where $F$ denotes faces, $O$ objects, and
    $U$ and $I$ upright and inverted stimuli. Positive costs indicate movement
    away from the face direction for faces and towards it for objects. Solid
    curves denote faces; dashed curves objects. The representational face
    inversion effect is the gap between the two curves,
    $\mathrm{FIE}=C_F-C_O$.
    (C) Face costs from A and B on a common axis.
    (D) Mooney amplification of the face cost: the mean difference between the
    inversion cost of each face in its Mooney and greyscale versions. Positive
    values indicate a larger cost for Mooney faces. C and D concern faces only
    and are not the FIE, which also depends on object costs.
    Filled markers in D indicate two-sided one-sample $t$ tests surviving
    Bonferroni correction across 19 stages ($P<0.05/19$); open markers do not
    meet this threshold.
    Shading shows pointwise, unadjusted 95\% one-sample $t$ confidence intervals
    on paired source-image differences. Intervals are not simultaneous
    confidence bands. Projections were computed
    as dot products with a unit face direction estimated from upright greyscale
    calibration images and rescaled so that 0 and 1 are the mean projections of
    upright greyscale calibration objects and faces at each stage. All estimates use the same
    500 held-out source images (251 faces, 249 objects), with upright and inverted
    variants paired within source image; stimuli are unscrambled and unwarped.
    Input denotes stage 0, preceding the 18 language-model layers; straight
    segments connect discrete stages without smoothing. Each stage uses its own
    face-object gap, so magnitudes are fractions of that stage's gap, not a
    common raw activation scale. No peak layer was selected for display.
    '''
    (out / 'representational_fie_caption.tex').write_text(caption, encoding='utf-8')
    companion = '''The companion figure shows the representational FIE (A) and its Mooney
amplification (B). With face cost C_F = face upright - face inverted and object
cost C_O = object inverted - object upright on the face axis, the FIE is
C_F - C_O. Amplification is the Mooney FIE minus the greyscale FIE, tested with
two-sided Welch tests on within-source-image differences. Filled markers in B
survive Bonferroni correction across 19 stages. Shading denotes pointwise
unadjusted 95% Welch confidence intervals. All other sampling, pairing and
scaling conventions match the main figure.
'''
    (out / 'representational_fie_comparison_caption.txt').write_text(companion, encoding='utf-8')
    face_sig, fie_sig = face_amp.p < .05 / 19, fie_amp.p < .05 / 19
    manifest = dict(width_cm=17.8, main_height_cm=14.4, png_dpi=600,
        primary_metric='main C/D: face inversion cost and its paired Mooney-minus-greyscale difference; companion: FIE = C_F - C_O',
        stages=19, confidence_intervals='pointwise 95%, unadjusted',
        significance='main panel D and companion panel B: two-sided p < .05/19',
        face_cost_amplification_stages=face_amp.loc[face_sig & (face_amp.effect > 0), 'layer'].tolist(),
        face_cost_attenuation_stages=face_amp.loc[face_sig & (face_amp.effect < 0), 'layer'].tolist(),
        fie_amplification_stages=fie_amp.loc[fie_sig & (fie_amp.effect > 0), 'layer'].tolist(),
        fie_attenuation_stages=fie_amp.loc[fie_sig & (fie_amp.effect < 0), 'layer'].tolist(),
        scrambled_fie_significant_stages=scrambled_significant,
        matplotlib=matplotlib.__version__,
        sources={name: hashlib.sha256((args.data_dir / name).read_bytes()).hexdigest()
                 for name in ['contrasts.csv', 'category_costs.csv',
                              'category_cost_amplification.csv', 'scrambled_contrasts.csv',
                              'scrambled_category_costs.csv', 'provenance.json']},
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out / 'representational_fie_figure_provenance.json').write_text(json.dumps(manifest, indent=2))
    print('Saved PDF, editable SVG and 600-dpi PNG figures to', out)
    for key in ['face_cost_amplification_stages', 'face_cost_attenuation_stages',
                'fie_amplification_stages', 'fie_attenuation_stages']:
        print(f'Bonferroni-significant {key}:', manifest[key])


if __name__ == '__main__':
    main()
