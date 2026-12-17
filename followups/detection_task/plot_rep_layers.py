"""Figure: representational inversion costs in the detection task across processing stages.

Styled after Figure 3A (12_plot_representational_fie.py). Reads outputs/rep_table_values.csv from make_rep_table.py
(frozen positions and bootstrap; stages other than layer 13 and the encoder are exploratory).
Usage (from the project root or this folder):  python followups/detection_task/plot_rep_layers.py
Writes outputs/rep_layers.png/.pdf.
"""
import importlib
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
F = importlib.import_module('12_plot_representational_fie')

ENC_X = -2.4                       # the vision-encoder output, drawn left of the language-model stages
SITES = ['enc27'] + [f'lm{l}' for l in range(19)]
XPOS = {s: (ENC_X if s == 'enc27' else int(s[2:])) for s in SITES}
COLOR = {'mooney': F.AMBER, 'gray': F.TEAL}
NAME = {'mooney': 'Mooney', 'gray': 'Greyscale'}
CAT_STYLE = {'car': dict(color=F.INK, lw=.9), 'house': dict(color='#98A2AC', lw=.8),
             'tv': dict(color='#98A2AC', lw=.8, ls=(0, (1, 1.2)))}
CAT_LABEL = {'car': 'Car', 'house': 'House', 'tv': 'TV'}


def frame(v, stim, measure):
    d = v[(v.stim == stim) & (v.measure == measure)].copy()
    d['layer'] = d.site.map(XPOS)
    return d.rename(columns={'est': 'cost', 'lo': 'ci_low', 'hi': 'ci_high'}).sort_values('layer')


def axes_setup(ax, letter, title, ylim, ylabel):
    F.base(ax, letter, title, ylim, ylabel)
    ax.set_xlim(ENC_X - .8, 18.6)
    ax.set_title(title, loc='left', pad=11, fontweight='normal')
    ax.set_xticks([ENC_X, 0, 3, 6, 9, 12, 15, 18])
    ax.set_xticklabels(['Enc.', 'Input', '3', '6', '9', '12', '15', '18'])
    ax.axvline((ENC_X + 0) / 2, color='#D0D6DC', lw=.55, ls=(0, (1, 3)), zorder=1)


def segmented(ax, d, value, **kw):
    """Plot the encoder point on its own and the 19 language-model stages as a line."""
    lm, enc = d[d.site != 'enc27'], d[d.site == 'enc27']
    ax.plot(lm.layer, lm[value], **kw)
    kw = {k: v for k, v in kw.items() if k not in ('label', 'ls')}
    ax.plot(enc.layer, enc[value], **kw)


def band(ax, d, color, alpha):
    lm = d[d.site != 'enc27']
    ax.fill_between(lm.layer, lm.ci_low, lm.ci_high, color=color, alpha=alpha, lw=0)
    enc = d[d.site == 'enc27']
    ax.errorbar(enc.layer, enc.cost, yerr=[enc.cost - enc.ci_low, enc.ci_high - enc.cost],
                color=color, lw=.8, capsize=0, zorder=2)


def costs_panel(ax, v, stim, letter, ylim):
    axes_setup(ax, letter, f'{NAME[stim]}: inversion cost by category', ylim,
               'Inversion cost (fraction of gap)')
    ends = {}
    for cat, st in CAT_STYLE.items():
        d = frame(v, stim, cat)
        segmented(ax, d, 'cost', marker='', zorder=2, **st)
        ends[cat] = d[d.site == 'lm18'].cost.iloc[0]
    # direct labels at the right end, nudged apart where they would overlap
    order = sorted(ends, key=ends.get)
    ys = [ends[c] for c in order]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + .032)
    for cat, y in zip(order, ys):
        ax.annotate(CAT_LABEL[cat], (18, ends[cat]), xytext=(18.5, y), textcoords='data',
                    va='center', fontsize=6.5, color=CAT_STYLE[cat]['color'], annotation_clip=False)
    color = COLOR[stim]
    for measure, dashed in [('object_mean', True), ('face', False)]:
        d = frame(v, stim, measure)
        band(ax, d, color, .075 if dashed else .14)
        segmented(ax, d, 'cost', color=color, lw=1.3, ls=(0, (3, 2)) if dashed else '-',
                  marker='s' if dashed else 'o', ms=2.6, mew=.65,
                  mfc='white' if dashed else color, zorder=3)


def fie_panel(ax, v, letter, ylim):
    axes_setup(ax, letter, 'FIE: face cost minus object mean', ylim, 'FIE (fraction of gap)')
    ax.texts[-1].set_x(-.072)   # panel letter: the default offset is for a half-width panel
    for stim in ['gray', 'mooney']:
        d = frame(v, stim, 'fie')
        band(ax, d, COLOR[stim], .12)
        segmented(ax, d, 'cost', color=COLOR[stim], lw=1.3, zorder=3, label=NAME[stim])
        sig = d.p_bonf < .05
        for mask, filled in [(~sig, False), (sig, True)]:
            ax.scatter(d.loc[mask, 'layer'], d.loc[mask, 'cost'], s=11, zorder=4, linewidths=.7,
                       facecolors=COLOR[stim] if filled else 'white', edgecolors=COLOR[stim])
    handles = [Line2D([], [], color=F.TEAL, lw=1.3, label='Greyscale'),
               Line2D([], [], color=F.AMBER, lw=1.3, label='Mooney'),
               Line2D([], [], marker='o', color=F.INK, lw=0, ms=3.3, label=r'Filled: $P_{\mathrm{Bonf}}<0.05$')]
    ax.legend(handles=handles, loc='upper left', ncol=3, frameon=False, handlelength=1.6, borderaxespad=0, columnspacing=1.4)


def main():
    v = pd.read_csv(HERE / 'outputs/rep_table_values.csv')
    F.style()
    fig = plt.figure(figsize=(17.8 / 2.54, 13.0 / 2.54))
    gs = fig.add_gridspec(2, 2, left=.085, right=.94, bottom=.085, top=.93, wspace=.38, hspace=.62)
    ylim = (-.08, .52)
    costs_panel(fig.add_subplot(gs[0, 0]), v, 'mooney', 'A', ylim)
    costs_panel(fig.add_subplot(gs[0, 1]), v, 'gray', 'B', ylim)
    fie_panel(fig.add_subplot(gs[1, :]), v, 'C', (-.3, .2))
    handles = [Line2D([], [], color=F.INK, lw=1.3, marker='o', ms=2.6, label='Faces'),
               Line2D([], [], color=F.INK, lw=1.3, ls=(0, (3, 2)), marker='s', ms=2.6, mfc='white',
                      label='Object mean (car, house, TV)')]
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(.5, .505), ncol=2, frameon=False,
               handlelength=2.1, columnspacing=1.5)
    for ext in ['png', 'pdf']:
        fig.savefig(HERE / f'outputs/rep_layers.{ext}', dpi=600)
    print('Wrote', HERE / 'outputs/rep_layers.png')


if __name__ == '__main__':
    main()
