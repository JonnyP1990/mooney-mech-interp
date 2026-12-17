"""Figure 3 (draft name figure2_draft): representational inversion costs across stages, image positions, and detection-task costs.

Main task ("Is this a FACE or OBJECT?"), held-out analysis half. CPU only.
Usage:  python 14_plot_axis_positions.py
Writes output/pdf/figure2_draft.png/.pdf and experiment_results/tables/axis_positions_main.csv.

A: category-specific inversion costs on the face-object axis at every stage (projection SD; the data of the
   current Figure 2A-B, from experiment_results/representational_metric_comparison/category_costs.csv).
B (behaviour): log-odds of P(face) per image (normalised to the face/object choice, clipped to [1e-6, 1-1e-6]);
   0 = P(face) = 0.5. Original stimuli and de-aligned stimuli (reviewer_checks/runs/jit_meta.csv, same held-out
   source images). The right margin gives the percentage of images on the wrong side, upright -> inverted.
B (positions, LM layer 13): projection onto the face direction (fitted on the calibration half), rescaled so
   the calibration mean of upright greyscale objects is 0 and of upright greyscale faces is 1. Original stimuli
   only: the de-aligned activations are not on this machine.
Drawing of B and C: axis_plot.py (split violins: upright above the line, inverted below; arrows between means).
"""
import importlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import axis_plot as AP
from analysis_utils import prepare_dataframe

ROOT = Path(__file__).resolve().parent
NPZ = ROOT / 'experiment_results/activations_20260212_093919.npz'
META = NPZ.with_name(NPZ.stem + '_metadata.csv')
JIT = ROOT / 'reviewer_checks/runs/jit_meta.csv'
COSTS = ROOT / 'experiment_results/representational_metric_comparison/category_costs.csv'
PROV = ROOT / 'experiment_results/tables/provenance.json'
OUT_FIG = ROOT / 'output/pdf'
OUT_CSV = ROOT / 'experiment_results/tables/axis_positions_main.csv'
LAYER = 13
CLIP = 1e-6
F2 = importlib.import_module('12_plot_representational_fie')   # base() and curve() of the current Figure 2
DET = ROOT / 'followups/detection_task'
_spec = importlib.util.spec_from_file_location('plot_rep_layers', DET / 'plot_rep_layers.py')
DETFIG = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(DETFIG)                                # costs_panel() for panels C and D

# (category is_face, image type, stimulus set) -> row position; the same rows in B and C
ROWS = [(True, 'gray', 'orig'), (True, 'gray', 'jit'), (True, 'mooney', 'orig'), (True, 'mooney', 'jit'),
        (False, 'gray', 'orig'), (False, 'gray', 'jit'), (False, 'mooney', 'orig'), (False, 'mooney', 'jit')]
ROW_LABEL = {('gray', 'orig'): 'Greyscale', ('gray', 'jit'): 'Greyscale, de-aligned',
             ('mooney', 'orig'): 'Mooney', ('mooney', 'jit'): 'Mooney, de-aligned'}


def logit(p):
    p = np.clip(np.asarray(p, float), CLIP, 1 - CLIP)
    return np.log(p / (1 - p))


def load():
    prov = json.loads(PROV.read_text())
    cal, ana = set(prov['calibration_base_names']), set(prov['analysis_base_names'])
    df = prepare_dataframe(META)
    acts = np.load(NPZ)['activations'][:, LAYER, :].astype(np.float32)
    keep = (~df.is_warped & ~df.is_scrambled).to_numpy()
    df, acts = df[keep].reset_index(drop=True), acts[keep]
    ref = df.base_name.isin(cal).to_numpy() & (df.condition == 'gray_intact').to_numpy()
    face = df.is_face_stimulus.to_numpy()
    d = acts[ref & face].mean(0) - acts[ref & ~face].mean(0)
    proj = acts @ (d / np.linalg.norm(d))
    lo, hi = proj[ref & ~face].mean(), proj[ref & face].mean()
    df = df.assign(pos=(proj - lo) / (hi - lo), logit_face=logit(df.p_face_norm), set='orig')
    jit = pd.read_csv(JIT)
    jit = jit.assign(logit_face=logit(jit.p_face_norm), pos=np.nan, set='jit')
    cols = ['set', 'base_name', 'is_face_stimulus', 'condition', 'logit_face', 'pos']
    both = pd.concat([df[cols], jit[cols]], ignore_index=True)
    return both[both.base_name.isin(ana)]


def layout(rows, gap=.9):
    """Row positions, with a gap between the face rows and the object rows."""
    return {r: i + (gap if not r[0] else 0) for i, r in enumerate(rows)}


def groups(a, col, ys):
    out = []
    for r, y in ys.items():
        is_face, stim, sset = r
        g = a[(a.set == sset) & (a.is_face_stimulus == is_face)]
        up = g[g.condition == f'{stim}_intact'][col].dropna().to_numpy()
        inv = g[g.condition == f'{stim}_flipped'][col].dropna().to_numpy()
        if len(up):
            out.append(dict(y=y, color=AP.COLOR[stim], up=up, inv=inv, wrong_side='below' if is_face else 'above'))
    return out


def main():
    a = load()
    summary = (a.groupby(['set', 'is_face_stimulus', 'condition'])[['logit_face', 'pos']]
               .agg(['mean', 'count']).round(3))
    summary.to_csv(OUT_CSV)
    print(summary.to_string())

    AP.style()
    F2.style()
    OUT_FIG.mkdir(parents=True, exist_ok=True)

    # Behavioural figure (single column, drawn at its printed width so no text is scaled down)
    ys = layout(ROWS, gap=.8)
    short = {('gray', 'orig'): 'Greyscale', ('gray', 'jit'): 'de-aligned',
             ('mooney', 'orig'): 'Mooney', ('mooney', 'jit'): 'de-aligned'}
    with plt.rc_context({'font.size': 7, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7.5,
                         'legend.fontsize': 7}):
        fig, ax = plt.subplots(figsize=(8.1 / 2.54, 9.2 / 2.54))
        fig.subplots_adjust(left=.25, right=.77, top=.91, bottom=.2)
        AP.draw(ax, groups(a, 'logit_face', ys), (-6, 6), 0, height=.42, pct_size=7)
        AP.finish(ax, list(ys.values()), [short[r[1:]] for r in ys], (max(ys.values()) + .6, -.8),
                  'Log-odds of $P(\\mathrm{face})$', '', '')
        for lab, r in zip(ax.get_yticklabels(), ys):
            if r[2] == 'jit':
                lab.set_style('italic')
                lab.set_color(AP.MUTED)
        ax.set_xticks(range(-6, 7, 2))
        headers(ax, ys, x=-.42, y0=-.8)
        ax.text(1.02, -.8, 'Wrong side of\nboundary', transform=ax.get_yaxis_transform(),
                ha='left', va='bottom', fontsize=7, color=AP.MUTED)
        h = [Line2D([], [], color=AP.TEAL, marker='o', lw=1.2, ms=4.5, label='Greyscale'),
             Line2D([], [], color=AP.AMBER, marker='o', lw=1.2, ms=4.5, label='Mooney'),
             Line2D([], [], color=AP.INK, marker='o', ls='', ms=4.5, label='Upright (filled, above)'),
             Line2D([], [], color=AP.INK, marker='o', mfc='white', ls='', ms=4.5, label='Inverted (outline, below)')]
        fig.legend(handles=h, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(.5, 0),
                   columnspacing=1.2, handletextpad=.4)
        for ext in ['png', 'pdf']:
            fig.savefig(OUT_FIG / f'behaviour_positions_draft.{ext}', dpi=600)

    # Figure 3: A = costs across stages; B = positions on the face-object axis (original stimuli);
    # C, D = detection-task costs by category (followups/detection_task, per-prompt axes)
    fig = plt.figure(figsize=(17.8 / 2.54, 13.8 / 2.54))
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=.42, left=.075, right=.95, top=.93, bottom=.07)
    gs = outer[0].subgridspec(1, 2, width_ratios=[1.55, 1], wspace=.62)
    ax = fig.add_subplot(gs[0, 0])
    costs = pd.read_csv(COSTS)
    F2.base(ax, 'A', 'Face–object task: inversion costs', (-.06, .25), 'Inversion cost (fraction of face–object gap)')
    for condition, color in F2.COLORS.items():
        for category in ['Faces', 'Objects']:
            data = costs[(costs.condition == condition) & (costs.category == category)]
            F2.curve(ax, data, color, dashed=category == 'Objects', value='cost')
    handles = [Line2D([], [], color=AP.TEAL, lw=1.25, label='Greyscale'),
               Line2D([], [], color=AP.AMBER, lw=1.25, label='Mooney'),
               Line2D([], [], color=AP.INK, lw=1.25, marker='o', ms=2.6, label='Faces'),
               Line2D([], [], color=AP.INK, lw=1.25, ls=(0, (3, 2)), marker='s', ms=2.6, mfc='white',
                      label='Objects')]
    ax.legend(handles=handles, loc='upper center', ncol=4, frameon=False, handlelength=2.1,
              bbox_to_anchor=(.5, 1.0), borderaxespad=0, columnspacing=1.2)
    orig = [r for r in ROWS if r[2] == 'orig']
    ys = layout(orig, gap=.6)
    axB = fig.add_subplot(gs[0, 1])
    AP.draw(axB, groups(a, 'pos', ys), (-.35, 1.3), None, height=.42)
    AP.finish(axB, list(ys.values()), [ROW_LABEL[r[1:]] for r in ys], (max(ys.values()) + .6, -.75),
              'Axis position (0 = mean object, 1 = mean face)',
              'Positions at layer 13', 'B')
    headers(axB, ys, x=-.42)
    for t in axB.texts:
        if t.get_text() == 'B':
            t.set_position((-.42, 1.1))
    # no upright/inverted legend: the encoding is explained in Figure 2 and the caption
    bottom = outer[1].subgridspec(1, 2, wspace=.38)
    values = pd.read_csv(DET / 'outputs/rep_table_values.csv')
    for i, (stim, letter, name) in enumerate([('mooney', 'C', 'Mooney'), ('gray', 'D', 'greyscale')]):
        axd = fig.add_subplot(bottom[0, i])
        DETFIG.costs_panel(axd, values, stim, letter, (-.08, .52))
        axd.set_title(f'Detection task, {name}: inversion costs', loc='left', pad=11, fontweight='normal')
        axd.set_ylabel('Inversion cost (fraction of target–other gap)', labelpad=7)
    h = [Line2D([], [], color=AP.INK, lw=1.3, marker='o', ms=2.6, label='Faces'),
         Line2D([], [], color=AP.INK, lw=1.3, ls=(0, (3, 2)), marker='s', ms=2.6, mfc='white',
                label='Object mean (car, house, TV)')]
    fig.axes[-2].legend(handles=h, loc='upper left', frameon=False, handlelength=2.1, borderaxespad=0)
    for ext in ['png', 'pdf']:
        fig.savefig(OUT_FIG / f'figure2_draft.{ext}', dpi=300, bbox_inches='tight')


def headers(ax, ys, x=-.55, y0=-.75):
    first_obj = min(y for r, y in ys.items() if not r[0])
    for label, y in [('Faces', y0), ('Objects', first_obj - .75)]:
        ax.text(x, y, label, transform=ax.get_yaxis_transform(), fontweight='bold', va='bottom', ha='left')


if __name__ == '__main__':
    main()
