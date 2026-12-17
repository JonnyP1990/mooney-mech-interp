"""DRAFT figure: where each category's images sit, upright and inverted, in the detection task.

Descriptive; reads the frozen detection-run outputs. Usage (from this folder):  python plot_axis_positions.py
Writes outputs/axis_positions.png/.pdf and outputs/axis_positions.csv (per-image values).

A (behaviour): log-odds of P(yes) for each category's own images under its own prompt (all 100 per category);
   0 = P(yes) = 0.5. The right margin gives the percentage of images below it (missed), upright -> inverted.
B (representation, LM layer 13): position on each task's target axis (fitted on greyscale upright calibration
   images, targets vs the other four categories, as in det_analyse.py), analysis half (50 per category);
   0 = non-target calibration mean, 1 = target calibration mean.
Drawing: ../../axis_plot.py (split violins, upright above the line, inverted below; arrows between means).
"""
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from det_config import OUT, ROOT
from det_measures import image_z
import measures as SM

sys.path.insert(0, str(ROOT))
import axis_plot as AP  # noqa: E402

TASKS = ['face', 'car', 'house', 'chair', 'tv']
NAMES = {'face': 'Face', 'car': 'Car', 'house': 'House', 'chair': 'Chair$^{\\dagger}$', 'tv': 'TV'}
STIMS = ['gray', 'mooney']
LAYER = 13


def per_image(df):
    z = image_z(df)
    z = z[z.is_target].assign(panel='behaviour', value=lambda d: d.z)[['panel', 'task', 'stem', 'condition', 'value']]
    keys, lm = [], []
    for f in sorted((OUT / 'acts').glob('chunk_*.npz')):
        zf = np.load(f)
        keys += zf['keys'].tolist()
        lm.append(zf['lm'][:, LAYER].astype(np.float32))
    kidx, lm = {k: i for i, k in enumerate(keys)}, np.concatenate(lm)
    rep = []
    for k in TASKS:
        meta = df[df.task == k].reset_index(drop=True)
        X = lm[meta.key.map(kidx).to_numpy()]
        cal = ((meta.split == 'cal') & (meta.condition == 'gray_up')).to_numpy()
        tgt = meta.is_target.to_numpy()
        p = X @ SM.axis(X[cal & tgt], X[cal & ~tgt])
        pos = SM.rescale(p, p[cal & tgt].mean(), p[cal & ~tgt].mean())
        sel = tgt & (meta.split == 'ana').to_numpy()
        rep.append(pd.DataFrame(dict(panel='representation', task=k, stem=meta.stem[sel],
                                     condition=meta.condition[sel], value=pos[sel])))
    return pd.concat([z] + rep, ignore_index=True)


def main():
    df = pd.read_csv(OUT / 'behaviour.csv', dtype={'stem': str})
    t = per_image(df)
    t.to_csv(OUT / 'axis_positions.csv', index=False)
    for panel in ['behaviour', 'representation']:
        print(panel, np.percentile(t[t.panel == panel].value, [0.5, 2, 50, 98, 99.5]).round(2))

    AP.style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 6.4), gridspec_kw=dict(wspace=.45))
    ys = {(k, s): 2.4 * i + j for i, k in enumerate(TASKS) for j, s in enumerate(STIMS)}
    specs = [('behaviour', (-5, 7.5), 0, 'Log-odds of $P(\\mathrm{yes})$ for own-category images', 'Behaviour', 'A'),
             ('representation', (-0.35, 1.3), None,
              f'Position on category axis, layer {LAYER}\n(0 = mean of other categories, 1 = mean of own category)',
              'Representation', 'B')]
    for ax, (panel, xlim, boundary, xlabel, title, letter) in zip(axes, specs):
        tt = t[t.panel == panel]
        groups = [dict(y=y, color=AP.COLOR[s], wrong_side='below',
                       up=tt[(tt.task == k) & (tt.condition == f'{s}_up')].value.to_numpy(),
                       inv=tt[(tt.task == k) & (tt.condition == f'{s}_inv')].value.to_numpy())
                  for (k, s), y in ys.items()]
        AP.draw(ax, groups, xlim, boundary, height=.42)
        AP.finish(ax, [2.4 * i + .5 for i in range(len(TASKS))], [NAMES[k] for k in TASKS],
                  (2.4 * (len(TASKS) - 1) + 1.55, -.55), xlabel, title, letter)
    AP.legend(fig, y=-.04)
    for ext in ['png', 'pdf']:
        fig.savefig(OUT / f'axis_positions.{ext}', dpi=300, bbox_inches='tight')


if __name__ == '__main__':
    main()
