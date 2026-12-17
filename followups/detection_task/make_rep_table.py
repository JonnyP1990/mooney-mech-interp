"""Appendix table: representational inversion costs in the detection task at every stage.

Exploratory companion to det_analyse.py (frozen), which bootstrapped only layer 13 (H3) and SigLIP layer 27.
Positions, axes, split, seed and resampling scheme are the frozen ones, so the layer-13 and SigLIP-27 FIEs
reproduce results.txt; the other stages are new, descriptive estimates.
Usage (from this folder):  python make_rep_table.py
Writes outputs/rep_table.tex and outputs/rep_table_values.csv.

Position: projection on each prompt's own axis (upright greyscale calibration targets vs the other four
categories), rescaled so the calibration non-target mean is 0 and the target mean is 1. Hit cost = upright minus
inverted position for the category's own analysis-half images under its own prompt. FIE = face cost minus the mean
over the object categories that passed the manipulation check (car, house, TV).
"""
import numpy as np
import pandas as pd

from det_config import MANIFEST, N_BOOT, OUT, TASKS
import measures as SM

OBJS = ['car', 'house', 'tv']
SITES = ['enc27'] + [f'lm{l}' for l in range(19)]
COLS = TASKS + ['object_mean', 'fie']
STIMS = ['mooney', 'gray']


def positions(df):
    keys, lm, enc = [], [], []
    for f in sorted((OUT / 'acts').glob('chunk_*.npz')):
        zf = np.load(f)
        keys += zf['keys'].tolist()
        lm.append(zf['lm'].astype(np.float32))
        enc.append(zf['enc'].astype(np.float32))
    kidx, lm, enc = {k: i for i, k in enumerate(keys)}, np.concatenate(lm), np.concatenate(enc)
    look = {}
    for k in TASKS:
        meta = df[df.task == k].reset_index(drop=True)
        r = meta.key.map(kidx).to_numpy()
        mats = {'enc27': enc[r, 3], **{f'lm{l}': lm[r, l] for l in range(19)}}
        cal = ((meta.split == 'cal') & (meta.condition == 'gray_up')).to_numpy()
        tgt = meta.is_target.to_numpy()
        cols = {}
        for s, X in mats.items():
            v = SM.axis(X[cal & tgt], X[cal & ~tgt])
            p = X @ v
            cols[s] = SM.rescale(p, p[cal & tgt].mean(), p[cal & ~tgt].mean())
        pos = pd.DataFrame(cols).assign(stem=meta.stem, condition=meta.condition)
        pos = pos[tgt & meta.split.eq('ana').to_numpy()]
        for stim in STIMS:
            up = pos[pos.condition == f'{stim}_up'].set_index('stem')[SITES]
            inv = pos[pos.condition == f'{stim}_inv'].set_index('stem').loc[up.index, SITES]
            look[(stim, k)] = up - inv
    return look


def stat_fn(look):
    def f(idx):
        out = []
        for stim in STIMS:
            h = np.array([look[(stim, k)].loc[idx[k]].mean().to_numpy() for k in TASKS])  # tasks x sites
            obj = h[[TASKS.index(o) for o in OBJS]].mean(0)
            out.append(np.vstack([h, obj, h[0] - obj]))                                 # cols x sites
        return np.stack(out).ravel()                                                      # stim x col x site
    return f


def main():
    sources = pd.read_csv(MANIFEST, dtype={'stem': str})
    df = pd.read_csv(OUT / 'behaviour.csv', dtype={'stem': str})
    look = positions(df)
    ana = sources[sources.split == 'ana']
    f = stat_fn(look)
    full = {k: g.stem.to_numpy() for k, g in ana.groupby('category')}
    est, d = f(full), SM.bootstrap(ana, f, n=N_BOOT)
    lo, hi = np.quantile(d, .025, axis=0), np.quantile(d, .975, axis=0)
    p = np.array([SM.boot_p(d[:, i]) for i in range(d.shape[1])])
    idx = pd.MultiIndex.from_product([STIMS, COLS, SITES], names=['stim', 'measure', 'site'])
    vals = pd.DataFrame(dict(est=est, lo=lo, hi=hi, p=p), index=idx).reset_index()
    vals['p_bonf'] = np.minimum(1, vals.p * len(SITES))
    vals.to_csv(OUT / 'rep_table_values.csv', index=False)
    v = vals.set_index(['stim', 'measure', 'site'])

    rows = [r'& \multicolumn{5}{c}{Mooney} & \multicolumn{5}{c}{Greyscale} \\',
            r'\cmidrule(lr){2-6}\cmidrule(l){7-11}',
            r'Stage & Face & Car & House & TV & FIE [95\% CI] & Face & Car & House & TV & FIE [95\% CI] \\',
            r'\midrule']
    for s in SITES:
        cells = []
        for stim in STIMS:
            cells += [f'${v.loc[(stim, k, s), "est"]:.3f}$' for k in ['face'] + OBJS]
            r = v.loc[(stim, 'fie', s)]
            star = r'^{*}' if r.p_bonf < .05 else ''
            cells.append(rf'${r.est:.3f}{star}\;[{r.lo:.3f},\,{r.hi:.3f}]$')
        label = 'Encoder' if s == 'enc27' else ('0 (input)' if s == 'lm0' else s[2:])
        rows.append(label + ' & ' + ' & '.join(cells) + r' \\')
        if s == 'enc27':
            rows.append(r'\addlinespace')
    note = (r"\textit{Note.} Values are mean upright-minus-inverted axis positions for each category's "
            r"own held-out images (50 per category) under its own prompt (``Is there a \textit{X} in this image?''). "
            r'Each prompt has its own axis, fitted at each stage on upright greyscale calibration images, from the mean '
            r'of the other four categories (0) to the mean of the target category (1). Positive values indicate '
            r'movement away from the target end of the axis. The FIE is the face cost minus the mean cost for car, '
            r'house and TV; chair, which failed the behavioural manipulation check, is excluded. Brackets give 95\% '
            r'bootstrap confidence intervals (2,000 resamples of source images within category); $^{*}$the FIE '
            r'differed from zero after Bonferroni correction across the 20 stages (bootstrap $p<.05/20$). '
            r'Encoder: output of the final vision-encoder layer (SigLIP layer 27), before the projector. '
            r'Layer 13 and the encoder output were the planned tests; the other stages are exploratory.')
    tex = '\n'.join([
        '% Generated by followups/detection_task/make_rep_table.py; do not edit numerical values manually.',
        r'\begin{table*}[htbp]', r'\centering',
        r'\caption{Representational inversion costs in the category detection task at each stage.}',
        r'\label{tab:detection_representation}', r'\begingroup\small\setlength{\tabcolsep}{3pt}',
        r'\begin{tabular}{@{}lrrrrrrrrrr@{}}', r'\toprule', *rows, r'\bottomrule', r'\end{tabular}',
        r'\endgroup', r'\par\vspace{0.4em}', r'\begin{minipage}{\linewidth}', r'\footnotesize\raggedright',
        note, r'\end{minipage}', r'\end{table*}', ''])
    (OUT / 'rep_table.tex').write_text(tex, encoding='utf-8')
    for stim in STIMS:
        print(stim, vals[(vals.stim == stim) & (vals.measure == 'fie')]
              .set_index('site')[['est', 'lo', 'hi', 'p_bonf']].round(3).to_string(), sep='\n')


if __name__ == '__main__':
    main()
