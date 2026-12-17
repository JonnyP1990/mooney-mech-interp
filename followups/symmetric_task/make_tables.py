"""Appendix tables for the symmetric-task experiment (descriptive; reads the frozen run outputs).

Usage (from this folder):  python make_tables.py
Writes outputs/tables.tex (two table* environments) and outputs/table_values.csv.
"""
import numpy as np
import pandas as pd

import analyse as A
import measures as M
from config import FACE_PAIRS, OBJECT_PAIRS, OUT, run_name

OBJ = ['car', 'house', 'chair', 'tv']
REV = OUT / 'ref_reversed'    # exploratory reversed-order reference run
PASSING = ['face-house', 'face-chair']          # manipulation check, results.txt
NAMES = {'face': 'Face', 'car': 'Car', 'house': 'House', 'chair': 'Chair', 'tv': 'TV', 'pooled': 'Object'}

# (panel, run, A, B): reference rows compare the paper-prompt face cost with each object category
ROWS = ([('ref', 'ref', 'face', b) for b in OBJ + ['pooled']]
        + [('ref', 'refrev', 'face', 'pooled'), ('ref', 'avg', 'face', 'pooled')]
        + [('face', run_name(a, b), a, b) for a, b in FACE_PAIRS] + [('face', 'mean', 'face', 'partner')]
        + [('obj', run_name(a, b), a, b) for a, b in OBJECT_PAIRS])


def stats_vector(cost):
    """cost(idx, run, cat) -> mean cost. Returns [C_A, C_B, FIE] for every row, flattened."""
    def f(idx):
        out = []
        for _, run, a, b in ROWS:
            if run == 'mean':
                ca = np.mean([cost(idx, r, 'face') for r in PASSING])
                cb = np.mean([cost(idx, r, r.split('-')[1]) for r in PASSING])
            else:
                ca, cb = cost(idx, run, a), cost(idx, run, b)
            out += [ca, cb, ca - cb]
        return np.array(out)
    return f


def summarise(f, sources):
    full = {k: g.stem.to_numpy() for k, g in sources.groupby('category')}
    d = M.bootstrap(sources, f)
    est = f(full)
    lo, hi = np.quantile(d, .025, axis=0), np.quantile(d, .975, axis=0)
    return est.reshape(-1, 3), lo.reshape(-1, 3), hi.reshape(-1, 3)


def image_p(df):
    """P(correct) averaged over answer orders (probability scale); column named z so M.costs applies."""
    return df.assign(z=M.p_correct(df)).groupby(['run', 'stem', 'category', 'condition'], as_index=False).z.mean()


def behaviour(df, sources, scale='logodds'):
    """scale: 'logodds' (preregistered) or 'prob' (companion check)."""
    fn = M.image_z if scale == 'logodds' else image_p
    thr = 0.0 if scale == 'logodds' else 0.5
    rev = pd.read_csv(REV / 'behaviour.csv')
    avg = pd.concat([df[df.run == 'ref'], rev]).assign(run='avg')   # the two orders averaged per image
    z = pd.concat([fn(df), fn(rev), fn(avg)], ignore_index=True)
    res = {}
    for stim in ['gray', 'mooney']:
        look = A.cost_lookup(M.costs(z, stim))

        def cost(idx, run, cat):
            if cat == 'pooled':
                return np.concatenate([look[run][k].loc[idx[k]].to_numpy() for k in OBJ]).mean()
            return A.mean_cost(look, run, cat, idx)
        res[stim] = summarise(stats_vector(cost), sources)
    # upright Mooney accuracy (P(correct) > 0.5), A and B
    up = z[z.condition == 'mooney_up']
    acc = []
    for _, run, a, b in ROWS:
        if run == 'mean':
            acc.append((np.nan, np.nan))
            continue
        g = up[up.run == run]
        ga = (g[g.category == a].z > thr).mean()
        gb = (g[g.category.isin(OBJ)].z > thr).mean() if b == 'pooled' else (g[g.category == b].z > thr).mean()
        acc.append((ga, gb))
    gray_acc = (z[z.condition.isin(['gray_up'])].z > thr).groupby(z.run).mean()
    return res, acc, gray_acc


def representation(df, sources):
    kidx, lm, enc = A.load_acts()
    ana = sources[sources.split == 'ana']
    dirs, m_face, m_obj = A.paper_axis()
    ref = df[df.run == 'ref'].reset_index(drop=True)
    rows = ref.key.map(kidx).to_numpy()
    pos = np.stack([M.rescale(lm[rows, l] @ dirs[l], m_face[l], m_obj[l]) for l in range(19)], 1)
    costs = {'ref': A.rep_costs(pos, ref, 'face')}
    keys, lmr = [], []
    for f in sorted(REV.glob('chunk_*.npz')):
        zf = np.load(f)
        keys += zf['keys'].tolist()
        lmr.append(zf['lm'].astype(np.float32))
    kr, lmr = {k: i for i, k in enumerate(keys)}, np.concatenate(lmr)
    rev = pd.read_csv(REV / 'behaviour.csv').reset_index(drop=True)
    rr = rev.key.map(kr).to_numpy()
    posr = np.stack([M.rescale(lmr[rr, l] @ dirs[l], m_face[l], m_obj[l]) for l in range(19)], 1)
    costs['refrev'] = A.rep_costs(posr, rev, 'face')
    costs['avg'] = {s: ((costs['ref'][s][0] + costs['refrev'][s][0].loc[costs['ref'][s][0].index]) / 2,
                        costs['ref'][s][1]) for s in ['gray', 'mooney']}
    for a, b in FACE_PAIRS + OBJECT_PAIRS:
        run = run_name(a, b)
        meta = df[(df.run == run) & (df.order == 0)].reset_index(drop=True)
        mats = A.site_matrix(lm, enc, meta.key.map(kidx).to_numpy())
        cal = ((meta.split == 'cal') & (meta.condition == 'gray_up')).to_numpy()
        is_a = (meta.category == a).to_numpy()
        cols = []
        for X in mats:
            v = M.axis(X[cal & is_a], X[cal & ~is_a])
            p = X @ v
            cols.append(M.rescale(p, p[cal & is_a].mean(), p[cal & ~is_a].mean()))
        costs[run] = A.rep_costs(np.stack(cols, 1), meta, a)
    res = {}
    for stim in ['gray', 'mooney']:
        for site in ['lm13', 'enc27']:
            def cost(idx, run, cat):
                if site not in costs[run][stim][0]:
                    return np.nan
                s = costs[run][stim][0][site]
                if cat == 'pooled':
                    return np.concatenate([s.loc[idx[k]].to_numpy() for k in OBJ]).mean()
                return s.loc[idx[cat]].mean()
            res[(stim, site)] = summarise(stats_vector(cost), ana)
    return res


def cell(v, lo=None, hi=None, nd=2):
    if v is None or np.isnan(v):
        return '--', ''
    main = f'${v:.{nd}f}$'
    ci = '' if lo is None else f'{{\\scriptsize $[{lo:.{nd}f}, {hi:.{nd}f}]$}}'
    return main, ci


def label(panel, run, a, b):
    if panel == 'ref':
        if run == 'refrev':
            return 'Face vs all four, reversed'
        if run == 'avg':
            return 'Face vs all four, both orders'
        return (f'Face vs {NAMES[b] if b == "tv" else NAMES[b].lower()}' if b != 'pooled' else 'Face vs all four')
    if run == 'mean':
        return 'Mean, passing pairs'
    return f'{NAMES[a]}--{NAMES[b].lower() if b != "tv" else "TV"}'


PANELS = {'ref': '\\textit{Face--object task}',
          'face': '\\textit{Category-pair task: face pairs}',
          'obj': '\\textit{Category-pair task: object pairs}'}


def body(blocks, nd, extra=None):
    """blocks: list of (est, lo, hi) arrays (n_rows x 3); extra: optional per-row leading cells."""
    lines, panel = [], None
    ncol = 1 + (2 if extra else 0) + 3 * len(blocks)
    for i, (p, run, a, b) in enumerate(ROWS):
        if p != panel:
            if panel is not None:
                lines.append('\\addlinespace')
            lines.append(f'\\multicolumn{{{ncol}}}{{@{{}}l}}{{{PANELS[p]}}} \\\\')
            panel = p
        fail = '' if (run in PASSING or run in ('ref', 'refrev', 'avg', 'mean')) else '$^{\\dagger}$'
        top, bot = [label(p, run, a, b) + fail], ['']
        if extra:
            for v in extra[i]:
                top.append('--' if np.isnan(v) else f'${100 * v:.0f}$')
                bot.append('')
        for est, lo, hi in blocks:
            for j in range(3):
                m, c = cell(est[i, j], lo[i, j], hi[i, j], nd)
                top.append(m)
                bot.append(c)
        lines.append(' & '.join(top) + ' \\\\')
        if any(bot):
            lines.append(' & '.join(bot) + ' \\\\')
    return '\n'.join(lines)


def main():
    df = pd.read_csv(OUT / 'behaviour.csv')
    sources = pd.read_csv(OUT / 'manifest.csv')
    beh, acc, gray_acc = behaviour(df, sources)
    rep = representation(df, sources)

    t1 = r"""\begin{table*}[htbp]
\centering
\caption{Behavioural inversion costs when neither response option is a default.}
\label{tab:symmetric_behaviour}
\begingroup
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
& \multicolumn{2}{c}{Mooney acc.\ (\%)} & \multicolumn{3}{c}{Greyscale} & \multicolumn{3}{c}{Mooney} \\
\cmidrule(lr){2-3} \cmidrule(lr){4-6} \cmidrule(lr){7-9}
Contrast (A vs B) & A & B & Cost A & Cost B & A $-$ B & Cost A & Cost B & A $-$ B \\
\midrule
""" + body([beh['gray'], beh['mooney']], 2, extra=acc) + r"""
\bottomrule
\end{tabular}
\endgroup
\par\vspace{0.4em}
\begin{minipage}{\linewidth}
\footnotesize\raggedright
\textit{Note.} 100 source images per category (500 in total; faces not among those used in the main experiments), each presented upright and inverted, in greyscale and Mooney versions. In the face--object task, all 500 images were presented with the prompt ``\texttt{Is this a FACE or OBJECT?}''; each row compares the same faces with one object category, or with all four pooled. ``Reversed'' uses the prompt ``\texttt{Is this an OBJECT or FACE?}'' (an exploratory run after the preregistered analysis), and ``both orders'' averages the two prompts in log-odds for each image. In the category-pair task, the images of each pair were presented with the prompt ``\texttt{Is this a A or B?}'' (e.g.\ ``\texttt{Is this a FACE or CHAIR?}''), in both answer orders, and $P(\mathrm{correct})$ is the probability of the correct category name normalised over the two names. Costs are the mean upright-minus-inverted log-odds of $P(\mathrm{correct})$ (averaged over the two answer orders); positive values indicate deterioration under inversion, negative values improvement. A $-$ B is the inversion effect (the FIE in face rows). Mooney accuracy is the percentage of upright Mooney images with $P(\mathrm{correct})>0.5$; upright greyscale accuracy was """ + f'{100 * gray_acc.min():.0f}--{100 * gray_acc.max():.0f}' + r"""\% in every run. $^{\dagger}$Fails the preregistered manipulation check (upright Mooney accuracy $\geq 60\%$ for both categories) and is excluded from the confirmatory test; ``Mean, passing pairs'' averages the face--house and face--chair pairs. Brackets give 95\% bootstrap confidence intervals (2,000 resamples of source images within category).
\end{minipage}
\end{table*}
"""

    blocks = [rep[('gray', 'lm13')], rep[('mooney', 'lm13')]]
    fie_enc = [(rep[(s, 'enc27')][0][:, 2:3], rep[(s, 'enc27')][1][:, 2:3], rep[(s, 'enc27')][2][:, 2:3])
               for s in ['gray', 'mooney']]

    # representation body: 3 cols greyscale L13, 3 cols Mooney L13, then SigLIP-27 A-B for greyscale and Mooney
    def rep_body():
        lines, panel = [], None
        for i, (p, run, a, b) in enumerate(ROWS):
            if p != panel:
                if panel is not None:
                    lines.append('\\addlinespace')
                lines.append(f'\\multicolumn{{9}}{{@{{}}l}}{{{PANELS[p]}}} \\\\')
                panel = p
            fail = '' if (run in PASSING or run in ('ref', 'refrev', 'avg', 'mean')) else '$^{\\dagger}$'
            top, bot = [label(p, run, a, b) + fail], ['']
            for est, lo, hi in blocks:
                for j in range(3):
                    m, c = cell(est[i, j], lo[i, j], hi[i, j], 3)
                    top.append(m)
                    bot.append(c)
            for est, lo, hi in fie_enc:
                m, c = cell(est[i, 0], lo[i, 0], hi[i, 0], 3)
                top.append(m)
                bot.append(c)
            lines.append(' & '.join(top) + ' \\\\')
            if any(bot):
                lines.append(' & '.join(bot) + ' \\\\')
        return '\n'.join(lines)

    t2 = r"""\begin{table*}[htbp]
\centering
\caption{Representational inversion costs on the face--object axis and on axes for specific category pairs.}
\label{tab:symmetric_representation}
\begingroup
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
& \multicolumn{3}{c}{Greyscale, layer 13} & \multicolumn{3}{c}{Mooney, layer 13} & \multicolumn{2}{c}{SigLIP block 27, A $-$ B} \\
\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-9}
Contrast (A vs B) & Cost A & Cost B & A $-$ B & Cost A & Cost B & A $-$ B & Greyscale & Mooney \\
\midrule
""" + rep_body() + r"""
\bottomrule
\end{tabular}
\endgroup
\par\vspace{0.4em}
\begin{minipage}{\linewidth}
\footnotesize\raggedright
\textit{Note.} Held-out half of the source images in Table~\ref{tab:symmetric_behaviour} (50 per category). Face--object task: projections onto the face direction (Equation~\ref{eq:face_vector}) estimated from the main calibration set, with activations from the ``\texttt{FACE or OBJECT?}'' prompt, or from ``\texttt{OBJECT or FACE?}'' (``reversed''); ``both orders'' averages the two costs for each image. This axis is defined only for the language model. Category-pair task: for each pair, the axis is the normalised difference between the mean upright greyscale activations of A and B in the calibration half of this experiment, with activations from that pair's own prompt (A named first). Activations are mean-pooled over the 256 image tokens. Projections are expressed as fractions of the separation between the calibration means of the two categories (A at 1, B at 0), so a cost of 0.10 means that inversion moved an image 10\% of the way towards the other category. Costs are positive when inversion moves an image towards the other category. SigLIP block 27 is the vision-encoder output, which does not depend on the prompt. $^{\dagger}$Pair fails the behavioural manipulation check (Table~\ref{tab:symmetric_behaviour}). Brackets give 95\% bootstrap confidence intervals (2,000 resamples of source images within category).
\end{minipage}
\end{table*}
"""
    (OUT / 'tables.tex').write_text(t1 + '\n' + t2, encoding='utf-8')

    # companion check, not for the paper: same rows on the probability scale
    beh_p, acc_p, _ = behaviour(df, sources, 'prob')
    t3 = r"""\begin{table*}[htbp]
\centering
\caption{Behavioural inversion costs on the probability scale (companion to Table~\ref{tab:symmetric_behaviour}).}
\label{tab:symmetric_behaviour_prob}
\begingroup
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
& \multicolumn{2}{c}{Mooney acc.\ (\%)} & \multicolumn{3}{c}{Greyscale} & \multicolumn{3}{c}{Mooney} \\
\cmidrule(lr){2-3} \cmidrule(lr){4-6} \cmidrule(lr){7-9}
Contrast (A vs B) & A & B & Cost A & Cost B & A $-$ B & Cost A & Cost B & A $-$ B \\
\midrule
""" + body([beh_p['gray'], beh_p['mooney']], 3, extra=acc_p) + r"""
\bottomrule
\end{tabular}
\endgroup
\par\vspace{0.4em}
\begin{minipage}{\linewidth}
\footnotesize\raggedright
\textit{Note.} As Table~\ref{tab:symmetric_behaviour}, but costs are the mean upright-minus-inverted $P(\mathrm{correct})$, with $P(\mathrm{correct})$ averaged over the two answer orders (or the two prompts, in ``both orders'') in probability units. Accuracy is the percentage of upright Mooney images whose order-averaged $P(\mathrm{correct})$ exceeds 0.5. Not preregistered.
\end{minipage}
\end{table*}
"""
    (OUT / 'tables_prob.tex').write_text(t3, encoding='utf-8')

    recs = []
    for key, (est, lo, hi) in ([(('beh', s, ''), beh[s]) for s in beh] + [(('beh_prob', s, ''), beh_p[s]) for s in beh_p]
                               + [(('rep',) + k, v) for k, v in rep.items()]):
        for i, (p, run, a, b) in enumerate(ROWS):
            for j, m in enumerate(['C_A', 'C_B', 'diff']):
                recs.append(dict(measure=key[0], stim=key[1], site=key[2], panel=p, run=run, A=a, B=b,
                                 stat=m, est=est[i, j], lo=lo[i, j], hi=hi[i, j]))
    pd.DataFrame(recs).to_csv(OUT / 'table_values.csv', index=False)
    print(t1 + '\n' + t2 + '\n' + t3)


if __name__ == '__main__':
    main()
