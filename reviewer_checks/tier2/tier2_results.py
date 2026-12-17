"""Tier-2 confirmatory and secondary analyses, as frozen in PREDICTIONS.md.

Run from the project root:
  python reviewer_checks/tier2/tier2_results.py            # PaliGemma + pixel baseline
  python reviewer_checks/tier2/tier2_results.py --pixels   # pixel baseline only

z is log-odds of normalised P(face) (PaliGemma) or the decision function of
the pixel classifier. For a source image, delta = z_upright - z_inverted.
  L  = mean delta_F - mean delta_ref     bias-free separation loss
  FIE = mean delta_F + mean delta_O       the paper's measure (C_F - C_O)
  B3 = mean delta_P - mean delta_M        mono objects lose more objectness
  T  = (delta_F - delta_P) - (delta_P - delta_M)   bias-corrected face cost
                                                    minus mono-object cost
Bootstrap: 2,000 draws; faces by image, objects by category then image.
"""
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
OUT = HERE / 'outputs'
EPS, B, SESOI, CALIPER, MIN_PAIRS = 1e-6, 2000, 0.25, 0.5, 100
NOISE = ['gray', 'noise40', 'noise90', 'noise120', 'noise160']
CONTRAST = ['gray', 'contrast0p3', 'contrast0p15', 'contrast0p11', 'contrast0p08']
BLUR = ['gray', 'blur2', 'blur4', 'blur6', 'blur8']
A_STIMS = list(dict.fromkeys(NOISE + CONTRAST + BLUR + ['mooney']))


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def pboot(boot):
    return min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))


def ci(boot, level=95):
    a = (100 - level) / 2
    return np.percentile(boot, [a, 100 - a])


def wide(df):
    """One row per source, one column per condition, values z."""
    w = df.pivot_table(index=['group', 'stem', 'category'], columns='condition', values='z', aggfunc='first')
    return w.reset_index()


def draws(w, rng):
    """Bootstrap index arrays (B, n) into each group's rows; objects resampled by category, then image."""
    idx = {}
    for g, sub in w.groupby('group'):
        pos = sub.index.to_numpy()
        if g == 'F':
            idx[g] = pos[rng.integers(0, len(pos), (B, len(pos)))]
            continue
        cats = {c: s.index.to_numpy() for c, s in sub.groupby('category')}
        names = list(cats)
        out = np.empty((B, len(pos)), int)
        for b in range(B):
            chosen = rng.choice(names, len(names))
            out[b] = np.concatenate([rng.choice(cats[c], len(cats[c])) for c in chosen])[:len(pos)]
        idx[g] = out
    return idx


class Stat:
    """Point estimate and bootstrap draws of a group mean of a per-source column."""

    def __init__(self, w, idx):
        self.w, self.idx = w, idx

    def mean(self, group, col):
        v = self.w[col].to_numpy()
        pos = self.w.index[self.w.group == group].to_numpy()
        return v[pos].mean(), v[self.idx[group]].mean(1)


def summarise(name, point, boot, rows, null=False):
    lo, hi = ci(boot)
    r = dict(statistic=name, estimate=point, ci_low=lo, ci_high=hi, p=pboot(boot))
    if null:
        e_lo, e_hi = ci(boot, 90)
        r['equivalent_to_0'] = bool(-SESOI < e_lo and e_hi < SESOI)
    rows.append(r)
    return r


def auc(z_f, z_o):
    y = np.r_[np.ones(len(z_f)), np.zeros(len(z_o))]
    return roc_auc_score(y, np.r_[z_f, z_o])


def match(w, rng):
    """Greedy 1:1 nearest-neighbour matching of faces to mono objects on realisation-2 upright log-odds P(correct)."""
    f = w[w.group == 'F']
    m = w[w.group == 'M']
    fv, mv = f['mooney_up_r2'].to_numpy(), -m['mooney_up_r2'].to_numpy()
    free = np.ones(len(m), bool)
    pairs = []
    for i in rng.permutation(len(f)):
        d = np.where(free, np.abs(mv - fv[i]), np.inf)
        j = int(np.argmin(d))
        if d[j] <= CALIPER:
            free[j] = False
            pairs.append((f.index[i], m.index[j]))
    return np.array(pairs)


def smd(a, b):
    return (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)


def analyse(df, label, accuracy=True):
    rng = np.random.default_rng(0)
    w = wide(df)
    idx = draws(w, rng)
    S = Stat(w, idx)
    rows, desc = [], []

    # Experiment A
    for s in A_STIMS:
        w[f'd_{s}'] = w[f'{s}_up'] - w[f'{s}_rot']
    for s in A_STIMS:
        f, fb = S.mean('F', f'd_{s}')
        o, ob = S.mean('O', f'd_{s}')
        summarise(f'A L {s}', f - o, fb - ob, rows, null=True)
        r = dict(stimulus=s, L=f - o, FIE=f + o, delta_F=f, delta_O=o)
        for orient in ['up', 'rot']:
            zf = w.loc[w.group == 'F', f'{s}_{orient}'].to_numpy()
            zo = w.loc[w.group == 'O', f'{s}_{orient}'].to_numpy()
            r[f'auc_{orient}'] = auc(zf, zo)
            if accuracy:
                r[f'acc_face_{orient}'] = (zf > 0).mean()
                r[f'acc_obj_{orient}'] = (zo < 0).mean()
        r['auc_drop'] = r['auc_up'] - r['auc_rot']
        desc.append(r)
    f90, f90b = S.mean('F', 'd_noise90')
    o90, o90b = S.mean('O', 'd_noise90')
    f0, f0b = S.mean('F', 'd_gray')
    o0, o0b = S.mean('O', 'd_gray')
    fm, fmb = S.mean('F', 'd_mooney')
    om, omb = S.mean('O', 'd_mooney')
    a1 = summarise('A1 L noise90 - L gray', (f90 - o90) - (f0 - o0), (f90b - o90b) - (f0b - o0b), rows)
    summarise('A2 L noise90', f90 - o90, f90b - o90b, rows, null=True)
    summarise('A2 ratio L noise90 / L mooney', (f90 - o90) / (fm - om), (f90b - o90b) / (fmb - omb), rows)

    # Experiment B
    for orient in ['rot', 'refl']:
        for s in ['mooney', 'gray']:
            col = f'dB_{s}_{orient}'
            w[col] = w[f'{s}_up'] - w[f'{s}_{orient}']
            (f, fb), (m, mb), (p, pb) = (S.mean(g, col) for g in 'FMP')
            tag = f'{s} {orient}'
            b1 = summarise(f'B1 T {tag}', (f - p) - (p - m), (fb - pb) - (pb - mb), rows, null=True)
            summarise(f'B3 P - M {tag}', p - m, pb - mb, rows, null=True)
            summarise(f'B face cost corrected {tag}', f - p, fb - pb, rows)
            summarise(f'B mono cost corrected {tag}', p - m, pb - mb, rows)
            if (s, orient) == ('mooney', 'rot'):
                b1_primary = b1
    pairs = match(w, rng)
    col = 'dB_mooney_rot'
    b2 = dict(pairs=len(pairs))
    if len(pairs) >= MIN_PAIRS:
        v = w[col].to_numpy()
        pf, pm = pairs[:, 0], pairs[:, 1]
        p, pb = S.mean('P', col)
        k = rng.integers(0, len(pairs), (B, len(pairs)))
        point = (v[pf].mean() - p) - (p - v[pm].mean())
        boot = (v[pf[k]].mean(1) - pb) - (pb - v[pm[k]].mean(1))
        summarise('B2 T mooney rot, matched', point, boot, rows, null=True)
        up_f, up_m = w.loc[pf, 'mooney_up'].to_numpy(), -w.loc[pm, 'mooney_up'].to_numpy()
        r2_f, r2_m = w.loc[pf, 'mooney_up_r2'].to_numpy(), -w.loc[pm, 'mooney_up_r2'].to_numpy()
        b2.update(smd_matching=smd(r2_f, r2_m), smd_realisation1=smd(up_f, up_m),
                  smd_unmatched_r2=smd(w.loc[w.group == 'F', 'mooney_up_r2'].to_numpy(),
                                       -w.loc[w.group == 'M', 'mooney_up_r2'].to_numpy()))
    else:
        b2['status'] = 'unsupported (too few pairs)'

    # Holm over the confirmatory family {A1, B1 mooney rot}
    ps = {'A1': a1['p'], 'B1': b1_primary['p']}
    order = sorted(ps, key=ps.get)
    holm, running = {}, 0
    for i, k in enumerate(order):
        running = max(running, min(1, (len(ps) - i) * ps[k]))
        holm[k] = running
    res = pd.DataFrame(rows)
    res.insert(0, 'model', label)
    return res, pd.DataFrame(desc).assign(model=label), b2, holm


def pixel_z(stim):
    """Pixel baseline decision function for every tier-2 image (trained on tier-1 calibration images)."""
    def feats(paths):
        return np.stack([cv2.resize(np.asarray(Image.open(p).convert('L'), np.float32), (32, 32),
                                    interpolation=cv2.INTER_AREA).ravel() for p in paths])
    t1 = pd.read_csv(HERE.parent / 'runs/jit_meta.csv')
    t1 = t1[(t1.split == 'cal') & t1.condition.isin(['gray_intact', 'mooney_intact'])]
    sc = StandardScaler().fit(feats(t1.path))
    clf = LogisticRegression(C=1.0, solver='lbfgs', max_iter=5000)
    clf.fit(sc.transform(feats(t1.path)), t1.is_face_stimulus.astype(int))
    out = stim.copy()
    out['z'] = clf.decision_function(sc.transform(feats(stim.path)))
    return out


def checks(stim, beh):
    """Clipped-pixel fraction per noise level (50 face sources) and answer mass per condition."""
    rows = []
    sub = stim[stim.stem.isin(stim[stim.group == 'F'].stem.unique()[:50])]
    for c in [f'{s}_up' for s in NOISE]:
        a = np.stack([np.asarray(Image.open(p)) for p in sub[sub.condition == c].path])
        rows.append(dict(condition=c, clipped_fraction=((a == 0) | (a == 255)).mean()))
    mass = beh.groupby('condition').answer_mass.agg(['mean', 'min']).reset_index() if beh is not None else None
    return pd.DataFrame(rows), mass


def main(pixels_only=False):
    OUT.mkdir(exist_ok=True)
    stim = pd.read_csv(HERE / 'stimuli/stimulus_list.csv')
    results, descs, report = [], [], []
    pix = pixel_z(stim)
    beh = None
    runs = [('pixels', pix, False)]
    if not pixels_only:
        beh = pd.read_csv(HERE / 'runs/tier2_behaviour.csv')
        assert beh.key.is_unique and set(beh.key) == set(stim.key), 'run incomplete'
        beh['z'] = logit(beh.p_face_norm)
        runs.insert(0, ('paligemma', beh, True))
    for label, df, acc in runs:
        res, desc, b2, holm = analyse(df, label, accuracy=acc)
        results.append(res)
        descs.append(desc)
        report.append(f'== {label}\n' + res.round(3).to_string(index=False) +
                      f'\n\nB2 matching: {b2}\nHolm-adjusted confirmatory p: {holm}\n\n' +
                      desc.round(3).to_string(index=False))
    clip, mass = checks(stim, beh)
    report.append('== clipped pixels\n' + clip.round(4).to_string(index=False))
    if mass is not None:
        report.append('== answer mass\n' + mass.round(3).to_string(index=False))
    pd.concat(results).to_csv(OUT / 'tier2_tests.csv', index=False)
    pd.concat(descs).to_csv(OUT / 'tier2_levels.csv', index=False)
    text = '\n\n'.join(report)
    (OUT / ('tier2_pixels_only.txt' if pixels_only else 'tier2_results.txt')).write_text(text)
    print(text)


if __name__ == '__main__':
    main(pixels_only='--pixels' in sys.argv)
