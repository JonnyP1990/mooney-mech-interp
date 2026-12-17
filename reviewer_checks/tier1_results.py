"""Analyse the tier-1 runs (run_paligemma.py outputs in reviewer_checks/runs/).

Run from the project root:  python reviewer_checks/tier1_results.py

Sections
  0  validation: local re-run against the paper's metadata and Table A3
  1  rotation vs vertical reflection
  2  scrambling order (Mooney-then-scramble vs scramble-then-Mooney)
  3  de-aligned (jittered) stimuli
  4  PaliGemma's own vision encoder
  5  matching faces and objects on the pixel-template inversion cost
  6  steering effect vs starting projection (paper's steering data)
  7  where the remaining answer probability goes
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from analysis_utils import welch_test, prepare_dataframe
import axis_analysis as A
from feature_baselines import load_image

RUNS, OUT = HERE / 'runs', HERE / 'outputs'
N_STAGES = 19
EPS = 1e-6
pd.set_option('display.width', 250, 'display.max_rows', 400, 'display.max_columns', 40)


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def load(name):
    z = np.load(RUNS / f'{name}.npz', allow_pickle=True)
    meta = pd.read_csv(RUNS / f'{name}_meta.csv')
    assert (meta.key.values == z['keys']).all()
    meta['lo_correct'] = np.where(meta.is_face_stimulus, 1, -1) * logit(meta.p_face_norm)
    meta['lo_face'] = logit(meta.p_face_norm)
    meta['p_correct'] = np.where(meta.is_face_stimulus, meta.p_face_norm, 1 - meta.p_face_norm)
    return z['lm'], z['enc'], meta


def section(title):
    print(f'\n{"=" * 100}\n{title}\n{"=" * 100}')


def behaviour(rows, upright, inverted, label):
    """Behavioural FIE (P(correct) and log-odds) and separation loss for one condition pair."""
    out = dict(contrast=label)
    for col, aligned in [('p_correct', True), ('lo_correct', True), ('lo_face', False)]:
        t = rows.pivot_table(index=['base_name', 'is_face_stimulus'], columns='condition', values=col)
        t = t[[upright, inverted]].dropna()
        face = t.index.get_level_values('is_face_stimulus').values
        diff = (t[upright] - t[inverted]).values
        w = welch_test(diff[face], diff[~face])
        name = {'p_correct': 'fie_p', 'lo_correct': 'fie_logodds', 'lo_face': 'sep_logodds'}[col]
        out[name], out[name + '_pval'] = w['effect'], w['p']
    return out


def behaviour_interaction(rows_a, pair_a, rows_b, pair_b, col='lo_correct'):
    """Per image: inversion cost in A minus in B, faces vs objects."""
    def cost(rows, pair):
        t = rows.pivot_table(index=['base_name', 'is_face_stimulus'], columns='condition', values=col)
        return t[pair[0]] - t[pair[1]]
    d = (cost(rows_a, pair_a) - cost(rows_b, pair_b)).dropna()
    face = d.index.get_level_values('is_face_stimulus').values
    w = welch_test(d[face], d[~face])
    return w['effect'], w['p']


def stagewise(x_cal, cal_rows, x_ana, ana_rows, pairs, n_stages=N_STAGES):
    """Representational FIE per stage for each (label, upright, inverted) pair."""
    recs = []
    for s in range(n_stages):
        axis = A.fit_axis(x_cal[:, s], cal_rows)
        z = A.project(x_ana[:, s], axis)
        g = A.gap(ana_rows, z) if (ana_rows.condition == 'gray_intact').any() else np.nan
        for label, u, i in pairs:
            r = A.contrast(ana_rows, z, u, i, g)
            recs.append(dict(stage=s, contrast=label, **r))
    return pd.DataFrame(recs)


def bonf(p, m=N_STAGES):
    return np.minimum(np.asarray(p) * m, 1)


# ----------------------------------------------------------------------------
def s0_validation(lm, meta):
    section('0. Validation: local MPS run vs the paper (CUDA)')
    paper = prepare_dataframe(ROOT / 'experiment_results/activations_20260212_093919_metadata.csv')
    paper['key'] = ['orig/' + Path(b).stem + '/' + c for b, c in zip(paper.base_name, paper.condition)]
    m = meta.merge(paper[['key', 'p_face_norm']], on='key', suffixes=('', '_paper'))
    print(f'{len(m)} matched rows; P(face) r = {np.corrcoef(m.p_face_norm, m.p_face_norm_paper)[0, 1]:.5f}, '
          f'max |diff| = {(m.p_face_norm - m.p_face_norm_paper).abs().max():.4f}, '
          f'classification agreement = {((m.p_face_norm > .5) == (m.p_face_norm_paper > .5)).mean():.4f}')
    cal, ana = meta[meta.split == 'cal'], meta[meta.split == 'ana']
    st = stagewise(lm[cal.index], cal, lm[ana.index], ana,
                   [('Greyscale', 'gray_intact', 'gray_flipped'), ('Mooney', 'mooney_intact', 'mooney_flipped')])
    a3 = pd.read_csv(ROOT / 'experiment_results/tables/representational_fie.csv')
    local = st.pivot_table(index='stage', columns='contrast', values='fie')
    ref = a3[a3.condition.isin(['Greyscale', 'Mooney'])].pivot_table(index='layer', columns='condition',
                                                                     values='effect')
    cmp = pd.concat({'local': local, 'paper': ref}, axis=1)
    print('Representational FIE by stage, local vs paper (Table A3):')
    print(cmp.round(3).T.to_string())
    print(f'max |local - paper| = {(local.values - ref.values).__abs__().max():.4f}')
    return st


def s1_rotation(lm, meta):
    section('1. Rotation (180 deg) vs vertical reflection')
    lr, _, rot = load('rot')
    both = pd.concat([meta, rot], ignore_index=True)
    lm_all = np.concatenate([lm, lr])
    ana = both[both.split == 'ana']
    beh = pd.DataFrame([behaviour(ana, f'{t}_intact', f'{t}_{inv}', f'{t}, {inv}')
                        for t in ['gray', 'mooney'] for inv in ['flipped', 'rotated']])
    print('Behaviour:'); print(beh.round(4).to_string(index=False))
    for t in ['gray', 'mooney']:
        e, p = behaviour_interaction(ana, (f'{t}_intact', f'{t}_flipped'), ana, (f'{t}_intact', f'{t}_rotated'))
        print(f'  {t}: (reflection - rotation) FIE difference, log-odds = {e:+.3f}, p = {p:.3g}')
    cal = meta[meta.split == 'cal']
    st = stagewise(lm[cal.index], cal, lm_all[ana.index], ana,
                   [(f'{t}, {inv}', f'{t}_intact', f'{t}_{inv}') for t in ['gray', 'mooney']
                    for inv in ['flipped', 'rotated']])
    print('Representational FIE by stage:')
    print(st.pivot_table(index='stage', columns='contrast', values='fie').round(3).T.to_string())
    # Per-image agreement of face costs between the two inversions, stage 7 and 13.
    for s in [0, 7, 13]:
        axis = A.fit_axis(lm[cal.index][:, s], cal)
        z = pd.Series(A.project(lm_all[ana.index][:, s], axis), index=ana.index)
        t = ana.assign(z=z).pivot_table(index=['base_name', 'is_face_stimulus'], columns='condition', values='z')
        for img in ['gray', 'mooney']:
            cf = t[f'{img}_intact'] - t[f'{img}_flipped']
            cr = t[f'{img}_intact'] - t[f'{img}_rotated']
            print(f'  stage {s:2d} {img:6}: per-image cost r(reflection, rotation) = {np.corrcoef(cf, cr)[0, 1]:.3f}')
    return beh, st


def s2_scramble_order(lm, meta):
    section('2. Scrambling order: Mooney-then-scramble vs scramble-then-Mooney (paper)')
    lms, _, ms = load('mscr')
    cal = meta[meta.split == 'cal']
    pairs = [('Mooney intact (regenerated)', 'mooney_intact', 'mooney_flipped'),
             ('Greyscale scrambled', 'gray_scrambled_intact', 'gray_scrambled_flipped'),
             ('Mooney scrambled, Mooney first', 'mooneyfirst_scrambled_intact', 'mooneyfirst_scrambled_flipped'),
             ('Mooney scrambled, scramble first', 'scramblefirst_scrambled_intact', 'scramblefirst_scrambled_flipped')]
    beh = pd.DataFrame([behaviour(ms, u, i, l) for l, u, i in pairs])
    print('Behaviour:'); print(beh.round(4).to_string(index=False))
    for a, b in [(0, 2), (0, 3), (2, 3)]:
        e, p = behaviour_interaction(ms, pairs[a][1:], ms, pairs[b][1:])
        print(f'  [{pairs[a][0]}] minus [{pairs[b][0]}]: log-odds FIE difference {e:+.3f}, p = {p:.3g}')
    st = stagewise(lm[cal.index], cal, lms, ms, pairs)
    st['p_bonf'] = bonf(st.fie_p)
    print('Representational FIE by stage:')
    print(st.pivot_table(index='stage', columns='contrast', values='fie').round(3).T.to_string())
    print('Stages with Bonferroni p < .05:')
    print(st[st.p_bonf < .05].groupby('contrast').stage.apply(list).to_string())
    # Direct attenuation tests at every stage, intact minus Mooney-first scrambled.
    att = []
    for s in range(N_STAGES):
        axis = A.fit_axis(lm[cal.index][:, s], cal)
        z = A.project(lms[:, s], axis)
        for lab, k in [('Mooney-first', 2), ('scramble-first', 3)]:
            r = A.difference_of_costs(ms, z, pairs[0][1:], ms, z, pairs[k][1:])
            att.append(dict(stage=s, scrambled=lab, attenuation=r['effect'], p=r['p']))
    att = pd.DataFrame(att)
    att['p_bonf'] = bonf(att.p)
    print('Attenuation of the Mooney FIE by scrambling (intact minus scrambled), by stage:')
    print(att.pivot_table(index='stage', columns='scrambled', values=['attenuation', 'p_bonf']).round(3).T.to_string())
    return beh, st, att


def s3_jitter(meta):
    section('3. De-aligned (jittered) faces and objects')
    lj, ej, jit = load('jit')
    ana = jit[jit.split == 'ana']
    cal = jit[jit.split == 'cal']
    print('Accuracy (P(correct) > .5) and mean P(face):')
    acc = ana.assign(correct=ana.p_correct > .5).groupby(['condition', 'is_face_stimulus']).agg(
        acc=('correct', 'mean'), p_face=('p_face_norm', 'mean'))
    print(acc.round(3).to_string())
    beh = pd.DataFrame([behaviour(ana, f'{t}_intact', f'{t}_flipped', t) for t in ['gray', 'mooney']])
    print('Behaviour:'); print(beh.round(4).to_string(index=False))
    e, p = behaviour_interaction(ana, ('mooney_intact', 'mooney_flipped'), ana, ('gray_intact', 'gray_flipped'))
    print(f'  Mooney amplification of the log-odds FIE: {e:+.3f}, p = {p:.3g}')
    e2, p2 = behaviour_interaction(ana, ('mooney_intact', 'mooney_flipped'), ana, ('gray_intact', 'gray_flipped'),
                                   col='p_correct')
    print(f'  Mooney amplification of the probability FIE: {e2:+.4f}, p = {p2:.3g}')
    pairs = [('Greyscale', 'gray_intact', 'gray_flipped'), ('Mooney', 'mooney_intact', 'mooney_flipped')]
    own = stagewise(lj[cal.index], cal, lj[ana.index], ana, pairs)
    own['p_bonf'] = bonf(own.fie_p)
    print('Representational inversion effects, axis fitted on jittered calibration images:')
    print(own.pivot_table(index='stage', columns='contrast', values=['frac_face', 'frac_fie', 'p_bonf'])
          .round(3).T.to_string())
    # Amplification by stage.
    amp = []
    for s in range(N_STAGES):
        axis = A.fit_axis(lj[cal.index][:, s], cal)
        z = A.project(lj[ana.index][:, s], axis)
        r = A.difference_of_costs(ana, z, pairs[1][1:], ana, z, pairs[0][1:])
        amp.append(dict(stage=s, amplification=r['effect'], p=r['p']))
    amp = pd.DataFrame(amp)
    amp['p_bonf'] = bonf(amp.p)
    print('Mooney amplification of the representational FIE (jittered):')
    print(amp.round(3).T.to_string())
    # Pixel template on the same images.
    X = np.stack([load_image(p)[..., 0].ravel() for p in jit.path])
    axis = A.fit_axis(X[cal.index], cal)
    z = A.project(X[ana.index], axis)
    g = A.gap(ana, z)
    print('Pixel template on jittered images: ' + '; '.join(
        f"{l}: face {A.contrast(ana, z, u, i, g)['frac_face']:.3f} of gap, "
        f"FIE p = {A.contrast(ana, z, u, i, g)['fie_p']:.3g}" for l, u, i in pairs)
          + f'; separation d = {welch_test(z[(ana.condition == "gray_intact").values & ana.is_face_stimulus.values], z[(ana.condition == "gray_intact").values & ~ana.is_face_stimulus.values])["d"]:.2f}')
    enc = stagewise(ej[cal.index], cal, ej[ana.index], ana, pairs, n_stages=ej.shape[1])
    enc['encoder_layer'] = enc.stage.map(dict(enumerate([0, 9, 18, 27])))
    print('PaliGemma encoder, jittered:')
    print(enc.pivot_table(index='encoder_layer', columns='contrast', values=['frac_face', 'frac_fie', 'fie_p'])
          .round(3).T.to_string())
    return beh, own, amp, enc


def s4_encoder(enc, meta):
    section("4. PaliGemma's vision encoder (original stimuli)")
    cal, ana = meta[meta.split == 'cal'], meta[meta.split == 'ana']
    st = stagewise(enc[cal.index], cal, enc[ana.index], ana,
                   [('Greyscale', 'gray_intact', 'gray_flipped'), ('Mooney', 'mooney_intact', 'mooney_flipped')],
                   n_stages=enc.shape[1])
    st['encoder_layer'] = st.stage.map(dict(enumerate([0, 9, 18, 27])))
    amp = []
    for s in range(enc.shape[1]):
        axis = A.fit_axis(enc[cal.index][:, s], cal)
        z = A.project(enc[ana.index][:, s], axis)
        r = A.difference_of_costs(ana, z, ('mooney_intact', 'mooney_flipped'), ana, z, ('gray_intact', 'gray_flipped'))
        amp.append(dict(encoder_layer=[0, 9, 18, 27][s], amplification=r['effect'], p=r['p']))
    print(st.pivot_table(index='encoder_layer', columns='contrast',
                         values=['face_cost', 'fie', 'frac_face', 'frac_fie', 'fie_p']).round(3).T.to_string())
    print('Mooney amplification:'); print(pd.DataFrame(amp).round(4).to_string(index=False))
    return st


def s5_matching(lm, meta):
    section('5. Model inversion cost controlling for the pixel-template cost (original stimuli)')
    X = np.stack([load_image(p)[..., 0].ravel() for p in meta.path])
    cal, ana = meta[meta.split == 'cal'], meta[meta.split == 'ana']
    px = A.project(X[ana.index], A.fit_axis(X[cal.index], cal))
    recs = []
    for s in [0, 3, 7, 10, 13, 16]:
        z = A.project(lm[ana.index][:, s], A.fit_axis(lm[cal.index][:, s], cal))
        for img in ['gray', 'mooney']:
            pair = (f'{img}_intact', f'{img}_flipped')
            def aligned_cost(v):
                u, i, face = A.per_image(ana, v, *pair)
                return pd.Series(np.where(face, u - i, i - u), index=u.index)
            m, p = aligned_cost(z), aligned_cost(px)
            face = m.index.get_level_values('is_face_stimulus').values.astype(float)
            X_ = np.column_stack([np.ones(len(m)), face, p.values])
            beta, *_ = np.linalg.lstsq(X_, m.values, rcond=None)
            resid = m.values - X_ @ beta
            cov = np.linalg.inv(X_.T @ X_) * (resid @ resid) / (len(m) - 3)
            se = np.sqrt(np.diag(cov))
            # Matched subsets: faces and objects with overlapping pixel cost.
            lo, hi = np.percentile(p[face == 0], [5, 95])
            keep = (p.values >= lo) & (p.values <= hi)
            mf, mo = m.values[keep & (face == 1)], m.values[keep & (face == 0)]
            w = welch_test(mf, mo)
            recs.append(dict(stage=s, image_type=img, fie_raw=m[face == 1].mean() - m[face == 0].mean(),
                             fie_adjusted=beta[1], fie_adjusted_p=2 * stats.t.sf(abs(beta[1] / se[1]), len(m) - 3),
                             pixel_slope=beta[2], n_faces_matched=len(mf), n_obj_matched=len(mo),
                             fie_matched=w['effect'], fie_matched_p=w['p']))
    res = pd.DataFrame(recs)
    print(res.round(4).to_string(index=False))
    return res


def s6_steering_projection(lm, meta):
    section("6. Paper's steering effects vs each image's starting projection (stage 7)")
    st = pd.read_csv(ROOT / 'experiment_results/holistic_analysis/steering_alpha_sweep_layer_7_results.csv')
    st = st[st.steer == 'face'].copy()
    unit = st.alpha.abs().max() / 2
    st['k'] = (st.alpha / unit).round(2)
    base = st[st.k == 0].set_index(['base_name', 'condition']).p_face
    dose = st[((st.k == -1) & st.is_face) | ((st.k == 1) & ~st.is_face)].copy()
    dose['p0'] = base.reindex(pd.MultiIndex.from_frame(dose[['base_name', 'condition']])).values
    sign = np.where(dose.is_face, -1, 1)
    dose['effect_lo'] = sign * (logit(dose.p_face) - logit(dose.p0))
    cal = meta[meta.split == 'cal']
    z = pd.Series(A.project(lm[:, 7], A.fit_axis(lm[cal.index][:, 7], cal)), index=meta.key)
    dose['z0'] = [z.get(f'orig/{Path(b).stem}/{c}', np.nan) for b, c in zip(dose.base_name, dose.condition)]
    out = []
    for face in [True, False]:
        d = dose[(dose.is_face == face)].dropna(subset=['z0'])
        X_ = np.column_stack([np.ones(len(d)), d.z0, d.condition.str.contains('flipped').astype(float),
                              d.condition.str.startswith('mooney').astype(float), logit(d.p0)])
        names = ['intercept', 'start_projection', 'inverted', 'mooney', 'start_logodds']
        beta, *_ = np.linalg.lstsq(X_, d.effect_lo.values, rcond=None)
        resid = d.effect_lo.values - X_ @ beta
        g = d.base_name.values
        bread = np.linalg.inv(X_.T @ X_)
        meat = sum(np.outer(X_[g == k].T @ resid[g == k], X_[g == k].T @ resid[g == k]) for k in np.unique(g))
        se = np.sqrt(np.diag(bread @ meat @ bread))
        for n, b, s in zip(names, beta, se):
            out.append(dict(category='faces' if face else 'objects', term=n, beta=b, se=s,
                            p=2 * stats.t.sf(abs(b / s), len(np.unique(g)) - 1)))
        # Projection-matched comparison: inverted vs upright greyscale faces in overlapping z0.
        if face:
            gu, gi = d[d.condition == 'gray_intact'], d[d.condition == 'gray_flipped']
            lo, hi = max(gu.z0.min(), gi.z0.min()), min(gu.z0.max(), gi.z0.max())
            mu, mi = gu[gu.z0.between(lo, hi)], gi[gi.z0.between(lo, hi)]
            w = welch_test(mi.effect_lo, mu.effect_lo)
            print(f'Greyscale faces with overlapping start projection [{lo:.2f}, {hi:.2f}]: '
                  f'inverted {mi.effect_lo.mean():.3f} (n={len(mi)}) vs upright {mu.effect_lo.mean():.3f} '
                  f'(n={len(mu)}), p = {w["p"]:.3g}')
    res = pd.DataFrame(out)
    print(res.round(4).to_string(index=False))
    return res


def s7_other_tokens(meta):
    section('7. Where the remaining answer probability goes (top-5 tokens, original stimuli)')
    toks = {}
    for row in meta.top5:
        for item in row.split(' | '):
            tok, p = item.rsplit(':', 1)
            toks.setdefault(tok, []).append(float(p))
    s = pd.Series({k: np.sum(v) / len(meta) for k, v in toks.items()}).sort_values(ascending=False)
    print('Mean probability per stimulus among top-5 tokens:'); print(s.head(12).round(4).to_string())


def main():
    OUT.mkdir(exist_ok=True)
    lm, enc, meta = load('orig')
    results = {}
    results['validation'] = s0_validation(lm, meta)
    if (RUNS / 'rot.npz').exists():
        results['rotation_beh'], results['rotation_rep'] = s1_rotation(lm, meta)
    if (RUNS / 'mscr.npz').exists():
        results['scramble_beh'], results['scramble_rep'], results['scramble_att'] = s2_scramble_order(lm, meta)
    if (RUNS / 'jit.npz').exists():
        (results['jitter_beh'], results['jitter_rep'], results['jitter_amp'],
         results['jitter_encoder']) = s3_jitter(meta)
    results['encoder'] = s4_encoder(enc, meta)
    results['pixel_matched'] = s5_matching(lm, meta)
    results['steering_projection'] = s6_steering_projection(lm, meta)
    s7_other_tokens(meta)
    for k, v in results.items():
        v.to_csv(OUT / f'tier1_{k}.csv', index=False)


if __name__ == '__main__':
    main()
