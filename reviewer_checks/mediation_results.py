"""Summarise mediation_patch.csv and mediation_tokenwise.csv.

Run from the project root:  python reviewer_checks/mediation_results.py

All quantities are in log-odds of P(correct). For each stage, image type and
category:
  cost      upright minus inverted (the natural inversion cost)
  restored  patched inverted minus unpatched inverted (face direction, and
            the random-direction control)
  impaired  unpatched upright minus patched upright
  fraction  mean restored / mean cost, with a 95% source-bootstrap interval
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
EPS = 1e-6


def lo(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def boot_ratio(num, den, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), (n, len(num)))
    r = num[idx].mean(1) / den[idx].mean(1)
    return np.percentile(r, [2.5, 97.5])


def main():
    d = pd.read_csv(HERE / 'outputs/mediation_patch.csv')
    s = np.where(d.is_face, 1, -1)  # log-odds of the correct answer
    lu, li = s * lo(d.p_upright), s * lo(d.p_inverted)
    d['cost'] = lu - li
    for k in ['face_dir', 'random']:
        d[f'restored_{k}'] = s * lo(d[f'restore_{k}']) - li
        d[f'impaired_{k}'] = lu - s * lo(d[f'impair_{k}'])
    rows = []
    for (stage, img, face), g in d.groupby(['stage', 'image_type', 'is_face']):
        r = dict(stage=stage, image_type=img, category='faces' if face else 'objects', n=len(g),
                 mean_alpha=g.alpha.mean(), cost=g.cost.mean())
        for k in ['restored', 'impaired']:
            r[k] = g[f'{k}_face_dir'].mean()
            r[f'{k}_random'] = g[f'{k}_random'].mean()
            r[f'{k}_vs_random_p'] = stats.ttest_rel(g[f'{k}_face_dir'], g[f'{k}_random']).pvalue
        r['fraction_restored'] = r['restored'] / r['cost']
        r['fraction_restored_ci'] = '[{:.2f}, {:.2f}]'.format(*boot_ratio(g.restored_face_dir.values,
                                                                          g.cost.values))
        r['fraction_impaired'] = r['impaired'] / r['cost']
        rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(HERE / 'outputs/mediation_summary.csv', index=False)
    pd.set_option('display.width', 250, 'display.max_rows', 200)
    cols = ['stage', 'image_type', 'category', 'n', 'mean_alpha', 'cost', 'restored', 'restored_random',
            'fraction_restored', 'fraction_restored_ci', 'impaired', 'impaired_random', 'fraction_impaired',
            'restored_vs_random_p']
    print(res[cols].round(3).to_string(index=False))


def tokenwise():
    """Token-wise restoration and full-replacement ceilings (mediation_tokenwise.csv)."""
    path = HERE / 'outputs/mediation_tokenwise.csv'
    if not path.exists():
        return
    d = pd.read_csv(path)
    uni = pd.read_csv(HERE / 'outputs/mediation_patch.csv')
    d = d.merge(uni[['base_name', 'image_type', 'stage', 'restore_face_dir']], how='left',
                on=['base_name', 'image_type', 'stage'])
    s = np.where(d.is_face, 1, -1)
    li = s * lo(d.p_inverted)
    d['cost'] = s * lo(d.p_upright) - li
    names = ['restore_face_dir', 'axis_tokenwise', 'random_tokenwise', 'full_mapped', 'full_unmapped']
    for k in names:
        d[f'rec_{k}'] = s * lo(d[k]) - li
    rows = []
    for (stage, img, face), g in d[d.is_face].groupby(['stage', 'image_type', 'is_face']):
        r = dict(stage=stage, image_type=img, n=len(g), cost=g.cost.mean())
        for k in names:
            r[f'frac_{k}'] = g[f'rec_{k}'].mean() / r['cost']
        r['frac_axis_tokenwise_ci'] = '[{:.2f}, {:.2f}]'.format(
            *boot_ratio(g.rec_axis_tokenwise.values, g.cost.values))
        # Share of what the image tokens still carry at this stage that the axis accounts for.
        r['axis_share_of_ceiling'] = g.rec_axis_tokenwise.mean() / g.rec_full_unmapped.mean()
        r['axis_share_ci'] = '[{:.2f}, {:.2f}]'.format(
            *boot_ratio(g.rec_axis_tokenwise.values, g.rec_full_unmapped.values))
        r['tokenwise_vs_random_p'] = stats.ttest_rel(g.rec_axis_tokenwise, g.rec_random_tokenwise).pvalue
        r['tokenwise_vs_uniform_p'] = stats.ttest_rel(g.rec_axis_tokenwise, g.rec_restore_face_dir).pvalue
        rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(HERE / 'outputs/mediation_tokenwise_summary.csv', index=False)
    obj = d[~d.is_face].groupby(['stage', 'image_type'])[[f'rec_{k}' for k in names] + ['cost']].mean()
    print('\n== Faces: fraction of the inversion cost recovered (log-odds), by intervention')
    print(res.round(3).to_string(index=False))
    print('\n== Objects: mean recovery (log-odds)')
    print(obj.round(3).to_string())


def tokenwise_controls():
    """Separation recovery for every intervention.

    Uses mediation_tokenwise.csv, mediation_tokenwise_controls.csv and
    mediation_patch.csv. f and o are the mean shifts in log-odds P(face) from
    the unpatched inverted image for faces and objects; c_F and c_O are the
    inversion costs in log-odds P(correct), so c_F + c_O is the loss of mean
    log-odds separation between faces and objects. The estimand
        r = (f - o) / (c_F + c_O)
    is the fraction of that lost separation the intervention restores; it
    cancels any shift common to both categories and needs no assumption about
    how recovery divides between them. g = f - r c_F is reported only as a
    descriptive, model-implied common shift (it assumes equal fractional
    recovery for the two categories). "Full replacement" is a benchmark, not a
    bound: the hybrid run can overshoot 1.

    Bootstrap intervals resample source images within category; paired
    differences between interventions reuse the same draws.
    """
    path = HERE / 'outputs/mediation_tokenwise_controls.csv'
    if not path.exists():
        return
    t = pd.read_csv(HERE / 'outputs/mediation_tokenwise.csv')
    c = pd.read_csv(path)
    u = pd.read_csv(HERE / 'outputs/mediation_patch.csv')[['base_name', 'image_type', 'stage', 'restore_face_dir']]
    keys = ['base_name', 'image_type', 'stage']
    for name, frame in [('tokenwise', t), ('controls', c), ('uniform', u)]:
        assert not frame.duplicated(keys).any(), f'duplicate rows in {name}'
    d = t.merge(c, on=keys + ['is_face'], validate='one_to_one').merge(u, on=keys, validate='one_to_one')
    assert len(d) == len(t) == len(c)
    base = lo(d.p_inverted)
    d['cost'] = np.where(d.is_face, 1, -1) * (lo(d.p_upright) - base)  # inversion cost, log-odds P(correct)
    conds = {'restore_face_dir': 'uniform shift', 'axis_tokenwise': 'token-wise, content-matched',
             'axis_unmapped': 'token-wise, same position', 'axis_shuffled': 'token-wise, shuffled',
             'random_tokenwise': 'token-wise, random direction', 'full_unmapped': 'full replacement (benchmark)'}
    for k in conds:
        d[f'shift_{k}'] = lo(d[k]) - base
    rng = np.random.default_rng(0)
    rows, contrasts = [], []
    for (stage, img), g in d.groupby(['stage', 'image_type']):
        assert g.base_name.is_unique
        f, o = g[g.is_face], g[~g.is_face]
        fi = rng.integers(0, len(f), (2000, len(f)))
        oi = rng.integers(0, len(o), (2000, len(o)))
        for k, label in conds.items():
            fs, os_ = f[f'shift_{k}'].values, o[f'shift_{k}'].values
            cf, co = f.cost.values, o.cost.values
            r = (fs.mean() - os_.mean()) / (cf.mean() + co.mean())
            boot = (fs[fi].mean(1) - os_[oi].mean(1)) / (cf[fi].mean(1) + co[oi].mean(1))
            rows.append(dict(stage=stage, image_type=img, intervention=label, separation_restored=r,
                             ci_low=np.percentile(boot, 2.5), ci_high=np.percentile(boot, 97.5),
                             faces_shift=fs.mean(), objects_shift=os_.mean(),
                             common_push=fs.mean() - r * cf.mean()))
        # Paired contrasts between interventions on the same bootstrap draws.
        def r_of(k, fi_, oi_):
            fs, os_ = f[f'shift_{k}'].values, o[f'shift_{k}'].values
            cf, co = f.cost.values, o.cost.values
            return (fs[fi_].mean(-1) - os_[oi_].mean(-1)) / (cf[fi_].mean(-1) + co[oi_].mean(-1))
        for a, b in [('axis_tokenwise', 'axis_unmapped'), ('axis_tokenwise', 'restore_face_dir')]:
            point = r_of(a, np.arange(len(f)), np.arange(len(o))) - r_of(b, np.arange(len(f)), np.arange(len(o)))
            boot = r_of(a, fi, oi) - r_of(b, fi, oi)
            contrasts.append(dict(stage=stage, image_type=img, contrast=f'{conds[a]} minus {conds[b]}',
                                  difference=point, ci_low=np.percentile(boot, 2.5),
                                  ci_high=np.percentile(boot, 97.5)))
    res = pd.DataFrame(rows)
    res.to_csv(HERE / 'outputs/mediation_category_specific.csv', index=False)
    con = pd.DataFrame(contrasts)
    con.to_csv(HERE / 'outputs/mediation_intervention_contrasts.csv', index=False)
    print('\n== Fraction of lost face-object separation restored (log-odds), with 95% bootstrap CI')
    wide = res.assign(cell=[f'{r:.2f} [{a:.2f}, {b:.2f}]' for r, a, b in
                            zip(res.separation_restored, res.ci_low, res.ci_high)])
    print(wide.pivot_table(index=['image_type', 'stage'], columns='intervention', values='cell',
                           aggfunc='first').to_string())
    print('\n== Paired differences in separation restored, 95% bootstrap CI')
    print(con.assign(cell=[f'{x:.2f} [{a:.2f}, {b:.2f}]' for x, a, b in zip(con.difference, con.ci_low, con.ci_high)])
          .pivot_table(index=['image_type', 'stage'], columns='contrast', values='cell', aggfunc='first').to_string())
    print('\n== Model-implied common shift towards "face" (log-odds P(face)), descriptive only')
    print(res.pivot_table(index=['image_type', 'stage'], columns='intervention',
                          values='common_push').round(3).to_string())


if __name__ == '__main__':
    main()
    tokenwise()
    tokenwise_controls()
