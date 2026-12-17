"""Pure functions for the detection-task analysis (spec: Measures, Manipulation check, Interpretation)."""
import numpy as np
from scipy.stats import norm, rankdata

import det_config  # noqa: F401  (puts symmetric_task on sys.path)
from measures import CLIP

KEYS = ['task', 'stem', 'category', 'condition', 'is_target']


def image_z(df):
    """Log-odds of P(yes), clipped to [CLIP, 1 - CLIP]: one row per task/stem/condition."""
    p = df.p_pos.clip(CLIP, 1 - CLIP)
    return df.assign(z=np.log(p / (1 - p)))[KEYS + ['z']].reset_index(drop=True)


def costs(z, stim):
    """C per task/stem: z_up - z_inv for targets, z_inv - z_up for non-targets (positive = worse)."""
    w = z[z.condition.isin([f'{stim}_up', f'{stim}_inv'])].pivot_table(
        index=['task', 'stem', 'category', 'is_target'], columns='condition', values='z').reset_index()
    sign = np.where(w.is_target, 1.0, -1.0)
    return w.assign(C=sign * (w[f'{stim}_up'] - w[f'{stim}_inv']))[['task', 'stem', 'category', 'is_target', 'C']]


def lookup(c):
    """{(task, category): Series of C indexed by stem}, for fast bootstrap indexing."""
    return {(t, k): g.set_index('stem').C for (t, k), g in c.groupby(['task', 'category'])}


def task_costs(look, task, idx):
    """(hit, fa, sep) for one task. idx: {category: resampled stems}; non-targets are the other categories."""
    hit = look[(task, task)].loc[idx[task]].mean()
    fa = np.concatenate([look[(task, k)].loc[idx[k]].to_numpy() for k in idx if k != task]).mean()
    return hit, fa, hit + fa


def fie(per_cat, objects):
    return per_cat['face'] - np.mean([per_cat[o] for o in objects])


def auroc(a, b):
    r = rankdata(np.concatenate([a, b]))
    return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def dprime(a, b):
    """d' and criterion from z > 0 responses; rates clipped to [0.5/n, 1 - 0.5/n]."""
    h = np.clip((np.asarray(a) > 0).mean(), 0.5 / len(a), 1 - 0.5 / len(a))
    f = np.clip((np.asarray(b) > 0).mean(), 0.5 / len(b), 1 - 0.5 / len(b))
    return float(norm.ppf(h) - norm.ppf(f)), float(-(norm.ppf(h) + norm.ppf(f)) / 2)


def verdict(est, p, ci90, margin, face_pass, n_obj_pass):
    """Exactly one label, in the spec's order. Significant: p < .05. Inside: CI strictly within (-m, m)."""
    if not face_pass:
        return 'unsupported: Mooney faces not detected'
    if n_obj_pass < 2:
        return 'unsupported: Mooney objects not detected'
    sig = p < .05
    inside = -margin < ci90[0] and ci90[1] < margin
    if sig and est > 0:
        return 'significant but negligible' if inside else 'holds'
    if sig and est < 0:
        return 'reversed'
    if not sig and inside:
        return 'equivalent to zero'
    return 'inconclusive'
