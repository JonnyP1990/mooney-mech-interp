"""Pure functions for the symmetric-task analysis (see the spec's Measures section)."""
import numpy as np
import pandas as pd

from config import SEED

CLIP = 1e-6


def p_correct(df):
    """P(correct): p_pos (normalised P of the pair's first-named category) for that category, else 1 - p_pos."""
    return pd.Series(np.where(df.category == df.pos_cat, df.p_pos, 1 - df.p_pos), index=df.index)


def image_z(df):
    """Log-odds of P(correct), clipped, averaged over answer orders: one row per run/stem/category/condition."""
    p = p_correct(df).clip(CLIP, 1 - CLIP)
    out = df.assign(z=np.log(p / (1 - p)))
    return out.groupby(['run', 'stem', 'category', 'condition'], as_index=False).z.mean()


def costs(z, stim):
    """Inversion cost C = z[stim_up] - z[stim_inv] per run/stem/category."""
    w = z[z.condition.isin([f'{stim}_up', f'{stim}_inv'])].pivot_table(
        index=['run', 'stem', 'category'], columns='condition', values='z')
    return (w[f'{stim}_up'] - w[f'{stim}_inv']).rename('C').reset_index()


def pair_stats(c, run, a='face'):
    """Mean costs for one pair. C_face is the cost of category `a` (face in face pairs), C_X of the other."""
    g = c[c.run == run]
    cf = g[g.category == a].C.mean()
    cx = g[g.category != a].C.mean()
    return dict(C_face=cf, C_X=cx, S=cf - cx, S_prime=cf - max(cx, 0.0), L=cf + cx)


def accuracy(df, run, cond):
    """Share of images with P(correct) > 0.5 (after averaging orders in log-odds), per category."""
    z = image_z(df[(df.run == run) & (df.condition == cond)])
    return {k: float(v) for k, v in (z.z > 0).groupby(z.category, sort=False).mean().items()}


def bootstrap(sources, stat_fn, n=2000, seed=SEED):
    """Resample stems within category; one draw per category per replicate, shared by every run.

    stat_fn receives {category: array of resampled stems} and returns a scalar or vector."""
    rng = np.random.default_rng(seed)
    pools = {c: g.stem.to_numpy() for c, g in sources.groupby('category', sort=False)}
    return np.array([stat_fn({c: rng.choice(s, len(s), replace=True) for c, s in pools.items()})
                     for _ in range(n)])


def ci(draws, level=0.95):
    a = (1 - level) / 2
    return float(np.quantile(draws, a)), float(np.quantile(draws, 1 - a))


def boot_p(draws):
    """Two-sided bootstrap p-value against zero, floored at 1/len(draws)."""
    d = np.asarray(draws)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return float(min(1.0, max(p, 1 / len(d))))


def axis(acts_a, acts_b):
    v = acts_a.mean(0) - acts_b.mean(0)
    return v / np.linalg.norm(v)


def rescale(proj, m_a, m_b):
    """Fraction of category separation: B's calibration mean at 0, A's at 1."""
    return (proj - m_b) / (m_a - m_b)
