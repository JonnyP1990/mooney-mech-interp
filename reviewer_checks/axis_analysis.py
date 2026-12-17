"""Shared face-axis analysis for the tier-1 checks.

Follows the paper: the face direction is the normalised difference between
calibration upright greyscale face and object means; projections are z-scored
with the mean and SD of the calibration images in the four intact conditions;
tests use one value per source image and Welch tests across categories.

Inversion costs are reported in the paper's standardised units and as a
fraction of the held-out upright greyscale face-object gap, which makes
representations with different overall separation comparable.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis_utils import welch_test

INTACT = ['gray_intact', 'gray_flipped', 'mooney_intact', 'mooney_flipped']


def fit_axis(x_cal, cal_rows):
    """Direction and standardisation constants from calibration rows (intact conditions)."""
    face = cal_rows.is_face_stimulus.values
    gu = (cal_rows.condition == 'gray_intact').values
    d = x_cal[gu & face].mean(0) - x_cal[gu & ~face].mean(0)
    d /= np.linalg.norm(d)
    ref = x_cal[cal_rows.condition.isin(INTACT).values] @ d
    return d, ref.mean(), ref.std()


def project(x, axis):
    d, mu, sd = axis
    return (x @ d - mu) / sd


def per_image(rows, z, upright, inverted):
    """Per-source upright and inverted projections for a pair of conditions."""
    t = rows.assign(z=z).pivot_table(index=['base_name', 'is_face_stimulus'],
                                     columns='condition', values='z')
    t = t[[upright, inverted]].dropna()
    return t[upright], t[inverted], t.index.get_level_values('is_face_stimulus').values


def inversion_costs(rows, z, upright, inverted):
    """C_F (faces towards objects) and C_O (objects towards faces), per image."""
    u, i, face = per_image(rows, z, upright, inverted)
    return (u - i)[face].values, (i - u)[~face].values


def gap(rows, z):
    t = rows.assign(z=z)
    t = t[t.condition == 'gray_intact']
    return t[t.is_face_stimulus].z.mean() - t[~t.is_face_stimulus].z.mean()


def contrast(rows, z, upright, inverted, g):
    cf, co = inversion_costs(rows, z, upright, inverted)
    # inversion_costs already reverses the object sign. Test the same
    # face-minus-object contrast that we report, not the separation loss.
    fie = welch_test(cf, co)
    return dict(face_cost=cf.mean(), object_cost=co.mean(), fie=cf.mean() - co.mean(), fie_p=fie['p'],
                separation_loss=cf.mean() + co.mean(), frac_face=cf.mean() / g,
                frac_fie=(cf.mean() - co.mean()) / g, n_face=len(cf), n_obj=len(co))


def difference_of_costs(rows_a, z_a, pair_a, rows_b, z_b, pair_b):
    """Per image (cost in A minus cost in B), faces vs objects: an interaction test."""
    def costs(rows, z, pair):
        u, i, face = per_image(rows, z, *pair)
        aligned = np.where(face, u - i, i - u)  # positive = moved the wrong way
        return pd.Series(aligned, index=u.index)
    d = (costs(rows_a, z_a, pair_a) - costs(rows_b, z_b, pair_b)).dropna()
    face = d.index.get_level_values('is_face_stimulus').values
    w = welch_test(d[face], d[~face])
    return dict(effect=w['effect'], p=w['p'], face=d[face].mean(), obj=d[~face].mean())


def bootstrap_ci(values, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    m = [rng.choice(values, len(values)).mean() for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])


def ttest_1samp(v):
    r = stats.ttest_1samp(v, 0)
    return r.statistic, r.pvalue
