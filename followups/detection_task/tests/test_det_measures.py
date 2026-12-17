import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from det_measures import auroc, costs, dprime, fie, image_z, lookup, task_costs, verdict


def rows(spec):
    """spec: list of (task, stem, category, condition, z) -> behaviour-like frame with p_pos."""
    return pd.DataFrame([dict(task=t, stem=s, category=c, condition=k, is_target=t == c, p_pos=expit(z))
                         for t, s, c, k, z in spec])


def test_image_z_clips():
    df = pd.DataFrame(dict(task=['face'], stem=['a'], category=['face'], condition=['gray_up'],
                           is_target=[True], p_pos=[1.0]))
    assert np.isclose(image_z(df).z.iloc[0], np.log((1 - 1e-6) / 1e-6))


def test_cost_signs():
    # target: z drops by 1 under inversion -> C = +1; non-target: z rises by 1 -> C = +1 (both got worse)
    df = rows([('face', 'f1', 'face', 'mooney_up', 2.0), ('face', 'f1', 'face', 'mooney_inv', 1.0),
               ('face', 'c1', 'car', 'mooney_up', -2.0), ('face', 'c1', 'car', 'mooney_inv', -1.0)])
    c = costs(image_z(df), 'mooney').set_index('stem').C
    assert np.isclose(c['f1'], 1.0) and np.isclose(c['c1'], 1.0)


def test_task_costs_sep():
    # face task: one face with hit cost 0.5; one car and one house with false-alarm costs 0.1 and 0.3
    df = rows([('face', 'f1', 'face', 'mooney_up', 2.0), ('face', 'f1', 'face', 'mooney_inv', 1.5),
               ('face', 'c1', 'car', 'mooney_up', -2.0), ('face', 'c1', 'car', 'mooney_inv', -1.9),
               ('face', 'h1', 'house', 'mooney_up', -2.0), ('face', 'h1', 'house', 'mooney_inv', -1.7)])
    look = lookup(costs(image_z(df), 'mooney'))
    hit, fa, sep = task_costs(look, 'face', {'face': np.array(['f1']), 'car': np.array(['c1']),
                                             'house': np.array(['h1'])})
    assert np.isclose(hit, 0.5) and np.isclose(fa, 0.2) and np.isclose(sep, 0.7)


def test_fie():
    assert np.isclose(fie({'face': 1.0, 'car': 0.2, 'house': 0.4, 'tv': 9.0}, ['car', 'house']), 0.7)


def test_auroc_ties():
    assert auroc(np.zeros(5), np.zeros(5)) == 0.5
    assert auroc(np.ones(3), np.zeros(3)) == 1.0


def test_dprime_clips_perfect_rates():
    d, c = dprime(np.ones(100), -np.ones(100))
    assert np.isfinite(d) and np.isclose(c, 0.0)


@pytest.mark.parametrize('est,p,ci,expected', [
    (0.60, .001, (0.40, 0.80), 'holds'),
    (0.12, .010, (0.04, 0.20), 'significant but negligible'),   # the reviewer's case
    (-0.40, .001, (-0.60, -0.20), 'reversed'),
    (-0.10, .020, (-0.20, -0.02), 'reversed'),
    (0.02, .600, (-0.10, 0.14), 'equivalent to zero'),
    (0.10, .300, (-0.10, 0.30), 'inconclusive'),
])
def test_verdict(est, p, ci, expected):
    assert verdict(est, p, ci, 0.25, True, 4) == expected


def test_verdict_unsupported():
    assert verdict(0.6, .001, (0.4, 0.8), 0.25, False, 4) == 'unsupported: Mooney faces not detected'
    assert verdict(0.6, .001, (0.4, 0.8), 0.25, True, 1) == 'unsupported: Mooney objects not detected'


def test_verdict_boundaries():
    assert verdict(0.2, .05, (0.1, 0.24), 0.25, True, 4) == 'equivalent to zero'   # p = .05 not significant
    assert verdict(0.2, .01, (0.1, 0.25), 0.25, True, 4) == 'holds'                # endpoint not inside
