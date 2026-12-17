import numpy as np
import pandas as pd
import pytest

from measures import (accuracy, axis, boot_p, bootstrap, ci, costs, image_z, p_correct, pair_stats, rescale)


def rows(run, pos, neg, spec):
    """spec: list of (stem, category, condition, order, p_pos)."""
    return pd.DataFrame([dict(run=run, pos_cat=pos, neg_cat=neg, stem=s, category=c, condition=k, order=o, p_pos=p)
                         for s, c, k, o, p in spec])


def test_p_correct_sign_per_category():
    df = rows('face-car', 'face', 'car', [('f1', 'face', 'mooney_up', 0, 0.9), ('c1', 'car', 'mooney_up', 0, 0.2)])
    assert np.allclose(p_correct(df), [0.9, 0.8])


def test_p_correct_reference_objects():
    df = rows('ref', 'face', 'object', [('c1', 'car', 'gray_up', 0, 0.1)])
    assert np.allclose(p_correct(df), [0.9])


def test_orders_averaged_in_logodds_and_clipped():
    df = rows('face-car', 'face', 'car', [('f1', 'face', 'gray_up', 0, 0.9), ('f1', 'face', 'gray_up', 1, 0.5),
                                          ('f2', 'face', 'gray_up', 0, 1.0), ('f2', 'face', 'gray_up', 1, 1.0)])
    z = image_z(df).set_index('stem').z
    assert np.isclose(z['f1'], np.log(9) / 2)
    assert np.isclose(z['f2'], np.log((1 - 1e-6) / 1e-6))


def _z_frame(c_face, c_x, n=4):
    out = []
    for i in range(n):
        out += [dict(run='face-car', stem=f'f{i}', category='face', condition='mooney_up', z=2.0),
                dict(run='face-car', stem=f'f{i}', category='face', condition='mooney_inv', z=2.0 - c_face),
                dict(run='face-car', stem=f'c{i}', category='car', condition='mooney_up', z=1.0),
                dict(run='face-car', stem=f'c{i}', category='car', condition='mooney_inv', z=1.0 - c_x)]
    return pd.DataFrame(out)


def test_costs_up_minus_inv():
    c = costs(_z_frame(1.0, 0.3), 'mooney').set_index('stem').C
    assert np.isclose(c['f0'], 1.0) and np.isclose(c['c0'], 0.3)


def test_pair_stats_generic_cost_gives_zero_s():
    s = pair_stats(costs(_z_frame(0.5, 0.5), 'mooney'), 'face-car')
    assert np.isclose(s['S'], 0) and np.isclose(s['L'], 1.0)


def test_pair_stats_fallback_partner_improves_is_bounded():
    s = pair_stats(costs(_z_frame(1.0, -0.4), 'mooney'), 'face-car')
    assert np.isclose(s['C_face'], 1.0) and np.isclose(s['C_X'], -0.4)
    assert np.isclose(s['S'], 1.4) and np.isclose(s['S_prime'], 1.0)


def test_pair_stats_object_pair_uses_first_category_as_a():
    z = _z_frame(1.0, 0.2).replace({'face-car': 'car-house', 'face': 'car', 'car': 'house'})
    s = pair_stats(costs(z, 'mooney'), 'car-house', a='car')
    assert np.isclose(s['C_face'], 1.0) and np.isclose(s['C_X'], 0.2)


def test_accuracy_threshold_half():
    df = rows('face-car', 'face', 'car', [('f1', 'face', 'mooney_up', 0, 0.9), ('f2', 'face', 'mooney_up', 0, 0.4),
                                          ('c1', 'car', 'mooney_up', 0, 0.2)])
    acc = accuracy(df, 'face-car', 'mooney_up')
    assert acc == {'face': 0.5, 'car': 1.0}


@pytest.fixture
def sources():
    cats = ['face', 'car', 'house', 'chair', 'tv']
    return pd.DataFrame([dict(stem=f'{c}{i}', category=c) for c in cats for i in range(100)])


def test_bootstrap_joint_faces(sources):
    seen = []
    draws = bootstrap(sources, lambda idx: seen.append(idx) or 0.0, n=3)
    assert draws.shape == (3,)
    assert len(seen) == 3 and all(set(d) == {'face', 'car', 'house', 'chair', 'tv'} for d in seen)
    assert all(len(d['face']) == 100 and set(d['face']) <= set(sources[sources.category == 'face'].stem) for d in seen)
    assert not np.array_equal(seen[0]['face'], seen[1]['face'])


def test_ci_and_boot_p():
    d = np.linspace(-1, 3, 2001)
    lo, hi = ci(d, 0.90)
    assert np.isclose(lo, np.quantile(d, 0.05)) and np.isclose(hi, np.quantile(d, 0.95))
    assert boot_p(np.ones(2000)) == 1 / 2000
    assert np.isclose(boot_p(np.r_[np.ones(1500), -np.ones(500)]), 0.5)


def test_rescale_and_axis():
    assert np.allclose(rescale(np.array([2., 5.]), m_a=5., m_b=2.), [0., 1.])
    a = np.array([[2., 0.], [4., 0.]])
    b = np.array([[0., 0.], [0., 0.]])
    assert np.allclose(axis(a, b), [1., 0.])
