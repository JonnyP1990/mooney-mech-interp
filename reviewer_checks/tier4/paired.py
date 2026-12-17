"""Within-source paired accuracy, the primary tier-4 measure (PREDICTIONS.md v2).

afc:    c = 1 if P(left | manipulated left) > P(left | manipulated right), 0.5 if equal, else 0.
single: c = 1 if P(yes | manipulated) > P(yes | normal) for the same source and orientation,
        0.5 if equal, else 0.
"""
import numpy as np
import pandas as pd

META = ['task', 'group', 'source', 'kind', 'level', 'orient', 'side', 'prompt', 'path']


def load(run_csv, manifest_csv):
    """Read a run and check it one-to-one against its frozen manifest, metadata included."""
    r = pd.read_csv(run_csv, dtype={'source': str})
    m = pd.read_csv(manifest_csv, dtype={'source': str})
    assert m.key.is_unique, 'duplicate keys in manifest'
    assert r.key.is_unique, 'duplicate keys in run'
    assert set(r.key) == set(m.key), f'run/manifest mismatch: {len(set(m.key) ^ set(r.key))} keys differ'
    j = m[['key'] + META].merge(r[['key'] + META + ['p', 'mass']], on='key', suffixes=('', '_run'),
                               validate='one_to_one')
    for c in META:
        a, b = j[c], j[c + '_run']
        same = (a == b) | (a.isna() & b.isna())
        if c == 'level':
            same = np.isclose(pd.to_numeric(a).fillna(0), pd.to_numeric(b).fillna(0))
        assert same.all(), f'metadata mismatch in {c}'
    j = j[['key'] + META + ['p', 'mass']].copy()
    assert np.isfinite(j.p).all() and j.p.between(0, 1).all()
    j['level'] = pd.to_numeric(j.level, errors='coerce').fillna(0.0)
    return j


def step(x):
    x = np.asarray(x, float)
    assert np.isfinite(x).all(), 'incomplete pairs'
    return np.where(x > 0, 1.0, np.where(x == 0, 0.5, 0.0))


def afc(r):
    d = r[r.task == 'afc'].pivot(index=['group', 'source', 'kind', 'level', 'orient'], columns='side', values='p')
    assert list(d.columns) == ['left', 'right'] and not d.isna().any().any(), 'incomplete afc pairs'
    return pd.Series(step(d.left - d.right), index=d.index, name='c').reset_index()


def single(r):
    s = r[r.task == 'single']
    n = s[s.kind == 'normal'].set_index(['source', 'orient']).p
    assert n.index.is_unique
    m = s[s.kind != 'normal'].copy()
    idx = pd.MultiIndex.from_arrays([m.source, m.orient])
    assert idx.isin(n.index).all(), 'manipulated image without its normal'
    m['c'] = step(m.p.to_numpy() - n.reindex(idx).to_numpy())
    return m[['group', 'source', 'kind', 'level', 'orient', 'c']]
