"""Exploratory additions after the tier-3 results (Astra's review), not preregistered.

- Direct face vs object contrast of the Thatcher inversion cost (AUC), per model.
- Share of P(face) values clipped by the logit, Qwen tier-2 key conditions.
Writes outputs/tier3_extra.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
B = 2000


def cost(d):
    a = []
    for o in ['up', 'inv']:
        x = d[(d.orient == o) & d.kind.isin(['normal', 'thatcher'])]
        a.append(roc_auc_score(x.kind == 'thatcher', x.p))
    return a[0] - a[1]


def main():
    rng = np.random.default_rng(20261015)
    rows = []
    for model in ['paligemma', 'qwen']:
        t = pd.read_csv(HERE / f'runs/{model}_thatcher.csv')
        g = {k: dict(list(t[t.group == k].groupby('source'))) for k in ['face', 'object']}
        est = cost(t[t.group == 'face']) - cost(t[t.group == 'object'])
        bs = []
        for _ in range(B):
            f, o = (pd.concat([g[k][s] for s in rng.choice(list(g[k]), len(g[k]))]) for k in ['face', 'object'])
            bs.append(cost(f) - cost(o))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append(dict(model=model, statistic='Thatcher cost face - object (AUC)', estimate=est, ci_low=lo, ci_high=hi))
    q = pd.read_csv(HERE / 'runs/qwen_tier2.csv')
    q = q[q.condition.isin(['gray_up', 'gray_rot', 'noise90_up', 'noise90_rot', 'mooney_up', 'mooney_rot'])]
    for c, d in q.groupby('condition'):
        rows.append(dict(model='qwen', statistic=f'clipped share {c}', estimate=((d.p < 1e-6) | (d.p > 1 - 1e-6)).mean()))
    out = pd.DataFrame(rows)
    out.to_csv(HERE / 'outputs/tier3_extra.csv', index=False)
    print(out.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
