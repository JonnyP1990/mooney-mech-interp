"""End-to-end test of the tier-4 pipeline on synthetic scores, run before any model data.

Builds, in a temporary directory: synthetic calibration runs for both models from
the real calibration manifest, calibration files (calibrate.py), the real main
manifests and stimuli (make_stimuli_tier4.build), synthetic main runs with a planted
effect, and then runs tier4_results.main on them. Also checks degenerate cases of
tier4_results.test and that corrupted runs are rejected.
  python reviewer_checks/tier4/test_e2e.py <tmpdir>
"""
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import calibrate  # noqa: E402
import make_stimuli_tier4 as ms  # noqa: E402
import paired  # noqa: E402
import tier4_results as T  # noqa: E402


def score(m, rng, sep):
    def z(r):
        lvl = float(r.level) if pd.notna(r.level) and r.level != '' else 0.0
        s = sep(r, lvl)
        if r.task == 'afc':
            return (s if r.side == 'left' else -s) + rng.normal()
        return s + rng.normal()
    out = m.copy()
    out['p'] = 1 / (1 + np.exp(-out.apply(z, axis=1)))
    out['mass'] = 0.9
    return out


def sep_cal(r, lvl):
    return {'thatcher': 2.0, 'blur': 0.6 * lvl, 'patchrot': 1.3 * lvl, 'normal': 0.0}[r.kind]


def sep_main(r, lvl):
    inv = r.orient == 'inv'
    if r.kind == 'thatcher':
        return 0.8 if inv else 2.0
    if r.kind == 'blur':
        return 0.6 * lvl * (0.8 if inv else 1.0)
    if r.kind == 'patchrot':
        return 1.3 * lvl * (0.95 if inv else 1.0)
    return 0.0


def main(tmp):
    tmp = Path(tmp)
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / 'runs').mkdir(parents=True)
    shutil.copy(HERE / 'manifest_calibration.csv', tmp)
    rng = np.random.default_rng(7)
    calibrate.HERE = tmp
    ms.OUT = tmp / 'stimuli'
    cal_man = pd.read_csv(tmp / 'manifest_calibration.csv', dtype={'source': str})
    for m in T.MODELS:
        score(cal_man, rng, sep_cal).to_csv(tmp / f'runs/{m}_calibration.csv', index=False)
        calibrate.main(m)
        import json
        levels = json.loads((tmp / f'calibration_{m}.json').read_text())
        assert levels['final']
        df = ms.build('main', levels)
        df['key'] = df.key.str.replace('T4/main/', f'T4/main_{m}/')
        df.to_csv(tmp / f'manifest_main_{m}.csv', index=False)
        man = pd.read_csv(tmp / f'manifest_main_{m}.csv', dtype={'source': str})
        score(man, rng, sep_main).to_csv(tmp / f'runs/{m}_main.csv', index=False)
    T.main(base=tmp)
    C = pd.read_csv(tmp / 'outputs/tier4_confirmatory.csv')
    assert len(C) == 8 and (C.decision == 'SUPPORTED').sum() >= 6, C
    # degenerate cases
    t = T.test('one', np.zeros(400))
    assert t['p_one_sided'] == 1.0 and t['ci95_low'] == 0
    t = T.test('two', (np.ones(400), np.ones(200)))
    assert t['p_one_sided'] == 1.0 and np.isfinite(t['ci90_low'])
    t = T.test('two', (np.ones(400), np.zeros(200)))
    assert t['p_one_sided'] == 0.0
    t = T.test('one', np.r_[np.zeros(399), 1.0])
    assert np.isfinite(t['p_one_sided'])
    # corrupted runs must fail
    m = T.MODELS[0]
    run = pd.read_csv(tmp / f'runs/{m}_main.csv', dtype={'source': str})
    for name, bad in [('dropped row', run.iloc[1:]), ('duplicate', pd.concat([run, run.iloc[:1]])),
                      ('wrong side', run.assign(side=np.where(run.index == 0, 'right', run.side))),
                      ('wrong level', run.assign(level=np.where(run.kind == 'blur', 99, run.level)))]:
        p = tmp / 'runs/bad.csv'
        bad.to_csv(p, index=False)
        try:
            paired.afc(paired.load(p, tmp / f'manifest_main_{m}.csv'))
        except AssertionError:
            print('rejected as expected:', name)
        else:
            raise SystemExit(f'corrupted run accepted: {name}')
    print('E2E OK')
    print(C[['model', 'test', 'estimate', 'p_holm', 'decision']].round(4).to_string(index=False))


if __name__ == '__main__':
    main(sys.argv[1])
