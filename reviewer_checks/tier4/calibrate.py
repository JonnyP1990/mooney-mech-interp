"""Choose the per-model control levels from the calibration run (rule in PREDICTIONS.md v2).

  python reviewer_checks/tier4/calibrate.py <model>
Step 1 uses runs/<model>_calibration.csv (base grid). If any chosen level misses its
target by more than 0.05, the extension is required: calibration_<model>.json is
written with final = false, and after runs/<model>_calibration_ext.csv exists,
rerunning this script repeats the choice over the full grid and sets final = true.
An extension run that was not triggered is an error. make_stimuli_tier4.py main
refuses a calibration that is not final.
"""
import json
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paired  # noqa: E402

TOL = 0.05


def pick(target, cands):
    lvl = min(sorted(cands), key=lambda k: abs(cands[k] - target))
    return lvl, cands[lvl]


def choose(r):
    a, s = paired.afc(r), paired.single(r)
    fa = a[a.group == 'face']
    t_afc = fa[fa.kind == 'thatcher'].c.mean()
    t_one = s[s.kind == 'thatcher'].c.mean()
    grids = {'afc_blur_sigma': (t_afc, fa[fa.kind == 'blur'].groupby('level').c.mean().to_dict()),
             'single_blur_sigma': (t_one, s[s.kind == 'blur'].groupby('level').c.mean().to_dict()),
             'object_k': (t_afc, a[a.group == 'object'].groupby('level').c.mean().to_dict())}
    out = {'n_faces': int(fa.source.nunique()), 'n_objects': int(a[a.group == 'object'].source.nunique()),
           'target_afc_thatcher': t_afc, 'target_single_thatcher': t_one,
           'ceiling_afc': bool(t_afc > 0.97), 'ceiling_single': bool(t_one > 0.97)}
    miss = False
    for name, (target, cands) in grids.items():
        lvl, v = pick(target, cands)
        out[name] = float(lvl)
        out[name + '_value'] = v
        out[name + '_within_tol'] = bool(abs(v - target) <= TOL)
        out[name + '_grid'] = {str(k): v for k, v in cands.items()}
        miss |= abs(v - target) > TOL
    return out, miss


def main(model):
    base = paired.load(HERE / f'runs/{model}_calibration.csv', HERE / 'manifest_calibration.csv')
    out, triggered = choose(base)
    ext = HERE / f'runs/{model}_calibration_ext.csv'
    out['extension_triggered'] = bool(triggered)
    if not triggered:
        assert not ext.exists(), 'extension run present but the extension rule did not fire'
        out['final'] = True
    elif ext.exists():
        full = pd.concat([base, paired.load(ext, HERE / 'manifest_calibration_ext.csv')])
        out_full, _ = choose(full)
        out = out_full | {'extension_triggered': True, 'base_grid_choice': out, 'final': True}
    else:
        out['final'] = False
        print('extension rule fires: build calibration_ext stimuli, run them, then rerun this script')
    (HERE / f'calibration_{model}.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
