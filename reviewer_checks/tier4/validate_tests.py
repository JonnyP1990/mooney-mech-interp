"""Check, before any main run, that the tier-4 test procedure (tier4_results.py)
(a) recovers planted effects end to end from synthetic trial-level data, and
(b) keeps familywise error at or below .05 under the complete null, including
near-ceiling accuracy and ties. Writes outputs/tier4_validation.txt.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tier4_results as T  # noqa: E402


def synth_trials(rng, sep, nf=400, no=200, tie_rate=0.02):
    """Trial-level frame. sep[(group, kind, orient)] = logit separation of the correct answer."""
    rows = []
    for g, n, kinds in [('face', nf, ['thatcher', 'blur']), ('object', no, ['patchrot'])]:
        for i in range(n):
            u = rng.normal(0, 1)  # source difficulty, shared across conditions
            for o in ['up', 'inv']:
                for k in kinds:
                    s = sep[(g, k, o)] + 0.5 * u
                    zl, zr = s + rng.normal(), -s + rng.normal()
                    if rng.random() < tie_rate:
                        zr = zl
                    for side, z in [('left', zl), ('right', zr)]:
                        rows.append(dict(task='afc', group=g, source=f'{g}{i}', kind=k, level=1.0, orient=o,
                                         side=side, p=1 / (1 + np.exp(-z)), mass=1.0))
                if g == 'face':
                    base = rng.normal()
                    rows.append(dict(task='single', group=g, source=f'{g}{i}', kind='normal', level=0.0, orient=o,
                                     side=np.nan, p=1 / (1 + np.exp(-base)), mass=1.0))
                    for k in kinds:
                        z = base + sep[('single', k, o)] + 0.5 * u + rng.normal()
                        rows.append(dict(task='single', group=g, source=f'{g}{i}', kind=k, level=1.0, orient=o,
                                         side=np.nan, p=1 / (1 + np.exp(-z)), mass=1.0))
    return pd.DataFrame(rows)


def family(rng, sep):
    rows = []
    for _ in T.MODELS:
        F, O = T.per_source(synth_trials(rng, sep))
        rows += [T.test(k, x)['p_one_sided'] for k, x in T.contrasts(F, O).values()]
    return T.holm(np.array(rows))


def null_sep(level):
    return {(g, k, o): level for g, k in [('face', 'thatcher'), ('face', 'blur'), ('object', 'patchrot'),
                                          ('single', 'thatcher'), ('single', 'blur')] for o in ['up', 'inv']}


def main(n_null=500):
    rng = np.random.default_rng(1)
    lines = []
    alt = null_sep(2.0)
    alt[('face', 'thatcher', 'inv')] = 0.8
    alt[('single', 'thatcher', 'inv')] = 0.8
    adj = family(rng, alt)
    lines.append(f'planted effect (thatcher inverted separation 0.8 vs 2.0 elsewhere): Holm p = {np.round(adj, 4)}')
    for level in [0.3, 1.5, 3.5]:
        fw = np.mean([(family(rng, null_sep(level)) < 0.05).any() for _ in range(n_null)])
        F, _ = T.per_source(synth_trials(rng, null_sep(level)))
        lines.append(f'complete null, separation {level} (paired acc ~{F.afc_thatcher_up.mean():.2f}): '
                     f'familywise rejection {fw:.3f} over {n_null} simulated studies')
    txt = '\n'.join(lines)
    (HERE / 'outputs').mkdir(exist_ok=True)
    (HERE / 'outputs/tier4_validation.txt').write_text(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 500)
