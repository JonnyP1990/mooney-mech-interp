"""Reviewer checks: answer-probability mass, and FIE vs separation loss.

Run from the project root:  python reviewer_checks/check_scoring_and_separation.py

1. Answer mass. P(face) is renormalised over the six face/object answer tokens.
   Report how much of the full next-token distribution those tokens carry,
   so a reader can see whether the renormalisation hides low answer mass.

2. FIE vs separation loss. With per-image costs C_F (faces moving towards the
   object end) and C_O (objects moving towards the face end):
       FIE             = C_F - C_O
       separation loss = C_F + C_O
   A common shift of every stimulus towards "object" raises the FIE but leaves
   separation unchanged, so the two are reported side by side. Their difference
   is -2 C_O. Behaviour is computed here from the metadata; representations
   are read from representational_metric_comparison/contrasts.csv, which
   already holds both metrics (separation = C_F + C_O, category_aligned = FIE).
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis_utils import prepare_dataframe, clustered_fie_test, clustered_threeway_test

OUT = Path(__file__).resolve().parent / 'outputs'


def load_analysis_rows():
    prov = json.loads((ROOT / 'experiment_results/tables/provenance.json').read_text())
    df = prepare_dataframe(ROOT / 'experiment_results/activations_20260212_093919_metadata.csv')
    df = df[~df.is_warped & df.base_name.isin(prov['analysis_base_names'])].copy()
    df['answer_mass'] = df.prob_face_total + df.prob_object_total
    p = df.p_face_norm.clip(1e-9, 1 - 1e-9)
    df['p_face_logit'] = np.log(p) - np.log1p(-p)
    df['p_correct_logit_c'] = np.where(df.is_face_stimulus, df.p_face_logit, -df.p_face_logit)
    return df


def answer_mass(df):
    g = df.groupby(['condition', 'is_face_stimulus']).answer_mass
    out = pd.DataFrame({'median': g.median(), 'p05': g.quantile(.05), 'min': g.min(),
                        'frac_below_0.5': g.apply(lambda s: (s < .5).mean())})
    return out.reset_index()


def behaviour_fie_vs_separation(df):
    """FIE uses P(correct); separation loss uses raw P(face). See module docstring."""
    rows = []
    for scale, aligned, raw in [('probability', 'p_correct', 'p_face_norm'),
                                ('log-odds', 'p_correct_logit_c', 'p_face_logit')]:
        for scrambled in [False, True]:
            sub = df[df.is_scrambled == scrambled]
            for name, mask in [('Greyscale', ~sub.is_mooney), ('Mooney', sub.is_mooney)]:
                fie = clustered_fie_test(sub, aligned, mask)
                sep = clustered_fie_test(sub, raw, mask)
                rows.append(dict(scale=scale, scrambled=scrambled, contrast=name,
                                 fie=fie['effect'], fie_p=fie['p'],
                                 separation_loss=sep['effect'], sep_p=sep['p'],
                                 object_cost=(fie['effect'] - sep['effect']) / -2))
            fie = clustered_threeway_test(sub, aligned)
            sep = clustered_threeway_test(sub, raw)
            rows.append(dict(scale=scale, scrambled=scrambled, contrast='Amplification',
                             fie=fie['effect'], fie_p=fie['p'],
                             separation_loss=sep['effect'], sep_p=sep['p'],
                             object_cost=np.nan))
    return pd.DataFrame(rows)


def representation_fie_vs_separation():
    c = pd.read_csv(ROOT / 'experiment_results/representational_metric_comparison/contrasts.csv')
    wide = c.pivot_table(index=['contrast', 'layer'], columns='metric',
                         values=['effect', 'p']).reset_index()
    wide.columns = ['contrast', 'layer', 'fie', 'separation_loss', 'fie_p', 'sep_p']
    n_layers = wide.layer.nunique()
    for col in ['fie_p', 'sep_p']:
        wide[col + '_bonf'] = (wide[col] * n_layers).clip(upper=1)
    wide['ratio_sep_to_fie'] = wide.separation_loss / wide.fie
    return wide


def main():
    OUT.mkdir(exist_ok=True)
    df = load_analysis_rows()
    pd.set_option('display.width', 200, 'display.max_rows', 200)

    mass = answer_mass(df)
    mass.to_csv(OUT / 'answer_mass.csv', index=False)
    print('== Answer mass: P(six face/object tokens) in the full next-token distribution')
    print(mass.round(3).to_string(index=False))

    beh = behaviour_fie_vs_separation(df)
    beh.to_csv(OUT / 'behaviour_fie_vs_separation.csv', index=False)
    print('\n== Behaviour: FIE (C_F - C_O) vs separation loss (C_F + C_O)')
    print(beh.round(4).to_string(index=False))

    rep = representation_fie_vs_separation()
    rep.to_csv(OUT / 'representation_fie_vs_separation.csv', index=False)
    print('\n== Representations: FIE vs separation loss by layer (Bonferroni over 19)')
    print(rep.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
