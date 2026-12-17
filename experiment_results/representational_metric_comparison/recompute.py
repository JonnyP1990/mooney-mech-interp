"""Compare separation loss with category-aligned inversion costs.

Run from the project root. Keeps the existing calibration split and selected
layer fixed; does not replace the primary analysis or its outputs.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from analysis_utils import (prepare_dataframe, per_image_inversion_diffs,
                            clustered_fie_test, clustered_threeway_test)


def main():
    provenance = json.loads((ROOT / 'experiment_results/tables/provenance.json').read_text())
    metadata = Path(provenance['metadata'])
    assert hashlib.sha256(metadata.read_bytes()).hexdigest() == provenance['metadata_sha256']
    df = prepare_dataframe(metadata)
    keep = ~df.is_warped & ~df.is_scrambled
    cal = (keep & df.base_name.isin(provenance['calibration_base_names'])).values
    ana = (keep & df.base_name.isin(provenance['analysis_base_names'])).values
    face = df.is_face_stimulus.values
    gray_upright = (df.condition == 'gray_intact').values
    held = df.loc[ana].copy()
    scr = (~df.is_warped & df.is_scrambled
           & df.base_name.isin(provenance['analysis_base_names'])).values
    held_s = df.loc[scr].copy()
    existing_s = pd.read_csv(ROOT / 'experiment_results/tables/scrambled_fie.csv')
    acts = np.load(provenance['activations'])['activations']
    existing = pd.read_csv(ROOT / 'experiment_results/tables/representational_fie.csv')
    records, costs, paired_costs = [], [], []
    scrambled, scrambled_costs = [], []
    for layer in range(acts.shape[1]):
        x = acts[:, layer, :]
        direction = x[cal & gray_upright & face].mean(0) - x[cal & gray_upright & ~face].mean(0)
        direction /= np.linalg.norm(direction)
        raw = x @ direction
        obj_mean = raw[cal & gray_upright & ~face].mean()
        z = (raw - obj_mean) / (raw[cal & gray_upright & face].mean() - obj_mean)
        held['projection'] = z[ana]
        held['aligned_projection'] = np.where(held.is_face_stimulus, z[ana], -z[ana])
        for name, mask in [('Overall', None), ('Greyscale', ~held.is_mooney),
                           ('Mooney', held.is_mooney)]:
            f, o = per_image_inversion_diffs(held, 'aligned_projection', mask)
            for category, values in [('Faces', f), ('Objects', o)]:
                values = np.asarray(values, dtype=float)
                se = stats.sem(values)
                margin = stats.t.ppf(.975, len(values)-1) * se
                result = stats.ttest_1samp(values, 0)
                costs.append(dict(layer=layer, condition=name, category=category,
                    cost=values.mean(), se=se, ci_low=values.mean()-margin,
                    ci_high=values.mean()+margin, t=result.statistic,
                    p=result.pvalue, df=len(values)-1, n=len(values)))
            for metric, col in [('separation', 'projection'), ('category_aligned', 'aligned_projection')]:
                result = clustered_fie_test(held, col, mask)
                if metric == 'category_aligned':
                    old = existing[(existing.layer == layer) & (existing.condition == name)].iloc[0]
                    for field in ['effect', 'd', 't']:
                        np.testing.assert_allclose(result[field], old[field], rtol=2e-5, atol=1e-7)
                records.append(dict(layer=layer, metric=metric, contrast=name, **result))
        for metric, col in [('separation', 'projection'), ('category_aligned', 'aligned_projection')]:
            records.append(dict(layer=layer, metric=metric, contrast='Amplification',
                                **clustered_threeway_test(held, col)))
        # Scrambled control on the same axis: FIE and category costs by image type.
        held_s['aligned_projection'] = np.where(held_s.is_face_stimulus, z[scr], -z[scr])
        for name, mask in [('Greyscale', ~held_s.is_mooney), ('Mooney', held_s.is_mooney)]:
            result = clustered_fie_test(held_s, 'aligned_projection', mask)
            old = existing_s[(existing_s.layer == layer) & (existing_s.condition == name)].iloc[0]
            for field in ['effect', 'd', 't']:
                np.testing.assert_allclose(result[field], old[field], rtol=2e-5, atol=1e-7)
            scrambled.append(dict(layer=layer, contrast=name, **result))
            f, o = per_image_inversion_diffs(held_s, 'aligned_projection', mask)
            for category, values in [('Faces', f), ('Objects', o)]:
                values = np.asarray(values, dtype=float)
                se = stats.sem(values)
                margin = stats.t.ppf(.975, len(values)-1) * se
                scrambled_costs.append(dict(layer=layer, condition=name, category=category,
                    cost=values.mean(), se=se, ci_low=values.mean()-margin,
                    ci_high=values.mean()+margin, df=len(values)-1, n=len(values)))
        # Mooney cost minus greyscale cost, paired within source image, per category.
        pt = held.pivot_table(index=['base_name', 'is_face_stimulus'],
                              columns=['is_mooney', 'is_flipped'],
                              values='aligned_projection', aggfunc='mean')
        paired = ((pt[(True, False)] - pt[(True, True)])
                  - (pt[(False, False)] - pt[(False, True)])).dropna()
        is_face = paired.index.get_level_values('is_face_stimulus')
        for category, values in [('Faces', paired[is_face].values), ('Objects', paired[~is_face].values)]:
            se = stats.sem(values)
            margin = stats.t.ppf(.975, len(values)-1) * se
            result = stats.ttest_1samp(values, 0)
            paired_costs.append(dict(layer=layer, category=category, effect=values.mean(),
                se=se, ci_low=values.mean()-margin, ci_high=values.mean()+margin,
                t=result.statistic, p=result.pvalue, df=len(values)-1, n=len(values),
                dz=values.mean()/values.std(ddof=1)))
    results = pd.DataFrame(records)
    margin = stats.t.ppf(.975, results['df']) * results.se
    results['ci_low'] = results.effect - margin
    results['ci_high'] = results.effect + margin
    out = Path(__file__).parent
    results.to_csv(out / 'contrasts.csv', index=False)
    costs = pd.DataFrame(costs)
    costs.to_csv(out / 'category_costs.csv', index=False)
    scrambled = pd.DataFrame(scrambled)
    margin = stats.t.ppf(.975, scrambled['df']) * scrambled.se
    scrambled['ci_low'] = scrambled.effect - margin
    scrambled['ci_high'] = scrambled.effect + margin
    scrambled.to_csv(out / 'scrambled_contrasts.csv', index=False)
    pd.DataFrame(scrambled_costs).to_csv(out / 'scrambled_category_costs.csv', index=False)
    paired_costs = pd.DataFrame(paired_costs)
    paired_costs.to_csv(out / 'category_cost_amplification.csv', index=False)
    peak = provenance['peak_fie_layer']
    print('Existing representational FIE contrasts reproduced at every layer.')
    print('Previously selected calibration peak retained:', peak)
    print(results[results.layer == peak].to_string(index=False))
    print(costs[costs.layer == peak].to_string(index=False))
    for contrast in ['Overall', 'Greyscale', 'Mooney', 'Amplification']:
        sub = results[(results.metric == 'category_aligned') & (results.contrast == contrast)]
        print(contrast, 'positive and p<.05/19 layers:',
              sub.loc[(sub.effect > 0) & (sub.p < .05/19), 'layer'].tolist())
    (out / 'provenance.json').write_text(json.dumps(dict(
        source=provenance, selected_layer=peak,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        definition='z = axis position (0 = calibration upright greyscale object mean, 1 = face mean); aligned projection = z for faces, -z for objects; costs upright minus inverted',
        inference='two-sided Welch tests on source-image contrasts; unadjusted CIs and p-values',
        category_cost_amplification='Mooney minus greyscale cost, paired within source image; one-sample t'
    ), indent=2))


if __name__ == '__main__':
    main()
