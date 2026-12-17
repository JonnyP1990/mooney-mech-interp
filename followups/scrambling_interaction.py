"""Does scrambling reduce Mooney amplification? Run from the repository root."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis_utils import load_activations, welch_test
from paper_inputs import check_text_hash, local_input


def interaction(frame, scores):
    """Scores increase towards the correct category. Pair all eight versions."""
    data = frame.assign(score=np.asarray(scores, dtype=float))
    wide = data.pivot(index=['base_name', 'is_face_stimulus'],
                      columns=['is_scrambled', 'is_mooney', 'is_flipped'], values='score')
    if wide.shape[1] != 8 or wide.isna().any().any():
        raise ValueError('Expected all eight versions of every source image')
    faces = wide.index.get_level_values('is_face_stimulus')

    def amplification(scrambled):
        mooney = wide[scrambled, True, False] - wide[scrambled, True, True]
        gray = wide[scrambled, False, False] - wide[scrambled, False, True]
        return mooney - gray

    intact, scrambled = amplification(False), amplification(True)
    reduction = intact - scrambled
    result = welch_test(reduction[faces], reduction[~faces])
    half = t.ppf(.975, result['df']) * result['se']
    return dict(intact=intact[faces].mean() - intact[~faces].mean(),
                scrambled=scrambled[faces].mean() - scrambled[~faces].mean(),
                lower=result['effect'] - half, upper=result['effect'] + half, **result)


def main():
    folder = ROOT / 'experiment_results'
    provenance = json.loads((folder / 'tables/provenance.json').read_text())
    archive = local_input(folder, provenance['activations'])
    check_text_hash(archive.with_name(archive.stem + '_metadata.csv'), provenance['metadata_sha256'])
    acts, df, _ = load_activations(archive)
    held = ~df.is_warped & df.base_name.isin(provenance['analysis_base_names'])
    cal = df.condition.eq('gray_intact') & df.base_name.isin(provenance['calibration_base_names'])
    face = df.is_face_stimulus
    data = df.loc[held]
    sign = np.where(face[held], 1, -1)
    rows = {name: interaction(data, scores) for name, scores in
            [('probability', data.p_correct), ('log_odds', data.p_correct_logit)]}
    for stage in range(acts.shape[1]):
        x = acts[:, stage, :]
        direction = x[cal & face].mean(0) - x[cal & ~face].mean(0)
        direction /= np.linalg.norm(direction)
        projection = x @ direction
        gap = projection[cal & face].mean() - projection[cal & ~face].mean()
        # A constant offset cancels within each upright-inverted pair.
        row = interaction(data, sign * projection[held] / gap)
        row['p_bonf'] = min(1., row['p'] * acts.shape[1])
        rows[stage] = row
    print(pd.DataFrame.from_dict(rows, orient='index').to_string())


if __name__ == '__main__':
    main()
