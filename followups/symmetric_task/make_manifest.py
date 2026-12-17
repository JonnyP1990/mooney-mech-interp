"""Build the source list (manifest.csv) and the run list (runs.csv).

Run from anywhere:  python followups/symmetric_task/make_manifest.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import (CATEGORIES, CONDITIONS, FACE_PAIRS, N_PER_CATEGORY, OBJECT_PAIRS, OUT, REF_PROMPT,
                    ROOT, SEED, STIM, prompt_for, run_name)


def paper_stems():
    prov = json.loads((ROOT / 'experiment_results/tables/provenance.json').read_text())
    return {Path(b).stem for b in prov['calibration_base_names'] + prov['analysis_base_names']}


def build_sources():
    dirs = sorted(d.name for d in STIM.iterdir() if d.is_dir())
    rows = []
    for i, (cat, (prefix, _)) in enumerate(CATEGORIES.items()):
        if cat == 'face':
            pool = sorted(set(d for d in dirs if d[0].isdigit()) - paper_stems())
            stems = sorted(np.random.default_rng(SEED).choice(pool, N_PER_CATEGORY, replace=False))
        else:
            stems = [d for d in dirs if d.rsplit('_', 1)[0] == prefix]
            assert len(stems) == N_PER_CATEGORY, (cat, len(stems))
        order = np.array(sorted(stems))
        np.random.default_rng(SEED + i).shuffle(order)
        cal = set(order[:N_PER_CATEGORY // 2])
        rows += [dict(stem=s, category=cat, split='cal' if s in cal else 'ana') for s in sorted(stems)]
    return pd.DataFrame(rows)


def stim_path(stem, category, condition):
    ext = '.png' if category == 'face' else '.jpg'
    return str(STIM / stem / f'{CONDITIONS[condition]}{ext}')


def build_runs(sources):
    runs = []
    for a, b in FACE_PAIRS + OBJECT_PAIRS:
        for order, (x, y) in enumerate([(a, b), (b, a)]):
            runs.append((run_name(a, b), order, prompt_for(x, y), a, b, [a, b]))
    runs.append(('ref', 0, REF_PROMPT, 'face', 'object', list(CATEGORIES)))
    rows = []
    for run, order, prompt, pos, neg, cats in runs:
        for s in sources[sources.category.isin(cats)].itertuples():
            for cond in CONDITIONS:
                rows.append(dict(key=f'{run}/{order}/{s.stem}/{cond}', run=run, order=order, prompt=prompt,
                                 pos_cat=pos, neg_cat=neg, stem=s.stem, category=s.category, split=s.split,
                                 condition=cond, path=stim_path(s.stem, s.category, cond)))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = build_sources()
    runs = build_runs(sources)
    sources.to_csv(OUT / 'manifest.csv', index=False)
    runs.to_csv(OUT / 'runs.csv', index=False)
    print(len(sources), 'sources;', len(runs), 'rows')
    print(runs.groupby('run').size().to_string())


if __name__ == '__main__':
    main()
