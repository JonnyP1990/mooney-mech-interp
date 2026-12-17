"""Build the run list (outputs/runs.csv): every manifest source x 4 conditions x 5 detection tasks.

Usage:  python followups/detection_task/make_runs.py
"""
import pandas as pd

from det_config import CONDITIONS, MANIFEST, OUT, TASKS, prompt_for
from make_manifest import stim_path


def build_runs(sources):
    rows = []
    for task in TASKS:
        for s in sources.itertuples():
            for cond in CONDITIONS:
                rows.append(dict(key=f'{task}/{s.stem}/{cond}', task=task, prompt=prompt_for(task), stem=s.stem,
                                 category=s.category, split=s.split, condition=cond,
                                 is_target=s.category == task, path=stim_path(s.stem, s.category, cond)))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = build_runs(pd.read_csv(MANIFEST, dtype={'stem': str}))
    runs.to_csv(OUT / 'runs.csv', index=False)
    print(len(runs), 'rows')


if __name__ == '__main__':
    main()
