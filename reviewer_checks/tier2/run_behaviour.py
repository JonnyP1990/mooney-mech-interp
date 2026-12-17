"""Behaviour-only PaliGemma run over a stimulus list (no activations saved).

Usage (from the project root):
  python reviewer_checks/tier2/run_behaviour.py <stimulus_list.csv> <out.csv>

Same model, prompt, precision and answer-token scoring as run_paligemma.py.
Appends to <out.csv> every 500 rows and resumes from it if interrupted.
"""
from pathlib import Path
import sys

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_paligemma as rp


def main(stim_csv, out_csv):
    stim = pd.read_csv(stim_csv)
    assert stim.key.is_unique
    out = Path(out_csv)
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=['key'])
    todo = stim[~stim.key.isin(set(done.key))]
    model, processor, ids = rp.load()
    rows = []
    for i, r in enumerate(tqdm(todo.itertuples(index=False), total=len(todo), mininterval=30)):
        _, _, row = rp.run_one(model, processor, ids, r.path)
        rows.append({**r._asdict(), **row})
        if len(rows) == 500 or i == len(todo) - 1:
            pd.DataFrame(rows).to_csv(out, mode='a', header=not out.exists(), index=False)
            rows = []
    print(f'wrote {out}')


if __name__ == '__main__':
    main(*sys.argv[1:3])
