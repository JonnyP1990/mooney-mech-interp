"""Run PaliGemma on the detection run list: behaviour plus pooled activations, resumable.

Usage (from the project root):
  python followups/detection_task/run_detection.py --precheck   # pre-freeze: answer mass only
  python followups/detection_task/run_detection.py              # main run (needs FROZEN.txt; resumes)

Chunks in outputs/acts/chunk_XXXX.npz hold keys, rows (JSON), lm (n, 19, 2048) and enc (n, 4, 1152) as
float16; outputs/behaviour.csv is rebuilt from them after every chunk.
"""
import argparse
import json

import numpy as np
import pandas as pd
from tqdm import tqdm

from det_config import HERE, MANIFEST, NO, OUT, ROOT, TASKS, YES, prompt_for
from make_manifest import paper_stems, stim_path

ACTS = OUT / 'acts'
CHUNK = 250
PRECHECK_SEED = 20261204


def todo(runs, done):
    return runs[~runs.key.isin(done)]


def _chunks():
    return sorted(ACTS.glob('chunk_*.npz'))


def _consolidate():
    rows = []
    for f in _chunks():
        rows += json.loads(str(np.load(f)['rows']))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'behaviour.csv', index=False)
    return df


def _model():
    from run_symmetric import load_model, token_ids
    model, processor, _ = load_model()
    return model, processor, token_ids(processor, YES), token_ids(processor, NO)


def precheck():
    """Answer mass and top-5 tokens for 10 unused faces + sofas_000-009, gray_up, all five prompts."""
    from run_symmetric import forward
    used = set(pd.read_csv(MANIFEST, dtype={'stem': str}).stem) | paper_stems()
    faces = sorted(d.name for d in (ROOT / 'mooney_stimuli').iterdir() if d.name[0].isdigit() and d.name not in used)
    faces = sorted(np.random.default_rng(PRECHECK_SEED).choice(faces, 10, replace=False))
    items = [(s, 'face') for s in faces] + [(f'sofas_{i:03d}', 'sofa') for i in range(10)]
    model, processor, yes, no = _model()
    rows = []
    for task in TASKS:
        for stem, cat in items:
            _, _, row = forward(model, processor, stim_path(stem, cat, 'gray_up'), prompt_for(task), yes, no)
            rows.append(dict(key=f'{task}/{stem}', task=task, stem=stem, mass=row['mass'], top5=row['top5']))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / 'precheck.csv', index=False)
    print(out.groupby('task').mass.mean().round(3).to_string())


def main_run():
    if not (HERE / 'FROZEN.txt').exists():
        raise SystemExit('FROZEN.txt missing: run freeze.py before the main run')
    from run_symmetric import forward
    runs = pd.read_csv(OUT / 'runs.csv', dtype={'stem': str})
    ACTS.mkdir(parents=True, exist_ok=True)
    for f in ACTS.glob('*.tmp.npz'):
        f.unlink()   # an interrupted write never became a chunk
    done = set()
    for f in _chunks():
        done |= set(np.load(f)['keys'].tolist())
    left = todo(runs, done)
    model, processor, yes, no = _model()
    buf = dict(rows=[], lm=[], enc=[])
    for i, r in enumerate(tqdm(left.itertuples(index=False), total=len(left), mininterval=30)):
        lm, enc, row = forward(model, processor, r.path, r.prompt, yes, no)
        buf['rows'].append({**r._asdict(), **row})
        buf['lm'].append(lm)
        buf['enc'].append(enc)
        if len(buf['rows']) == CHUNK or i == len(left) - 1:
            k = len(_chunks())
            tmp = ACTS / f'chunk_{k:04d}.tmp.npz'
            np.savez(tmp, keys=np.array([x['key'] for x in buf['rows']]), rows=json.dumps(buf['rows']),
                     lm=np.stack(buf['lm']).astype(np.float16), enc=np.stack(buf['enc']).astype(np.float16))
            tmp.replace(ACTS / f'chunk_{k:04d}.npz')
            _consolidate()
            buf = dict(rows=[], lm=[], enc=[])
    df = _consolidate()
    print(f'{len(df)} rows in behaviour.csv; {len(runs) - len(df)} remaining')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--precheck', action='store_true')
    a = ap.parse_args()
    precheck() if a.precheck else main_run()
