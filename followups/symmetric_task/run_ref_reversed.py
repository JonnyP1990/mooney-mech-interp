"""EXPLORATORY (2026-12-04, after the frozen analysis): reference run with the answer order reversed.

Same 500 sources x 4 conditions as the 'ref' run in runs.csv, prompt "Is this an OBJECT or FACE?".
Scoring is unchanged (p_pos = P(face tokens) / (P(face) + P(object))). Writes to outputs/ref_reversed/,
leaving the frozen outputs alone. Resumable by chunk.

Usage (from this folder):  python run_ref_reversed.py
"""
import json

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import OUT, token_words
from run_symmetric import forward, load_model, token_ids

PROMPT = '<image>Is this an OBJECT or FACE?'
DIR = OUT / 'ref_reversed'
CHUNK = 250


def chunks():
    return sorted(DIR.glob('chunk_*.npz'))


def consolidate():
    rows = []
    for f in chunks():
        rows += json.loads(str(np.load(f)['rows']))
    df = pd.DataFrame(rows)
    df.to_csv(DIR / 'behaviour.csv', index=False)
    return df


def main():
    DIR.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(OUT / 'runs.csv')
    todo = runs[runs.run == 'ref'].copy()
    todo['run'], todo['prompt'] = 'refrev', PROMPT
    todo['key'] = todo.key.str.replace('ref/', 'refrev/', n=1, regex=False)
    done = set()
    for f in chunks():
        done |= set(np.load(f)['keys'].tolist())
    todo = todo[~todo.key.isin(done)]
    print(f'{len(todo)} passes to run')
    model, processor, _ = load_model()
    pos, neg = token_ids(processor, token_words('face')), token_ids(processor, token_words('object'))
    buf = dict(rows=[], lm=[], enc=[])
    for i, r in enumerate(tqdm(todo.itertuples(index=False), total=len(todo), mininterval=30)):
        lm, enc, row = forward(model, processor, r.path, PROMPT, pos, neg)
        buf['rows'].append({**r._asdict(), **row})
        buf['lm'].append(lm)
        buf['enc'].append(enc)
        if len(buf['rows']) == CHUNK or i == len(todo) - 1:
            k = len(chunks())
            np.savez(DIR / f'chunk_{k:04d}.npz', keys=np.array([x['key'] for x in buf['rows']]),
                     rows=json.dumps(buf['rows']), lm=np.stack(buf['lm']).astype(np.float16),
                     enc=np.stack(buf['enc']).astype(np.float16))
            consolidate()
            buf = dict(rows=[], lm=[], enc=[])
    print(f'{len(consolidate())} rows')


if __name__ == '__main__':
    main()
