"""Run PaliGemma over runs.csv: behaviour plus pooled activations, resumable.

Usage (from the project root):
  python followups/symmetric_task/run_symmetric.py --sanity     # reproduce the paper's P(face)
  python followups/symmetric_task/run_symmetric.py [--limit N]  # main run (resumes)

Each chunk in outputs/acts/chunk_XXXX.npz holds keys, behaviour rows (JSON),
lm (n, 19, 2048) and enc (n, 4, 1152) as float16. The chunks are the record;
outputs/behaviour.csv is rebuilt from them after every save, so the two can
never disagree.
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from config import OUT, REF_PROMPT, ROOT, SEED, token_words

sys.path.insert(0, str(ROOT / 'reviewer_checks'))
import run_paligemma as rp  # noqa: E402

ACTS = OUT / 'acts'
CHUNK = 250


def load_model():
    model, processor, _ = rp.load()
    return model, processor, rp


def token_ids(processor, words):
    ids = []
    for w in words:
        enc = processor.tokenizer.encode(w, add_special_tokens=False)
        assert len(enc) == 1, f'{w!r} is not a single token'
        ids.append(enc[0])
    return ids


@torch.no_grad()
def forward(model, processor, path, prompt, pos_ids, neg_ids):
    """Same computation as run_paligemma.run_one, with the prompt and answer tokens as arguments."""
    image = Image.open(path).convert('RGB')
    inputs = processor(text=prompt, images=image, return_tensors='pt').to(rp.DEVICE)
    inputs['pixel_values'] = inputs['pixel_values'].to(torch.float16)
    store = {}
    tower = model.model.vision_tower
    handle = tower.register_forward_hook(rp.encoder_hook(store))
    try:
        out = model(**inputs, output_hidden_states=True)
    finally:
        handle.remove()
    probs = torch.softmax(out.logits[0, -1].float(), -1)
    p, n = probs[pos_ids].sum().item(), probs[neg_ids].sum().item()
    top = torch.topk(probs, 5)
    row = dict(prob_pos_total=p, prob_neg_total=n, mass=p + n, p_pos=p / (p + n),
               top5=' | '.join(f'{processor.tokenizer.decode([i])!r}:{q:.3f}'
                               for q, i in zip(top.values.tolist(), top.indices.tolist())))
    lm = torch.stack([h[0, :256].float().mean(0) for h in out.hidden_states]).cpu().numpy()
    enc_states = store['enc'].hidden_states if getattr(store['enc'], 'hidden_states', None) else None
    if enc_states is None:
        eo = tower(pixel_values=inputs['pixel_values'], output_hidden_states=True)
        enc_states, last = eo.hidden_states, eo.last_hidden_state
    else:
        last = store['enc'].last_hidden_state
    enc = np.stack([(last if l == 27 else enc_states[l])[0].float().mean(0).cpu().numpy()
                    for l in rp.ENCODER_LAYERS])
    return lm, enc, row


def chunk_files():
    return sorted(ACTS.glob('chunk_*.npz'))


def done_keys():
    keys = set()
    for f in chunk_files():
        keys |= set(np.load(f, allow_pickle=False)['keys'].tolist())
    return keys


def consolidate():
    rows = []
    for f in chunk_files():
        rows += json.loads(str(np.load(f, allow_pickle=False)['rows']))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'behaviour.csv', index=False)
    return df


def save_chunk(buf):
    i = len(chunk_files())
    tmp = ACTS / f'chunk_{i:04d}.tmp.npz'
    np.savez(tmp, keys=np.array([r['key'] for r in buf['rows']]), rows=json.dumps(buf['rows']),
             lm=np.stack(buf['lm']).astype(np.float16), enc=np.stack(buf['enc']).astype(np.float16))
    tmp.replace(ACTS / f'chunk_{i:04d}.npz')
    consolidate()


def print_tokens(processor, runs):
    for (run, order), g in runs.groupby(['run', 'order']):
        r = g.iloc[0]
        pos, neg = token_ids(processor, token_words(r.pos_cat)), token_ids(processor, token_words(r.neg_cat))
        print(run, order, repr(r.prompt), 'pos', [processor.tokenizer.decode([i]) for i in pos],
              'neg', [processor.tokenizer.decode([i]) for i in neg], flush=True)


def main_run(limit=None):
    runs = pd.read_csv(OUT / 'runs.csv')
    assert runs.key.is_unique
    ACTS.mkdir(parents=True, exist_ok=True)
    for f in ACTS.glob('*.tmp.npz'):
        f.unlink()  # an interrupted write never became a chunk
    todo = runs[~runs.key.isin(done_keys())]
    if limit:
        todo = todo.iloc[:limit]
    model, processor, _ = load_model()
    print_tokens(processor, runs)
    ids = {c: token_ids(processor, token_words(c)) for c in set(runs.pos_cat) | set(runs.neg_cat)}
    buf = dict(rows=[], lm=[], enc=[])
    for i, r in enumerate(tqdm(todo.itertuples(index=False), total=len(todo), mininterval=30)):
        lm, enc, row = forward(model, processor, r.path, r.prompt, ids[r.pos_cat], ids[r.neg_cat])
        buf['rows'].append({**r._asdict(), **row})
        buf['lm'].append(lm)
        buf['enc'].append(enc)
        if len(buf['rows']) == CHUNK or i == len(todo) - 1:
            save_chunk(buf)
            buf = dict(rows=[], lm=[], enc=[])
    df = consolidate()
    print(f'{len(df)} rows in behaviour.csv; {len(runs) - len(df)} remaining')


def sanity():
    meta = pd.read_csv(ROOT / 'experiment_results/activations_20260212_093919_metadata.csv')
    grey = meta[meta.stim_name.str.startswith('gray.')]
    pick = pd.concat([grey[grey.source_dir == 'faces'].sample(10, random_state=SEED),
                      grey[grey.source_dir != 'faces'].sample(10, random_state=SEED)])
    stored = (pick.prob_face_total / (pick.prob_face_total + pick.prob_object_total)).to_numpy()
    model, processor, _ = load_model()
    pos, neg = token_ids(processor, token_words('face')), token_ids(processor, token_words('object'))
    new = np.array([forward(model, processor, str(ROOT / 'mooney_stimuli' / p), REF_PROMPT, pos, neg)[2]['p_pos']
                    for p in pick.output_path])
    r = np.corrcoef(stored, new)[0, 1]
    print(f'sanity: r = {r:.6f}, max |diff| = {np.abs(stored - new).max():.4f} over {len(new)} images')
    return r


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--sanity', action='store_true')
    ap.add_argument('--limit', type=int)
    a = ap.parse_args()
    if a.sanity:
        sys.exit(0 if sanity() > 0.999 else 1)
    main_run(a.limit)
