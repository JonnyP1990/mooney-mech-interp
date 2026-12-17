"""Run PaliGemma on a stimulus list and save behaviour plus pooled activations.

Usage (from the project root):
  python reviewer_checks/run_paligemma.py <stimulus_list.csv> <output_stem>

The stimulus list needs columns `key` (unique row id) and `path` (image file);
any other columns are copied into the output metadata. Matches script 05:
same model, prompt, half precision, eager attention and answer tokens.

Saves <output_stem>.npz with
  lm       (n, 19, 2048)  mean over the 256 image tokens, LM stages 0-18
  encoder  (n, 4, 1152)   mean over tokens at SigLIP blocks 0, 9, 18, 27
                          (27 = post-layernorm output fed to the projector)
and <output_stem>_meta.csv with per-token answer probabilities, the
normalised P(face), the total answer mass and the five most likely tokens.
Resumes from <output_stem>.partial.npz if interrupted.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
MODEL_ID = 'google/paligemma-3b-mix-224'
PROMPT = '<image>Is this a FACE or OBJECT?'
FACE_TOKENS, OBJECT_TOKENS = ['face', 'FACE', 'Face'], ['object', 'OBJECT', 'Object']
ENCODER_LAYERS = [0, 9, 18, 27]
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
SAVE_EVERY = 250


def load():
    from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor
    processor = PaliGemmaProcessor.from_pretrained(MODEL_ID)
    model = PaliGemmaForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=torch.float16, attn_implementation='eager').to(DEVICE).eval()
    ids = {}
    for t in FACE_TOKENS + OBJECT_TOKENS:
        enc = processor.tokenizer.encode(t, add_special_tokens=False)
        assert len(enc) == 1, f'{t!r} is not a single token'
        ids[t] = enc[0]
    return model, processor, ids


def encoder_hook(store):
    def hook(_module, _inp, out):
        store['enc'] = out
    return hook


@torch.no_grad()
def run_one(model, processor, ids, path):
    image = Image.open(path).convert('RGB')
    inputs = processor(text=PROMPT, images=image, return_tensors='pt').to(DEVICE)
    inputs['pixel_values'] = inputs['pixel_values'].to(torch.float16)
    store = {}
    tower = model.model.vision_tower
    handle = tower.register_forward_hook(encoder_hook(store))
    try:
        out = model(**inputs, output_hidden_states=True)
    finally:
        handle.remove()
    probs = torch.softmax(out.logits[0, -1].float(), -1)
    row = {f'prob_{t}': probs[i].item() for t, i in ids.items()}
    pf = sum(row[f'prob_{t}'] for t in FACE_TOKENS)
    po = sum(row[f'prob_{t}'] for t in OBJECT_TOKENS)
    row.update(prob_face_total=pf, prob_object_total=po, answer_mass=pf + po, p_face_norm=pf / (pf + po))
    top = torch.topk(probs, 5)
    row['top5'] = ' | '.join(f'{processor.tokenizer.decode([i])!r}:{p:.3f}'
                            for p, i in zip(top.values.tolist(), top.indices.tolist()))
    n_img = 256
    lm = torch.stack([h[0, :n_img].float().mean(0) for h in out.hidden_states]).cpu().numpy()
    enc_states = store['enc'].hidden_states if getattr(store['enc'], 'hidden_states', None) else None
    if enc_states is None:  # tower called without hidden states: rerun it directly
        eo = tower(pixel_values=inputs['pixel_values'], output_hidden_states=True)
        enc_states, last = eo.hidden_states, eo.last_hidden_state
    else:
        last = store['enc'].last_hidden_state
    enc = np.stack([(last if l == 27 else enc_states[l])[0].float().mean(0).cpu().numpy()
                    for l in ENCODER_LAYERS])
    return lm, enc, row


def main(stim_csv, stem):
    stim = pd.read_csv(stim_csv)
    assert stim.key.is_unique
    stem = Path(stem)
    partial = stem.with_suffix('.partial.npz')
    done_lm, done_enc, done_rows = [], [], []
    if partial.exists():
        z = np.load(partial, allow_pickle=True)
        done_lm, done_enc = list(z['lm']), list(z['enc'])
        done_rows = list(pd.read_json(str(z['rows'])).to_dict('records'))
        print(f'resuming after {len(done_rows)} rows')
    model, processor, ids = load()
    todo = stim.iloc[len(done_rows):]

    def save(final=False):
        rows = pd.DataFrame(done_rows)
        if final:
            np.savez_compressed(stem.with_suffix('.npz'), lm=np.stack(done_lm).astype(np.float32),
                                enc=np.stack(done_enc).astype(np.float32), keys=rows.key.values)
            rows.to_csv(f'{stem}_meta.csv', index=False)
            partial.unlink(missing_ok=True)
        else:
            np.savez(partial, lm=np.stack(done_lm), enc=np.stack(done_enc), rows=rows.to_json())

    for i, r in enumerate(tqdm(todo.itertuples(index=False), total=len(todo), desc=stem.name)):
        lm, enc, row = run_one(model, processor, ids, r.path)
        done_lm.append(lm)
        done_enc.append(enc)
        done_rows.append({**r._asdict(), **row})
        if (i + 1) % SAVE_EVERY == 0:
            save()
    save(final=True)
    print(f'wrote {stem}.npz and {stem}_meta.csv ({len(done_rows)} rows)')


if __name__ == '__main__':
    main(*sys.argv[1:3])
