"""Token-wise restoration of the face-axis component, with full-replacement ceilings.

Run from the project root, after mediation_patch.py:
  python reviewer_checks/mediation_tokenwise.py

mediation_patch.py shifted every image token of an inverted image by the same
amount. Here each token is restored separately. Vertical reflection maps the
token at grid row r, column c of the inverted image to the token at row
15 - r, column c of the upright image (the same image content), so the
upright reference for inverted token i = 16 r + c is token j = 16 (15 - r) + c.

Interventions on the inverted image at one stage s (all on image tokens only):
  axis_tokenwise   h_i += ((h_U[j] - h_i) . d) d    face-axis component of each
                                                    token set to its upright match
  random_tokenwise h_i += ((h_U[j] - h_i) . d) r    same per-token amounts along
                                                    a random orthogonal unit r
  full_mapped      h_i  = h_U[j]                    every image token replaced by
                                                    its content-matched upright token
  full_unmapped    h_i  = h_U[i]                    image tokens replaced by the
                                                    upright run's tokens in place

full_unmapped is the ceiling: it gives the upright image's own image-token
states from stage s on, so whatever it does not recover was already passed to
the text tokens before stage s. At stage 0 it must reproduce the upright run,
which checks the hooks.

Uses the same sources, stages and face directions as mediation_patch.py.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_paligemma as rp
from mediation_patch import STAGES, SEED, load_orig, raw_directions, sample_sources

N_IMG = 256
GRID = 16
FLIP = torch.tensor([(GRID - 1 - i // GRID) * GRID + i % GRID for i in range(N_IMG)])


def layer_hook(model, stage, fn):
    """Apply fn to the image-token block of the hidden state at `stage` (script 08 mapping)."""
    layers = model.language_model.layers
    if stage == 0:
        def pre(module, args, kwargs):
            if args:
                h = args[0].clone()
                h[:, :N_IMG] = fn(h[:, :N_IMG])
                return (h,) + tuple(args[1:]), kwargs
            kwargs = dict(kwargs)
            h = kwargs['hidden_states'].clone()
            h[:, :N_IMG] = fn(h[:, :N_IMG])
            kwargs['hidden_states'] = h
            return args, kwargs
        return layers[0].register_forward_pre_hook(pre, with_kwargs=True)

    def post(module, inp, out):
        h = (out[0] if isinstance(out, tuple) else out).clone()
        h[:, :N_IMG] = fn(h[:, :N_IMG])
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    return layers[stage - 1].register_forward_hook(post)


def p_face(model, processor, inputs, stage=None, fn=None):
    handle = layer_hook(model, stage, fn) if fn is not None else None
    try:
        with torch.no_grad():
            out = model(**inputs)
    finally:
        if handle is not None:
            handle.remove()
    probs = torch.softmax(out.logits[0, -1].float(), -1)
    ids = rp_ids(processor)
    f = sum(probs[ids[t]].item() for t in rp.FACE_TOKENS)
    o = sum(probs[ids[t]].item() for t in rp.OBJECT_TOKENS)
    return f / (f + o)


_IDS = {}


def rp_ids(processor):
    if not _IDS:
        for t in rp.FACE_TOKENS + rp.OBJECT_TOKENS:
            _IDS[t] = processor.tokenizer.encode(t, add_special_tokens=False)[0]
    return _IDS


def main():
    lm, meta = load_orig()
    dirs = raw_directions(lm, meta)
    sources = sample_sources(meta)
    model, processor, _ = rp.load()
    rng = np.random.default_rng(SEED + 1)
    idx = {k: i for i, k in enumerate(meta.key)}
    out_path = HERE / 'outputs/mediation_tokenwise.csv'
    rows = pd.read_csv(out_path).to_dict('records') if out_path.exists() else []
    done = {(r['base_name'], r['image_type']) for r in rows}

    for base in tqdm(sources, desc='sources'):
        face = not base.endswith('.jpg')
        for img in ['gray', 'mooney']:
            if (base, img) in done:
                continue
            inputs = {}
            for tag, cond in [('upright', 'intact'), ('inverted', 'flipped')]:
                k = f'orig/{Path(base).stem}/{img}_{cond}'
                image = Image.open(meta.path[idx[k]]).convert('RGB')
                inp = processor(text=rp.PROMPT, images=image, return_tensors='pt').to(rp.DEVICE)
                inp['pixel_values'] = inp['pixel_values'].to(torch.float16)
                inputs[tag] = inp
            with torch.no_grad():
                up = model(**inputs['upright'], output_hidden_states=True)
            p_up = p_face(model, processor, inputs['upright'])
            p_inv = p_face(model, processor, inputs['inverted'])
            for stage in STAGES:
                hu = up.hidden_states[stage][0, :N_IMG]           # (256, 2048), fp16
                hu_mapped = hu[FLIP.to(hu.device)]
                d = torch.tensor(dirs[stage], dtype=hu.dtype, device=hu.device)
                r = rng.standard_normal(d.shape[0])
                r -= (r @ dirs[stage]) * dirs[stage]
                r = torch.tensor(r / np.linalg.norm(r), dtype=hu.dtype, device=hu.device)

                def axis_fn(h, vec):
                    delta = ((hu_mapped - h[0]) @ d)[:, None]       # per-token shortfall along d
                    return h + (delta * vec)[None]

                res = dict(base_name=base, is_face=face, image_type=img, stage=stage,
                           p_upright=p_up, p_inverted=p_inv)
                res['axis_tokenwise'] = p_face(model, processor, inputs['inverted'], stage,
                                               lambda h: axis_fn(h, d))
                res['random_tokenwise'] = p_face(model, processor, inputs['inverted'], stage,
                                                 lambda h: axis_fn(h, r))
                res['full_mapped'] = p_face(model, processor, inputs['inverted'], stage,
                                            lambda h: hu_mapped[None].expand_as(h).clone())
                res['full_unmapped'] = p_face(model, processor, inputs['inverted'], stage,
                                              lambda h: hu[None].expand_as(h).clone())
                rows.append(res)
            if len(rows) <= len(STAGES):  # first image: hook sanity check
                s0 = rows[-len(STAGES)]
                print(f"check: stage-0 full_unmapped {s0['full_unmapped']:.4f} vs upright {p_up:.4f}")
        pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f'wrote {out_path} ({len(rows)} rows)')


if __name__ == '__main__':
    main()
