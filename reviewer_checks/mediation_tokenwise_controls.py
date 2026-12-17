"""Controls for the token-wise restoration in mediation_tokenwise.py.

Run from the project root:  python reviewer_checks/mediation_tokenwise_controls.py

For objects, the token-wise face-axis restoration raised P(face), the opposite
of what restoring their upright values should do. The patch may therefore
push any image towards "face" through the redistribution of face-axis values
across tokens, independently of restoring the right values to the right
tokens. These controls keep the upright image's face-axis values but assign
them to the wrong tokens:

  axis_unmapped  token i gets the face-axis component of upright token i
                 (same grid position, ignoring the reflection)
  axis_shuffled  token i gets the face-axis component of upright token pi(i),
                 for a random permutation pi drawn per image and stage

If face recovery depends on content-matched restoration, axis_tokenwise
(content-matched) should exceed both controls for faces. The P(face) shift for
objects under the controls estimates the category-general push.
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
from mediation_tokenwise import N_IMG, p_face


def main():
    lm, meta = load_orig()
    dirs = raw_directions(lm, meta)
    sources = sample_sources(meta)
    model, processor, _ = rp.load()
    gen = torch.Generator().manual_seed(SEED + 2)
    idx = {k: i for i, k in enumerate(meta.key)}
    out_path = HERE / 'outputs/mediation_tokenwise_controls.csv'
    rows = pd.read_csv(out_path).to_dict('records') if out_path.exists() else []
    done = {(r['base_name'], r['image_type']) for r in rows}

    for base in tqdm(sources, desc='sources'):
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
            for stage in STAGES:
                hu = up.hidden_states[stage][0, :N_IMG]
                d = torch.tensor(dirs[stage], dtype=hu.dtype, device=hu.device)
                perm = torch.randperm(N_IMG, generator=gen).to(hu.device)

                def restore_to(target):
                    def fn(h):
                        delta = ((target - h[0]) @ d)[:, None]
                        return h + (delta * d)[None]
                    return fn

                rows.append(dict(
                    base_name=base, is_face=not base.endswith('.jpg'), image_type=img, stage=stage,
                    axis_unmapped=p_face(model, processor, inputs['inverted'], stage, restore_to(hu)),
                    axis_shuffled=p_face(model, processor, inputs['inverted'], stage, restore_to(hu[perm]))))
        pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f'wrote {out_path} ({len(rows)} rows)')


if __name__ == '__main__':
    main()
