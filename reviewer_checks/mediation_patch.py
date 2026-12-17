"""Does the natural shift along the face axis carry the behavioural inversion cost?

Run from the project root, after run_paligemma.py has produced runs/orig.npz:
  python reviewer_checks/mediation_patch.py

For each source image and image type, and at each tested stage, the inverted
version is run with its pooled projection onto the face direction moved back
to the upright version's value: alpha = p_upright - p_inverted is added along
the unit face direction to every image token, which shifts the pooled
projection by exactly alpha. The converse moves the upright version to the
inverted version's value. Controls add the same magnitude along a random unit
direction orthogonal to the face direction.

If the face axis carries the inversion cost, restoring inverted faces should
recover a substantial part of the drop in log-odds P(correct), the converse
should reproduce it, and the random controls should do neither. Objects, which
barely move along the axis, give the comparison.

Uses up to 100 faces and 100 objects from the analysis half that were not
used in the paper's steering or knockout experiments (about 100 remain). Hooks come from script 08.
"""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location('steer08', ROOT / '08_activation_steering.py')
steer08 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(steer08)
sys.path.insert(0, str(HERE))
import run_paligemma as rp

STAGES = [0, 3, 5, 7, 9, 13]
N_PER_CATEGORY = 100
SEED = 7


def load_orig():
    z = np.load(HERE / 'runs/orig.npz', allow_pickle=True)
    meta = pd.read_csv(HERE / 'runs/orig_meta.csv')
    assert (meta.key.values == z['keys']).all()
    return z['lm'], meta


def raw_directions(lm, meta):
    cal = (meta.split == 'cal') & (meta.condition == 'gray_intact')
    f = cal & meta.is_face_stimulus
    o = cal & ~meta.is_face_stimulus
    d = lm[f.values].mean(0) - lm[o.values].mean(0)
    return d / np.linalg.norm(d, axis=1, keepdims=True)  # (19, 2048)


def sample_sources(meta):
    res = ROOT / 'experiment_results/holistic_analysis'
    used = set()
    for f in ['steering_layer_sweep_results.csv', 'steering_alpha_sweep_layer_7_results.csv',
              'attention_knockout_results.csv']:
        used |= set(pd.read_csv(res / f).base_name)
    pool = meta[(meta.split == 'ana') & ~meta.base_name.isin(used)].drop_duplicates('base_name')
    rng = np.random.default_rng(SEED)
    out = []
    for face in [True, False]:
        names = sorted(pool[pool.is_face_stimulus == face].base_name)
        out += list(rng.choice(names, min(N_PER_CATEGORY, len(names)), replace=False))
    return out


def main():
    lm, meta = load_orig()
    dirs = raw_directions(lm, meta)
    sources = sample_sources(meta)
    model, processor, _ = rp.load()
    rng = np.random.default_rng(SEED)
    idx = {k: i for i, k in enumerate(meta.key)}
    out_path = HERE / 'outputs/mediation_patch.csv'
    done = pd.read_csv(out_path) if out_path.exists() else pd.DataFrame()
    done_keys = set(zip(done.get('base_name', []), done.get('image_type', []), done.get('stage', [])))
    rows = done.to_dict('records')

    for base in tqdm(sources, desc='sources'):
        face = not base.endswith('.jpg')
        for img in ['gray', 'mooney']:
            ku, ki = f'orig/{Path(base).stem}/{img}_intact', f'orig/{Path(base).stem}/{img}_flipped'
            inputs = {}
            for tag, k in [('upright', ku), ('inverted', ki)]:
                image = Image.open(meta.path[idx[k]]).convert('RGB')
                inp = processor(text=rp.PROMPT, images=image, return_tensors='pt').to(rp.DEVICE)
                inp['pixel_values'] = inp['pixel_values'].to(torch.float16)
                inputs[tag] = inp
            for stage in STAGES:
                if (base, img, stage) in done_keys:
                    continue
                d = dirs[stage]
                pu, pi = lm[idx[ku], stage] @ d, lm[idx[ki], stage] @ d
                alpha = float(pu - pi)
                r = rng.standard_normal(d.shape)
                r -= (r @ d) * d
                r /= np.linalg.norm(r)
                dt = torch.tensor(d, dtype=torch.float32)
                rt = torch.tensor(r, dtype=torch.float32)
                res = dict(base_name=base, is_face=face, image_type=img, stage=stage, alpha=alpha,
                           p_upright=meta.p_face_norm[idx[ku]], p_inverted=meta.p_face_norm[idx[ki]])
                for name, tag, vec, a in [('restore_face_dir', 'inverted', dt, alpha),
                                          ('restore_random', 'inverted', rt, abs(alpha)),
                                          ('impair_face_dir', 'upright', dt, -alpha),
                                          ('impair_random', 'upright', rt, abs(alpha))]:
                    res[name] = steer08.pface_from_inputs(model, processor, inputs[tag], stage, vec, a)
                rows.append(res)
        pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f'wrote {out_path} ({len(rows)} rows)')


if __name__ == '__main__':
    main()
