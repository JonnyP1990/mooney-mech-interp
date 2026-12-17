"""Build the tier-3 stimuli and manifests (see PREDICTIONS.md).

Run from the project root:  python reviewer_checks/tier3/make_stimuli_tier3.py

Writes reviewer_checks/tier3/stimuli/ and these manifests (columns key,
experiment, path, prompt, plus design columns):
  manifest_thatcher.csv   T3a faces and object control
  manifest_identity.csv   T3b pairs (upright, tile-rotated, layout check)
  manifest_prompts.csv    T3c tier-2 stimuli under four prompts
  manifest_qwen_gate.csv  tier-1 calibration Mooney images for the Qwen gate
"""
import io
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image
from sklearn.datasets import fetch_lfw_pairs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from thatcher import thatcherise, blur_regions

OUT = HERE / 'stimuli'
SEED = 20261015
BLUR_SIGMA = 2


def save(arr, rel):
    p = OUT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(p)
    return str(p)


def rot(a):
    return a[::-1, ::-1].copy()


def thatcher_rows(rng):
    rows = []
    qc = pd.read_csv(HERE / 'thatcher_qc.csv', dtype={'stem': str})
    for s in qc[qc.included].stem:
        g = np.asarray(Image.open(ROOT / f'mooney_stimuli/{s}/gray.png').convert('L'))
        for kind, a in [('normal', g), ('thatcher', thatcherise(g)), ('blur', blur_regions(g, BLUR_SIGMA))]:
            for orient, b in [('up', a), ('inv', rot(a))]:
                rows.append(dict(key=f'T3a/F/{s}/{kind}_{orient}', experiment='T3a', group='face', source=s,
                                 kind=kind, orient=orient, prompt='face_distorted',
                                 path=save(b, f'T3a/F/{s}/{kind}_{orient}.png')))
    prov = json.loads((ROOT / 'experiment_results/tables/provenance.json').read_text())
    used = {Path(b).stem for b in prov['calibration_base_names'] + prov['analysis_base_names']}
    used |= set(pd.read_csv(ROOT / 'reviewer_checks/tier2/stimuli/stimulus_list.csv', dtype={'stem': str}).stem)
    objs = pd.DataFrame({'stem': sorted(d.name for d in (ROOT / 'mooney_stimuli').iterdir()
                                        if d.is_dir() and not d.name[0].isdigit() and d.name not in used)})
    objs['category'] = objs.stem.str.rsplit('_', n=1).str[0]
    pick = pd.concat([g.sample(4, random_state=SEED) for _, g in objs.groupby('category')])
    for r in pick.itertuples():
        g = np.asarray(Image.open(ROOT / f'mooney_stimuli/{r.stem}/gray.jpg').convert('L'))
        assert g.shape == (256, 256)
        for kind, a in [('normal', g), ('thatcher', thatcherise(g))]:
            for orient, b in [('up', a), ('inv', rot(a))]:
                rows.append(dict(key=f'T3a/O/{r.stem}/{kind}_{orient}', experiment='T3a', group='object',
                                 source=r.stem, kind=kind, orient=orient, prompt='image_distorted',
                                 path=save(b, f'T3a/O/{r.stem}/{kind}_{orient}.png')))
    return rows


def tile(a, mode):
    """Square 112x112 greyscale tile: letterbox with mean luminance, or centre crop."""
    if a.dtype != np.uint8:
        a = np.clip(a * 255 if a.max() <= 1 else a, 0, 255).astype(np.uint8)
    h, w = a.shape
    if mode == 'crop':
        s = min(h, w)
        a = a[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    else:
        s = max(h, w)
        c = np.full((s, s), int(round(a.mean())), np.uint8)
        c[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = a
        a = c
    return np.asarray(Image.fromarray(a).resize((112, 112), Image.LANCZOS))


def composite(x, y):
    c = np.full((224, 224), 128, np.uint8)
    c[56:168, :112], c[56:168, 112:] = x, y
    return c


def build_pairs(labels, rng, n_each=500):
    """500 same-class and 500 different-class pairs; no image used twice."""
    free = np.ones(len(labels), bool)
    pairs = []
    classes = np.unique(labels)
    while sum(p[2] for p in pairs) < n_each:
        c = rng.choice(classes)
        idx = np.where((labels == c) & free)[0]
        if len(idx) < 2:
            continue
        i, j = rng.choice(idx, 2, replace=False)
        free[[i, j]] = False
        pairs.append((i, j, 1))
    while len(pairs) < 2 * n_each:
        i, j = rng.choice(np.where(free)[0], 2, replace=False)
        if labels[i] == labels[j]:
            continue
        free[[i, j]] = False
        pairs.append((i, j, 0))
    return pairs


def identity_rows(rng):
    rows = []
    lfw = fetch_lfw_pairs(subset='test', color=False, resize=1.0, funneled=True)
    cars = pd.read_parquet(hf_hub_download('tanganke/stanford_cars', 'data/test-00001-of-00002.parquet',
                                           repo_type='dataset'))
    dtd = pd.read_parquet(hf_hub_download('tanganke/dtd', 'data/test-00000-of-00001.parquet', repo_type='dataset'))

    def img(frame, i):
        return np.asarray(Image.open(io.BytesIO(frame.image.iloc[i]['bytes'])).convert('L'))

    sets = {
        'face': ('same_person', 'box', [(lfw.pairs[k, 0], lfw.pairs[k, 1], int(lfw.target[k]), f'lfw{k}')
                                        for k in range(len(lfw.target))]),
        'car': ('same_car', 'box', [(i, j, s, f'car{i}_{j}') for i, j, s in build_pairs(cars.label.values, rng)]),
        'texture': ('same_texture', 'crop', [(i, j, s, f'dtd{i}_{j}') for i, j, s in build_pairs(dtd.label.values, rng, n_each=470)]),
    }
    for cat, (prompt, mode, pairs) in sets.items():
        frame = {'car': cars, 'texture': dtd}.get(cat)
        for n, (a, b, same, pid) in enumerate(pairs):
            if frame is not None:
                a, b = img(frame, a), img(frame, b)
            x, y = tile(a, mode), tile(b, mode)
            if rng.random() < 0.5:
                x, y = y, x
            conds = {'up': composite(x, y), 'inv': composite(rot(x), rot(y))}
            if n < 200:
                conds['canvas'] = rot(conds['up'])
            for orient, c in conds.items():
                rows.append(dict(key=f'T3b/{cat}/{pid}/{orient}', experiment='T3b', group=cat, source=pid,
                                 same=same, orient=orient, prompt=prompt,
                                 path=save(c, f'T3b/{cat}/{pid}/{orient}.png')))
    return rows


def prompt_rows():
    t2 = pd.read_csv(ROOT / 'reviewer_checks/tier2/stimuli/stimulus_list.csv', dtype={'stem': str})
    keep = t2[(t2.group.isin(['F', 'O', 'M']) & t2.condition.isin(['mooney_up', 'mooney_rot'])) |
              (t2.group.isin(['F', 'O']) & t2.condition.isin(['noise90_up', 'noise90_rot']))]
    rows = []
    for p in ['faceobj', 'face_present', 'show_faceobj', 'oneword_faceobj']:
        for r in keep.itertuples():
            rows.append(dict(key=f'T3c/{p}/{r.key}', experiment='T3c', group=r.group, source=r.stem,
                             category=r.category, condition=r.condition, prompt=p, path=r.path))
    return rows


def gate_rows():
    m = pd.read_csv(ROOT / 'reviewer_checks/runs/jit_meta.csv')
    m = m[(m.split == 'cal') & (m.condition == 'mooney_intact')]
    return [dict(key=f'gate/{r.key}', experiment='gate', group='F' if r.is_face_stimulus else 'O',
                 source=r.base_name, prompt='faceobj', path=r.path) for r in m.itertuples()]


def main():
    rng = np.random.default_rng(SEED)
    for name, rows in [('thatcher', thatcher_rows(rng)), ('identity', identity_rows(rng)),
                       ('prompts', prompt_rows()), ('qwen_gate', gate_rows())]:
        df = pd.DataFrame(rows)
        assert df.key.is_unique
        df.to_csv(HERE / f'manifest_{name}.csv', index=False)
        print(name, len(df), df.groupby(['experiment', 'group']).size().to_dict())


if __name__ == '__main__':
    main()
