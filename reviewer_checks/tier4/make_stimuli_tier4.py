"""Build tier-4 stimuli and manifests (see PREDICTIONS.md).

  python reviewer_checks/tier4/make_stimuli_tier4.py calibration
  python reviewer_checks/tier4/make_stimuli_tier4.py calibration_ext   (only if the extension rule fires)
  python reviewer_checks/tier4/make_stimuli_tier4.py main <model>     (reads calibration_<model>.json)

Faces: FFHQ aligned 256x256 greyscale, landmark-placed Thatcherisation
(thatcher4.py), screened in qc_visual.csv. Objects: Dollar Street images of
mono-oriented categories not used in the paper, tier 2 or tier 3.

Tasks
  single  one 256x256 image; "Is this face distorted? Answer yes or no."
  afc     two 112x112 tiles side by side (rows 56-168 of a 224x224 grey canvas),
          one normal and one manipulated version of the same source; manipulated
          side counterbalanced (each source appears with the manipulation on the
          left and on the right). Inversion rotates each tile by 180 degrees in place.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from thatcher4 import regions, thatcherise, blur_regions  # noqa: E402

OUT = HERE / 'stimuli'
SEED = 20261016
SIGMAS = [1, 1.5, 2, 3, 4, 6]
KS = [1.0, 1.25, 1.5, 1.75]
SIGMAS_EXT = [0.5, 8, 10]  # used only if calibration_extend is requested (PREDICTIONS.md)
KS_EXT = [0.75, 2.0]
FACE_CROP = (32, 40, 224, 232)  # x0, y0, x1, y1 of the 256 face shown in a tile
OBJ_REGIONS = [(95, 120, 46, 30), (160, 120, 46, 30), (128, 187, 76, 38)]  # tier-3 fixed regions


def save(arr, rel):
    p = OUT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(p)
    return str(p)


def rot(a):
    return a[::-1, ::-1].copy()


def tile(a, crop=None):
    im = Image.fromarray(a)
    if crop:
        im = im.crop(crop)
    return np.asarray(im.resize((112, 112), Image.LANCZOS))


def composite(x, y):
    c = np.full((224, 224), 128, np.uint8)
    c[56:168, :112], c[56:168, 112:] = x, y
    return c


def obj_regions(k, centre=(128, 140)):
    out = []
    for cx, cy, w, h in OBJ_REGIONS:
        nx, ny = centre[0] + k * (cx - centre[0]), centre[1] + k * (cy - centre[1])
        nw, nh = int(round(k * w)) // 2 * 2, int(round(k * h)) // 2 * 2
        nx = int(np.clip(round(nx), nw // 2, 256 - nw // 2))
        ny = int(np.clip(round(ny), nh // 2, 256 - nh // 2))
        out.append((nx, ny, nw, nh))
    return out


def faces(split):
    q = pd.read_csv(HERE / 'qc_visual.csv', dtype={'stem': str})
    L = pd.read_csv(HERE / 'landmarks.csv', dtype={'stem': str}).set_index('stem')
    for s in q[q.split == split].stem:
        g = np.asarray(Image.open(ROOT / f'mooney_stimuli/{s}/gray.png').convert('L'))
        yield s, g, regions(L.loc[s])


def objects(split):
    groups = pd.read_csv(ROOT / 'reviewer_checks/tier2/orientation_groups.csv')
    mono = set(groups[groups.group == 'mono'].category)
    prov = json.loads((ROOT / 'experiment_results/tables/provenance.json').read_text())
    used = {Path(b).stem for b in prov['calibration_base_names'] + prov['analysis_base_names']}
    used |= set(pd.read_csv(ROOT / 'reviewer_checks/tier2/stimuli/stimulus_list.csv', dtype={'stem': str}).stem)
    used |= set(pd.read_csv(ROOT / 'reviewer_checks/tier3/manifest_thatcher.csv', dtype={'source': str}).source)
    pool = sorted(d.name for d in (ROOT / 'mooney_stimuli').iterdir()
                  if d.is_dir() and d.name.rsplit('_', 1)[0] in mono and d.name not in used)
    rng = np.random.default_rng(SEED)
    order = list(rng.permutation(pool))
    pick = order[:100] if split == 'calibration' else order[100:300]
    for s in pick:
        g = np.asarray(Image.open(ROOT / f'mooney_stimuli/{s}/gray.jpg').convert('L'))
        assert g.shape == (256, 256)
        yield s, g


def afc_rows(group, s, normal, manip, kind, level, orients, crop, prompt, split):
    rows = []
    a, b = tile(normal, crop), tile(manip, crop)
    for orient in orients:
        x, y = (a, b) if orient == 'up' else (rot(a), rot(b))
        for side, img in [('left', composite(y, x)), ('right', composite(x, y))]:
            key = f'T4/{split}/afc/{group}/{s}/{kind}{level}_{orient}_{side}'
            rows.append(dict(key=key, task='afc', split=split, group=group, source=s, kind=kind, level=level,
                             orient=orient, side=side, prompt=prompt, path=save(img, key.replace('T4/', '') + '.png')))
    return rows


def single_rows(s, img, kind, level, orients, split):
    rows = []
    for orient in orients:
        key = f'T4/{split}/single/face/{s}/{kind}{level}_{orient}'
        rows.append(dict(key=key, task='single', split=split, group='face', source=s, kind=kind, level=level,
                         orient=orient, side='', prompt='face_distorted',
                         path=save(img if orient == 'up' else rot(img), key.replace('T4/', '') + '.png')))
    return rows


def build(split, levels=None, sigmas=SIGMAS, ks=KS, base=True):
    """base=False builds only the control levels (calibration grid extension)."""
    rows = []
    orients = ['up'] if split == 'calibration' else ['up', 'inv']
    for s, g, reg in faces(split):
        t = thatcherise(g, reg)
        if base:
            rows += afc_rows('face', s, g, t, 'thatcher', '', orients, FACE_CROP, 'which_face_altered', split)
            rows += single_rows(s, g, 'normal', '', orients, split)
            rows += single_rows(s, t, 'thatcher', '', orients, split)
        afc_sig = sigmas if levels is None else [levels['afc_blur_sigma']]
        one_sig = sigmas if levels is None else [levels['single_blur_sigma']]
        for sg in sorted(set(afc_sig) | set(one_sig)):
            b = blur_regions(g, sg, reg)
            if sg in afc_sig:
                rows += afc_rows('face', s, g, b, 'blur', sg, orients, FACE_CROP, 'which_face_altered', split)
            if sg in one_sig:
                rows += single_rows(s, b, 'blur', sg, orients, split)
    for s, g in objects(split):
        for k in (ks if levels is None else [levels['object_k']]):
            rows += afc_rows('object', s, g, thatcherise(g, obj_regions(k)), 'patchrot', k, orients, None,
                             'which_image_altered', split)
    return pd.DataFrame(rows)


def main():
    split = sys.argv[1]
    if split == 'calibration':
        df = build('calibration')
        name = 'manifest_calibration.csv'
    elif split == 'calibration_ext':
        df = build('calibration', sigmas=SIGMAS_EXT, ks=KS_EXT, base=False)
        name = 'manifest_calibration_ext.csv'
    else:
        model = sys.argv[2]
        levels = json.loads((HERE / f'calibration_{model}.json').read_text())
        assert levels.get('final') is True, 'calibration is not final (extension pending)'
        df = build('main', levels)
        df['key'] = df.key.str.replace('T4/main/', f'T4/main_{model}/')
        name = f'manifest_main_{model}.csv'
    assert df.key.is_unique
    df.to_csv(HERE / name, index=False)
    print(name, len(df), df.groupby(['task', 'group', 'kind']).size().to_dict())


if __name__ == '__main__':
    main()
