"""Build the tier-1 stimulus sets and one stimulus list for run_paligemma.py.

Run from the project root:  python reviewer_checks/make_stimuli.py

All sets start from the existing 256x256 greyscale images (`gray.*`) of the
1,000 source images used in the paper. Mooney images are regenerated with
`mooney()`, which reimplements the original generator from the manifest
parameters (13-px Gaussian blur, threshold at the mean of the central 40%)
and agrees with the original Mooney files on 95-100% of pixels.

Sets (condition names follow analysis_utils: <gray|mooney>_<intact|flipped>,
with _scrambled inserted for scrambled images):
  orig   the paper's own files, intact conditions, all 1,000 sources
  rot    180-degree rotations of the paper's gray and Mooney files (analysis
         half), to compare with the vertical reflections used in the paper
  mscr   analysis half: regenerated Mooney (intact, flipped); scrambled
         greyscale; Mooney made from the finished Mooney image by shuffling
         its tiles ("mooney_first"); Mooney made by thresholding the scrambled
         greyscale image as in the paper ("scramble_first"). One 4x4 tile
         permutation per source image is shared by all scrambled versions.
  jit    all 1,000 sources, de-aligned: each greyscale image is shrunk to a
         random scale in [0.45, 0.8] and pasted at a random position on a
         canvas filled with its own mean luminance; the same procedure is
         applied to faces and objects. Mooney images are made from the
         jittered greyscale image.
Inverted images are vertical reflections, as in the paper, except in `rot`.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
STIM = ROOT / 'mooney_stimuli'
OUT = Path(__file__).resolve().parent / 'stimuli'
SEED = 20261013


def mooney(g, ksize=13, frac=0.4):
    b = cv2.GaussianBlur(g, (ksize, ksize), 0)
    h, w = b.shape
    ph, pw = int(h * frac), int(w * frac)
    y0, x0 = (h - ph) // 2, (w - pw) // 2
    return np.where(b > b[y0:y0 + ph, x0:x0 + pw].mean(), 255, 0).astype(np.uint8)


def scramble(img, perm, tiles=4):
    t = img.shape[0] // tiles
    blocks = [img[r * t:(r + 1) * t, c * t:(c + 1) * t] for r in range(tiles) for c in range(tiles)]
    blocks = [blocks[i] for i in perm]
    return np.vstack([np.hstack(blocks[r * tiles:(r + 1) * tiles]) for r in range(tiles)])


def jitter(g, rng):
    s = rng.uniform(0.45, 0.8)
    n = int(round(256 * s))
    small = cv2.resize(g, (n, n), interpolation=cv2.INTER_AREA)
    canvas = np.full_like(g, int(round(g.mean())))
    y, x = rng.integers(0, 256 - n + 1, size=2)
    canvas[y:y + n, x:x + n] = small
    return canvas, dict(scale=s, x=int(x), y=int(y))


def vflip(a):
    return a[::-1].copy()


def rot180(a):
    return a[::-1, ::-1].copy()


def main():
    prov = json.loads((ROOT / 'experiment_results/tables/provenance.json').read_text())
    cal, ana = set(prov['calibration_base_names']), set(prov['analysis_base_names'])
    rng = np.random.default_rng(SEED)
    rows = []

    def add(set_name, base, cond, path, **extra):
        rows.append(dict(key=f'{set_name}/{Path(base).stem}/{cond}', set=set_name, base_name=base,
                         is_face_stimulus=not base.endswith('.jpg'), condition=cond,
                         split='cal' if base in cal else 'ana', path=str(path), **extra))

    def write(set_name, base, cond, arr, **extra):
        p = OUT / set_name / Path(base).stem / f'{cond}.png'
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(p)
        add(set_name, base, cond, p, **extra)

    for base in sorted(cal | ana):
        d, ext = STIM / Path(base).stem, Path(base).suffix
        g = np.asarray(Image.open(d / f'gray{ext}').convert('L'))
        orig = {'gray_intact': 'gray', 'gray_flipped': 'flipped_gray',
                'mooney_intact': 'mooney', 'mooney_flipped': 'flipped'}
        for cond, stem in orig.items():
            add('orig', base, cond, d / f'{stem}{ext}')

        if base in ana:
            gm = np.asarray(Image.open(d / f'mooney{ext}').convert('L'))
            write('rot', base, 'gray_rotated', rot180(g))
            write('rot', base, 'mooney_rotated', rot180(gm))

            m = mooney(g)
            perm = rng.permutation(16)
            gs = scramble(g, perm)
            variants = {'mooney_intact': m, 'mooney_flipped': vflip(m),
                        'gray_scrambled_intact': gs, 'gray_scrambled_flipped': vflip(gs),
                        'mooneyfirst_scrambled_intact': scramble(m, perm),
                        'mooneyfirst_scrambled_flipped': vflip(scramble(m, perm)),
                        'scramblefirst_scrambled_intact': mooney(gs),
                        'scramblefirst_scrambled_flipped': vflip(mooney(gs))}
            for cond, arr in variants.items():
                write('mscr', base, cond, arr, perm=' '.join(map(str, perm)))

        gj, info = jitter(g, rng)
        mj = mooney(gj)
        for cond, arr in {'gray_intact': gj, 'gray_flipped': vflip(gj),
                          'mooney_intact': mj, 'mooney_flipped': vflip(mj)}.items():
            write('jit', base, cond, arr, **info)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'stimulus_list.csv', index=False)
    print(df.groupby(['set', 'split']).size())


if __name__ == '__main__':
    main()
