"""Reviewer check: does the face-axis inversion profile need a trained model?

Run from the project root:  python reviewer_checks/feature_baselines.py

FFHQ faces are aligned and centred, whereas Dollar Street objects are not. A
mean-difference face axis built from any representation of aligned faces may
therefore show "inversion displaces faces but not objects". This script repeats
the paper's representational analysis (same calibration/analysis split, same
axis definition, same standardisation, same per-image tests) on representations
that contain no learned face knowledge:

  pixels          224x224 greyscale pixels, as the model sees them
  pixels_16       16x16 block means: coarse luminance layout only
  patch_bag       random ReLU features of each 14x14 patch, averaged over
                  positions: local content and orientation, no layout
  siglip_random_* randomly initialised SigLIP-so400m (3 seeds), mean-pooled
  siglip_trained  pretrained google/siglip-so400m-patch14-224, mean-pooled

For the SigLIP models, three depths are reported: the patch embeddings (L0),
the middle block (L13) and the final, post-layernorm output (L27), which is
what PaliGemma passes to its projector. The paper's stage 0 (projector output
of PaliGemma's fine-tuned SigLIP) is the reference point.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis_utils import prepare_dataframe, clustered_fie_test, clustered_threeway_test, welch_test

HERE = Path(__file__).resolve().parent
OUT, CACHE = HERE / 'outputs', HERE / 'cache'
STIM = ROOT / 'mooney_stimuli'
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
SIGLIP_LAYERS = {'L0': 0, 'L13': 13, 'L27': None}  # None = post-layernorm output
INTACT = ['gray_intact', 'gray_flipped', 'mooney_intact', 'mooney_flipped']
SCRAMBLED = ['gray_scrambled', 'gray_scrambled_flipped', 'mooney_scrambled', 'mooney_scrambled_flipped']

# Paper, stage 0 (Tables 1, A2, A3, A4, A5), for comparison. gap is the
# upright greyscale face mean minus object mean on the held-out set (Table 1).
_G = 1.26 + 1.37
PAPER_STAGE0 = dict(sep_d=6.39, gap=_G, fie_gray=0.473, cost_face_gray=0.4348, cost_obj_gray=-0.0380,
                    fie_mooney=0.346, amp=-0.127, fie_gray_scr=0.155, fie_mooney_scr=0.020,
                    frac_face_gray=0.4348 / _G, frac_face_mooney=0.3613 / _G, frac_fie_gray=0.473 / _G,
                    frac_fie_mooney=0.346 / _G, frac_fie_gray_scr=0.155 / _G, frac_fie_mooney_scr=0.020 / _G)


def load_rows():
    prov = json.loads((ROOT / 'experiment_results/tables/provenance.json').read_text())
    df = prepare_dataframe(ROOT / 'experiment_results/activations_20260212_093919_metadata.csv')
    cal = df.base_name.isin(prov['calibration_base_names']) & df.condition.isin(INTACT)
    ana = df.base_name.isin(prov['analysis_base_names']) & df.condition.isin(INTACT + SCRAMBLED)
    df = df[~df.is_warped & (cal | ana)].copy().reset_index(drop=True)
    df['split'] = np.where(df.base_name.isin(prov['calibration_base_names']), 'cal', 'ana')
    df['path'] = [STIM / Path(b).stem / s for b, s in zip(df.base_name, df.stim_name)]
    assert all(p.exists() for p in df.path), 'missing stimulus files'
    return df


def load_image(path):
    """Match the SigLIP processor: RGB, bicubic resize to 224, scale to [-1, 1]."""
    img = Image.open(path).convert('RGB').resize((224, 224), Image.BICUBIC)
    return (np.asarray(img, np.float32) / 255 - 0.5) / 0.5


def pixel_features(paths):
    seed_rng = np.random.default_rng(0)
    w = seed_rng.standard_normal((196, 2048)).astype(np.float32) / 14
    b = seed_rng.standard_normal(2048).astype(np.float32) * 0.5
    feats = {'pixels': [], 'pixels_16': [], 'patch_bag': []}
    for p in tqdm(paths, desc='pixels'):
        g = load_image(p)[..., 0]
        feats['pixels'].append(g.ravel())
        feats['pixels_16'].append(g.reshape(16, 14, 16, 14).mean((1, 3)).ravel())
        patches = g.reshape(16, 14, 16, 14).transpose(0, 2, 1, 3).reshape(256, 196)
        feats['patch_bag'].append(np.maximum(patches @ w + b, 0).mean(0))
    return {k: np.stack(v) for k, v in feats.items()}


def siglip_model(name):
    from transformers import SiglipConfig, SiglipVisionConfig, SiglipVisionModel
    if name == 'siglip_trained':
        # The checkpoint holds the joint text+vision model; load only the vision tower.
        repo = 'google/siglip-so400m-patch14-224'
        model = SiglipVisionModel.from_pretrained(repo, config=SiglipConfig.from_pretrained(repo).vision_config)
    else:
        seed = int(name.rsplit('_s', 1)[1])
        torch.manual_seed(seed)
        cfg = SiglipVisionConfig(hidden_size=1152, intermediate_size=4304, num_hidden_layers=27,
                                 num_attention_heads=16, patch_size=14, image_size=224)
        model = SiglipVisionModel(cfg)
    return model.eval().to(DEVICE)


@torch.no_grad()
def siglip_features(name, paths, batch=32):
    model = siglip_model(name)
    out = {k: [] for k in SIGLIP_LAYERS}
    for i in tqdm(range(0, len(paths), batch), desc=name):
        x = torch.from_numpy(np.stack([load_image(p) for p in paths[i:i + batch]]))
        o = model(pixel_values=x.permute(0, 3, 1, 2).to(DEVICE), output_hidden_states=True)
        for k, idx in SIGLIP_LAYERS.items():
            h = o.last_hidden_state if idx is None else o.hidden_states[idx]
            out[k].append(h.mean(1).float().cpu().numpy())
    return {f'{name}_{k}': np.concatenate(v) for k, v in out.items()}


def all_features(df):
    CACHE.mkdir(exist_ok=True)
    paths = list(df.path)
    keys = np.array([str(p.relative_to(STIM)) for p in paths])
    feats = {}
    for name in ['pixels', 'siglip_random_s0', 'siglip_random_s1', 'siglip_random_s2', 'siglip_trained']:
        f = CACHE / f'{name}.npz'
        if not f.exists():
            arrays = pixel_features(paths) if name == 'pixels' else siglip_features(name, paths)
            np.savez(f, _paths=keys, **arrays)
        cached = dict(np.load(f))
        if '_paths' in cached:
            assert (cached.pop('_paths') == keys).all(), f'{f} rows do not match the stimulus list'
        else:  # written before paths were stored: re-save with them (same row order as df)
            np.savez(f, _paths=keys, **cached)
        feats.update(cached)
    return feats


def face_axis_results(x, df):
    """Paper procedure: axis from calibration upright greyscale; z-score on calibration intact."""
    cal = (df.split == 'cal').values
    face = df.is_face_stimulus.values
    gu = (df.condition == 'gray_intact').values
    d = x[cal & gu & face].mean(0) - x[cal & gu & ~face].mean(0)
    d /= np.linalg.norm(d)
    raw = x @ d
    z = (raw - raw[cal].mean()) / raw[cal].std()
    held = df[~cal].copy()
    held['projection'] = z[~cal]
    held['aligned'] = np.where(held.is_face_stimulus, held.projection, -held.projection)
    up = held[held.condition == 'gray_intact']
    sep = welch_test(up[up.is_face_stimulus].projection, up[~up.is_face_stimulus].projection)
    # gap: upright greyscale face mean minus object mean, so costs can also be
    # read as the fraction of the face-object distance that inversion covers.
    res = dict(sep_d=sep['d'], gap=sep['effect'])
    for scr, tag in [(False, ''), (True, '_scr')]:
        sub = held[held.is_scrambled == scr]
        for img, mask in [('gray', ~sub.is_mooney), ('mooney', sub.is_mooney)]:
            fie = clustered_fie_test(sub, 'aligned', mask)
            sep = clustered_fie_test(sub, 'projection', mask)
            res[f'fie_{img}{tag}'] = fie['effect']
            res[f'fie_{img}{tag}_p'] = fie['p']
            res[f'cost_face_{img}{tag}'] = (fie['effect'] + sep['effect']) / 2
            res[f'cost_obj_{img}{tag}'] = (sep['effect'] - fie['effect']) / 2
            res[f'frac_face_{img}{tag}'] = res[f'cost_face_{img}{tag}'] / res['gap']
            res[f'frac_fie_{img}{tag}'] = fie['effect'] / res['gap']
        if not scr:
            amp = clustered_threeway_test(sub, 'aligned')
            res['amp'], res['amp_p'] = amp['effect'], amp['p']
    # Direct test of the scrambling attenuation: per image, intact inversion
    # cost minus scrambled inversion cost, faces vs objects (Welch).
    for img, moo in [('gray', False), ('mooney', True)]:
        sub = held[held.is_mooney == moo]
        diffs = {}
        for scr in [False, True]:
            pt = sub[sub.is_scrambled == scr].pivot_table(
                index=['base_name', 'is_face_stimulus'], columns='is_flipped', values='aligned')
            diffs[scr] = pt[False] - pt[True]
        dd = (diffs[False] - diffs[True]).dropna()
        cat = dd.index.get_level_values('is_face_stimulus')
        w = welch_test(dd[cat == True], dd[cat == False])
        res[f'scr_attenuation_{img}'], res[f'scr_attenuation_{img}_p'] = w['effect'], w['p']
    res.update(bootstrap_fractions(held))
    return res


def bootstrap_fractions(held, n_boot=2000, seed=0):
    """Source-image bootstrap (axis held fixed) of the gap-normalised face costs and FIEs."""
    rng = np.random.default_rng(seed)
    pt = held.pivot_table(index=['base_name', 'is_face_stimulus'],
                          columns=['condition'], values='projection')
    face = pt.index.get_level_values('is_face_stimulus').values
    up = pt['gray_intact'].values
    cost = {img: (pt[f'{img}_intact'] - pt[f'{img}_flipped']).values for img in ['gray', 'mooney']}
    fi, oi = np.where(face)[0], np.where(~face)[0]
    draws = {k: [] for k in ['face_gray', 'face_mooney', 'fie_gray', 'fie_mooney']}
    for _ in range(n_boot):
        f, o = rng.choice(fi, len(fi)), rng.choice(oi, len(oi))
        gap = up[f].mean() - up[o].mean()
        for img in ['gray', 'mooney']:
            cf, co = cost[img][f].mean(), -cost[img][o].mean()
            draws[f'face_{img}'].append(cf / gap)
            draws[f'fie_{img}'].append((cf - co) / gap)
    return {f'frac_{k}_ci': f'[{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]'
            for k, v in draws.items()}


def main():
    OUT.mkdir(exist_ok=True)
    df = load_rows()
    print(f'{len(df)} images on {DEVICE}: '
          f"{(df.split == 'cal').sum()} calibration, {(df.split == 'ana').sum()} analysis")
    feats = all_features(df)
    rows = [dict(features='PaliGemma stage 0 (paper)', **PAPER_STAGE0)]
    rows += [dict(features=k, **face_axis_results(v, df)) for k, v in feats.items()]
    res = pd.DataFrame(rows)
    res.to_csv(OUT / 'feature_baselines.csv', index=False)
    pd.set_option('display.width', 250)
    for title, cols in [
        ('Standardised units (as in the paper)',
         ['sep_d', 'fie_gray', 'cost_face_gray', 'cost_obj_gray', 'fie_mooney', 'amp', 'fie_gray_scr', 'fie_mooney_scr']),
        ('As a fraction of the upright face-object gap',
         ['gap', 'frac_face_gray', 'frac_face_mooney', 'frac_fie_gray', 'frac_fie_mooney',
          'frac_fie_gray_scr', 'frac_fie_mooney_scr']),
        ('95% source-bootstrap intervals for the gap fractions (axis fixed)',
         ['frac_face_gray_ci', 'frac_face_mooney_ci', 'frac_fie_gray_ci', 'frac_fie_mooney_ci']),
        ('Scrambling attenuation: (intact - scrambled) inversion cost, faces vs objects',
         ['scr_attenuation_gray', 'scr_attenuation_gray_p', 'scr_attenuation_mooney', 'scr_attenuation_mooney_p']),
        ('p-values (per-image contrasts, Welch across categories, unadjusted)',
         ['fie_gray_p', 'fie_mooney_p', 'amp_p', 'fie_gray_scr_p', 'fie_mooney_scr_p'])]:
        print(f'\n== {title}')
        print(res[['features'] + cols].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
