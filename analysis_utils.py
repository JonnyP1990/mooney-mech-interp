"""
analysis_utils.py - Shared utilities for activation analysis scripts.

Provides data loading, feature engineering, and statistical helpers used by
06_run_analysis.py, 07_face_direction_geometry.py and 08_activation_steering.py.

Statistical note: FIE statistics use the base image as the unit of analysis
(clustered_fie_test / clustered_threeway_test) because the stimulus variants
of one source image are not independent observations.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings('ignore')

# These scripts print Unicode (α, ×, −, ✕, …). On Windows the console / a
# redirected log defaults to cp1252, which raises UnicodeEncodeError mid-run.
# Reconfigure stdout/stderr to UTF-8 (replacing anything unencodable) so a
# stray character never aborts an analysis. Guarded for safety across streams
# that don't support reconfigure().
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding='utf-8', errors='replace')
    except (AttributeError, ValueError):
        pass

# ============================================================
# CONSTANTS
# ============================================================

PROJECT_DIR = Path(__file__).parent
OUTPUT_DIR = PROJECT_DIR / "experiment_results"

# Defaults for PaliGemma-3B. Overridden at runtime by detect_model_constants()
# when activations are loaded.
NUM_LM_LAYERS = 19   # Gemma-2B: 18 transformer layers + embedding = 19 hidden states
HIDDEN_DIM = 2048


def detect_model_constants(activations):
    """Infer NUM_LM_LAYERS and HIDDEN_DIM from activation shape and update module globals."""
    global NUM_LM_LAYERS, HIDDEN_DIM
    NUM_LM_LAYERS = activations.shape[1]
    HIDDEN_DIM = activations.shape[2]
    print(f"  Model constants: {NUM_LM_LAYERS} layers, {HIDDEN_DIM} hidden dim")


# ============================================================
# CONSOLE / IO
# ============================================================

def print_section(title):
    """Print a section header."""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def save_fig(fig, output_dir, name, scale=2):
    """Save figure as HTML, and PNG if kaleido works."""
    fig.write_html(str(output_dir / f"{name}.html"))
    try:
        fig.write_image(str(output_dir / f"{name}.png"), scale=scale)
        print(f"  Saved: {name}.html + .png")
    except Exception:
        print(f"  Saved: {name}.html (PNG export failed — kaleido issue)")


# ============================================================
# DATA PREPARATION
# ============================================================

def prepare_dataframe(metadata_csv_path):
    """Load metadata CSV and add derived columns."""
    df = pd.read_csv(metadata_csv_path)

    for col in ['is_warped', 'is_scrambled', 'is_flipped']:
        if col in df.columns:
            # fillna + astype(bool) guards against object-dtype columns, where
            # `~` would apply Python int inversion (~True == -2, still truthy).
            df[col] = (df[col].map({'True': True, 'False': False, True: True, False: False})
                       .fillna(False).astype(bool))

    df['is_face_stimulus'] = df['source_dir'] == 'faces'
    df['is_mooney'] = df['image_type'] == 'mooney'
    df['correct'] = ((df['is_face_stimulus'] & (df['predicted_class'] == 'face')) |
                     (~df['is_face_stimulus'] & (df['predicted_class'] == 'object')))

    # Normalized behavioral P(face): restricted to the binary face/object choice,
    # matching _extract_pface in 08_activation_steering.py. prob_face_total alone
    # is an unnormalized sum over face-token variants and is kept for reference.
    denom = df['prob_face_total'].astype(float) + df['prob_object_total'].astype(float)
    df['p_face_norm'] = np.where(denom > 0, df['prob_face_total'].astype(float) / denom, 0.5)
    # Probability assigned to the correct category, not observed accuracy.
    df['p_correct'] = np.where(df['is_face_stimulus'],
                               df['p_face_norm'], 1 - df['p_face_norm'])
    # Log-odds of the same quantity: not compressed near ceiling, so it checks
    # that Mooney amplification is not a scale artefact. Deliberately unclipped;
    # a probability of exactly 0 or 1 gives +/-inf, which callers must reject.
    with np.errstate(divide='ignore'):
        df['p_correct_logit'] = np.log(df['p_correct']) - np.log1p(-df['p_correct'])

    conditions = []
    for _, row in df.iterrows():
        parts = ['mooney' if row['is_mooney'] else 'gray']
        if row['is_warped']:
            parts.append('warped')
        if row['is_scrambled']:
            parts.append('scrambled')
        if row['is_flipped']:
            parts.append('flipped')
        if len(parts) == 1:
            parts.append('intact')
        conditions.append('_'.join(parts))
    df['condition'] = conditions

    return df


def load_activations(activations_file=None):
    """Auto-detect or load NPZ + metadata, return (activations, df, npz_path).

    Args:
        activations_file: Path to NPZ file, or None to auto-detect latest.

    Returns:
        (activations, df, npz_path) tuple.
    """
    if activations_file:
        npz_path = Path(activations_file)
    else:
        npz_files = sorted(OUTPUT_DIR.glob("activations_*.npz"), key=lambda p: p.stat().st_mtime)
        if not npz_files:
            raise FileNotFoundError(
                "No activations NPZ found in experiment_results/. Run 05_extract_activations.py first."
            )
        npz_path = npz_files[-1]
        print(f"Auto-detected: {npz_path}")

    csv_path = npz_path.with_name(npz_path.stem + "_metadata.csv")
    if not csv_path.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {csv_path}")

    print(f"Loading activations: {npz_path}")
    activations = np.load(npz_path)["activations"]
    print(f"  Shape: {activations.shape}")

    detect_model_constants(activations)

    print(f"Loading metadata: {csv_path}")
    df = prepare_dataframe(csv_path)
    print(f"  Rows: {len(df)}")

    assert len(df) == activations.shape[0], \
        f"Mismatch: {len(df)} metadata rows vs {activations.shape[0]} activations"

    return activations, df, npz_path


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def compute_face_directions(activations, df):
    """Compute per-layer face direction vectors from gray_intact stimuli.

    Returns dict mapping layer_idx -> unit-normalized direction vector (2048-dim).
    """
    gray_intact_mask = (df['condition'] == 'gray_intact').values
    face_mask = df['is_face_stimulus'].values

    face_acts = activations[gray_intact_mask & face_mask]
    obj_acts = activations[gray_intact_mask & ~face_mask]

    n_face = len(face_acts)
    n_obj = len(obj_acts)
    print(f"  Face direction calibration: {n_face} face, {n_obj} object (gray_intact)")

    if n_face == 0 or n_obj == 0:
        raise RuntimeError("Need both face and object gray_intact stimuli for calibration")

    directions = {}
    for layer_idx in range(NUM_LM_LAYERS):
        mean_face = face_acts[:, layer_idx, :].mean(axis=0)
        mean_obj = obj_acts[:, layer_idx, :].mean(axis=0)
        direction = mean_face - mean_obj
        norm = np.linalg.norm(direction)
        if norm > 0:
            direction = direction / norm
        directions[layer_idx] = direction

    return directions


def compute_layer_means(activations):
    """Per-layer grand mean of activations: dict layer_idx -> (2048,) array."""
    return {layer_idx: activations[:, layer_idx, :].mean(axis=0)
            for layer_idx in range(NUM_LM_LAYERS)}


def compute_projection_reference(activations, face_directions):
    """Per-layer (mean, sd) of the raw projection onto the face direction.

    Used to z-score `face_proj_z` so that projections are on a comparable scale
    across layers (raw activation norm grows with depth). Pass the calibration
    population's reference to every subset.

    What the rescaling does and does not preserve — these differ, so be precise:
      - t, p, and Cohen's d are IDENTICAL to the raw projection (both the mean
        and the SD scale by 1/sd, so standardised quantities cancel exactly).
      - The centring by `mean` alone leaves even the unstandardised effect
        magnitude unchanged, since a constant offset cancels from a difference.
      - Dividing by `sd` DOES rescale the unstandardised effect magnitude (at
        layer 13 the FIE effect is 3.639 raw vs 0.413 z-scored). Raw effects are
        therefore in units of each layer's own projection SD, which differs
        between layers — see the `plot_c1_fie_gray_vs_mooney` docstring in 06.
    """
    ref = {}
    for layer_idx in range(NUM_LM_LAYERS):
        proj = activations[:, layer_idx, :] @ face_directions[layer_idx]
        sd = proj.std()
        ref[layer_idx] = (float(proj.mean()), float(sd) if sd > 0 else 1.0)
    return ref


def compute_derived_features(activations, df, face_directions, center_means=None,
                             proj_ref=None):
    """Add norm and face projection columns to DataFrame for all layers.

    Four projection measures are added per layer. They differ only in how (or
    whether) activations are centred and normalised before projecting onto the
    face direction; the direction itself is unaffected by any of these choices.

      face_proj_z   — raw projection, z-scored with per-layer scalars from
                      `proj_ref`. PRIMARY measure for all contrast statistics.
                      Any constant offset cancels out of a difference (or a
                      difference of differences), so this measure is exactly
                      invariant to the centring choice — there is no analyst
                      degree of freedom left to justify.
      face_proj_raw — the underlying raw projection (dot product), unscaled.
      face_proj_cos — cosine with the model's own origin (no centring). Used
                      for the magnitude/direction dissociation plot, where it
                      shares an uncentred reference frame with `..._norm`.
      face_proj     — cosine after subtracting `center_means`. LEGACY: retained
                      only for the centring-robustness table. NOT invariant —
                      dividing by the *centred* norm lets condition-dependent
                      norm differences into the measure, and after centring
                      those differences are proportionally large (the residual
                      is ~8% of the raw norm). Do not use for contrasts.

    Args:
        center_means: optional dict layer_idx -> (2048,) mean vector used to
            centre activations for the legacy `face_proj` column. Defaults to
            the grand mean of the data passed in.
        proj_ref: optional dict layer_idx -> (mean, sd) from
            compute_projection_reference. Defaults to the data passed in.
    """
    if center_means is None:
        center_means = compute_layer_means(activations)
    if proj_ref is None:
        proj_ref = compute_projection_reference(activations, face_directions)

    for layer_idx in range(NUM_LM_LAYERS):
        acts = activations[:, layer_idx, :]  # (n, 2048)
        norms = np.linalg.norm(acts, axis=1)
        df[f'layer_{layer_idx}_norm'] = norms

        direction = face_directions[layer_idx]

        # --- Primary: raw projection, z-scored by per-layer scalars ---
        raw = acts @ direction
        ref_mean, ref_sd = proj_ref[layer_idx]
        df[f'layer_{layer_idx}_face_proj_raw'] = raw
        df[f'layer_{layer_idx}_face_proj_z'] = (raw - ref_mean) / ref_sd

        # --- Uncentred cosine: direction only, shares a frame with ..._norm ---
        df[f'layer_{layer_idx}_face_proj_cos'] = np.where(norms > 0, raw / norms, 0.0)

        # --- Legacy centred cosine: robustness table only ---
        acts_c = acts - center_means[layer_idx]
        norms_c = np.linalg.norm(acts_c, axis=1)
        dots = acts_c @ direction
        cos_sims = np.where(norms_c > 0, dots / norms_c, 0.0)
        df[f'layer_{layer_idx}_face_proj'] = cos_sims

    return df


def split_base_images(df, seed):
    """Split base images 50/50 into calibration/analysis, stratified by category.

    Shared by 06 and 08 so both scripts derive face directions from the same
    calibration images and evaluate on the same held-out images.

    Returns (calib_bases, analysis_bases) as sets of base_name values.
    """
    rng = np.random.RandomState(seed)
    calib_bases, analysis_bases = set(), set()
    for is_face in [True, False]:
        bases = np.array(sorted(df.loc[df['is_face_stimulus'] == is_face, 'base_name'].unique()))
        rng.shuffle(bases)
        half = len(bases) // 2
        calib_bases.update(bases[:half])
        analysis_bases.update(bases[half:])
    return calib_bases, analysis_bases


def find_best_layer(df, col_template="layer_{}_face_proj_z"):
    """Find layer with highest Cohen's d between face/object projections."""
    face_mask = df['is_face_stimulus'].values
    best_layer = 0
    best_d = 0
    for layer_idx in range(NUM_LM_LAYERS):
        col = col_template.format(layer_idx)
        face_vals = df.loc[face_mask, col].values
        obj_vals = df.loc[~face_mask, col].values
        diff = face_vals.mean() - obj_vals.mean()
        pooled_std = np.sqrt((face_vals.std()**2 + obj_vals.std()**2) / 2)
        d = diff / pooled_std if pooled_std > 0 else 0
        if abs(d) > abs(best_d):
            best_d = d
            best_layer = layer_idx
    return best_layer, best_d


# ============================================================
# STATISTICS
# ============================================================

def welch_test(g1, g2):
    """Welch two-sample t-test on independent groups (unequal variances).

    Returns dict with effect (mean1 - mean2), se, t, p (two-sided),
    d (Cohen's d with pooled SD), df, n1, n2.
    """
    g1 = np.asarray(g1, dtype=float)
    g2 = np.asarray(g2, dtype=float)
    n1, n2 = len(g1), len(g2)
    if n1 < 2 or n2 < 2:
        return {'effect': np.nan, 'se': np.nan, 't': np.nan, 'p': np.nan,
                'd': np.nan, 'df': np.nan, 'n1': n1, 'n2': n2}

    m1, m2 = g1.mean(), g2.mean()
    v1, v2 = g1.var(ddof=1), g2.var(ddof=1)
    effect = m1 - m2

    se = np.sqrt(v1 / n1 + v2 / n2)
    if se > 0:
        t_stat = effect / se
        df_w = (v1 / n1 + v2 / n2) ** 2 / (
            (v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
        p_val = 2 * stats.t.sf(abs(t_stat), df=df_w)
    else:
        t_stat, df_w, p_val = 0.0, n1 + n2 - 2, 1.0

    pooled_sd = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    d = effect / pooled_sd if pooled_sd > 0 else 0.0

    return {'effect': effect, 'se': se, 't': t_stat, 'p': p_val,
            'd': d, 'df': df_w, 'n1': n1, 'n2': n2}


def per_image_inversion_diffs(df, col, row_mask=None):
    """Per-base-image inversion difference: mean(upright) - mean(flipped).

    Aggregates within each base image first, so the returned values are
    independent across images (each source image contributes exactly one value).

    Returns (face_diffs, obj_diffs) as 1-D arrays, one entry per base image
    that has both upright and flipped rows in the (optionally masked) data.
    """
    sub = df if row_mask is None else df[row_mask]
    pt = sub.pivot_table(index=['base_name', 'is_face_stimulus'],
                         columns='is_flipped', values=col, aggfunc='mean')
    if True not in pt.columns or False not in pt.columns:
        return np.array([]), np.array([])
    diffs = (pt[False] - pt[True]).dropna()
    categories = diffs.index.get_level_values('is_face_stimulus')
    face_diffs = diffs[categories == True].values
    obj_diffs = diffs[categories == False].values
    return face_diffs, obj_diffs


def clustered_fie_test(df, col, row_mask=None):
    """Face inversion effect with the base image as the unit of analysis.

    FIE = mean per-image (upright - flipped) for face images
        - mean per-image (upright - flipped) for object images,
    tested with a Welch two-sample t-test across images. This respects the
    pairing of upright/flipped variants of the same image and avoids treating
    the 16 variants of one source image as independent observations.
    """
    face_diffs, obj_diffs = per_image_inversion_diffs(df, col, row_mask)
    return welch_test(face_diffs, obj_diffs)


def clustered_threeway_test(df, col):
    """Three-way interaction (category x inversion x image type), clustered.

    Per base image: (mooney upright - mooney flipped) - (gray upright - gray
    flipped); Welch t-test of face images vs object images on that quantity.
    Positive = Mooney amplifies the FIE.
    """
    pt = df.pivot_table(index=['base_name', 'is_face_stimulus'],
                        columns=['is_mooney', 'is_flipped'], values=col,
                        aggfunc='mean')
    needed = [(True, False), (True, True), (False, False), (False, True)]
    if any(c not in pt.columns for c in needed):
        return welch_test(np.array([]), np.array([]))
    mooney_diff = pt[(True, False)] - pt[(True, True)]
    gray_diff = pt[(False, False)] - pt[(False, True)]
    dd = (mooney_diff - gray_diff).dropna()
    categories = dd.index.get_level_values('is_face_stimulus')
    face_vals = dd[categories == True].values
    obj_vals = dd[categories == False].values
    return welch_test(face_vals, obj_vals)


def behavioral_fie_summary(df, col='p_correct'):
    """Performance FIE and Mooney amplification, paired within source image.

    Positive FIE = larger upright-minus-inverted P(correct) cost for faces.
    Amplification compares each image's Mooney-minus-gray inversion cost
    across categories. CIs and p-values are two-sided and unadjusted.
    Face-axis projection contrasts deliberately keep their original coding.
    `col='p_correct_logit'` runs the same contrasts on the log-odds scale.
    """
    if not np.isfinite(df[col]).all():
        raise ValueError(f'{col} contains non-finite values')
    records = {}
    for name, mask in [('overall', None), ('gray', ~df['is_mooney']),
                       ('mooney', df['is_mooney'])]:
        face, objects = per_image_inversion_diffs(df, col, mask)
        records[name] = dict(welch_test(face, objects),
                            face_cost=float(np.mean(face)),
                            object_cost=float(np.mean(objects)))
    records['amplification'] = clustered_threeway_test(df, col)
    for result in records.values():
        margin = stats.t.ppf(0.975, result['df']) * result['se']
        result['ci_low'] = result['effect'] - margin
        result['ci_high'] = result['effect'] + margin
    return records


def print_behavioral_fie(summary):
    """Shared console report for scripts 06 and 11."""
    print_section('BEHAVIORAL PERFORMANCE: P(correct)')
    print('  P(correct) = P(face) for faces; 1 - P(face) for objects.')
    print('  FIE = face inversion cost minus object inversion cost.')
    print('  Costs are upright minus inverted; overall averages image types per source image.')
    print('  Amplification = Mooney FIE minus greyscale FIE (paired within image).')
    print('  Two-sided Welch tests on source-image contrasts; unadjusted p and 95% CI.')
    for name, r in summary.items():
        print(f"  {name}: effect = {r['effect']:+.4f}, "
              f"95% CI [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}], "
              f"t({r['df']:.2f}) = {r['t']:.3f}, d = {r['d']:+.3f}, p = {r['p']:.2e}")
        if 'face_cost' in r:
            print(f"    Face cost = {r['face_cost']:+.4f}; object cost = {r['object_cost']:+.4f}")


def contrast_test(groups, weights):
    """General linear contrast test for independent groups.

    NOTE: treats every row as an independent observation. For FIE statistics
    use clustered_fie_test / clustered_threeway_test instead, which aggregate
    to one value per base image before testing.

    Args:
        groups: list of 1-D arrays (one per cell)
        weights: contrast weights (same length as groups, should sum to 0)

    Returns:
        dict with effect, mse, se, t, p, d
    """
    weights = np.array(weights, dtype=float)
    ns = np.array([len(g) for g in groups])
    means = np.array([g.mean() for g in groups])
    variances = np.array([g.var(ddof=1) for g in groups])

    effect = np.sum(weights * means)

    # Pooled MSE (weighted by df)
    dfs = ns - 1
    total_df = dfs.sum()
    pooled_var = np.sum(dfs * variances) / total_df if total_df > 0 else 0.0

    # SE of contrast
    se = np.sqrt(pooled_var * np.sum(weights**2 / ns)) if pooled_var > 0 else 0.0

    # t-statistic
    t_stat = effect / se if se > 0 else 0.0
    p_val = 2 * stats.t.sf(abs(t_stat), df=total_df) if total_df > 0 else 1.0

    # Cohen's d: effect / sqrt(pooled_var)
    d = effect / np.sqrt(pooled_var) if pooled_var > 0 else 0.0

    return {'effect': effect, 'mse': pooled_var, 'se': se, 't': t_stat, 'p': p_val, 'd': d}
