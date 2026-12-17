"""
09_analyze_sae_features.py - Analyze trained SAE features for face processing.

Loads trained SAEs from 08_train_sae.py and the original activations to
characterize learned features: reconstruction quality, sparsity, condition
selectivity, and whether face-selective SAE features show an inversion effect.

Five analysis sections:
  A. Reconstruction Quality (2 plots)
  B. Feature Discovery (3 plots)
  C. Condition-Selective Features (3 plots)
  D. Face Inversion Effect in Feature Space (2 plots)
  E. Feature Dashboard (HTML)

No GPU needed -- works from saved SAE weights and pre-extracted activations.

Usage:
  python 09_analyze_sae_features.py                                    # Auto-detect
  python 09_analyze_sae_features.py --sae-dir experiment_results/sae_models/
  python 09_analyze_sae_features.py --layers 6 7 8 9 10
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.decomposition import PCA

from analysis_utils import (
    PROJECT_DIR, OUTPUT_DIR, NUM_LM_LAYERS, HIDDEN_DIM,
    print_section, save_fig,
    load_activations, compute_face_directions, compute_derived_features,
    clustered_fie_test, split_base_images,
)
from sae_utils import load_trained_sae, get_sae_feature_activations

warnings.filterwarnings('ignore')

# ============================================================
# CLI
# ============================================================

parser = argparse.ArgumentParser(description="Analyze trained SAE features")
parser.add_argument("--sae-dir", type=str, default=None,
                    help="Path to sae_models/ directory (default: experiment_results/sae_models/)")
parser.add_argument("--activations-file", type=str, default=None,
                    help="Path to saved activations NPZ (auto-detects latest if omitted)")
parser.add_argument("--layers", type=int, nargs="+", default=None,
                    help="Layer indices to analyze (default: all available trained SAEs)")
parser.add_argument("--include-warped", action="store_true",
                    help="Include warped stimuli (excluded by default)")
parser.add_argument("--device", type=str, default="cpu",
                    help="Device for SAE inference (default: cpu)")
parser.add_argument("--split-seed", type=int, default=42,
                    help="Base-image calibration/analysis split seed for SAE FIE (default: 42)")
args = parser.parse_args()


# ============================================================
# HELPERS
# ============================================================

def discover_trained_layers(sae_dir):
    """Find which layers have trained SAEs."""
    layers = []
    for d in sorted(sae_dir.iterdir()):
        if d.is_dir() and d.name.startswith("layer_"):
            config_path = d / "sae_config.json"
            weights_path = d / "sae_weights.pt"
            if config_path.exists() and (weights_path.exists() or (d / "ae.pt").exists()):
                layer_idx = int(d.name.split("_")[1])
                layers.append(layer_idx)
    return layers


def compute_variance_explained(original, reconstructed):
    """Fraction of variance explained: 1 - var(residual) / var(original)."""
    residual = original - reconstructed
    var_orig = np.var(original)
    if var_orig == 0:
        return 0.0
    return 1.0 - np.var(residual) / var_orig


def compute_pca_baseline_var_explained(activations_layer, n_components):
    """Variance explained by PCA with n_components (for comparison)."""
    pca = PCA(n_components=min(n_components, activations_layer.shape[0], activations_layer.shape[1]))
    pca.fit(activations_layer)
    return sum(pca.explained_variance_ratio_)


def cohens_d(group1, group2):
    """Cohen's d for two independent groups."""
    n1, n2 = len(group1), len(group2)
    if n1 < 2 or n2 < 2:
        return 0.0
    mean_diff = group1.mean() - group2.mean()
    pooled_std = np.sqrt(((n1 - 1) * group1.var(ddof=1) + (n2 - 1) * group2.var(ddof=1))
                         / (n1 + n2 - 2))
    if pooled_std == 0:
        return 0.0
    return mean_diff / pooled_std


# ============================================================
# SECTION A: RECONSTRUCTION QUALITY
# ============================================================

def plot_a1_reconstruction_mse(layer_metrics, output_dir):
    """A1: Reconstruction MSE by layer."""
    print_section("A1: RECONSTRUCTION MSE BY LAYER")

    layers = [m['layer'] for m in layer_metrics]
    mses = [m['mse'] for m in layer_metrics]

    print(f"\n  {'Layer':>6} {'MSE':>12}")
    print("  " + "-" * 20)
    for m in layer_metrics:
        print(f"  {m['layer']:>6} {m['mse']:>12.6f}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=layers, y=mses, mode='lines+markers',
        line=dict(color='steelblue', width=2.5),
        marker=dict(size=8),
    ))

    fig.update_layout(
        title="SAE Reconstruction MSE by Layer<br>"
              "<sub>Lower = better reconstruction</sub>",
        xaxis_title="Language Model Layer",
        yaxis_title="Mean Squared Error",
        height=500, width=800,
    )
    save_fig(fig, output_dir, "A1_reconstruction_mse")


def plot_a2_variance_explained(layer_metrics, output_dir):
    """A2: Variance explained by SAE vs PCA baseline."""
    print_section("A2: VARIANCE EXPLAINED (SAE vs PCA)")

    layers = [m['layer'] for m in layer_metrics]
    sae_ve = [m['var_explained'] for m in layer_metrics]
    pca_ve = [m['pca_var_explained'] for m in layer_metrics]

    print(f"\n  {'Layer':>6} {'SAE VE':>10} {'PCA VE':>10} {'Diff':>10}")
    print("  " + "-" * 38)
    for m in layer_metrics:
        diff = m['var_explained'] - m['pca_var_explained']
        print(f"  {m['layer']:>6} {m['var_explained']:>10.4f} {m['pca_var_explained']:>10.4f} {diff:>+10.4f}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=layers, y=sae_ve, mode='lines+markers',
        name='SAE', line=dict(color='steelblue', width=2.5),
        marker=dict(size=8),
    ))
    fig.add_trace(go.Scatter(
        x=layers, y=pca_ve, mode='lines+markers',
        name=f'PCA (k dims)', line=dict(color='coral', width=2.5, dash='dash'),
        marker=dict(size=8, symbol='diamond'),
    ))

    fig.update_layout(
        title="Variance Explained: SAE vs PCA Baseline<br>"
              "<sub>PCA uses k components to match SAE average sparsity</sub>",
        xaxis_title="Language Model Layer",
        yaxis_title="Variance Explained",
        height=500, width=800,
        legend=dict(x=0.02, y=0.02),
    )
    save_fig(fig, output_dir, "A2_variance_explained")


# ============================================================
# SECTION B: FEATURE DISCOVERY
# ============================================================

def plot_b1_active_features(layer_metrics, output_dir):
    """B1: Active feature count by layer."""
    print_section("B1: ACTIVE FEATURE COUNT BY LAYER")

    layers = [m['layer'] for m in layer_metrics]
    active = [m['n_active_features'] for m in layer_metrics]
    total = [m['dict_size'] for m in layer_metrics]

    print(f"\n  {'Layer':>6} {'Active':>8} {'Total':>8} {'%':>8}")
    print("  " + "-" * 32)
    for m in layer_metrics:
        pct = 100 * m['n_active_features'] / m['dict_size']
        print(f"  {m['layer']:>6} {m['n_active_features']:>8} {m['dict_size']:>8} {pct:>7.1f}%")

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=layers, y=active,
        marker_color='steelblue',
        text=[f"{100*a/t:.0f}%" for a, t in zip(active, total)],
        textposition='auto',
    ))

    fig.update_layout(
        title="Active SAE Features by Layer<br>"
              "<sub>Features firing on >1% of stimuli</sub>",
        xaxis_title="Language Model Layer",
        yaxis_title="Number of Active Features",
        height=500, width=800,
    )
    save_fig(fig, output_dir, "B1_active_features")


def plot_b2_activation_frequency(all_feature_data, output_dir):
    """B2: Feature activation frequency distribution (aggregated across layers)."""
    print_section("B2: FEATURE ACTIVATION FREQUENCY DISTRIBUTION")

    # Pool activation frequencies across all layers
    all_freqs = []
    for ld in all_feature_data:
        all_freqs.extend(ld['feature_frequencies'].tolist())
    all_freqs = np.array(all_freqs)

    # Filter to features that fire at all
    nonzero_freqs = all_freqs[all_freqs > 0]

    print(f"  Total features across layers: {len(all_freqs)}")
    print(f"  Features that fire at all: {len(nonzero_freqs)} ({100*len(nonzero_freqs)/len(all_freqs):.1f}%)")
    print(f"  Median frequency (non-zero): {np.median(nonzero_freqs):.4f}")

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=nonzero_freqs,
        nbinsx=50,
        marker_color='steelblue',
    ))

    fig.update_layout(
        title="Feature Activation Frequency Distribution<br>"
              "<sub>Fraction of stimuli each feature fires on (pooled across layers)</sub>",
        xaxis_title="Activation Frequency (fraction of stimuli)",
        yaxis_title="Number of Features",
        height=500, width=800,
    )
    save_fig(fig, output_dir, "B2_activation_frequency")


def plot_b3_dead_features(layer_metrics, output_dir):
    """B3: Dead feature percentage by layer."""
    print_section("B3: DEAD FEATURES BY LAYER")

    layers = [m['layer'] for m in layer_metrics]
    dead_pct = [m['dead_pct'] for m in layer_metrics]

    print(f"\n  {'Layer':>6} {'Dead %':>8}")
    print("  " + "-" * 16)
    for m in layer_metrics:
        print(f"  {m['layer']:>6} {m['dead_pct']:>7.1f}%")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=layers, y=dead_pct, mode='lines+markers',
        line=dict(color='coral', width=2.5),
        marker=dict(size=8),
    ))

    fig.update_layout(
        title="Dead Feature Percentage by Layer<br>"
              "<sub>Features that never fire (0% activation frequency)</sub>",
        xaxis_title="Language Model Layer",
        yaxis_title="Dead Features (%)",
        height=500, width=800,
    )
    save_fig(fig, output_dir, "B3_dead_features")


# ============================================================
# SECTION C: CONDITION-SELECTIVE FEATURES
# ============================================================

def compute_feature_selectivity(feature_acts, df):
    """Compute face selectivity (Cohen's d) for each feature.

    Returns array of shape (dict_size,) with Cohen's d (face - object).
    Vectorized for speed with large dictionaries.
    """
    face_mask = df['is_face_stimulus'].values
    face_acts = feature_acts[face_mask]
    obj_acts = feature_acts[~face_mask]

    n_face, n_obj = face_acts.shape[0], obj_acts.shape[0]

    face_means = face_acts.mean(axis=0)
    obj_means = obj_acts.mean(axis=0)
    face_vars = face_acts.var(axis=0, ddof=1)
    obj_vars = obj_acts.var(axis=0, ddof=1)

    pooled_std = np.sqrt(((n_face - 1) * face_vars + (n_obj - 1) * obj_vars)
                         / (n_face + n_obj - 2))

    d_vals = np.where(pooled_std > 0, (face_means - obj_means) / pooled_std, 0.0)
    return d_vals


def plot_c1_selectivity_heatmap(selectivity_by_layer, layers, output_dir, top_n=50):
    """C1: Top face-selective features heatmap across layers."""
    print_section("C1: FACE-SELECTIVE FEATURES HEATMAP")

    # For each layer, get the top_n features by absolute selectivity
    # Build a matrix: rows = feature rank, columns = layers
    n_layers = len(layers)
    top_d_matrix = np.zeros((top_n, n_layers))

    for j, layer_idx in enumerate(layers):
        d_vals = selectivity_by_layer[layer_idx]
        top_indices = np.argsort(np.abs(d_vals))[::-1][:top_n]
        top_d_matrix[:, j] = d_vals[top_indices]

    print(f"  Top {top_n} features by |Cohen's d| at each layer")
    print(f"  Max selectivity: {np.abs(top_d_matrix).max():.3f}")
    print(f"  Layers with strongest selectivity: "
          f"{layers[np.argmax(np.abs(top_d_matrix).max(axis=0))]}")

    fig = go.Figure(go.Heatmap(
        z=top_d_matrix,
        x=[str(l) for l in layers],
        y=[f"#{i+1}" for i in range(top_n)],
        colorscale='RdBu',
        zmid=0,
        colorbar_title="Cohen's d<br>(face-object)",
    ))

    fig.update_layout(
        title=f"Top {top_n} Face-Selective SAE Features by Layer<br>"
              "<sub>Blue = object-selective, Red = face-selective</sub>",
        xaxis_title="Language Model Layer",
        yaxis_title="Feature Rank (by |d|)",
        height=700, width=900,
    )
    save_fig(fig, output_dir, "C1_face_selectivity_heatmap")


def plot_c2_top_feature_profiles(all_feature_data, df, layers, output_dir, top_n=10):
    """C2: Activation profiles of top face-selective features across conditions."""
    print_section("C2: TOP FEATURE ACTIVATION PROFILES")

    # Find the layer with the strongest face-selective feature
    best_layer = None
    best_d = 0
    best_feature_idx = 0
    for ld in all_feature_data:
        d_vals = ld['selectivity']
        max_idx = np.argmax(np.abs(d_vals))
        if np.abs(d_vals[max_idx]) > np.abs(best_d):
            best_d = d_vals[max_idx]
            best_layer = ld['layer']
            best_feature_idx = max_idx

    # Get data for the best layer
    best_data = [ld for ld in all_feature_data if ld['layer'] == best_layer][0]
    d_vals = best_data['selectivity']
    feature_acts = best_data['feature_acts']

    # Top features by absolute selectivity
    top_features = np.argsort(np.abs(d_vals))[::-1][:top_n]

    # Conditions to show
    conditions = ['gray_intact', 'gray_flipped', 'mooney_intact', 'mooney_flipped']
    condition_labels = ['Gray Intact', 'Gray Flipped', 'Mooney Intact', 'Mooney Flipped']

    face_mask = df['is_face_stimulus'].values

    n_cols = min(5, top_n)
    n_rows = (top_n + n_cols - 1) // n_cols
    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=[f"F{top_features[i]} (d={d_vals[top_features[i]]:+.2f})"
                        for i in range(top_n)],
        vertical_spacing=0.08,
    )

    for idx, feat_idx in enumerate(top_features):
        row = idx // n_cols + 1
        col = idx % n_cols + 1

        for cond, cond_label in zip(conditions, condition_labels):
            cond_mask = (df['condition'] == cond).values

            for cat_label, cat_mask in [('Face', face_mask), ('Object', ~face_mask)]:
                mask = cond_mask & cat_mask
                if mask.sum() == 0:
                    continue
                vals = feature_acts[mask, feat_idx]
                mean_val = vals.mean()

                color = 'steelblue' if cat_label == 'Face' else 'coral'
                fig.add_trace(go.Bar(
                    x=[f"{cond_label[:4]}\n{cat_label[:3]}"],
                    y=[mean_val],
                    marker_color=color,
                    showlegend=False,
                ), row=row, col=col)

    fig.update_layout(
        title=f"Top {top_n} Face-Selective Features at Layer {best_layer}<br>"
              "<sub>Mean activation by condition (blue=face, red=object)</sub>",
        height=250 * n_rows, width=200 * n_cols,
        margin=dict(t=100),
    )
    save_fig(fig, output_dir, "C2_feature_profiles")


def plot_c3_selectivity_vs_face_direction(all_feature_data, face_directions, layers,
                                           output_dir):
    """C3: Feature selectivity vs alignment with face direction vector."""
    print_section("C3: FEATURE SELECTIVITY vs FACE DIRECTION ALIGNMENT")

    fig = make_subplots(
        rows=1, cols=min(len(layers), 4),
        subplot_titles=[f"Layer {l}" for l in layers[:4]],
    )

    for col_idx, ld in enumerate(all_feature_data[:4]):
        layer_idx = ld['layer']
        d_vals = ld['selectivity']
        sae = ld['sae']

        # Decoder directions for each feature
        with torch.no_grad():
            dec_weights = sae.decoder.weight.cpu().numpy()  # (activation_dim, dict_size)

        face_dir = face_directions[layer_idx]  # (activation_dim,)

        # Cosine similarity of each decoder column with face direction
        norms = np.linalg.norm(dec_weights, axis=0)  # (dict_size,)
        norms = np.where(norms > 0, norms, 1.0)
        normalized = dec_weights / norms[np.newaxis, :]
        alignments = normalized.T @ face_dir  # (dict_size,)

        # Only plot features that fire
        active_mask = ld['feature_frequencies'] > 0
        fig.add_trace(go.Scatter(
            x=alignments[active_mask],
            y=d_vals[active_mask],
            mode='markers',
            marker=dict(size=3, color='steelblue', opacity=0.4),
            showlegend=False,
        ), row=1, col=col_idx + 1)

        r = np.corrcoef(alignments[active_mask], d_vals[active_mask])[0, 1]
        print(f"  Layer {layer_idx}: r = {r:.3f} (n={active_mask.sum()} active features)")

        fig.update_xaxes(title_text="Alignment with face dir", row=1, col=col_idx + 1)
        if col_idx == 0:
            fig.update_yaxes(title_text="Face selectivity (d)", row=1, col=1)

    fig.update_layout(
        title="SAE Feature Selectivity vs Face Direction Alignment<br>"
              "<sub>Each point = one SAE feature; alignment = cosine(decoder dir, face dir)</sub>",
        height=450, width=300 * min(len(layers), 4),
        margin=dict(t=100),
    )
    save_fig(fig, output_dir, "C3_selectivity_vs_face_direction")


# ============================================================
# SECTION D: FACE INVERSION EFFECT IN FEATURE SPACE
# ============================================================

def compute_feature_fie(feature_acts, df, feature_indices):
    """Compute FIE for specific SAE features.

    FIE = (face_intact - face_flipped) - (object_intact - object_flipped)
    measured in the activation of selected features.

    Returns dict with Cohen's d and p-value.
    """
    # Mean activation across selected features for each stimulus
    selected_acts = feature_acts[:, feature_indices].mean(axis=1)
    return clustered_fie_test(df.assign(sae_activation=selected_acts), 'sae_activation')


def compute_heldout_feature_fie(feature_acts, df, top_n=20, split_seed=42):
    """Select features on calibration images; test on disjoint analysis images.

    This holds out supervised feature selection, not unsupervised SAE training.
    """
    if top_n <= 0:
        raise ValueError("top_n must be positive")
    calib_bases, analysis_bases = split_base_images(df, split_seed)
    calib_mask = df['base_name'].isin(calib_bases).values
    analysis_mask = df['base_name'].isin(analysis_bases).values
    if np.any(calib_mask & analysis_mask):
        raise ValueError("Base image names must uniquely identify a source category")
    for mask in (calib_mask, analysis_mask):
        counts = df.loc[mask].groupby('is_face_stimulus')['base_name'].nunique()
        if any(counts.get(category, 0) < 2 for category in (True, False)):
            raise ValueError("SAE FIE needs at least four base images per category for split-half analysis")
    selectivity = compute_feature_selectivity(feature_acts[calib_mask], df.loc[calib_mask])
    selected = np.argsort(selectivity)[::-1][:top_n]
    result = compute_feature_fie(feature_acts[analysis_mask], df.loc[analysis_mask], selected)
    return {**result, 'selected_features': selected.tolist(), 'split_seed': split_seed}


def plot_d1_sae_feature_fie(all_feature_data, df, layers, output_dir, top_n=20, split_seed=42):
    """D1: FIE measured in face-selective SAE features."""
    print_section("D1: FIE IN FACE-SELECTIVE SAE FEATURES")

    fie_by_layer = []
    for ld in all_feature_data:
        feature_acts = ld['feature_acts']

        fie = compute_heldout_feature_fie(feature_acts, df, top_n, split_seed)
        fie_by_layer.append({
            'layer': ld['layer'],
            **fie,
        })

    pd.DataFrame(fie_by_layer).to_csv(output_dir / 'sae_fie_metrics.csv', index=False)

    layers_arr = [f['layer'] for f in fie_by_layer]
    d_vals = [f['d'] for f in fie_by_layer]
    p_vals = np.array([f['p'] for f in fie_by_layer])

    alpha = 0.05 / len(layers_arr)
    sig_mask = p_vals < alpha

    print(f"\n  {'Layer':>6} {'FIE d':>10} {'t':>10} {'p':>12} {'Sig':>5}")
    print("  " + "-" * 45)
    for f in fie_by_layer:
        sig = "*" if f['p'] < alpha else ""
        print(f"  {f['layer']:>6} {f['d']:>+10.3f} {f['t']:>10.2f} {f['p']:>12.2e} {sig:>5}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=layers_arr, y=d_vals, mode='lines+markers',
        name='SAE Feature FIE',
        line=dict(color='darkorchid', width=2.5),
        marker=dict(size=8),
    ))

    if sig_mask.any():
        sig_layers = [layers_arr[i] for i in range(len(layers_arr)) if sig_mask[i]]
        sig_d = [d_vals[i] for i in range(len(d_vals)) if sig_mask[i]]
        fig.add_trace(go.Scatter(
            x=sig_layers, y=sig_d,
            mode='markers', name=f'p < {alpha:.4f} (Bonferroni)',
            marker=dict(size=14, symbol='star', color='gold',
                        line=dict(width=1, color='black')),
        ))

    fig.add_hline(y=0, line_dash='dash', line_color='gray', opacity=0.5)

    fig.update_layout(
        title=f"FIE in Top {top_n} Face-Selective SAE Features<br>"
              "<sub>Held-out base images; image-clustered category × inversion test</sub>",
        xaxis_title="Language Model Layer",
        yaxis_title="FIE (Cohen's d)",
        height=550, width=900,
        legend=dict(x=0.02, y=0.98),
    )
    save_fig(fig, output_dir, "D1_sae_feature_fie")

    return fie_by_layer


def plot_d2_sae_vs_cossim_fie(fie_by_layer, cossim_df, output_dir):
    """D2: Compare SAE and projection FIE on the same held-out images."""
    print_section("D2: SAE FIE vs COSINE SIMILARITY FIE")

    sae_layers = [f['layer'] for f in fie_by_layer]
    sae_d = [f['d'] for f in fie_by_layer]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=cossim_df['layer'].values, y=cossim_df['fie_overall_d'].values,
        mode='lines+markers',
        name='Face projection FIE (held-out)',
        line=dict(color='steelblue', width=2.5),
        marker=dict(size=7),
    ))
    fig.add_trace(go.Scatter(
        x=sae_layers, y=sae_d,
        mode='lines+markers',
        name='SAE Feature FIE',
        line=dict(color='darkorchid', width=2.5),
        marker=dict(size=7),
    ))
    fig.add_hline(y=0, line_dash='dash', line_color='gray', opacity=0.5)

    # Compute correlation where we have both
    common_layers = set(sae_layers) & set(cossim_df['layer'].values)
    if len(common_layers) >= 3:
        cos_vals = []
        sae_vals = []
        for l in sorted(common_layers):
            cos_vals.append(cossim_df.loc[cossim_df['layer'] == l, 'fie_overall_d'].values[0])
            sae_vals.append([f['d'] for f in fie_by_layer if f['layer'] == l][0])
        r = np.corrcoef(cos_vals, sae_vals)[0, 1]
        corr_text = f"r = {r:.3f} across {len(common_layers)} layers"
        print(f"  Correlation: {corr_text}")
    else:
        corr_text = ""

    fig.update_layout(
        title=f"FIE Comparison: SAE Features vs Face Projection<br>"
              f"<sub>{corr_text}</sub>",
        xaxis_title="Language Model Layer",
        yaxis_title="FIE (Cohen's d)",
        height=550, width=900,
        legend=dict(x=0.02, y=0.98),
    )
    save_fig(fig, output_dir, "D2_sae_vs_cossim_fie")


# ============================================================
# SECTION E: FEATURE DASHBOARD
# ============================================================

def generate_feature_dashboard(all_feature_data, df, output_dir, top_n=50):
    """E: HTML dashboard for top face-selective features."""
    print_section("E: GENERATING FEATURE DASHBOARD")

    # Find the layer with the strongest overall face selectivity
    best_layer = None
    best_max_d = 0
    for ld in all_feature_data:
        max_d = np.abs(ld['selectivity']).max()
        if max_d > best_max_d:
            best_max_d = max_d
            best_layer = ld['layer']

    if best_layer is None:
        print("  No feature data available for dashboard.")
        return

    best_data = [ld for ld in all_feature_data if ld['layer'] == best_layer][0]
    d_vals = best_data['selectivity']
    feature_acts = best_data['feature_acts']
    freqs = best_data['feature_frequencies']

    top_features = np.argsort(np.abs(d_vals))[::-1][:top_n]

    face_mask = df['is_face_stimulus'].values
    conditions = sorted(df['condition'].unique())

    html_parts = [
        "<!DOCTYPE html><html><head>",
        "<title>SAE Feature Dashboard</title>",
        "<style>",
        "body { font-family: monospace; margin: 20px; background: #fafafa; }",
        "h1 { color: #333; }",
        ".feature { border: 1px solid #ddd; margin: 10px 0; padding: 15px; background: white; }",
        ".feature h3 { margin-top: 0; }",
        "table { border-collapse: collapse; margin: 5px 0; }",
        "td, th { border: 1px solid #ddd; padding: 4px 8px; text-align: right; }",
        "th { background: #f0f0f0; }",
        ".pos { color: #c00; } .neg { color: #00c; }",
        "</style></head><body>",
        f"<h1>SAE Feature Dashboard -- Layer {best_layer}</h1>",
        f"<p>Top {top_n} features by |Cohen's d| (face vs object selectivity)</p>",
    ]

    for rank, feat_idx in enumerate(top_features):
        d = d_vals[feat_idx]
        freq = freqs[feat_idx]
        d_class = 'pos' if d > 0 else 'neg'
        direction = 'face-selective' if d > 0 else 'object-selective'

        html_parts.append(f'<div class="feature">')
        html_parts.append(
            f'<h3>#{rank+1}: Feature {feat_idx} -- '
            f'<span class="{d_class}">d = {d:+.3f}</span> ({direction}), '
            f'frequency = {freq:.3f}</h3>'
        )

        # Condition breakdown table
        html_parts.append("<table><tr><th>Condition</th><th>Face Mean</th>"
                          "<th>Object Mean</th><th>Diff</th></tr>")
        for cond in conditions:
            cond_mask = (df['condition'] == cond).values
            face_vals = feature_acts[cond_mask & face_mask, feat_idx]
            obj_vals = feature_acts[cond_mask & ~face_mask, feat_idx]
            if len(face_vals) > 0 and len(obj_vals) > 0:
                diff = face_vals.mean() - obj_vals.mean()
                html_parts.append(
                    f"<tr><td style='text-align:left'>{cond}</td>"
                    f"<td>{face_vals.mean():.4f}</td>"
                    f"<td>{obj_vals.mean():.4f}</td>"
                    f"<td class='{'pos' if diff > 0 else 'neg'}'>{diff:+.4f}</td></tr>"
                )
        html_parts.append("</table>")

        # Top activating stimuli
        top_stim_idx = np.argsort(feature_acts[:, feat_idx])[::-1][:5]
        html_parts.append("<p><b>Top activating stimuli:</b></p><ol>")
        for si in top_stim_idx:
            act_val = feature_acts[si, feat_idx]
            stim_name = df.iloc[si].get('stim_name', f'idx_{si}')
            category = 'face' if face_mask[si] else 'object'
            condition = df.iloc[si].get('condition', '?')
            html_parts.append(
                f"<li>{stim_name} ({category}, {condition}) -- "
                f"activation = {act_val:.4f}</li>"
            )
        html_parts.append("</ol></div>")

    html_parts.append("</body></html>")

    dashboard_path = output_dir / "feature_dashboard.html"
    with open(dashboard_path, "w") as f:
        f.write("\n".join(html_parts))
    print(f"  Saved: feature_dashboard.html ({top_n} features at layer {best_layer})")


# ============================================================
# MAIN
# ============================================================

def main():
    # Setup
    sae_dir = Path(args.sae_dir) if args.sae_dir else OUTPUT_DIR / "sae_models"
    if not sae_dir.exists():
        print(f"Error: SAE directory not found: {sae_dir}")
        print("Run 08_train_sae.py first.")
        return

    output_dir = OUTPUT_DIR / "sae_analysis"
    output_dir.mkdir(exist_ok=True, parents=True)

    # Discover trained layers
    available_layers = discover_trained_layers(sae_dir)
    if not available_layers:
        print(f"Error: No trained SAEs found in {sae_dir}")
        return

    layers = args.layers if args.layers else available_layers
    layers = [l for l in layers if l in available_layers]
    if not layers:
        print(f"Error: None of requested layers have trained SAEs.")
        print(f"  Available: {available_layers}")
        return

    print(f"Analyzing layers: {layers}")
    print(f"SAE directory: {sae_dir}")
    print(f"Device: {args.device}")

    # Load activations
    activations, df, npz_path = load_activations(args.activations_file)

    # Filter warped
    if not args.include_warped:
        keep_mask = ~df['is_warped'].values
        df = df[keep_mask].reset_index(drop=True)
        activations = activations[keep_mask]
        print(f"  Filtered warped: {keep_mask.sum()} stimuli retained")

    # Compute face directions for comparison
    print_section("COMPUTING FACE DIRECTIONS")
    unscram_mask = ~df['is_scrambled'].values
    df_unscram = df[unscram_mask].reset_index(drop=True)
    act_unscram = activations[unscram_mask]
    calib_bases, analysis_bases = split_base_images(df_unscram, args.split_seed)
    calib_mask = df_unscram['base_name'].isin(calib_bases).values
    analysis_mask = df_unscram['base_name'].isin(analysis_bases).values
    face_directions = compute_face_directions(act_unscram[calib_mask], df_unscram.loc[calib_mask])

    # Process each layer
    print_section("ENCODING STIMULI THROUGH SAEs")
    layer_metrics = []
    all_feature_data = []

    for layer_idx in layers:
        layer_subdir = sae_dir / f"layer_{layer_idx:02d}"
        print(f"\n  Layer {layer_idx}: loading SAE from {layer_subdir}")

        sae, config = load_trained_sae(layer_subdir, device=args.device)
        dict_size = config['dict_size']
        k = config['k']

        # Encode all unscrambled stimuli
        feature_acts, reconstructions = get_sae_feature_activations(
            sae, act_unscram, layer_idx,
            batch_size=1024, device=args.device,
        )

        original = act_unscram[:, layer_idx, :]

        # Reconstruction metrics
        mse = np.mean((original - reconstructions) ** 2)
        var_explained = compute_variance_explained(original, reconstructions)
        pca_ve = compute_pca_baseline_var_explained(original, n_components=k)

        # Feature sparsity metrics
        feature_frequencies = (feature_acts > 0).mean(axis=0)  # (dict_size,)
        n_active = (feature_frequencies > 0.01).sum()
        n_dead = (feature_frequencies == 0).sum()
        dead_pct = 100 * n_dead / dict_size
        mean_l0 = (feature_acts > 0).sum(axis=1).mean()

        # Face selectivity
        selectivity = compute_feature_selectivity(feature_acts, df_unscram)

        print(f"    MSE={mse:.6f}, VE={var_explained:.4f}, L0={mean_l0:.1f}, "
              f"active={n_active}/{dict_size}, dead={dead_pct:.1f}%")

        layer_metrics.append({
            'layer': layer_idx,
            'dict_size': dict_size,
            'k': k,
            'mse': mse,
            'var_explained': var_explained,
            'pca_var_explained': pca_ve,
            'n_active_features': int(n_active),
            'n_dead': int(n_dead),
            'dead_pct': dead_pct,
            'mean_l0': mean_l0,
            'max_face_selectivity': float(np.abs(selectivity).max()),
        })

        all_feature_data.append({
            'layer': layer_idx,
            'feature_acts': feature_acts,
            'selectivity': selectivity,
            'feature_frequencies': feature_frequencies,
            'sae': sae,
        })

    # Save metrics CSV
    metrics_df = pd.DataFrame(layer_metrics)
    metrics_df.to_csv(output_dir / "layer_metrics.csv", index=False)
    print(f"\n  Saved: layer_metrics.csv")

    # Save per-layer selectivity
    selectivity_by_layer = {ld['layer']: ld['selectivity'] for ld in all_feature_data}

    selectivity_rows = []
    for ld in all_feature_data:
        d_vals = ld['selectivity']
        top_indices = np.argsort(np.abs(d_vals))[::-1][:100]
        for rank, fi in enumerate(top_indices):
            selectivity_rows.append({
                'layer': ld['layer'],
                'feature_idx': int(fi),
                'rank': rank + 1,
                'cohens_d': float(d_vals[fi]),
                'frequency': float(ld['feature_frequencies'][fi]),
            })
    sel_df = pd.DataFrame(selectivity_rows)
    sel_df.to_csv(output_dir / "feature_selectivity.csv", index=False)
    print(f"  Saved: feature_selectivity.csv")

    # ============================================================
    # SECTION A: RECONSTRUCTION QUALITY
    # ============================================================
    plot_a1_reconstruction_mse(layer_metrics, output_dir)
    plot_a2_variance_explained(layer_metrics, output_dir)

    # ============================================================
    # SECTION B: FEATURE DISCOVERY
    # ============================================================
    plot_b1_active_features(layer_metrics, output_dir)
    plot_b2_activation_frequency(all_feature_data, output_dir)
    plot_b3_dead_features(layer_metrics, output_dir)

    # ============================================================
    # SECTION C: CONDITION-SELECTIVE FEATURES
    # ============================================================
    plot_c1_selectivity_heatmap(selectivity_by_layer, layers, output_dir)
    plot_c2_top_feature_profiles(all_feature_data, df_unscram, layers, output_dir)
    plot_c3_selectivity_vs_face_direction(all_feature_data, face_directions, layers,
                                          output_dir)

    # ============================================================
    # SECTION D: FIE IN FEATURE SPACE
    # ============================================================
    fie_by_layer = plot_d1_sae_feature_fie(
        all_feature_data, df_unscram, layers, output_dir, split_seed=args.split_seed)

    # Recompute the reference here so a stale CSV or different 06 split cannot
    # silently put the two methods on different evaluation populations.
    projection_metrics = []
    for layer_idx in layers:
        projection = act_unscram[analysis_mask, layer_idx, :] @ face_directions[layer_idx]
        reference = clustered_fie_test(
            df_unscram.loc[analysis_mask].assign(projection=projection), 'projection')
        projection_metrics.append({'layer': layer_idx, 'fie_overall_d': reference['d']})
    plot_d2_sae_vs_cossim_fie(fie_by_layer, pd.DataFrame(projection_metrics), output_dir)

    # ============================================================
    # SECTION E: FEATURE DASHBOARD
    # ============================================================
    generate_feature_dashboard(all_feature_data, df_unscram, output_dir)

    # ============================================================
    # CONSOLE SUMMARY
    # ============================================================
    print_section("SAE ANALYSIS SUMMARY")

    print(f"\n  Layers analyzed: {layers}")
    print(f"  Dictionary size: {layer_metrics[0]['dict_size']}")

    best_ve_layer = max(layer_metrics, key=lambda m: m['var_explained'])
    print(f"\n  Best reconstruction: layer {best_ve_layer['layer']} "
          f"(VE={best_ve_layer['var_explained']:.4f}, MSE={best_ve_layer['mse']:.6f})")

    best_sel_layer = max(layer_metrics, key=lambda m: m['max_face_selectivity'])
    print(f"  Most face-selective: layer {best_sel_layer['layer']} "
          f"(max |d|={best_sel_layer['max_face_selectivity']:.3f})")

    if fie_by_layer:
        best_fie = max(fie_by_layer, key=lambda f: abs(f['d']))
        print(f"  Strongest SAE FIE: layer {best_fie['layer']} "
              f"(d={best_fie['d']:+.3f}, p={best_fie['p']:.2e})")

    avg_dead = np.mean([m['dead_pct'] for m in layer_metrics])
    print(f"\n  Average dead features: {avg_dead:.1f}%")

    print(f"\n  Total plots generated: 10 + dashboard")
    print(f"  Output directory: {output_dir}")
    print(f"\nDone! All outputs in: {output_dir}")


if __name__ == "__main__":
    main()
