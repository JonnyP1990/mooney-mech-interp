"""
06_run_analysis.py - Unified configural face processing analysis.

Investigates configural face processing in
PaliGemma using two independent measurement methods:
  1. Projection onto the mean-difference face direction (per-layer)
  2. Behavioral P(correct) output (probability assigned to the correct category,
     normalized to the binary face/object choice)

Projection measure (see compute_derived_features in analysis_utils):
  All contrast statistics use `face_proj_z` — the raw projection onto the unit
  face direction, z-scored by per-layer scalars. Because those scalars are
  constants within a layer, every contrast and every Cohen's d is exactly
  invariant to the centring choice. The earlier centred-cosine measure divided
  by the *centred* norm, which is condition-dependent: it suppressed the
  greyscale FIE specifically (d 2.38 -> 0.61 at layer 13) and thereby inflated
  the Mooney three-way interaction (0.67 -> 1.83). Section F reports the full
  robustness table across centring schemes.

Section A also validates that a full 2048-dim logistic regression probe
performs comparably to the 1D dot-product projection method (A4), justifying the
simpler metric for all downstream FIE analyses.

Statistical design:
  - Split-half calibration (default): base images are split 50/50. The
    calibration half provides the face directions, the centering means, and
    the peak-layer selection; all reported FIE statistics come from the
    held-out analysis half. This removes the circularity of computing the
    face direction and the effects on the same stimuli, and the winner's
    curse in peak-layer selection. Disable with --no-split.
  - Clustered statistics: the base image is the unit of analysis. Per-image
    upright-flipped differences are compared across face vs object images
    with Welch t-tests (clustered_fie_test), so the 16 variants of one
    source image are never treated as independent observations.
  - A4 cross-validation groups folds by base image (StratifiedGroupKFold),
    so variants of the same image never span train and test folds.

Six analysis sections:
  A. Establishing Face Selectivity (4 plots)
  B. Face Inversion Effect — Two Convergent Methods (4 plots)
  C. Mooney Amplification (2 plots)
  D. Scrambled Control (3 plots)
  E. Convergent Summary (1 plot + console)
  F. Centring Robustness (1 plot + CSV)

No GPU needed — works entirely from saved activations NPZ produced by
05_extract_activations.py.

Usage:
  python 06_run_analysis.py                                        # Auto-detect
  python 06_run_analysis.py --activations-file path/to/file.npz
  python 06_run_analysis.py --include-warped
  python 06_run_analysis.py --no-split --split-seed 7
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import analysis_utils
from analysis_utils import (
    PROJECT_DIR, OUTPUT_DIR, NUM_LM_LAYERS, HIDDEN_DIM,
    print_section, save_fig,
    load_activations, compute_face_directions, compute_derived_features,
    compute_layer_means, compute_projection_reference, find_best_layer,
    split_base_images, clustered_fie_test, clustered_threeway_test,
    behavioral_fie_summary, print_behavioral_fie,
)

warnings.filterwarnings('ignore')

# Primary projection measure for every contrast statistic. Invariant to the
# centring choice (see module docstring and Section F).
PROJ = "layer_{}_face_proj_z"
PROJ_LABEL = "Face Projection (z-scored)"

# ============================================================
# CLI
# ============================================================

parser = argparse.ArgumentParser(description="Unified configural face processing analysis")
parser.add_argument("--activations-file", type=str, default=None,
                    help="Path to saved activations NPZ (auto-detects latest if omitted)")
parser.add_argument("--include-warped", action="store_true",
                    help="Include warped stimuli (excluded by default)")
parser.add_argument("--no-split", action="store_true",
                    help="Disable split-half calibration: compute face directions, "
                         "centering and peak layer on the same data the FIE statistics "
                         "are reported on (legacy in-sample behavior)")
parser.add_argument("--split-seed", type=int, default=42,
                    help="Random seed for the calibration/analysis base-image split")
args = parser.parse_args()


# ============================================================
# NEW ANALYSIS FUNCTIONS
# ============================================================

def compute_lr_predictions(activations, df):
    """Per-layer cross-validated logistic regression P(face) predictions.

    For each layer, fits StandardScaler + LogisticRegression via 5-fold
    stratified *grouped* CV (groups = base image, so variants of the same
    source image never span train and test folds) and stores out-of-fold
    P(face) predictions.

    Adds column `layer_{i}_lr_pface` to df for each layer.
    Also returns per-layer CV accuracy stats for the A4 plot.
    """
    print_section("COMPUTING LR PREDICTIONS (5-FOLD GROUPED CV)")

    y = df['is_face_stimulus'].astype(int).values
    groups = df['base_name'].values
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    accuracy_results = []

    for layer_idx in range(NUM_LM_LAYERS):
        X = activations[:, layer_idx, :]  # (n, 2048)

        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('lr', LogisticRegression(C=1.0, max_iter=1000, random_state=42))
        ])

        # Out-of-fold predictions
        lr_proba = cross_val_predict(pipe, X, y, cv=cv, groups=groups,
                                     method='predict_proba')[:, 1]
        df[f'layer_{layer_idx}_lr_pface'] = lr_proba

        # Per-fold accuracy for reporting
        lr_scores = []
        for train_idx, test_idx in cv.split(X, y, groups):
            pipe.fit(X[train_idx], y[train_idx])
            lr_scores.append(pipe.score(X[test_idx], y[test_idx]))

        accuracy_results.append({
            'layer': layer_idx,
            'lr_accuracy': np.mean(lr_scores),
            'lr_std': np.std(lr_scores),
        })

        print(f"  Layer {layer_idx:>2}: CV accuracy = {100*np.mean(lr_scores):.1f}% (+/- {100*np.std(lr_scores):.1f}%)")

    return df, pd.DataFrame(accuracy_results)


def compute_projection_cv_accuracy(activations, df):
    """Per-layer cross-validated dot-product projection accuracy.

    Compute mean-diff direction on train fold, project, fit 1D LR, score on
    test fold. Folds are grouped by base image (same CV scheme as the LR probe).
    """
    print_section("COMPUTING DOT-PRODUCT PROJECTION CV ACCURACY")

    y = df['is_face_stimulus'].astype(int).values
    groups = df['base_name'].values
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    results = []
    for layer_idx in range(NUM_LM_LAYERS):
        X = activations[:, layer_idx, :]

        proj_scores = []
        for train_idx, test_idx in cv.split(X, y, groups):
            X_train, y_train = X[train_idx], y[train_idx]
            X_test, y_test = X[test_idx], y[test_idx]

            face_mean = X_train[y_train == 1].mean(axis=0)
            obj_mean = X_train[y_train == 0].mean(axis=0)
            direction = face_mean - obj_mean
            norm = np.linalg.norm(direction)
            if norm > 0:
                direction = direction / norm

            proj_train = (X_train @ direction).reshape(-1, 1)
            proj_test = (X_test @ direction).reshape(-1, 1)

            lr_1d = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
            lr_1d.fit(proj_train, y_train)
            proj_scores.append(lr_1d.score(proj_test, y_test))

        results.append({
            'layer': layer_idx,
            'projection_accuracy': np.mean(proj_scores),
            'projection_std': np.std(proj_scores),
        })

        print(f"  Layer {layer_idx:>2}: CV accuracy = {100*np.mean(proj_scores):.1f}% (+/- {100*np.std(proj_scores):.1f}%)")

    return pd.DataFrame(results)


def compute_fie_metrics(df, col_template):
    """Compute FIE and interaction metrics at each layer using given DV columns.

    All tests are clustered at the base-image level: per-image upright-flipped
    differences are compared across face vs object images (Welch t-test).

    Args:
        df: DataFrame with columns matching col_template
        col_template: Format string like "layer_{}_face_proj" or "layer_{}_lr_pface"

    Returns DataFrame with per-layer FIE metrics.
    """
    gray_mask = (~df['is_mooney']).values
    mooney_mask = df['is_mooney'].values

    rows = []
    for layer_idx in range(NUM_LM_LAYERS):
        col = col_template.format(layer_idx)

        fie_overall = clustered_fie_test(df, col)
        fie_gray = clustered_fie_test(df, col, gray_mask)
        fie_mooney = clustered_fie_test(df, col, mooney_mask)
        three_way = clustered_threeway_test(df, col)

        rows.append({
            'layer': layer_idx,
            'fie_overall_effect': fie_overall['effect'],
            'fie_overall_t': fie_overall['t'],
            'fie_overall_p': fie_overall['p'],
            'fie_overall_d': fie_overall['d'],
            'fie_gray_effect': fie_gray['effect'],
            'fie_gray_t': fie_gray['t'],
            'fie_gray_p': fie_gray['p'],
            'fie_gray_d': fie_gray['d'],
            'fie_mooney_effect': fie_mooney['effect'],
            'fie_mooney_t': fie_mooney['t'],
            'fie_mooney_p': fie_mooney['p'],
            'fie_mooney_d': fie_mooney['d'],
            'three_way_effect': three_way['effect'],
            'three_way_t': three_way['t'],
            'three_way_p': three_way['p'],
            'three_way_d': three_way['d'],
        })

    return pd.DataFrame(rows)


# ============================================================
# SECTION A: ESTABLISHING FACE SELECTIVITY
# ============================================================

def plot_a1_accuracy_by_condition(df, output_dir):
    """A1: Classification accuracy by condition — grouped bar chart."""
    print_section("A1: CLASSIFICATION ACCURACY BY CONDITION")

    rows = []
    for condition in sorted(df['condition'].unique()):
        cond_df = df[df['condition'] == condition]
        face_cond = cond_df[cond_df['is_face_stimulus']]
        obj_cond = cond_df[~cond_df['is_face_stimulus']]
        face_acc = face_cond['correct'].mean() if len(face_cond) > 0 else float('nan')
        obj_acc = obj_cond['correct'].mean() if len(obj_cond) > 0 else float('nan')
        overall_acc = cond_df['correct'].mean()
        rows.append({
            'condition': condition,
            'n_face': len(face_cond), 'n_obj': len(obj_cond),
            'face_acc': face_acc, 'obj_acc': obj_acc, 'overall_acc': overall_acc,
        })

    stats_df = pd.DataFrame(rows).sort_values('overall_acc', ascending=False)

    print(f"\n{'Condition':<28} {'N face':>7} {'N obj':>7} {'Face Acc':>10} {'Obj Acc':>10} {'Overall':>10}")
    print("-" * 74)
    for _, r in stats_df.iterrows():
        print(f"{r['condition']:<28} {r['n_face']:>7} {r['n_obj']:>7} "
              f"{100*r['face_acc']:>9.1f}% {100*r['obj_acc']:>9.1f}% {100*r['overall_acc']:>9.1f}%")

    plot_df = stats_df.sort_values('overall_acc', ascending=True)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=plot_df['condition'], x=100 * plot_df['face_acc'], orientation='h',
        name='Face accuracy', marker_color='royalblue',
        text=[f"{100*v:.0f}%" for v in plot_df['face_acc']], textposition='outside',
    ))
    fig.add_trace(go.Bar(
        y=plot_df['condition'], x=100 * plot_df['obj_acc'], orientation='h',
        name='Object accuracy', marker_color='indianred',
        text=[f"{100*v:.0f}%" for v in plot_df['obj_acc']], textposition='outside',
    ))
    fig.add_vline(x=50, line_dash='dot', line_color='gray', opacity=0.5)
    fig.update_layout(
        title="Classification Accuracy by Condition<br>"
              "<sub>Face (blue) and object (red) accuracy shown separately</sub>",
        xaxis_title="Accuracy (%)",
        barmode='group',
        height=350 + len(plot_df) * 35, width=900,
        legend=dict(orientation='h', yanchor='top', y=-0.20, xanchor='center', x=0.5),
        margin=dict(b=100),
    )
    save_fig(fig, output_dir, "A1_accuracy_by_condition")
    return stats_df


def plot_a2_pface_bias(df, output_dir):
    """A2: P(face) response bias by condition — box plot."""
    print_section("A2: P(FACE) RESPONSE BIAS BY CONDITION")

    print(f"\n{'Condition':<28} {'Mean P(face) face':>18} {'Mean P(face) obj':>18}")
    print("-" * 66)
    for condition in sorted(df['condition'].unique()):
        cond_df = df[df['condition'] == condition]
        face_pf = cond_df.loc[cond_df['is_face_stimulus'], 'p_face_norm'].mean()
        obj_pf = cond_df.loc[~cond_df['is_face_stimulus'], 'p_face_norm'].mean()
        print(f"{condition:<28} {face_pf:>18.4f} {obj_pf:>18.4f}")

    condition_order = sorted(df['condition'].unique())
    face_df = df[df['is_face_stimulus']]
    obj_df = df[~df['is_face_stimulus']]

    fig = go.Figure()
    fig.add_trace(go.Box(
        x=face_df['condition'], y=face_df['p_face_norm'],
        name='Face stimuli', marker_color='royalblue', boxmean=True,
    ))
    fig.add_trace(go.Box(
        x=obj_df['condition'], y=obj_df['p_face_norm'],
        name='Object stimuli', marker_color='indianred', boxmean=True,
    ))
    fig.add_hline(y=0.5, line_dash='dash', line_color='gray', opacity=0.6,
                  annotation_text='decision boundary', annotation_position='top left')
    fig.update_layout(
        title="P(face) Distribution by Condition<br>"
              "<sub>Face stimuli (blue) vs Object stimuli (red); "
              "P(face) normalized to the binary face/object choice</sub>",
        xaxis_title="Condition",
        yaxis_title="P(face)",
        boxmode='group',
        height=550, width=1000,
        xaxis=dict(categoryorder='array', categoryarray=condition_order),
        legend=dict(orientation='h', yanchor='top', y=-0.20, xanchor='center', x=0.5),
        margin=dict(b=100),
    )
    save_fig(fig, output_dir, "A2_pface_bias")


def plot_a3_dissociation(df, output_dir):
    """A3: Magnitude vs direction dissociation — 2-panel subplot."""
    print_section("A3: MAGNITUDE-DIRECTION DISSOCIATION")

    layers = list(range(NUM_LM_LAYERS))
    face_mask = df['is_face_stimulus'].values

    conditions = ['gray_intact', 'gray_scrambled', 'mooney_intact', 'mooney_scrambled']
    colors = {
        'gray_intact': 'blue', 'gray_scrambled': 'orange',
        'mooney_intact': 'green', 'mooney_scrambled': 'red',
    }

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=['Activation Magnitude (Norm)', 'Face Direction Projection'],
        shared_xaxes=True,
    )

    for cond in conditions:
        cond_mask = (df['condition'] == cond).values & face_mask
        if cond_mask.sum() == 0:
            continue

        # Uncentred cosine: shares the model's own origin with the norm panel,
        # so both panels of this dissociation are in the same reference frame.
        norms = [df.loc[cond_mask, f'layer_{i}_norm'].mean() for i in layers]
        projs = [df.loc[cond_mask, f'layer_{i}_face_proj_cos'].mean() for i in layers]

        fig.add_trace(go.Scatter(
            x=layers, y=norms, mode='lines+markers', name=cond,
            line=dict(color=colors[cond], width=2), marker=dict(size=5),
            legendgroup=cond,
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=layers, y=projs, mode='lines+markers', name=cond,
            line=dict(color=colors[cond], width=2), marker=dict(size=5),
            legendgroup=cond, showlegend=False,
        ), row=1, col=2)

    fig.add_hline(y=0, line_dash='dash', line_color='gray', opacity=0.5, row=1, col=2)

    fig.update_layout(
        title="The Dissociation: Magnitude vs Direction (Face Stimuli)<br>"
              "<sub>Norms are suppressed by scrambling, but face projection stays high for grayscale</sub>",
        height=500, width=1100,
        legend=dict(orientation='h', yanchor='top', y=-0.20, xanchor='center', x=0.5),
        margin=dict(b=100),
    )
    fig.update_xaxes(title_text="Language Model Layer", row=1, col=1)
    fig.update_xaxes(title_text="Language Model Layer", row=1, col=2)
    fig.update_yaxes(title_text="Mean Activation Norm", row=1, col=1)
    fig.update_yaxes(title_text="Face Projection (cosine, uncentred)", row=1, col=2)

    save_fig(fig, output_dir, "A3_dissociation")

    best_layer, _ = find_best_layer(df, PROJ)
    print(f"\n  Summary at best layer ({best_layer}):")
    print(f"  {'Condition':<25} {'Norm':>10} {'Face Proj':>12}")
    print("  " + "-" * 49)
    for cond in conditions:
        cond_mask = (df['condition'] == cond).values & face_mask
        if cond_mask.sum() > 0:
            norm_val = df.loc[cond_mask, f'layer_{best_layer}_norm'].mean()
            proj_val = df.loc[cond_mask, f'layer_{best_layer}_face_proj_cos'].mean()
            print(f"  {cond:<25} {norm_val:>10.2f} {proj_val:>+12.4f}")


def plot_a4_lr_vs_projection_accuracy(lr_acc_df, projection_acc_df, output_dir):
    """A4: LR vs dot-product projection decoding accuracy across layers."""
    print_section("A4: LR VS DOT-PRODUCT PROJECTION DECODING ACCURACY")

    merged = lr_acc_df.merge(projection_acc_df, on='layer')

    best_lr = merged.loc[merged['lr_accuracy'].idxmax()]
    best_projection = merged.loc[merged['projection_accuracy'].idxmax()]
    print(f"  Best LR: layer {int(best_lr['layer'])} ({100*best_lr['lr_accuracy']:.1f}%)")
    print(f"  Best 1D projection: layer {int(best_projection['layer'])} ({100*best_projection['projection_accuracy']:.1f}%)")
    print(f"  LR advantage at best LR layer: "
          f"{100*(best_lr['lr_accuracy'] - merged.loc[merged['layer'] == best_lr['layer'], 'projection_accuracy'].values[0]):+.1f}%")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=merged['layer'], y=100 * merged['lr_accuracy'],
        mode='lines+markers', name='LR (2048-dim)',
        line=dict(color='blue', width=2), marker=dict(size=6),
        error_y=dict(type='data', array=100 * merged['lr_std'], visible=True, thickness=1)
    ))
    fig.add_trace(go.Scatter(
        x=merged['layer'], y=100 * merged['projection_accuracy'],
        mode='lines+markers', name='1D mean-diff projection',
        line=dict(color='orange', width=2, dash='dash'), marker=dict(size=6),
        error_y=dict(type='data', array=100 * merged['projection_std'], visible=True, thickness=1)
    ))
    fig.add_hline(y=50, line_dash='dot', line_color='gray', opacity=0.5,
                  annotation_text='chance', annotation_position='bottom right')
    fig.update_layout(
        title="Face vs Object Classification Accuracy by Layer<br>"
              "<sub>LR on full 2048-dim vectors vs LR on 1D mean-diff projection (5-fold CV)</sub>",
        xaxis_title="Language Model Layer",
        yaxis_title="Accuracy (%)",
        height=500, width=900,
        legend=dict(x=0.02, y=0.02)
    )
    save_fig(fig, output_dir, "A4_lr_vs_projection_accuracy")

    merged.to_csv(output_dir / "cv_accuracy_by_layer.csv", index=False)
    return merged


# ============================================================
# SECTION B: FACE INVERSION EFFECT — TWO CONVERGENT METHODS
# ============================================================

def plot_b1_fie_two_methods(projection_metrics, behavioral_fie, output_dir):
    """B1: FIE across layers — dot-product projection + behavioral P(correct)."""
    print_section("B1: FIE ACROSS LAYERS — TWO METHODS")

    layers = projection_metrics['layer'].values
    alpha = 0.05 / NUM_LM_LAYERS

    # Dot-product projection FIE
    proj_d = projection_metrics['fie_overall_d'].values
    proj_p = projection_metrics['fie_overall_p'].values
    proj_t = projection_metrics['fie_overall_t'].values
    proj_se_d = np.where(proj_t != 0, np.abs(proj_d / proj_t * 1.96), 0)

    print(f"  Behavioral P(correct) FIE: d = {behavioral_fie['overall']['d']:+.3f}, p = {behavioral_fie['overall']['p']:.2e}")
    print(f"\n  {'Layer':>6} {'Proj d':>10} {'Proj p':>12}")
    print("  " + "-" * 30)
    for i in range(NUM_LM_LAYERS):
        print(f"  {i:>6} {proj_d[i]:>+10.3f} {proj_p[i]:>12.2e}")

    fig = go.Figure()

    # Projection CI band
    fig.add_trace(go.Scatter(
        x=np.concatenate([layers, layers[::-1]]),
        y=np.concatenate([proj_d + proj_se_d, (proj_d - proj_se_d)[::-1]]),
        fill='toself', fillcolor='rgba(100,149,237,0.15)',
        line=dict(color='rgba(255,255,255,0)'),
        showlegend=False,
    ))

    # Projection line
    fig.add_trace(go.Scatter(
        x=layers, y=proj_d, mode='lines+markers',
        name="Face projection", line=dict(color='steelblue', width=2.5),
        marker=dict(size=7),
    ))

    # Behavioral P(correct) horizontal line
    fig.add_hline(y=behavioral_fie['overall']['d'], line_dash='dot', line_color='firebrick', line_width=2,
                  annotation_text=f"P(correct) d={behavioral_fie['overall']['d']:+.3f}",
                  annotation_position='top right',
                  annotation=dict(font=dict(color='firebrick')))

    # Significance markers — projection
    proj_sig = proj_p < alpha
    if proj_sig.any():
        fig.add_trace(go.Scatter(
            x=layers[proj_sig], y=proj_d[proj_sig],
            mode='markers', name=f'p < {alpha:.4f} (Bonferroni)',
            marker=dict(size=14, symbol='star', color='gold',
                        line=dict(width=1, color='steelblue')),
        ))

    fig.add_hline(y=0, line_dash='dash', line_color='gray', opacity=0.5)

    fig.update_layout(
        title="Face Inversion Effect Across Layers — Two Methods<br>"
              "<sub>Projection: face-axis interaction; behavior: correct-category probability interaction; "
              "stars = Bonferroni significant</sub>",
        xaxis_title="Language Model Layer",
        yaxis_title="FIE (Cohen's d)",
        height=600, width=1000,
        legend=dict(x=0.02, y=0.98),
        margin=dict(t=100),
    )
    save_fig(fig, output_dir, "B1_fie_two_methods")


def plot_b2_projection_interaction_bar(df, projection_metrics, peak_layer, output_dir):
    """B2: 2x2 interaction at peak layer — face projection."""
    print_section("B2: FIE 2x2 AT PEAK LAYER — FACE PROJECTION")

    peak_row = projection_metrics[projection_metrics['layer'] == peak_layer].iloc[0]
    peak_d = peak_row['fie_overall_d']
    peak_p = peak_row['fie_overall_p']

    col = PROJ.format(peak_layer)
    _plot_2x2_bar(df, col, peak_layer, peak_d, peak_p,
                  "Face Projection", f"Mean {PROJ_LABEL}",
                  "B2_projection_interaction_bar", output_dir)


def plot_b3_pcorrect_interaction_bar(df, behavioral_fie, output_dir):
    """B3: 2x2 interaction — behavioral P(correct)."""
    print_section("B3: FIE 2x2 — BEHAVIORAL P(CORRECT)")

    _plot_2x2_bar(df, 'p_correct', None, behavioral_fie['overall']['d'], behavioral_fie['overall']['p'],
                  "Behavioral P(correct)", "Mean P(correct)",
                  "B3_pcorrect_interaction_bar", output_dir)


def _plot_2x2_bar(df, col, layer, d_val, p_val, method_name, yaxis_label, filename, output_dir):
    """Shared helper for 2x2 bar plots.

    Cell means/SEMs are computed over per-base-image means so the error bars
    match the image-level unit of analysis used by the statistics.
    """
    face_mask = df['is_face_stimulus'].values
    intact_mask = (~df['is_flipped']).values

    cells = {
        'Face Intact': df.loc[face_mask & intact_mask].groupby('base_name')[col].mean(),
        'Face Flipped': df.loc[face_mask & ~intact_mask].groupby('base_name')[col].mean(),
        'Object Intact': df.loc[~face_mask & intact_mask].groupby('base_name')[col].mean(),
        'Object Flipped': df.loc[~face_mask & ~intact_mask].groupby('base_name')[col].mean(),
    }

    layer_str = f" at Layer {layer}" if layer is not None else ""
    print(f"  {method_name}{layer_str}: FIE d = {d_val:+.3f}, p = {p_val:.2e}")
    print(f"\n  {'Cell':<20} {'N img':>6} {'Mean':>10} {'SEM':>10}")
    print("  " + "-" * 48)
    for label, vals in cells.items():
        print(f"  {label:<20} {len(vals):>6} {vals.mean():>+10.4f} {vals.sem():>10.4f}")

    categories = ['Face', 'Object']
    intact_means = [cells['Face Intact'].mean(), cells['Object Intact'].mean()]
    flipped_means = [cells['Face Flipped'].mean(), cells['Object Flipped'].mean()]
    intact_sems = [cells['Face Intact'].sem(), cells['Object Intact'].sem()]
    flipped_sems = [cells['Face Flipped'].sem(), cells['Object Flipped'].sem()]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=categories, y=intact_means, name='Intact',
        marker_color='steelblue',
        error_y=dict(type='data', array=intact_sems, visible=True),
    ))
    fig.add_trace(go.Bar(
        x=categories, y=flipped_means, name='Flipped',
        marker_color='coral',
        error_y=dict(type='data', array=flipped_sems, visible=True),
    ))

    if col == 'p_correct':
        fig.add_hline(y=0.5, line_dash='dash', line_color='gray', opacity=0.5,
                      annotation_text='decision boundary', annotation_position='top left')
    else:
        fig.add_hline(y=0, line_dash='dash', line_color='gray', opacity=0.5)

    title = f"Face Inversion Effect: {method_name}{layer_str}<br>" \
            f"<sub>FIE: Cohen's d = {d_val:+.3f}, p = {p_val:.2e}</sub>"

    fig.update_layout(
        title=title,
        yaxis_title=yaxis_label,
        barmode='group',
        height=500, width=600,
        margin=dict(t=100, b=100),
        legend=dict(orientation='h', yanchor='top', y=-0.20, xanchor='center', x=0.5),
    )
    save_fig(fig, output_dir, filename)


def plot_b4_full_factorial(df, peak_layer, output_dir):
    """B4: Full 2x2x2 factorial at peak layer."""
    print_section("B4: FULL 2x2x2 FACTORIAL AT PEAK LAYER")

    col = PROJ.format(peak_layer)

    face_mask = df['is_face_stimulus'].values
    intact_mask = (~df['is_flipped']).values
    gray_mask = (~df['is_mooney']).values
    mooney_mask = df['is_mooney'].values

    cells = {}
    for cat_label, cat_mask in [('Face', face_mask), ('Object', ~face_mask)]:
        for inv_label, inv_mask in [('Intact', intact_mask), ('Flipped', ~intact_mask)]:
            for img_label, img_mask in [('Gray', gray_mask), ('Mooney', mooney_mask)]:
                key = (cat_label, inv_label, img_label)
                cells[key] = (df.loc[cat_mask & inv_mask & img_mask]
                              .groupby('base_name')[col].mean())

    print(f"  Peak layer: {peak_layer}")
    print(f"\n  {'Cell':<30} {'N img':>6} {'Mean':>10} {'SEM':>10}")
    print("  " + "-" * 58)
    for key, vals in sorted(cells.items()):
        label = f"{key[2]} {key[0]} {key[1]}"
        print(f"  {label:<30} {len(vals):>6} {vals.mean():>+10.4f} {vals.sem():>10.4f}")

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=['Gray (Greyscale)', 'Mooney'],
        shared_yaxes=True,
    )

    categories = ['Face', 'Object']
    for col_idx, img_type in enumerate(['Gray', 'Mooney'], 1):
        intact_means = [cells[(cat, 'Intact', img_type)].mean() for cat in categories]
        flipped_means = [cells[(cat, 'Flipped', img_type)].mean() for cat in categories]
        intact_sems = [cells[(cat, 'Intact', img_type)].sem() for cat in categories]
        flipped_sems = [cells[(cat, 'Flipped', img_type)].sem() for cat in categories]

        fig.add_trace(go.Bar(
            x=categories, y=intact_means, name='Intact',
            marker_color='steelblue',
            error_y=dict(type='data', array=intact_sems, visible=True),
            legendgroup='intact', showlegend=(col_idx == 1),
        ), row=1, col=col_idx)

        fig.add_trace(go.Bar(
            x=categories, y=flipped_means, name='Flipped',
            marker_color='coral',
            error_y=dict(type='data', array=flipped_sems, visible=True),
            legendgroup='flipped', showlegend=(col_idx == 1),
        ), row=1, col=col_idx)

    fig.add_hline(y=0, line_dash='dash', line_color='gray', opacity=0.5)

    fig.update_layout(
        title=f"Full 2x2x2 Factorial at Layer {peak_layer}<br>"
              f"<sub>Category x Inversion x Image Type; error bars = SEM</sub>",
        barmode='group',
        height=550, width=900,
        margin=dict(t=100, b=100),
        legend=dict(orientation='h', yanchor='top', y=-0.20, xanchor='center', x=0.5),
    )
    fig.update_yaxes(title_text=f"Mean {PROJ_LABEL}", row=1, col=1)
    save_fig(fig, output_dir, "B4_full_factorial")


# ============================================================
# SECTION C: MOONEY AMPLIFICATION
# ============================================================

def plot_c1_fie_gray_vs_mooney(projection_metrics, output_dir):
    """C1: FIE gray vs mooney across layers, as an UNSTANDARDISED effect.

    "Unstandardised" refers to the statistic, not the measure: the DV is still
    face_proj_z, but the plotted quantity is the mean per-image difference rather
    than Cohen's d. Amplification is a claim about magnitude, and each
    condition's d divides by its own between-image SD — so a larger-but-noisier
    Mooney effect can show a *smaller* d than greyscale while genuinely being
    larger (it does at layer 13: 0.496 vs 0.329, but d 2.32 vs 2.38).

    Comparing the two lines within a layer is exact, because face_proj_z applies
    one scalar per layer to every condition. That divisor differs BETWEEN layers,
    so the y-axis is in units of each layer's own projection SD — read movement
    across layers accordingly. The formal test is C2's three-way interaction.
    """
    print_section("C1: FIE GRAY VS MOONEY (unstandardised effect)")

    layers = projection_metrics['layer'].values
    gray_d = projection_metrics['fie_gray_effect'].values
    mooney_d = projection_metrics['fie_mooney_effect'].values

    print(f"\n  {'Layer':>6} {'Gray':>10} {'Mooney':>10} {'Diff':>10}")
    print("  " + "-" * 38)
    for _, row in projection_metrics.iterrows():
        diff = row['fie_mooney_effect'] - row['fie_gray_effect']
        print(f"  {int(row['layer']):>6} {row['fie_gray_effect']:>+10.4f} "
              f"{row['fie_mooney_effect']:>+10.4f} {diff:>+10.4f}")
    n_amp = int((projection_metrics['fie_mooney_effect'] >
                 projection_metrics['fie_gray_effect']).sum())
    print(f"\n  Mooney effect exceeds gray at {n_amp}/{NUM_LM_LAYERS} layers")

    fig = go.Figure()

    # Shaded region between the two lines
    fig.add_trace(go.Scatter(
        x=np.concatenate([layers, layers[::-1]]),
        y=np.concatenate([mooney_d, gray_d[::-1]]),
        fill='toself', fillcolor='rgba(144,238,144,0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        showlegend=False,
    ))

    fig.add_trace(go.Scatter(
        x=layers, y=gray_d, mode='lines+markers',
        name='FIE (gray)', line=dict(color='steelblue', width=2.5),
        marker=dict(size=7),
    ))
    fig.add_trace(go.Scatter(
        x=layers, y=mooney_d, mode='lines+markers',
        name='FIE (mooney)', line=dict(color='seagreen', width=2.5),
        marker=dict(size=7),
    ))
    fig.add_hline(y=0, line_dash='dash', line_color='gray', opacity=0.5)

    fig.update_layout(
        title="FIE by Image Type Across Layers (unstandardised effect)<br>"
              "<sub>Mooney above gray = amplification. Mean difference, not Cohen's d:<br>"
              "each condition's d carries its own between-image SD</sub>",
        xaxis_title="Language Model Layer",
        yaxis_title="FIE (mean difference, projection SD units)",
        height=550, width=900,
        legend=dict(x=0.02, y=0.98),
        margin=dict(t=110),
    )
    save_fig(fig, output_dir, "C1_fie_gray_vs_mooney")


def plot_c2_three_way(projection_metrics, output_dir):
    """C2: Three-way interaction across layers."""
    print_section("C2: THREE-WAY INTERACTION")

    layers = projection_metrics['layer'].values
    d_vals = projection_metrics['three_way_d'].values
    p_vals = projection_metrics['three_way_p'].values

    alpha = 0.05 / NUM_LM_LAYERS
    sig_mask = p_vals < alpha

    print(f"  Bonferroni threshold: p < {alpha:.4f}")
    print(f"  Significant layers: {list(layers[sig_mask])}")

    print(f"\n  {'Layer':>6} {'Cohen d':>10} {'t':>10} {'p':>12} {'Sig':>5}")
    print("  " + "-" * 45)
    for _, row in projection_metrics.iterrows():
        sig = "*" if row['three_way_p'] < alpha else ""
        print(f"  {int(row['layer']):>6} {row['three_way_d']:>+10.3f} "
              f"{row['three_way_t']:>10.2f} {row['three_way_p']:>12.2e} {sig:>5}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=layers, y=d_vals, mode='lines+markers',
        name='Three-way interaction',
        line=dict(color='darkorchid', width=2.5),
        marker=dict(size=8, color='darkorchid'),
    ))

    if sig_mask.any():
        fig.add_trace(go.Scatter(
            x=layers[sig_mask], y=d_vals[sig_mask],
            mode='markers', name=f'p < {alpha:.4f} (Bonferroni)',
            marker=dict(size=14, symbol='star', color='gold',
                        line=dict(width=1, color='black')),
        ))

    fig.add_hline(y=0, line_dash='dash', line_color='gray', opacity=0.5)

    fig.update_layout(
        title="Three-Way Interaction: Category x Inversion x Image Type<br>"
              "<sub>Positive = mooney amplifies FIE at that layer</sub>",
        xaxis_title="Language Model Layer",
        yaxis_title="(FIE_mooney - FIE_gray) Cohen's d",
        height=550, width=900,
        legend=dict(x=0.02, y=0.98),
        margin=dict(t=100),
    )
    save_fig(fig, output_dir, "C2_three_way_interaction")


# ============================================================
# SECTION D: SCRAMBLED CONTROL
# ============================================================

def plot_d1_fie_control(projection_metrics, scram_projection_metrics, output_dir):
    """D1: FIE across layers — unscrambled vs scrambled."""
    print_section("D1: FIE CONTROL — UNSCRAMBLED VS SCRAMBLED")

    layers = projection_metrics['layer'].values
    proj_d = projection_metrics['fie_overall_d'].values
    s_proj_d = scram_projection_metrics['fie_overall_d'].values

    print(f"\n  {'Layer':>6} {'Unscrambled':>12} {'Scrambled':>12} {'Diff':>10}")
    print("  " + "-" * 40)
    for i, layer in enumerate(layers):
        print(f"  {int(layer):>6} {proj_d[i]:>+12.3f} {s_proj_d[i]:>+12.3f} "
              f"{proj_d[i] - s_proj_d[i]:>+10.3f}")

    fig = go.Figure()

    # Shaded region between unscrambled and scrambled
    fig.add_trace(go.Scatter(
        x=np.concatenate([layers, layers[::-1]]),
        y=np.concatenate([proj_d, s_proj_d[::-1]]),
        fill='toself', fillcolor='rgba(100,149,237,0.1)',
        line=dict(color='rgba(255,255,255,0)'),
        showlegend=False,
    ))

    fig.add_trace(go.Scatter(
        x=layers, y=proj_d, mode='lines+markers',
        name='Unscrambled (test)',
        line=dict(color='steelblue', width=2.5), marker=dict(size=7),
    ))
    fig.add_trace(go.Scatter(
        x=layers, y=s_proj_d, mode='lines+markers',
        name='Scrambled (control)',
        line=dict(color='steelblue', width=2.5, dash='dash'),
        marker=dict(size=7, symbol='diamond'),
    ))

    fig.add_hline(y=0, line_dash='dash', line_color='gray', opacity=0.5)

    fig.update_layout(
        title="FIE Control: Unscrambled vs Scrambled Stimuli<br>"
              "<sub>Solid = unscrambled (test), dashed = scrambled (control); "
              "FIE should vanish for scrambled if driven by configural processing</sub>",
        xaxis_title="Language Model Layer",
        yaxis_title="FIE (Cohen's d)",
        height=550, width=1000,
        legend=dict(x=0.02, y=0.98),
        margin=dict(t=100),
    )
    save_fig(fig, output_dir, "D1_fie_control_comparison")


def plot_d2_scrambled_bar(scram_df, peak_layer, output_dir):
    """D2: 2x2 bar chart for scrambled stimuli at peak FIE layer."""
    print_section("D2: SCRAMBLED CONTROL — 2x2 AT PEAK LAYER")

    col = PROJ.format(peak_layer)

    face_mask = scram_df['is_face_stimulus'].values
    intact_mask = (~scram_df['is_flipped']).values

    cells = {
        'Face Intact': scram_df.loc[face_mask & intact_mask].groupby('base_name')[col].mean(),
        'Face Flipped': scram_df.loc[face_mask & ~intact_mask].groupby('base_name')[col].mean(),
        'Object Intact': scram_df.loc[~face_mask & intact_mask].groupby('base_name')[col].mean(),
        'Object Flipped': scram_df.loc[~face_mask & ~intact_mask].groupby('base_name')[col].mean(),
    }

    scram_fie = clustered_fie_test(scram_df, col)

    print(f"  Peak layer from calibration: {peak_layer}")
    print(f"  Scrambled FIE: d = {scram_fie['d']:+.3f}, t = {scram_fie['t']:.2f}, p = {scram_fie['p']:.2e}")
    print(f"\n  {'Cell':<20} {'N img':>6} {'Mean':>10} {'SEM':>10}")
    print("  " + "-" * 48)
    for label, vals in cells.items():
        print(f"  {label:<20} {len(vals):>6} {vals.mean():>+10.4f} {vals.sem():>10.4f}")

    categories = ['Face', 'Object']
    intact_means = [cells['Face Intact'].mean(), cells['Object Intact'].mean()]
    flipped_means = [cells['Face Flipped'].mean(), cells['Object Flipped'].mean()]
    intact_sems = [cells['Face Intact'].sem(), cells['Object Intact'].sem()]
    flipped_sems = [cells['Face Flipped'].sem(), cells['Object Flipped'].sem()]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=categories, y=intact_means, name='Intact',
        marker_color='steelblue',
        error_y=dict(type='data', array=intact_sems, visible=True),
    ))
    fig.add_trace(go.Bar(
        x=categories, y=flipped_means, name='Flipped',
        marker_color='coral',
        error_y=dict(type='data', array=flipped_sems, visible=True),
    ))
    fig.add_hline(y=0, line_dash='dash', line_color='gray', opacity=0.5)

    fig.update_layout(
        title=f"Scrambled Control: Inversion Effect at Layer {peak_layer}<br>"
              f"<sub>FIE should be absent if driven by configural processing<br>"
              f"FIE: Cohen's d = {scram_fie['d']:+.3f}, p = {scram_fie['p']:.2e}</sub>",
        yaxis_title=f"Mean {PROJ_LABEL}",
        barmode='group',
        height=500, width=600,
        margin=dict(t=100, b=100),
        legend=dict(orientation='h', yanchor='top', y=-0.20, xanchor='center', x=0.5),
    )
    save_fig(fig, output_dir, "D2_scrambled_control_bar")


def plot_d3_scrambled_gray_vs_mooney(projection_metrics, scram_projection_metrics, output_dir):
    """D3: FIE gray vs mooney — unscrambled vs scrambled side by side."""
    print_section("D3: SCRAMBLED CONTROL — FIE GRAY VS MOONEY")

    layers = projection_metrics['layer'].values
    gray_d = projection_metrics['fie_gray_d'].values
    mooney_d = projection_metrics['fie_mooney_d'].values
    s_gray_d = scram_projection_metrics['fie_gray_d'].values
    s_mooney_d = scram_projection_metrics['fie_mooney_d'].values

    print(f"\n  {'Layer':>6} {'Gray':>8} {'Mooney':>8} {'|':>3} {'S.Gray':>8} {'S.Mooney':>9}")
    print("  " + "-" * 45)
    for i, layer in enumerate(layers):
        print(f"  {int(layer):>6} {gray_d[i]:>+8.3f} {mooney_d[i]:>+8.3f} {'|':>3} "
              f"{s_gray_d[i]:>+8.3f} {s_mooney_d[i]:>+9.3f}")

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=['Unscrambled (test)', 'Scrambled (control)'],
        shared_yaxes=True,
    )

    # Left panel: unscrambled
    fig.add_trace(go.Scatter(
        x=np.concatenate([layers, layers[::-1]]),
        y=np.concatenate([mooney_d, gray_d[::-1]]),
        fill='toself', fillcolor='rgba(144,238,144,0.15)',
        line=dict(color='rgba(255,255,255,0)'),
        showlegend=False,
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=layers, y=gray_d, mode='lines+markers',
        name='FIE (gray)', line=dict(color='steelblue', width=2.5),
        marker=dict(size=6), legendgroup='gray', showlegend=True,
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=layers, y=mooney_d, mode='lines+markers',
        name='FIE (mooney)', line=dict(color='seagreen', width=2.5),
        marker=dict(size=6), legendgroup='mooney', showlegend=True,
    ), row=1, col=1)

    # Right panel: scrambled
    fig.add_trace(go.Scatter(
        x=np.concatenate([layers, layers[::-1]]),
        y=np.concatenate([s_mooney_d, s_gray_d[::-1]]),
        fill='toself', fillcolor='rgba(144,238,144,0.15)',
        line=dict(color='rgba(255,255,255,0)'),
        showlegend=False,
    ), row=1, col=2)

    fig.add_trace(go.Scatter(
        x=layers, y=s_gray_d, mode='lines+markers',
        name='FIE (gray)', line=dict(color='steelblue', width=2.5),
        marker=dict(size=6), legendgroup='gray', showlegend=False,
    ), row=1, col=2)
    fig.add_trace(go.Scatter(
        x=layers, y=s_mooney_d, mode='lines+markers',
        name='FIE (mooney)', line=dict(color='seagreen', width=2.5),
        marker=dict(size=6), legendgroup='mooney', showlegend=False,
    ), row=1, col=2)

    fig.add_hline(y=0, line_dash='dash', line_color='gray', opacity=0.5)

    fig.update_layout(
        title="FIE by Image Type: Unscrambled vs Scrambled Control<br>"
              "<sub>Mooney amplification should be present for unscrambled but absent for scrambled</sub>",
        height=550, width=1100,
        margin=dict(t=100, b=100),
        legend=dict(orientation='h', yanchor='top', y=-0.20, xanchor='center', x=0.5),
    )
    fig.update_xaxes(title_text="Language Model Layer", row=1, col=1)
    fig.update_xaxes(title_text="Language Model Layer", row=1, col=2)
    fig.update_yaxes(title_text="FIE (Cohen's d)", row=1, col=1)

    save_fig(fig, output_dir, "D3_scrambled_gray_vs_mooney")


# ============================================================
# SECTION E: CONVERGENT SUMMARY
# ============================================================

def plot_e1_convergence_heatmap(projection_metrics, behavioral_fie,
                                scram_projection_metrics, scram_behavioral_fie,
                                peak_layer, output_dir):
    """E1: Convergence summary heatmap/table."""
    print_section("E1: CONVERGENCE SUMMARY")

    peak_idx = int(np.where(projection_metrics['layer'].values == peak_layer)[0][0])

    # Build convergence table
    methods = ['Face projection', 'P(correct)']
    conditions = ['Overall', 'Gray', 'Mooney', 'Scrambled']

    # Projection at peak layer
    proj_overall = projection_metrics['fie_overall_d'].values[peak_idx]
    proj_gray = projection_metrics['fie_gray_d'].values[peak_idx]
    proj_mooney = projection_metrics['fie_mooney_d'].values[peak_idx]
    proj_scram = scram_projection_metrics['fie_overall_d'].values[peak_idx]

    pf_overall = behavioral_fie['overall']['d']
    pf_gray = behavioral_fie['gray']['d']
    pf_mooney = behavioral_fie['mooney']['d']
    pf_scram = scram_behavioral_fie['overall']['d']

    data = np.array([
        [proj_overall, proj_gray, proj_mooney, proj_scram],
        [pf_overall, pf_gray, pf_mooney, pf_scram],
    ])

    # Console table
    print(f"\n  FIE Cohen's d at peak layer:")
    print(f"  Projection peak: layer {peak_layer}")
    print(f"\n  {'Method':<14} {'Overall':>10} {'Gray':>10} {'Mooney':>10} {'Scrambled':>10}")
    print("  " + "-" * 54)
    for i, method in enumerate(methods):
        vals = [f"{data[i,j]:+.3f}" if not np.isnan(data[i,j]) else "N/A" for j in range(4)]
        print(f"  {method:<14} {vals[0]:>10} {vals[1]:>10} {vals[2]:>10} {vals[3]:>10}")

    # Save convergence CSV
    conv_rows = []
    for i, method in enumerate(methods):
        for j, cond in enumerate(conditions):
            conv_rows.append({
                'method': method,
                'condition': cond,
                'fie_cohens_d': data[i, j],
            })
    conv_df = pd.DataFrame(conv_rows)
    conv_df.to_csv(output_dir / "convergence_summary.csv", index=False)
    print(f"  Saved: convergence_summary.csv")

    # Heatmap
    display_data = np.where(np.isnan(data), 0, data)
    text_data = [[f"{data[i,j]:+.3f}" if not np.isnan(data[i,j]) else "N/A"
                  for j in range(len(conditions))] for i in range(len(methods))]

    fig = go.Figure(go.Heatmap(
        z=display_data,
        x=conditions,
        y=methods,
        text=text_data,
        texttemplate="%{text}",
        textfont=dict(size=14),
        colorscale='RdBu',
        zmid=0,
        colorbar_title="FIE (d)",
    ))

    fig.update_layout(
        title=f"Convergence Summary: FIE Cohen's d at Peak Layer<br>"
              f"<sub>Peak layer {peak_layer} selected on calibration half; "
              f"projection: face-axis change; behavior: performance change</sub>",
        height=300, width=700,
        margin=dict(t=100),
    )
    save_fig(fig, output_dir, "E1_convergence_heatmap")


# ============================================================
# SECTION F: CENTRING ROBUSTNESS
# ============================================================

def _proj_under_scheme(acts, direction, center, normalise):
    """Project activations onto `direction` under one centring/normalisation scheme.

    normalise='centred_norm' -> cosine with the centred vector (legacy)
    normalise='raw_norm'     -> cosine with the model's own origin
    normalise='none'         -> raw dot product
    """
    a = acts if center is None else acts - center
    dots = a @ direction
    if normalise == 'none':
        return dots
    denom = np.linalg.norm(a if normalise == 'centred_norm' else acts, axis=1)
    return np.where(denom > 0, dots / denom, 0.0)


def section_f_centering_robustness(act_ana, df_ana, act_scram_ana, df_scram_ana,
                                   act_calib, df_calib, act_scram_calib,
                                   face_directions, peak_layer, output_dir):
    """F1: FIE / three-way / scrambled effects under every centring scheme.

    The face direction is identical under all schemes — only the measure built
    from it changes. Schemes differ in which population defines the centring
    reference and whether the projection is divided by a per-stimulus norm.
    """
    print_section("F1: CENTRING ROBUSTNESS")

    gi_calib = (df_calib['condition'] == 'gray_intact').values
    act_calib_all = np.concatenate([act_calib, act_scram_calib], axis=0)

    # Slim frames: the clustered tests need only these columns, and copying the
    # full ~80-column activation frame once per scheme x layer is wasteful.
    keys = ['base_name', 'is_face_stimulus', 'is_flipped', 'is_mooney']
    ana_keys = df_ana[keys].copy()
    scram_keys = df_scram_ana[keys].copy()

    # (label, centre-source, normalisation)
    schemes = [
        ("A: centred cosine, unscrambled pool (legacy)", 'unscram', 'centred_norm'),
        ("B: centred cosine, gray_intact pool",          'gray',    'centred_norm'),
        ("C: cosine, no centring",                       'none',    'raw_norm'),
        ("D: raw projection (INVARIANT, primary)",       'none',    'none'),
        ("E: centred cosine, all-condition pool",        'all',     'centred_norm'),
    ]

    rows = []
    for label, csrc, norm in schemes:
        for layer_idx in range(NUM_LM_LAYERS):
            d = face_directions[layer_idx]
            if csrc == 'unscram':
                c = act_calib[:, layer_idx, :].mean(axis=0)
            elif csrc == 'gray':
                c = act_calib[gi_calib, layer_idx, :].mean(axis=0)
            elif csrc == 'all':
                c = act_calib_all[:, layer_idx, :].mean(axis=0)
            else:
                c = None

            a = ana_keys.copy()
            a['v'] = _proj_under_scheme(act_ana[:, layer_idx, :], d, c, norm)
            s = scram_keys.copy()
            s['v'] = _proj_under_scheme(act_scram_ana[:, layer_idx, :], d, c, norm)

            three_way = clustered_threeway_test(a, 'v')
            rows.append({
                'scheme': label, 'layer': layer_idx,
                'fie_overall_d': clustered_fie_test(a, 'v')['d'],
                'fie_gray_d': clustered_fie_test(a, 'v', (~a['is_mooney']).values)['d'],
                'fie_mooney_d': clustered_fie_test(a, 'v', a['is_mooney'].values)['d'],
                'three_way_d': three_way['d'],
                'three_way_p': three_way['p'],
                'scrambled_fie_d': clustered_fie_test(s, 'v')['d'],
            })

    rob = pd.DataFrame(rows)
    rob.to_csv(output_dir / "F1_centering_robustness.csv", index=False)

    peak = rob[rob['layer'] == peak_layer]
    print(f"\n  At peak layer {peak_layer} (held-out analysis half):")
    print(f"\n  {'Scheme':<46} {'FIE':>7} {'gray':>7} {'mooney':>7} {'3-way':>7} {'scram':>7}")
    print("  " + "-" * 86)
    for _, r in peak.iterrows():
        print(f"  {r['scheme']:<46} {r['fie_overall_d']:>+7.2f} {r['fie_gray_d']:>+7.2f} "
              f"{r['fie_mooney_d']:>+7.2f} {r['three_way_d']:>+7.2f} {r['scrambled_fie_d']:>+7.2f}")

    spread = peak['three_way_d'].max() - peak['three_way_d'].min()
    print(f"\n  Three-way d ranges {peak['three_way_d'].min():+.2f} to "
          f"{peak['three_way_d'].max():+.2f} across schemes (spread {spread:.2f}).")
    print("  The FIE itself is robust; the Mooney amplification is not.")

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=['Face inversion effect (overall)',
                                        'Three-way (Mooney amplification)'],
                        shared_xaxes=True)
    colors = ['indianred', 'darkorange', 'mediumseagreen', 'steelblue', 'darkorchid']
    for (label, _, _), color in zip(schemes, colors):
        sub = rob[rob['scheme'] == label]
        primary = 'INVARIANT' in label
        style = dict(color=color, width=3.5 if primary else 2,
                     dash=None if primary else 'dot')
        for col_idx, metric in enumerate(['fie_overall_d', 'three_way_d'], 1):
            fig.add_trace(go.Scatter(
                x=sub['layer'], y=sub[metric], mode='lines+markers', name=label,
                line=style, marker=dict(size=7 if primary else 5),
                legendgroup=label, showlegend=(col_idx == 1),
            ), row=1, col=col_idx)

    fig.add_hline(y=0, line_dash='dash', line_color='gray', opacity=0.5)
    fig.update_layout(
        title="Centring Robustness: the FIE survives every scheme, "
              "the Mooney amplification does not<br>"
              "<sub>Same face direction throughout; only the projection measure differs. "
              "Solid = invariant primary measure</sub>",
        height=560, width=1200, margin=dict(t=110, b=140),
        legend=dict(orientation='h', yanchor='top', y=-0.18, xanchor='center', x=0.5),
    )
    fig.update_xaxes(title_text="Language Model Layer", row=1, col=1)
    fig.update_xaxes(title_text="Language Model Layer", row=1, col=2)
    fig.update_yaxes(title_text="FIE (Cohen's d)", row=1, col=1)
    fig.update_yaxes(title_text="Three-way (Cohen's d)", row=1, col=2)
    save_fig(fig, output_dir, "F1_centering_robustness")

    return rob


# ============================================================
# MAIN
# ============================================================

def main():
    # --- Setup output directory ---
    output_dir = OUTPUT_DIR / "holistic_analysis"
    output_dir.mkdir(exist_ok=True, parents=True)

    # --- Load data ---
    # load_activations calls detect_model_constants() which updates the module
    # globals; re-bind our local names so the rest of this script sees them.
    global NUM_LM_LAYERS, HIDDEN_DIM
    activations, df, npz_path = load_activations(args.activations_file)
    NUM_LM_LAYERS = analysis_utils.NUM_LM_LAYERS
    HIDDEN_DIM = analysis_utils.HIDDEN_DIM

    # --- Filter warped ---
    if not args.include_warped:
        keep_mask = ~df['is_warped'].values
        df = df[keep_mask].reset_index(drop=True)
        activations = activations[keep_mask]
        print(f"  Filtered warped: {keep_mask.sum()} stimuli retained")
    else:
        print(f"  Including warped stimuli")

    # --- Split into unscrambled / scrambled subsets ---
    unscram_mask = ~df['is_scrambled'].values
    scram_mask = df['is_scrambled'].values

    df_unscram = df[unscram_mask].reset_index(drop=True)
    act_unscram = activations[unscram_mask]

    df_scram = df[scram_mask].reset_index(drop=True)
    act_scram = activations[scram_mask]

    # --- Calibration / analysis split by base image ---
    # The calibration half provides the face directions, the centering means,
    # and the peak-layer selection; FIE statistics are reported on the held-out
    # analysis half. With --no-split both halves are the full dataset (legacy
    # in-sample behavior — biases the gray-condition FIE and the peak-layer d).
    if args.no_split:
        print("\n  --no-split: calibration = analysis = full dataset (in-sample)")
        calib_row_mask = np.ones(len(df_unscram), dtype=bool)
        ana_row_mask = np.ones(len(df_unscram), dtype=bool)
        ana_scram_mask = np.ones(len(df_scram), dtype=bool)
        n_calib_bases = df_unscram['base_name'].nunique()
        n_ana_bases = n_calib_bases
    else:
        calib_bases, analysis_bases = split_base_images(df_unscram, args.split_seed)
        calib_row_mask = df_unscram['base_name'].isin(calib_bases).values
        ana_row_mask = df_unscram['base_name'].isin(analysis_bases).values
        ana_scram_mask = df_scram['base_name'].isin(analysis_bases).values
        n_calib_bases, n_ana_bases = len(calib_bases), len(analysis_bases)

    # Calibration-half scrambled rows — needed only by the Section F scheme
    # whose centring pool spans all eight conditions.
    calib_scram_mask = (np.ones(len(df_scram), dtype=bool) if args.no_split
                        else df_scram['base_name'].isin(calib_bases).values)

    df_calib = df_unscram[calib_row_mask].reset_index(drop=True)
    act_calib = act_unscram[calib_row_mask]

    df_ana = df_unscram[ana_row_mask].reset_index(drop=True)
    act_ana = act_unscram[ana_row_mask]

    df_scram_ana = df_scram[ana_scram_mask].reset_index(drop=True)
    act_scram_ana = act_scram[ana_scram_mask]

    # --- Dataset summary ---
    print_section("DATASET SUMMARY")
    print(f"  Total stimuli: {len(df)}")
    print(f"  Unscrambled: {len(df_unscram)} ({df_unscram['is_face_stimulus'].sum()} face, "
          f"{(~df_unscram['is_face_stimulus']).sum()} object)")
    print(f"  Scrambled:   {len(df_scram)} ({df_scram['is_face_stimulus'].sum()} face, "
          f"{(~df_scram['is_face_stimulus']).sum()} object)")
    print(f"  Split: {n_calib_bases} calibration / {n_ana_bases} analysis base images "
          f"(seed {args.split_seed}{', NO SPLIT' if args.no_split else ''})")
    print(f"  Analysis half: {len(df_ana)} unscrambled, {len(df_scram_ana)} scrambled stimuli")
    print(f"  Unscrambled conditions: {sorted(df_unscram['condition'].unique())}")
    print(f"  Scrambled conditions:   {sorted(df_scram['condition'].unique())}")
    print(f"  Output directory: {output_dir}")

    # --- Compute face directions and centering means (calibration half only) ---
    print_section("COMPUTING DERIVED FEATURES")
    face_directions = compute_face_directions(act_calib, df_calib)

    # One shared reference (calibration unscrambled population) for every
    # subset, so projections are comparable across subsets and plots. The
    # z-scoring scalars are per-layer constants, so they cannot affect any
    # contrast; the centring means feed only the legacy cosine column.
    center_means = compute_layer_means(act_calib)
    proj_ref = compute_projection_reference(act_calib, face_directions)

    df_calib = compute_derived_features(act_calib, df_calib, face_directions,
                                        center_means, proj_ref)
    df_ana = compute_derived_features(act_ana, df_ana, face_directions,
                                      center_means, proj_ref)
    df_scram_ana = compute_derived_features(act_scram_ana, df_scram_ana,
                                            face_directions, center_means, proj_ref)

    best_layer, best_d = find_best_layer(df_calib, PROJ)
    print(f"  Best discriminating layer (calibration): {best_layer} (Cohen's d = {best_d:+.3f})")

    # --- A4 validation: grouped CV over all unscrambled data ---
    df_unscram, lr_acc_df = compute_lr_predictions(act_unscram, df_unscram)
    projection_acc_df = compute_projection_cv_accuracy(act_unscram, df_unscram)

    # --- Compute FIE metrics: face projection (invariant measure) ---
    print_section("COMPUTING FIE METRICS — FACE PROJECTION (image-level clustered tests)")
    projection_metrics = compute_fie_metrics(df_ana, PROJ)
    scram_projection_metrics = compute_fie_metrics(df_scram_ana, PROJ)

    # Peak layer: selected on the CALIBRATION half, reported on the analysis half.
    # Restrict to transformer layers (>= 1); layer 0 is the projected vision
    # features (LM input), not a language-model computation stage, so it is a
    # poor choice for the "where face processing happens" headline figures.
    calib_projection_metrics = compute_fie_metrics(df_calib, PROJ)
    eligible = calib_projection_metrics[calib_projection_metrics['layer'] >= 1]
    peak_layer = int(eligible.loc[eligible['fie_overall_d'].abs().idxmax(), 'layer'])
    print(f"  Peak FIE layer (selected on calibration half, layers >= 1): {peak_layer}")

    # --- Behavioral FIE (analysis half) ---
    behavioral_fie = behavioral_fie_summary(df_ana)
    scram_behavioral_fie = behavioral_fie_summary(df_scram_ana)

    print_behavioral_fie(behavioral_fie)
    pd.DataFrame.from_dict(behavioral_fie, orient='index').rename_axis('contrast').to_csv(
        output_dir / 'behavioral_fie_pcorrect.csv')
    pd.DataFrame.from_dict(scram_behavioral_fie, orient='index').rename_axis('contrast').to_csv(
        output_dir / 'behavioral_fie_scrambled_pcorrect.csv')

    # --- Save metrics CSVs ---
    projection_metrics.to_csv(output_dir / "fie_metrics_projection.csv", index=False)
    scram_projection_metrics.to_csv(output_dir / "fie_metrics_scrambled_projection.csv", index=False)
    print(f"  Saved FIE metrics CSVs")

    # ============================================================
    # SECTION A: ESTABLISHING FACE SELECTIVITY
    # ============================================================
    # A1/A2 are purely behavioral (no face direction involved) — full dataset.
    df_all = pd.concat([df_unscram, df_scram], ignore_index=True)
    plot_a1_accuracy_by_condition(df_all, output_dir)
    plot_a2_pface_bias(df_all, output_dir)

    # A3 uses face projections — analysis half only (calibration centering).
    df_ana_all = pd.concat([df_ana, df_scram_ana], ignore_index=True)
    plot_a3_dissociation(df_ana_all, output_dir)

    plot_a4_lr_vs_projection_accuracy(lr_acc_df, projection_acc_df, output_dir)

    # ============================================================
    # SECTION B: FACE INVERSION EFFECT — TWO METHODS
    # ============================================================
    plot_b1_fie_two_methods(projection_metrics, behavioral_fie, output_dir)
    plot_b2_projection_interaction_bar(df_ana, projection_metrics, peak_layer, output_dir)
    plot_b3_pcorrect_interaction_bar(df_ana, behavioral_fie, output_dir)
    plot_b4_full_factorial(df_ana, peak_layer, output_dir)

    # ============================================================
    # SECTION C: MOONEY AMPLIFICATION
    # ============================================================
    plot_c1_fie_gray_vs_mooney(projection_metrics, output_dir)
    plot_c2_three_way(projection_metrics, output_dir)

    # ============================================================
    # SECTION D: SCRAMBLED CONTROL
    # ============================================================
    plot_d1_fie_control(projection_metrics, scram_projection_metrics, output_dir)
    plot_d2_scrambled_bar(df_scram_ana, peak_layer, output_dir)
    plot_d3_scrambled_gray_vs_mooney(projection_metrics, scram_projection_metrics, output_dir)

    # ============================================================
    # SECTION E: CONVERGENT SUMMARY
    # ============================================================
    plot_e1_convergence_heatmap(projection_metrics, behavioral_fie,
                                scram_projection_metrics, scram_behavioral_fie,
                                peak_layer, output_dir)

    # ============================================================
    # SECTION F: CENTRING ROBUSTNESS
    # ============================================================
    section_f_centering_robustness(
        act_ana, df_ana, act_scram_ana, df_scram_ana,
        act_calib, df_calib, act_scram[calib_scram_mask],
        face_directions, peak_layer, output_dir)

    # ============================================================
    # CONSOLE SUMMARY
    # ============================================================
    print_section("FINAL SUMMARY: CONFIGURAL FACE PROCESSING IN PALIGEMMA")

    alpha = 0.05 / NUM_LM_LAYERS

    # Peak FIE — projection, at the calibration-selected layer, analysis-half stats
    proj_peak_layer = peak_layer
    proj_peak_idx = int(np.where(projection_metrics['layer'].values == proj_peak_layer)[0][0])
    proj_peak_d = projection_metrics['fie_overall_d'].values[proj_peak_idx]
    proj_peak_p = projection_metrics['fie_overall_p'].values[proj_peak_idx]

    print(f"\n  1. FACE INVERSION EFFECT (FIE)")
    print(f"     (layer selected on calibration half; statistics from held-out analysis half)")
    print(f"     Projection:  d = {proj_peak_d:+.3f} at layer {proj_peak_layer}, "
          f"p = {proj_peak_p:.2e} {'(SIG)' if proj_peak_p < alpha else ''}")
    print(f"     Behavioral P(correct):  d = {behavioral_fie['overall']['d']:+.3f}, "
          f"p = {behavioral_fie['overall']['p']:.2e} {'(SIG)' if behavioral_fie['overall']['p'] < 0.05 else ''}")

    both_positive = proj_peak_d > 0 and behavioral_fie['overall']['d'] > 0
    print(f"     Both methods positive: {'YES' if both_positive else 'NO'}")

    # Mooney amplification. The valid test is the three-way interaction on the
    # raw per-image difference of differences. Comparing fie_gray_d with
    # fie_mooney_d is NOT a test: each is standardised by its own cell SD, so
    # the two are on different scales and can order differently from the
    # interaction they are meant to summarise.
    proj_gray_at_peak = projection_metrics['fie_gray_d'].values[proj_peak_idx]
    proj_mooney_at_peak = projection_metrics['fie_mooney_d'].values[proj_peak_idx]
    three_way_d = projection_metrics['three_way_d'].values[proj_peak_idx]
    three_way_p = projection_metrics['three_way_p'].values[proj_peak_idx]
    mooney_amplifies = three_way_d > 0 and three_way_p < alpha

    print(f"\n  2. MOONEY AMPLIFICATION")
    print(f"     Three-way interaction (the test): d = {three_way_d:+.3f}, "
          f"p = {three_way_p:.2e} {'(SIG)' if three_way_p < alpha else ''}")
    print(f"     Amplifies:  {'YES' if mooney_amplifies else 'NO'}")
    print(f"     Per-condition FIE for reference (separately standardised, "
          f"NOT directly comparable):")
    print(f"       Gray FIE:   d = {proj_gray_at_peak:+.3f}")
    print(f"       Mooney FIE: d = {proj_mooney_at_peak:+.3f}")

    br = behavioral_fie['amplification']
    print(f"     Behavioral P(correct) amplification: effect = {br['effect']:+.4f}, "
          f"95% CI [{br['ci_low']:+.4f}, {br['ci_high']:+.4f}], "
          f"d = {br['d']:+.3f}, p = {br['p']:.2e}")

    # Scrambled control
    scram_proj_d = scram_projection_metrics['fie_overall_d'].values[proj_peak_idx]
    proj_control = abs(scram_proj_d) < abs(proj_peak_d)
    behavioral_control = abs(scram_behavioral_fie['overall']['d']) < abs(behavioral_fie['overall']['d'])

    print(f"\n  3. SCRAMBLED CONTROL")
    print(f"     Projection:  unscrambled d = {proj_peak_d:+.3f}, scrambled d = {scram_proj_d:+.3f} "
          f"-> {'PASSES' if proj_control else 'FAILS'}")
    print(f"     P(correct): unscrambled d = {behavioral_fie['overall']['d']:+.3f}, scrambled d = {scram_behavioral_fie['overall']['d']:+.3f} "
          f"-> {'PASSES' if behavioral_control else 'FAILS'}")

    # Layer localization
    proj_sig_layers = projection_metrics.loc[projection_metrics['fie_overall_p'] < alpha, 'layer'].values

    print(f"\n  4. LAYER LOCALIZATION")
    print(f"     Significant layers (Bonferroni): "
          f"{list(proj_sig_layers.astype(int)) if len(proj_sig_layers) > 0 else 'none'}")

    # Overall verdict
    n_evidence = sum([
        both_positive,
        proj_peak_p < alpha,
        mooney_amplifies,
        proj_control and behavioral_control,
    ])

    print(f"\n  OVERALL VERDICT: {n_evidence}/4 lines of evidence for configural face processing")
    if n_evidence >= 3:
        print(f"  STRONG evidence: PaliGemma exhibits configural face processing signatures!")
    elif n_evidence >= 2:
        print(f"  MODERATE evidence: some configural processing signatures present")
    elif n_evidence >= 1:
        print(f"  WEAK evidence: partial signatures")
    else:
        print(f"  No evidence of configural face processing")

    print(f"\n  Total plots generated: 15")
    print(f"  Output directory: {output_dir}")
    print(f"\nDone! All outputs in: {output_dir}")


if __name__ == "__main__":
    main()
