"""
07_face_direction_geometry.py - Visualise the geometry of the face direction vectors.

Two plots:
  1. Raw dot product vs cosine similarity across layers — shows why cosine sim
     is negative in early layers even though the dot product is positive.
  2. Two-component scatter at key layers — projects each stimulus onto the face
     direction (x) and the grand-mean baseline direction (y), showing how the
     clusters move relative to the origin as depth increases.

This script is a DIAGNOSTIC of the projection measure itself, not a source of
contrast statistics. It deliberately plots the centred cosine alongside the raw
dot product to show where the two diverge — the per-stimulus centred norm in the
denominator is condition-dependent, which is exactly why 06_run_analysis.py uses
the raw (z-scored) projection `face_proj_z` for every contrast and relegates the
centred cosine to the Section F robustness table. Read these plots as an
explanation of that choice; do not read effect sizes off them.

Usage:
  python 07_face_direction_geometry.py
  python 07_face_direction_geometry.py --activations-file path/to/file.npz
"""

import argparse
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import analysis_utils
from analysis_utils import (
    NUM_LM_LAYERS,
    load_activations,
    compute_face_directions,
    save_fig,
    print_section,
)


# ============================================================
# CLI
# ============================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--activations-file", type=str, default=None)
    return p.parse_args()


# ============================================================
# PLOT 1: dot product vs cosine similarity
# ============================================================

def plot_dot_vs_cossim(activations, df, face_directions, output_dir):
    """Compare per-layer mean dot product and cosine similarity for gray_intact
    face and object stimuli. Shows that dot product is positive by construction
    while cosine similarity collapses (and can go negative) in early layers."""
    print_section("PLOT 1: Dot product vs cosine similarity")

    layers = list(range(NUM_LM_LAYERS))
    face_mask = df["is_face_stimulus"].values
    gray_intact_mask = (df["condition"] == "gray_intact").values

    dot_face, dot_obj = [], []
    cos_face, cos_obj = [], []

    for i in layers:
        acts = activations[:, i, :]
        d = face_directions[i]
        acts_c = acts - acts.mean(axis=0)   # centre by per-layer grand mean
        norms_c = np.linalg.norm(acts_c, axis=1)
        dots = acts_c @ d
        cossims = np.where(norms_c > 0, dots / norms_c, 0.0)

        fi = gray_intact_mask & face_mask
        oi = gray_intact_mask & ~face_mask

        dot_face.append(dots[fi].mean())
        dot_obj.append(dots[oi].mean())
        cos_face.append(cossims[fi].mean())
        cos_obj.append(cossims[oi].mean())

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=[
            "Raw dot product  (a · d)",
            "Cosine similarity  (a · d) / ‖a‖",
        ],
    )

    colors = {"face": "royalblue", "object": "tomato"}

    for col, (face_vals, obj_vals, label) in enumerate(
        [
            (dot_face, dot_obj, "dot"),
            (cos_face, cos_obj, "cos"),
        ],
        start=1,
    ):
        fig.add_trace(
            go.Scatter(
                x=layers, y=face_vals, name="Face",
                mode="lines+markers",
                line=dict(color=colors["face"], width=2),
                marker=dict(size=5),
                legendgroup="face",
                showlegend=(col == 1),
            ),
            row=1, col=col,
        )
        fig.add_trace(
            go.Scatter(
                x=layers, y=obj_vals, name="Object",
                mode="lines+markers",
                line=dict(color=colors["object"], width=2),
                marker=dict(size=5),
                legendgroup="object",
                showlegend=(col == 1),
            ),
            row=1, col=col,
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray",
                      opacity=0.6, row=1, col=col)

    fig.update_xaxes(title_text="Language model layer")
    fig.update_yaxes(title_text="Mean dot product (a.u.)", row=1, col=1)
    fig.update_yaxes(title_text="Mean cosine similarity", row=1, col=2)
    fig.update_layout(
        title=(
            "Face direction geometry: centered dot product vs cosine similarity "
            "(gray_intact stimuli)<br>"
            "<sub>Activations centered by per-layer grand mean before projecting. "
            "Zero = population average; positive = more face-like, "
            "negative = more object-like.</sub>"
        ),
        height=480, width=1000,
        legend=dict(orientation="h", yanchor="top", y=-0.20,
                    xanchor="center", x=0.5),
        margin=dict(t=100, b=100),
    )

    save_fig(fig, output_dir, "face_direction_dot_vs_cossim")

    # Console summary
    print(f"\n  {'Layer':<8} {'dot(face)':>12} {'dot(obj)':>12} "
          f"{'cos(face)':>12} {'cos(obj)':>12}")
    print("  " + "-" * 58)
    for i in layers:
        print(f"  {i:<8} {dot_face[i]:>12.4f} {dot_obj[i]:>12.4f} "
              f"{cos_face[i]:>12.4f} {cos_obj[i]:>12.4f}")


# ============================================================
# PLOT 2: two-component scatter at key layers
# ============================================================

def plot_two_component_scatter(activations, df, face_directions, output_dir,
                               layers_to_show=(0, 5, 10, 13, 18)):
    """At each selected layer project gray_intact stimuli onto:
      x = face direction d  (raw dot product)
      y = grand-mean baseline direction g  (raw dot product)

    In early layers y >> x: the clusters sit far from the origin along y, so
    the angle from the origin to any stimulus is nearly perpendicular to the
    face direction — cosine similarity is tiny / negative.
    In late layers x dominates and face/object cleanly separate.
    """
    print_section("PLOT 2: Two-component scatter at key layers")

    face_mask = df["is_face_stimulus"].values
    gray_intact_mask = (df["condition"] == "gray_intact").values

    fig = make_subplots(
        rows=1, cols=len(layers_to_show),
        subplot_titles=[f"Layer {i}" for i in layers_to_show],
        shared_yaxes=False,
    )

    colors_arr = np.where(face_mask[gray_intact_mask], "royalblue", "tomato")

    for col, layer_idx in enumerate(layers_to_show, start=1):
        acts = activations[:, layer_idx, :]  # (n, 2048)
        d = face_directions[layer_idx]       # face direction

        # Grand-mean baseline direction (uncentered, used as y-axis to show
        # how large the common component is relative to the face signal)
        grand_mean = acts.mean(axis=0)
        gm_norm = np.linalg.norm(grand_mean)
        g = grand_mean / gm_norm if gm_norm > 0 else grand_mean

        # Centre activations before projecting onto the face direction (x-axis)
        # so the origin is meaningful: face cluster positive, object negative
        acts_c = acts - grand_mean
        sub_acts_c = acts_c[gray_intact_mask]
        sub_acts_raw = acts[gray_intact_mask]
        x = sub_acts_c @ d      # centered projection onto face direction
        y = sub_acts_raw @ g    # uncentered projection onto baseline (shows scale)

        sub_colors = colors_arr  # already indexed to gray_intact

        # Face stimuli
        fi = face_mask[gray_intact_mask]
        fig.add_trace(
            go.Scatter(
                x=x[fi], y=y[fi], mode="markers",
                marker=dict(color="royalblue", size=4, opacity=0.5),
                name="Face", legendgroup="face",
                showlegend=(col == 1),
            ),
            row=1, col=col,
        )
        # Object stimuli
        fig.add_trace(
            go.Scatter(
                x=x[~fi], y=y[~fi], mode="markers",
                marker=dict(color="tomato", size=4, opacity=0.5),
                name="Object", legendgroup="object",
                showlegend=(col == 1),
            ),
            row=1, col=col,
        )
        # Origin marker
        fig.add_trace(
            go.Scatter(
                x=[0], y=[0], mode="markers",
                marker=dict(color="black", size=10, symbol="x"),
                name="Origin", showlegend=(col == 1),
                legendgroup="origin",
            ),
            row=1, col=col,
        )

        # Annotation: cosine sim = x / sqrt(x^2 + y^2)  (approx, 2D projection)
        mean_cos_approx = float(np.mean(x[fi] / np.sqrt(x[fi]**2 + y[fi]**2 + 1e-12)))
        # Plotly subplot axis refs: first axis is "x"/"y", rest are "x2"/"y2" etc.
        ax_suffix = "" if col == 1 else str(col)
        fig.add_annotation(
            text=f"cos≈{mean_cos_approx:.3f}",
            x=0.05, y=0.95, xanchor="left", yanchor="top",
            showarrow=False,
            font=dict(size=11, color="royalblue"),
            xref=f"x{ax_suffix} domain", yref=f"y{ax_suffix} domain",
        )

    fig.update_xaxes(title_text="← Face direction (d) →", title_font_size=11)
    fig.update_yaxes(title_text="Baseline (grand mean g)", title_font_size=11,
                     row=1, col=1)
    fig.update_layout(
        title=(
            "Gray intact stimuli: centered face projection (x) vs baseline (y)<br>"
            "<sub>Blue=face, Red=object, ✕=origin. x = (a − ā) · d  "
            "(centered, meaningful zero). y = a · g (uncentered, shows common baseline scale). "
            "In early layers y >> x; in late layers x dominates and clusters separate.</sub>"
        ),
        height=420, width=230 * len(layers_to_show),
        legend=dict(orientation="h", yanchor="top", y=-0.25,
                    xanchor="center", x=0.5),
        margin=dict(t=100, b=110),
    )

    save_fig(fig, output_dir, "face_direction_geometry_scatter")


# ============================================================
# MAIN
# ============================================================

def main():
    args = parse_args()

    global NUM_LM_LAYERS
    activations, df, npz_path = load_activations(args.activations_file)
    NUM_LM_LAYERS = analysis_utils.NUM_LM_LAYERS

    # Use unscrambled stimuli only (same as main analysis)
    scram_mask = df["is_scrambled"].fillna(False).astype(bool)
    warp_mask = df["is_warped"].fillna(False).astype(bool)
    keep = ~scram_mask & ~warp_mask
    df = df[keep].reset_index(drop=True)
    activations = activations[keep.values]

    # Use qwen output dir if loading qwen activations, else default
    if "qwen" in str(npz_path).lower():
        output_dir = npz_path.parent / "holistic_analysis_qwen"
    else:
        output_dir = npz_path.parent / "holistic_analysis"
    output_dir.mkdir(exist_ok=True)

    print(f"Stimuli after filtering: {len(df)}")

    face_directions = compute_face_directions(activations, df)

    # Pick ~5 evenly spaced layers for the scatter plot
    n = NUM_LM_LAYERS
    scatter_layers = tuple(sorted(set([0, n//4, n//2, 3*n//4, n-1])))

    plot_dot_vs_cossim(activations, df, face_directions, output_dir)
    plot_two_component_scatter(activations, df, face_directions, output_dir,
                               layers_to_show=scatter_layers)

    print("\nDone. Figures saved to:", output_dir)


if __name__ == "__main__":
    main()
