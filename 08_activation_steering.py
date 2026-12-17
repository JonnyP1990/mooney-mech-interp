"""
08_activation_steering.py - Causal test of the face direction via activation steering.

At inference time, injects alpha * face_direction into the image-token hidden states
at a selected LM layer and measures the resulting change in P(face) behavioural output.

Three experiments, run on disjoint sets of held-out source images:
  1. Layer sweep   — +1× and −1× alpha across all 19 layers, for upright and inverted
                     greyscale and Mooney versions of each image, plus a control in which
                     a random direction orthogonal to the face direction is added at the
                     same magnitude
  2. Alpha sweep   — vary steering magnitude at the layer with the largest
                     direction-specific effect in the layer sweep, with the same control
  3. Propagation   — event-study view of how a −2× intervention at one layer propagates
                     downstream (image-token face projection + logit-lens virtual P(face))
  4. Attention knockout — text positions are prevented from attending to the image
                     tokens from a given decoder layer onwards, to find the point after
                     which the response no longer depends on the image tokens

Steering is applied only to image-token positions (0:256), consistent with how the
face direction was derived from mean-pooled image token activations. Analysis layer 0
is steered/captured at the input to decoder layer 0 (after PaliGemma's image-token
merge), so the layer-0 perturbation is not silently discarded by masked_scatter.

Requires GPU (loads PaliGemma for inference).

The alpha-sweep layer is selected from the layer sweep (see select_steering_layer),
NOT taken as the most-decodable layer: max decodability ≠ max causal efficacy
(steering the most face-selective deep layer is causally inert). Override with
--layer; with --skip-layer-sweep and no --layer it falls back to layer 7.

Usage:
  python 08_activation_steering.py
  python 08_activation_steering.py --layer 6 --n-per-condition 30
  python 08_activation_steering.py --activations-file path/to/file.npz --seed 42
  python 08_activation_steering.py --skip-layer-sweep   # alpha sweep only
"""

import argparse
import hashlib
import json
import random
import warnings
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image
from tqdm import tqdm
import torch

warnings.filterwarnings("ignore")

from analysis_utils import (
    NUM_LM_LAYERS,
    load_activations,
    compute_face_directions,
    compute_derived_features,
    compute_projection_reference,
    split_base_images,
    find_best_layer,
    save_fig,
    print_section,
)

PROJECT_DIR = Path(__file__).parent
STIMULI_DIR = PROJECT_DIR / "mooney_stimuli"
OUTPUT_DIR = PROJECT_DIR / "experiment_results" / "holistic_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_IMAGE_TOKENS = 256
PROMPT = "<image>Is this a FACE or OBJECT?"

# Fallback layer for the alpha sweep when the layer sweep is skipped and --layer
# is not given. Normally the layer is selected from the layer sweep on disjoint
# stimuli (select_steering_layer). It is NOT the maximum-decodability layer from
# find_best_layer: the most face-selective layer is causally inert under
# steering — image-token perturbations there arrive too late to reach the answer
# token — so an alpha sweep run at it shows a flat (misleading) dose-response.
DEFAULT_ALPHA_SWEEP_LAYER = 7


# ============================================================
# CLI
# ============================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--activations-file", type=str, default=None,
                   help="NPZ path (auto-detects latest if omitted)")
    p.add_argument("--layer", type=int, default=None,
                   help="LM layer to steer for alpha sweep (default: selected from the "
                        "layer sweep; the most-decodable layer is causally inert)")
    p.add_argument("--n-per-condition", type=int, default=50,
                   help="Source images per category for alpha sweep (default: 50)")
    p.add_argument("--n-layer-sweep", type=int, default=50,
                   help="Source images per category for layer sweep (default: 50)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-layer-sweep", action="store_true")
    p.add_argument("--skip-propagation", action="store_true")
    p.add_argument("--n-propagation", type=int, default=30,
                   help="Face source images for propagation experiment (default: 30)")
    p.add_argument("--skip-knockout", action="store_true")
    p.add_argument("--n-knockout", type=int, default=50,
                   help="Source images per category for attention knockout (default: 50)")
    p.add_argument("--split-seed", type=int, default=42,
                   help="Seed for the calibration/analysis base-image split "
                        "(must match 06_run_analysis.py to share the split)")
    p.add_argument("--output-dir", type=str, default=None,
                   help="Where to write results and figures (default: experiment_results/holistic_analysis)")
    p.add_argument("--no-split", action="store_true",
                   help="Derive face directions from the full dataset instead of the "
                        "calibration half (in-sample; steers stimuli along a direction "
                        "they helped define)")
    return p.parse_args()


# ============================================================
# MODEL
# ============================================================

def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor
    processor = PaliGemmaProcessor.from_pretrained("google/paligemma-3b-mix-224")
    model = PaliGemmaForConditionalGeneration.from_pretrained(
        "google/paligemma-3b-mix-224",
        dtype=torch.float16,
        device_map="auto",
        attn_implementation="eager",
    )
    model.eval()
    print("Model loaded.\n")
    return model, processor, device


def get_pface(model, processor, image, device):
    """Single forward pass; returns P(face) scalar (no steering)."""
    inputs = processor(text=PROMPT, images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits[0, -1].float()
    probs = torch.softmax(logits, dim=-1)
    return _extract_pface(probs, processor)


def _extract_pface(probs, processor):
    face_p, obj_p = 0.0, 0.0
    for tok in ["face", "FACE", "Face"]:
        ids = processor.tokenizer.encode(tok, add_special_tokens=False)
        if len(ids) == 1:
            face_p += probs[ids[0]].item()
    for tok in ["object", "OBJECT", "Object"]:
        ids = processor.tokenizer.encode(tok, add_special_tokens=False)
        if len(ids) == 1:
            obj_p += probs[ids[0]].item()
    total = face_p + obj_p
    return face_p / total if total > 0 else 0.5


# ============================================================
# STEERING HOOK
# ============================================================

def _add_steer_to_image_tokens(hidden, direction_tensor, alpha):
    """Return a copy of `hidden` with alpha*direction added to image-token rows."""
    steer = direction_tensor.to(device=hidden.device, dtype=hidden.dtype)
    hidden = hidden.clone()
    hidden[:, :NUM_IMAGE_TOKENS, :] += alpha * steer
    return hidden


@contextmanager
def steering_hook(model, analysis_layer_idx, direction_tensor, alpha):
    """Add alpha * direction to image-token hidden states at analysis_layer_idx.

    Analysis layer mapping (matches outputs.hidden_states indexing in script 05):
      0       → the normalized hidden state that ENTERS decoder layer 0, i.e.
                outputs.hidden_states[0]. Implemented as a forward PRE-hook on
                layers[0] (modifying its input), NOT a hook on embed_tokens.
                PaliGemma overwrites embed_tokens output for the 256 image-token
                positions via masked_scatter AFTER the embedding call, so a hook
                on embed_tokens output is silently discarded for exactly the
                positions we steer. The pre-hook on layers[0] runs after the
                image merge and after Gemma's sqrt(hidden_size) scaling, so the
                perturbation is both effective and in the same units as the
                captured layer-0 activation / face direction.
      1 – 18  → output of decoder layer (analysis_layer_idx - 1).
    """

    if analysis_layer_idx == 0:
        target = model.language_model.layers[0]

        def pre_hook_fn(module, args, kwargs):
            if len(args) > 0:
                return (_add_steer_to_image_tokens(args[0], direction_tensor, alpha),
                        ) + tuple(args[1:]), kwargs
            kwargs = dict(kwargs)
            kwargs["hidden_states"] = _add_steer_to_image_tokens(
                kwargs["hidden_states"], direction_tensor, alpha)
            return args, kwargs

        handle = target.register_forward_pre_hook(pre_hook_fn, with_kwargs=True)
    else:
        target = model.language_model.layers[analysis_layer_idx - 1]

        def hook_fn(module, input, output):
            # GemmaDecoderLayer returns a plain tensor in this version, but guard
            # for the tuple form just in case.
            hidden = output[0] if isinstance(output, tuple) else output
            steered = _add_steer_to_image_tokens(hidden, direction_tensor, alpha)
            if isinstance(output, tuple):
                return (steered,) + tuple(output[1:])
            return steered

        handle = target.register_forward_hook(hook_fn)

    try:
        yield
    finally:
        handle.remove()


def run_steered(model, processor, image, device, layer_idx, direction_tensor, alpha):
    """Forward pass with steering; returns P(face)."""
    inputs = processor(text=PROMPT, images=image, return_tensors="pt").to(device)
    return pface_from_inputs(model, processor, inputs, layer_idx, direction_tensor, alpha)


def pface_from_inputs(model, processor, inputs, layer_idx=None, direction_tensor=None,
                      alpha=0.0):
    """P(face) for preprocessed inputs, optionally steered. Lets the sweeps
    preprocess each image once instead of once per forward pass."""
    ctx = (steering_hook(model, layer_idx, direction_tensor, alpha)
           if layer_idx is not None else nullcontext())
    with ctx:
        with torch.no_grad():
            outputs = model(**inputs)
    probs = torch.softmax(outputs.logits[0, -1].float(), dim=-1)
    return _extract_pface(probs, processor)


@contextmanager
def block_text_to_image_attention(model, first_layer):
    """Stop text positions attending to image tokens in decoder layers >= first_layer.

    Each decoder layer receives a 4-D additive attention mask (zeros for this
    prompt: every position may attend to every other). A pre-hook on the affected
    layers sets the [text rows, image columns] block to the most negative value,
    so from that layer on the text positions, including the answer position, can
    no longer read the image tokens. Image tokens are otherwise untouched.
    Decoder layer j reads the stage-j hidden states, so first_layer = k leaves
    image-token stages 0..k-1 readable.
    """
    def pre_hook(module, args, kwargs):
        mask = kwargs["attention_mask"].clone()
        mask[:, :, NUM_IMAGE_TOKENS:, :NUM_IMAGE_TOKENS] = torch.finfo(mask.dtype).min
        kwargs = dict(kwargs)
        kwargs["attention_mask"] = mask
        return args, kwargs

    handles = [layer.register_forward_pre_hook(pre_hook, with_kwargs=True)
               for layer in model.language_model.layers[first_layer:]]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def as_steer_tensor(direction):
    """Shape (1, 1, hidden): broadcasts over (batch, token position, hidden)."""
    return torch.tensor(direction, dtype=torch.float16).unsqueeze(0).unsqueeze(0)


def random_orthogonal_direction(direction, rng):
    """Unit vector drawn uniformly from the subspace orthogonal to `direction`.

    Control for the specificity of steering: added at the same magnitude as the
    face direction, it perturbs the image tokens equally strongly without moving
    them along the face--object axis.
    """
    v = rng.standard_normal(direction.shape[0])
    v -= (v @ direction) * direction
    return v / np.linalg.norm(v)


# ============================================================
# STIMULUS SAMPLING
# ============================================================

def sample_base_images(pool_df, n_per_category, seed, exclude=(), categories=(True, False)):
    """Sample source images per category, avoiding any in `exclude`.

    Sampling source images (not stimuli) means every condition of an experiment
    uses the same images, and lets the experiments use disjoint image sets.
    """
    rng = random.Random(seed)
    chosen = []
    for is_face in categories:
        names = sorted(set(pool_df.loc[pool_df["is_face_stimulus"] == is_face, "base_name"])
                       - set(exclude))
        chosen += rng.sample(names, min(n_per_category, len(names)))
    return chosen


def stimuli_for(pool_df, base_names, conditions):
    """All rows of `conditions` for the given source images, in a stable order."""
    rows = pool_df[pool_df["base_name"].isin(base_names) & pool_df["condition"].isin(conditions)]
    return rows.sort_values(["base_name", "condition"]).reset_index(drop=True)


# ============================================================
# EXPERIMENT 1: ALPHA SWEEP
# ============================================================

def run_alpha_sweep(model, processor, device, sample_df, face_directions,
                    target_layer, alpha_values, seed):
    """For each stimulus × alpha, run steered forward pass and record P(face).

    Each stimulus is also steered along one random direction orthogonal to the
    face direction at every positive magnitude (steer == "random"); the sign of
    a random direction is arbitrary, so negative magnitudes add nothing.
    """
    print_section(f"EXPERIMENT 2: ALPHA SWEEP (layer {target_layer})")

    d = face_directions[target_layer]
    d_tensor = as_steer_tensor(d)

    results = []
    for stim_idx, (_, row) in enumerate(tqdm(list(sample_df.iterrows()), desc="Alpha sweep")):
        img_path = STIMULI_DIR / row["output_path"]
        if not img_path.exists():
            continue
        image = Image.open(img_path).convert("RGB")
        inputs = processor(text=PROMPT, images=image, return_tensors="pt").to(device)
        rng = np.random.default_rng([seed, target_layer, stim_idx])
        control_tensor = as_steer_tensor(random_orthogonal_direction(d, rng))

        def record(steer, alpha, p):
            results.append({
                "base_name": row["base_name"],
                "condition": row["condition"],
                "is_face": row["is_face_stimulus"],
                "image_type": "mooney" if row["is_mooney"] else "gray",
                "is_flipped": row["is_flipped"],
                "steer": steer,
                "alpha": alpha,
                "p_face": p,
            })

        for alpha in alpha_values:
            if alpha == 0.0:
                record("face", alpha, pface_from_inputs(model, processor, inputs))
                continue
            record("face", alpha, pface_from_inputs(
                model, processor, inputs, target_layer, d_tensor, alpha))
            if alpha > 0:
                record("random", alpha, pface_from_inputs(
                    model, processor, inputs, target_layer, control_tensor, alpha))

    return pd.DataFrame(results)


# ============================================================
# EXPERIMENT 2: LAYER SWEEP
# ============================================================

def run_layer_sweep(model, processor, device, sample_df, face_directions,
                    layer_alpha_scales, seed):
    """For each stimulus, record baseline P(face) then steered P(face) at every layer.

    Both positive (+1×) and negative (-1×) steering are applied at each layer so
    that the perturbation magnitude is comparable across layers and both ceiling
    (face stimuli) and floor (object stimuli) effects are visible. A third pass
    adds a random direction orthogonal to the face direction at the same
    magnitude (direction == "random"), drawn afresh for every stimulus and layer,
    so the control averages over many directions.
    """
    print_section("EXPERIMENT 1: LAYER SWEEP (±1× per-layer natural separation)")

    results = []
    for stim_idx, (_, row) in enumerate(tqdm(list(sample_df.iterrows()), desc="Layer sweep")):
        img_path = STIMULI_DIR / row["output_path"]
        if not img_path.exists():
            continue
        image = Image.open(img_path).convert("RGB")
        inputs = processor(text=PROMPT, images=image, return_tensors="pt").to(device)
        rng = np.random.default_rng([seed, stim_idx])

        # Baseline (no steering)
        p_baseline = pface_from_inputs(model, processor, inputs)

        for layer_idx in range(NUM_LM_LAYERS):
            scale = layer_alpha_scales[layer_idx]
            d = face_directions[layer_idx]
            steers = [("positive", d, scale), ("negative", d, -scale),
                      ("random", random_orthogonal_direction(d, rng), scale)]

            for direction, vector, alpha in steers:
                p_steered = pface_from_inputs(model, processor, inputs, layer_idx,
                                              as_steer_tensor(vector), alpha)
                results.append({
                    "base_name": row["base_name"],
                    "condition": row["condition"],
                    "is_face": row["is_face_stimulus"],
                    "image_type": "mooney" if row["is_mooney"] else "gray",
                    "is_flipped": row["is_flipped"],
                    "layer": layer_idx,
                    "direction": direction,
                    "alpha": alpha,
                    "p_face_baseline": p_baseline,
                    "p_face_steered": p_steered,
                    "delta_p_face": p_steered - p_baseline,
                })

    return pd.DataFrame(results)


def select_steering_layer(df_layers):
    """Layer with the largest direction-specific reduction in P(face) for faces.

    Direction-specific = change under −1× face-direction steering minus the change
    under the magnitude-matched random direction, so a layer where any large
    perturbation disrupts the response is not selected for that reason alone.
    Layer 18 is excluded (structural zero). Returns (layer, per-layer series).
    """
    faces = df_layers[df_layers["is_face"] & (df_layers["layer"] < NUM_LM_LAYERS - 1)]
    means = faces.groupby(["layer", "direction"])["delta_p_face"].mean().unstack("direction")
    specific = means["negative"] - means["random"]
    return int(specific.idxmin()), specific


# ============================================================
# PLOTS
# ============================================================

def plot_alpha_sweep(df, alpha_scale, target_layer, output_dir):
    """P(face) vs alpha for each condition, at the target layer."""

    # Normalise alpha to units of natural face–object separation
    df = df.copy()
    df["alpha_norm"] = df["alpha"] / alpha_scale

    conditions = [
        ("gray",   False, "royalblue",  "solid",  "Gray face (upright)"),
        ("gray",   True,  "royalblue",  "dash",   "Gray face (inverted)"),
        ("mooney", False, "green",      "solid",  "Mooney face (upright)"),
        ("mooney", True,  "green",      "dash",   "Mooney face (inverted)"),
        ("gray",   False, "tomato",     "solid",  "Gray object (upright)"),
        ("gray",   True,  "tomato",     "dash",   "Gray object (inverted)"),
        ("mooney", False, "orange",     "solid",  "Mooney object (upright)"),
        ("mooney", True,  "orange",     "dash",   "Mooney object (inverted)"),
    ]

    face_conditions = [(img, flip, col, dash, lbl)
                       for img, flip, col, dash, lbl in conditions
                       if "face" in lbl.lower()]
    obj_conditions  = [(img, flip, col, dash, lbl)
                       for img, flip, col, dash, lbl in conditions
                       if "object" in lbl.lower()]

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Face stimuli", "Object stimuli"],
        shared_yaxes=True,
    )

    for col_idx, cond_list in enumerate([face_conditions, obj_conditions], start=1):
        is_face_val = (col_idx == 1)
        for img_type, is_flip, color, dash, label in cond_list:
            mask = (
                (df["is_face"] == is_face_val) &
                (df["image_type"] == img_type) &
                (df["is_flipped"] == is_flip)
            )
            sub = df[mask].groupby("alpha_norm")["p_face"].agg(["mean", "sem"]).reset_index()
            if sub.empty:
                continue
            fig.add_trace(go.Scatter(
                x=sub["alpha_norm"], y=sub["mean"],
                error_y=dict(type="data", array=sub["sem"].fillna(0), visible=True,
                             thickness=1, width=3),
                mode="lines+markers",
                name=label,
                line=dict(color=color, dash=dash, width=2),
                marker=dict(size=5),
                legendgroup=label,
                showlegend=True,
            ), row=1, col=col_idx)

        fig.add_vline(x=0, line_dash="dash", line_color="gray",
                      opacity=0.5, row=1, col=col_idx)
        fig.add_hline(y=0.5, line_dash="dot", line_color="gray",
                      opacity=0.3, row=1, col=col_idx)

    fig.update_xaxes(title_text="Steering magnitude (× natural face–object separation)")
    fig.update_yaxes(title_text="P(face)", range=[0, 1], row=1, col=1)
    fig.update_layout(
        title=(
            f"Activation steering at LM layer {target_layer}: effect on P(face)<br>"
            "<sub>α = 0: unmodified model. α > 0: face direction amplified. "
            "α < 0: face direction suppressed.</sub>"
        ),
        height=500, width=1050,
        legend=dict(orientation="v", x=1.01, y=0.5),
        margin=dict(t=100, r=160),
    )
    save_fig(fig, output_dir, f"steering_alpha_sweep_layer_{target_layer}")


def plot_layer_sweep(df, scale_layer, output_dir):
    """ΔP(face) vs layer for positive and negative steering, side by side.

    Left panel (positive, α = +1×): primarily affects object stimuli (floor → up).
    Right panel (negative, α = −1×): primarily affects face stimuli (ceiling → down).
    """
    line_specs = [
        (True,  False, "royalblue", "solid", "Face (upright)"),
        (True,  True,  "royalblue", "dash",  "Face (inverted)"),
        (False, False, "tomato",    "solid", "Object (upright)"),
        (False, True,  "tomato",    "dash",  "Object (inverted)"),
    ]

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=[
            "Positive steering (α = +1×): face direction amplified",
            "Negative steering (α = −1×): face direction suppressed",
        ],
        shared_yaxes=True,
    )

    for col_idx, direction in enumerate(["positive", "negative"], start=1):
        sub_df = df[df["direction"] == direction]
        for is_face, is_flip, color, dash, label in line_specs:
            mask = (sub_df["is_face"] == is_face) & (sub_df["is_flipped"] == is_flip)
            grp = (sub_df[mask]
                   .groupby("layer")["delta_p_face"]
                   .agg(["mean", "sem"])
                   .reset_index())
            if grp.empty:
                continue
            fig.add_trace(go.Scatter(
                x=grp["layer"], y=grp["mean"],
                error_y=dict(type="data", array=grp["sem"].fillna(0), visible=True,
                             thickness=1, width=3),
                mode="lines+markers",
                name=label,
                line=dict(color=color, dash=dash, width=2),
                marker=dict(size=5),
                legendgroup=label,
                showlegend=(col_idx == 1),
            ), row=1, col=col_idx)

        fig.add_hline(y=0, line_dash="dash", line_color="gray",
                      opacity=0.5, row=1, col=col_idx)

    # Layer 18 is a structural zero: it is the final hidden state (output of the
    # last decoder layer), and steering only image-token positions there cannot
    # reach the answer token because no attention layer follows to propagate it.
    fig.add_annotation(
        x=NUM_LM_LAYERS - 1, y=0, xref="x", yref="y",
        text="layer 18: structural 0<br>(no attention follows)",
        showarrow=True, arrowhead=2, ax=-40, ay=-40,
        font=dict(size=9, color="gray"),
    )

    fig.update_xaxes(title_text="Language model layer")
    fig.update_yaxes(title_text="ΔP(face)  [steered − baseline]", row=1, col=1)
    fig.update_layout(
        title=(
            "Layer sweep: ΔP(face) at ±1× per-layer natural face–object separation<br>"
            "<sub>Each layer steered at its own scale for a fair comparison. "
            "Positive steering inflates P(face); negative suppresses it. "
            "Layer 18 is a structural zero (no attention layer follows the final hidden state).</sub>"
        ),
        height=480, width=1100,
        legend=dict(orientation="h", yanchor="top", y=-0.20,
                    xanchor="center", x=0.5),
        margin=dict(t=100, b=100),
    )
    save_fig(fig, output_dir, f"steering_layer_sweep_layer_{scale_layer}")


# ============================================================
# EXPERIMENT 3: DOWNSTREAM PROPAGATION
# ============================================================

# PROJECTION MEASURE
# Face projections here use the same invariant measure as 06_run_analysis.py:
# the raw projection onto the unit face direction, z-scored by the per-layer
# scalars in proj_ref (calibration population). Because those scalars are
# constants within a layer, every contrast is exactly invariant to the centring
# choice. Do NOT reintroduce a centred cosine: dividing by the *centred* norm
# lets condition-dependent norm differences into the measure (it suppressed the
# greyscale FIE by ~4x in the earlier version of 06).
#
# alpha_scale (layer_alpha_scales) is a face-object difference of raw
# projections, so it is already centring-invariant and stays in activation-space
# units — the correct scale for a vector actually added to the residual stream.


def capture_layer_projections(model, processor, image, device, face_directions,
                               proj_ref,
                               steer_layer=None, steer_direction=None, steer_alpha=0.0):
    """Forward pass that captures activations at every LM layer and projects onto
    the face direction. Returns a tuple (img_projs, lens_pface):

    img_projs:  mean-pooled image-token projection onto the face direction,
                z-scored by proj_ref (invariant measure, matching 06).
    lens_pface: logit-lens virtual P(face) — applies the final layer norm and
                unembedding to the captured answer-token hidden state at each layer,
                giving a direct read of what the model "would have predicted" if it
                had stopped at that layer.  Range [0, 1].

    Capture hooks fire before the steering hook, so the activation AT steer_layer
    is pre-steering; the steered signal appears from steer_layer + 1 onward.

    Both arrays have shape (NUM_LM_LAYERS,).
    """
    layer_img_acts = {}
    layer_ans_acts = {}

    # Analysis layer 18 is a special case. In HF, outputs.hidden_states[k] for
    # k < n_layers is the INPUT to decoder layer k, but the final element is the
    # output of the last layer AFTER model.norm. Script 05 saved that normed
    # state, so the layer-18 face direction and proj_ref live on the normed
    # scale (mean activation norm ~105 vs ~409 unnormed). A forward hook on
    # layers[17] sees the UNNORMED output, so it must be normed here to match —
    # otherwise layer-18 projections are inflated ~4x. The norm is applied
    # per-token before pooling, exactly as in 05 (RMSNorm is non-linear, so
    # norm(mean) != mean(norm)). The answer-token activation is stored raw
    # because the logit lens applies lm_norm itself.
    final_analysis_idx = NUM_LM_LAYERS - 1

    def _store(analysis_idx, hidden):
        img = hidden[0, :NUM_IMAGE_TOKENS, :]
        if analysis_idx == final_analysis_idx:
            with torch.no_grad():
                img = model.language_model.norm(img)
        layer_img_acts[analysis_idx] = (
            img.detach().float().cpu().numpy().mean(axis=0)
        )
        layer_ans_acts[analysis_idx] = (
            hidden[0, -1, :].detach().float().cpu().numpy()
        )

    def make_capture_hook(analysis_idx):
        def hook_fn(module, input, output):
            hidden = output[0] if isinstance(output, tuple) else output
            _store(analysis_idx, hidden)
        return hook_fn

    # Analysis layer 0 = input to decoder layer 0 = outputs.hidden_states[0]
    # (normalized, post image-merge). Captured via a PRE-hook on layers[0], not
    # embed_tokens, whose output is overwritten by masked_scatter for the image
    # tokens (see steering_hook for the full explanation).
    def capture_layer0_prehook(module, args, kwargs):
        hidden = args[0] if len(args) > 0 else kwargs["hidden_states"]
        _store(0, hidden)

    handles = []
    handles.append(
        model.language_model.layers[0].register_forward_pre_hook(
            capture_layer0_prehook, with_kwargs=True)
    )
    for dec_idx in range(NUM_LM_LAYERS - 1):
        handles.append(
            model.language_model.layers[dec_idx].register_forward_hook(
                make_capture_hook(dec_idx + 1)
            )
        )

    inputs = processor(text=PROMPT, images=image, return_tensors="pt").to(device)
    ctx = (steering_hook(model, steer_layer, steer_direction, steer_alpha)
           if steer_layer is not None else nullcontext())
    with ctx:
        with torch.no_grad():
            model(**inputs)

    for h in handles:
        h.remove()

    img_projs  = np.zeros(NUM_LM_LAYERS)
    lens_pface = np.zeros(NUM_LM_LAYERS)

    # Pre-fetch logit-lens components once (same device for both)
    lm_norm = model.language_model.norm
    lm_head  = model.lm_head
    norm_device = lm_norm.weight.device
    norm_dtype  = lm_norm.weight.dtype

    for layer_idx in range(NUM_LM_LAYERS):
        d = face_directions[layer_idx]
        if layer_idx in layer_img_acts:
            ref_mean, ref_sd = proj_ref[layer_idx]
            img_projs[layer_idx] = float(
                (layer_img_acts[layer_idx] @ d - ref_mean) / ref_sd)
        if layer_idx in layer_ans_acts:
            # Logit lens: apply final layer norm + unembedding to raw (uncentred) hidden state
            with torch.no_grad():
                h = torch.tensor(layer_ans_acts[layer_idx],
                                 dtype=norm_dtype).unsqueeze(0).to(norm_device)
                logits = lm_head(lm_norm(h))[0].float()
                probs = torch.softmax(logits, dim=-1)
                lens_pface[layer_idx] = _extract_pface(probs, processor)

    return img_projs, lens_pface


def run_propagation_experiment(model, processor, device, sample_df, face_directions,
                                intervention_layers, layer_alpha_scales,
                                proj_ref):
    """Experiment 3: downstream propagation of steering signal.

    Uses face stimuli steered in the NEGATIVE direction (suppressing the face
    signal). Face stimuli have high face projection, so negative steering has the
    most headroom and produces the largest measurable effect. Each intervention
    uses −1× the natural face–object separation at the intervention layer so
    comparisons across layers are on a common relative scale.

    Stores both the raw baseline and steered projections so the plot can show
    the full trajectory in event-study format.
    """
    print_section("EXPERIMENT 3: DOWNSTREAM PROPAGATION  (α = −2× per-layer scale, face stimuli)")

    results = []
    for _, row in tqdm(list(sample_df.iterrows()), desc="Propagation"):
        img_path = STIMULI_DIR / row["output_path"]
        if not img_path.exists():
            continue
        image = Image.open(img_path).convert("RGB")

        baseline_img, baseline_lens = capture_layer_projections(
            model, processor, image, device, face_directions,
            proj_ref,
        )

        for steer_layer in intervention_layers:
            d = face_directions[steer_layer]
            d_tensor = torch.tensor(d, dtype=torch.float16).unsqueeze(0).unsqueeze(0)
            alpha = -2 * layer_alpha_scales[steer_layer]   # negative: suppress face signal
            steered_img, steered_lens = capture_layer_projections(
                model, processor, image, device, face_directions,
                proj_ref,
                steer_layer=steer_layer, steer_direction=d_tensor,
                steer_alpha=alpha,
            )
            for meas_layer in range(NUM_LM_LAYERS):
                results.append({
                    "base_name": row["base_name"],
                    "condition": row["condition"],
                    "is_face": row["is_face_stimulus"],
                    "image_type": "mooney" if row["is_mooney"] else "gray",
                    "intervention_layer": steer_layer,
                    "measurement_layer": meas_layer,
                    "baseline_proj": float(baseline_img[meas_layer]),
                    "steered_proj": float(steered_img[meas_layer]),
                    "delta_proj": float(steered_img[meas_layer] - baseline_img[meas_layer]),
                    "lens_baseline_pface": float(baseline_lens[meas_layer]),
                    "lens_steered_pface": float(steered_lens[meas_layer]),
                    "lens_delta_pface": float(steered_lens[meas_layer] - baseline_lens[meas_layer]),
                })

    return pd.DataFrame(results)


def plot_downstream_propagation(df, intervention_layers, output_dir):
    """Event-study plot: face projection trajectory before and after steering.

    One subplot per intervention layer. Each subplot shows:
      - Baseline trajectory (dashed gray): unsteered face projection across layers.
      - Steered trajectory (solid colour): face projection after intervention.
      - Vertical dashed line: the intervention layer.
      - Shaded post-intervention region.

    Pre-intervention, both lines should overlap (parallel-trends check).
    Post-intervention divergence shows downstream propagation of the signal.
    Averaged over face stimuli in each condition (gray intact / Mooney intact /
    gray scrambled).

    Alpha used: −2× per-layer natural face–object separation for each
    intervention (face signal suppressed).
    """
    nrows, ncols = 2, 3

    subplot_titles = [f"Intervene at layer {sl}" for sl in intervention_layers]
    # Pad to fill the grid
    subplot_titles += [""] * (nrows * ncols - len(intervention_layers))

    fig = make_subplots(
        rows=nrows, cols=ncols,
        subplot_titles=subplot_titles,
        shared_xaxes=True,
        shared_yaxes=True,
        horizontal_spacing=0.06,
        vertical_spacing=0.14,
    )

    cond_specs = [
        ("gray_intact",    "royalblue", "Gray (intact)"),
        ("mooney_intact",  "green",     "Mooney (intact)"),
        ("gray_scrambled", "tomato",    "Gray (scrambled)"),
    ]

    grp = (df.groupby(["condition", "intervention_layer", "measurement_layer"])[
               ["baseline_proj", "steered_proj"]]
             .mean()
             .reset_index())

    for i, steer_layer in enumerate(intervention_layers):
        row = i // ncols + 1
        col = i % ncols + 1
        sub = grp[grp["intervention_layer"] == steer_layer]

        # Shaded post-intervention region — sized to data range across all conditions
        all_vals = sub[["baseline_proj", "steered_proj"]].values.ravel()
        if len(all_vals) == 0:
            continue
        y_lo = all_vals.min() - 0.5
        y_hi = all_vals.max() + 0.5
        x_post = [steer_layer + 1, NUM_LM_LAYERS - 1,
                  NUM_LM_LAYERS - 1, steer_layer + 1]
        fig.add_trace(go.Scatter(
            x=x_post, y=[y_lo, y_lo, y_hi, y_hi],
            fill="toself", fillcolor="rgba(200,200,200,0.18)",
            line=dict(width=0), showlegend=False, hoverinfo="skip",
        ), row=row, col=col)

        for cond, color, label in cond_specs:
            csub = sub[sub["condition"] == cond].sort_values("measurement_layer")
            if csub.empty:
                continue
            meas     = csub["measurement_layer"].values
            baseline = csub["baseline_proj"].values
            steered  = csub["steered_proj"].values
            show_leg = (i == 0)

            # Baseline (thin, same colour, dotted)
            fig.add_trace(go.Scatter(
                x=meas, y=baseline,
                mode="lines",
                name=f"{label} baseline",
                line=dict(color=color, dash="dot", width=1),
                legendgroup=f"{cond}_baseline",
                showlegend=show_leg,
            ), row=row, col=col)

            # Steered trajectory
            fig.add_trace(go.Scatter(
                x=meas, y=steered,
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=2),
                marker=dict(size=3),
                legendgroup=cond,
                showlegend=show_leg,
            ), row=row, col=col)

        # Vertical line at intervention layer
        fig.add_vline(
            x=steer_layer, line_dash="dot", line_color="tomato",
            line_width=1.5, row=row, col=col,
        )

    fig.update_xaxes(title_text="Layer", tickvals=list(range(0, NUM_LM_LAYERS, 3)))
    fig.update_yaxes(title_text="Face projection (z-scored)", col=1)
    fig.update_layout(
        title=(
            "Downstream propagation: event-study view  "
            "(α = −2× per-layer scale, face stimuli)<br>"
            "<sub>Dotted = baseline; solid = steered (face signal suppressed). "
            "Red dotted line = intervention. Shaded = post-intervention window. "
            "Pre-intervention overlap is the parallel-trends check.</sub>"
        ),
        height=260 * nrows + 100,
        width=300 * ncols + 150,
        legend=dict(orientation="h", yanchor="top", y=-0.08,
                    xanchor="center", x=0.5),
        margin=dict(t=100, b=80),
    )
    save_fig(fig, output_dir, "steering_propagation")



def plot_logit_lens_propagation(df, intervention_layers, output_dir):
    """Event-study plot tracking virtual P(face) via the logit lens.

    At each layer the final layer norm + unembedding is applied to the captured
    answer-token hidden state to read out a virtual probability distribution.
    This bypasses the face-direction entirely, so it is a direct measure of what
    the model would predict if it stopped processing at that layer.

    Unlike the cosine-similarity plots, the y-axis is P(face) in [0, 1], making
    it directly comparable to the actual P(face) from the alpha-sweep experiments.
    Post-intervention suppression that persists to layer 18 here is strong causal
    evidence that the steered layer's output propagates forward into the logit output.
    """
    nrows, ncols = 2, 3

    subplot_titles = [f"Intervene at layer {sl}" for sl in intervention_layers]
    subplot_titles += [""] * (nrows * ncols - len(intervention_layers))

    fig = make_subplots(
        rows=nrows, cols=ncols,
        subplot_titles=subplot_titles,
        shared_xaxes=True,
        shared_yaxes=True,
        horizontal_spacing=0.06,
        vertical_spacing=0.14,
    )

    cond_specs = [
        ("gray_intact",    "royalblue", "Gray (intact)"),
        ("mooney_intact",  "green",     "Mooney (intact)"),
        ("gray_scrambled", "tomato",    "Gray (scrambled)"),
    ]

    grp = (df.groupby(["condition", "intervention_layer", "measurement_layer"])[
               ["lens_baseline_pface", "lens_steered_pface"]]
             .mean()
             .reset_index())

    for i, steer_layer in enumerate(intervention_layers):
        row = i // ncols + 1
        col = i % ncols + 1
        sub = grp[grp["intervention_layer"] == steer_layer]

        if sub.empty:
            continue

        # Shade post-intervention region across the full [0,1] range
        x_post = [steer_layer + 1, NUM_LM_LAYERS - 1,
                  NUM_LM_LAYERS - 1, steer_layer + 1]
        fig.add_trace(go.Scatter(
            x=x_post, y=[0, 0, 1, 1],
            fill="toself", fillcolor="rgba(200,200,200,0.18)",
            line=dict(width=0), showlegend=False, hoverinfo="skip",
        ), row=row, col=col)

        for cond, color, label in cond_specs:
            csub = sub[sub["condition"] == cond].sort_values("measurement_layer")
            if csub.empty:
                continue
            meas     = csub["measurement_layer"].values
            baseline = csub["lens_baseline_pface"].values
            steered  = csub["lens_steered_pface"].values
            show_leg = (i == 0)

            fig.add_trace(go.Scatter(
                x=meas, y=baseline,
                mode="lines",
                name=f"{label} baseline",
                line=dict(color=color, dash="dot", width=1),
                legendgroup=f"{cond}_baseline",
                showlegend=show_leg,
            ), row=row, col=col)

            fig.add_trace(go.Scatter(
                x=meas, y=steered,
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=2),
                marker=dict(size=3),
                legendgroup=cond,
                showlegend=show_leg,
            ), row=row, col=col)

        fig.add_vline(
            x=steer_layer, line_dash="dot", line_color="tomato",
            line_width=1.5, row=row, col=col,
        )
        fig.add_hline(y=0.5, line_dash="dot", line_color="gray",
                      opacity=0.3, row=row, col=col)

    fig.update_xaxes(title_text="Layer", tickvals=list(range(0, NUM_LM_LAYERS, 3)))
    fig.update_yaxes(title_text="Virtual P(face)  [logit lens]", range=[0, 1], col=1)
    fig.update_layout(
        title=(
            "Logit lens: virtual P(face) at each layer  "
            "(α = −2× per-layer scale, face stimuli)<br>"
            "<sub>Dotted = baseline; solid = steered. Final norm + unembedding applied "
            "to answer-token hidden state at each layer — no face direction needed. "
            "Red dotted line = intervention. Shaded = post-intervention window.</sub>"
        ),
        height=260 * nrows + 100,
        width=300 * ncols + 150,
        legend=dict(orientation="h", yanchor="top", y=-0.08,
                    xanchor="center", x=0.5),
        margin=dict(t=100, b=80),
    )
    save_fig(fig, output_dir, "steering_propagation_logit_lens")


# ============================================================
# EXPERIMENT 4: ATTENTION KNOCKOUT
# ============================================================

def run_attention_knockout(model, processor, device, sample_df):
    """P(face) when text positions cannot attend to image tokens from layer k onwards.

    If the information used to answer is transferred from the image tokens to the
    text positions by some layer, blocking attention after that layer should
    leave P(face) unchanged; blocking from layer 0 removes all access to the image.
    """
    print_section("EXPERIMENT 4: ATTENTION KNOCKOUT (text → image, from layer k onwards)")
    n_decoder_layers = len(model.language_model.layers)

    results = []
    for _, row in tqdm(list(sample_df.iterrows()), desc="Attention knockout"):
        img_path = STIMULI_DIR / row["output_path"]
        if not img_path.exists():
            continue
        image = Image.open(img_path).convert("RGB")
        inputs = processor(text=PROMPT, images=image, return_tensors="pt").to(device)
        p_baseline = pface_from_inputs(model, processor, inputs)
        for first_layer in range(n_decoder_layers):
            with block_text_to_image_attention(model, first_layer):
                p_blocked = pface_from_inputs(model, processor, inputs)
            results.append({
                "base_name": row["base_name"],
                "condition": row["condition"],
                "is_face": row["is_face_stimulus"],
                "image_type": "mooney" if row["is_mooney"] else "gray",
                "is_flipped": row["is_flipped"],
                "first_blocked_layer": first_layer,
                "p_face_baseline": p_baseline,
                "p_face": p_blocked,
            })

    return pd.DataFrame(results)


# ============================================================
# MAIN
# ============================================================

def main():
    args = parse_args()
    random.seed(args.seed)
    output_dir = Path(args.output_dir) if args.output_dir else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------------
    # Load saved activations → face directions + natural scale
    # ----------------------------------------------------------
    print_section("LOADING ACTIVATIONS AND FACE DIRECTIONS")
    activations, df_full, npz_path = load_activations(args.activations_file)
    # Archived paths use Windows separators. Leave the original CSV untouched.
    df_full["output_path"] = df_full["output_path"].str.replace("\\", "/", regex=False)

    # Filter to unscrambled, unwarped (same as main analysis)
    keep = ~df_full["is_scrambled"].fillna(False).astype(bool) & \
           ~df_full["is_warped"].fillna(False).astype(bool)
    df_filtered = df_full[keep].reset_index(drop=True)
    act_filtered = activations[keep.values]

    # Calibration / analysis split — same function and seed as 06_run_analysis,
    # so the face direction is estimated from calibration images and every
    # steered stimulus is drawn from the held-out analysis half. Without this the
    # stimuli would be steered along a direction they helped define.
    if args.no_split:
        print("\n  --no-split: face directions from the full dataset (in-sample)")
        calib_mask = np.ones(len(df_filtered), dtype=bool)
        analysis_bases = set(df_filtered["base_name"].unique())
    else:
        calib_bases, analysis_bases = split_base_images(df_filtered, args.split_seed)
        calib_mask = df_filtered["base_name"].isin(calib_bases).values
        print(f"\n  Split (seed {args.split_seed}): {len(calib_bases)} calibration / "
              f"{len(analysis_bases)} analysis base images")

    df_calib = df_filtered[calib_mask].reset_index(drop=True)
    act_calib = act_filtered[calib_mask]

    face_directions = compute_face_directions(act_calib, df_calib)

    # Per-layer (mean, sd) of the raw projection — the invariant measure used by
    # 06. Constants within a layer, so they cannot affect any contrast.
    proj_ref = compute_projection_reference(act_calib, face_directions)

    # Most-decodable layer — used only for the layer-sweep output-file naming.
    # It is NOT the alpha-sweep default: max decodability ≠ max causal efficacy
    # (see DEFAULT_ALPHA_SWEEP_LAYER and the layer-sweep results).
    df_tmp = compute_derived_features(act_calib, df_calib.copy(), face_directions,
                                      proj_ref=proj_ref)
    best_layer, _ = find_best_layer(df_tmp)
    print(f"Most-decodable layer (for file naming): {best_layer}")

    face_mask = df_calib["is_face_stimulus"].values
    gi_mask = (df_calib["condition"] == "gray_intact").values

    # Per-layer natural face–object separation (used by the layer sweep so each
    # layer is steered at 1× its own scale, not a scale imported from another
    # layer). This is a difference of raw projections, so it is already
    # centring-invariant and carries activation-space units — the right scale for
    # a vector added to the residual stream. Estimated on the calibration half.
    layer_alpha_scales = {}
    for layer_idx in range(NUM_LM_LAYERS):
        projs_l = act_calib[:, layer_idx, :] @ face_directions[layer_idx]
        layer_alpha_scales[layer_idx] = float(
            projs_l[gi_mask & face_mask].mean() - projs_l[gi_mask & ~face_mask].mean()
        )
    print("Per-layer natural face–object separation:")
    for li, sc in layer_alpha_scales.items():
        print(f"  Layer {li:2d}: {sc:.2f}")

    # ----------------------------------------------------------
    # Sample stimuli from saved metadata
    # ----------------------------------------------------------
    # Steered stimuli come from the held-out analysis half only (see split above),
    # and the three experiments use disjoint source images, so the alpha-sweep
    # layer is selected on images that the alpha sweep itself never sees.
    df_pool = df_filtered[df_filtered["base_name"].isin(analysis_bases)].reset_index(drop=True)
    sweep_conditions = ["gray_intact", "mooney_intact", "gray_flipped", "mooney_flipped"]

    layer_bases = []
    if not args.skip_layer_sweep:
        layer_bases = sample_base_images(df_pool, args.n_layer_sweep, args.seed)
        sample_layer = stimuli_for(df_pool, layer_bases, sweep_conditions)
        print(f"\nLayer sweep sample:  {len(sample_layer)} stimuli "
              f"({len(layer_bases)} source images × {len(sweep_conditions)} conditions)")

    alpha_bases = sample_base_images(df_pool, args.n_per_condition, args.seed, exclude=layer_bases)
    sample_sweep = stimuli_for(df_pool, alpha_bases, sweep_conditions)
    print(f"Alpha sweep sample:  {len(sample_sweep)} stimuli "
          f"({len(alpha_bases)} source images × {len(sweep_conditions)} conditions)")

    # Propagation experiment: layers 3, 6, 9, 12, 15, 18 — skip 0 (embedding,
    # no meaningful face direction yet); include 18 to fill the 2×3 grid.
    prop_intervention_layers = list(range(3, NUM_LM_LAYERS, 3))
    prop_bases = []
    if not args.skip_propagation:
        # Include scrambled for the propagation experiment (warped still excluded).
        # Face directions are still derived from gray_intact (df_filtered), so the
        # scrambled projection measures how much configural information the face
        # direction captures relative to intact/Mooney.
        keep_prop = ~df_full["is_warped"].fillna(False).astype(bool) & \
                    df_full["base_name"].isin(analysis_bases)
        df_prop_pool = df_full[keep_prop].reset_index(drop=True)

        # Face stimuli only: they have high face projection so negative steering
        # (suppressing the face signal) has the most headroom and largest effect.
        prop_conditions = ["gray_intact", "mooney_intact", "gray_scrambled"]
        prop_bases = sample_base_images(df_prop_pool, args.n_propagation, args.seed,
                                        exclude=layer_bases + alpha_bases, categories=(True,))
        sample_prop = stimuli_for(df_prop_pool, prop_bases, prop_conditions)
        print(f"Propagation sample:  {len(sample_prop)} face stimuli  "
              f"(gray / mooney / scrambled gray, all upright, negative steering, "
              f"intervention layers: {prop_intervention_layers})")

    knockout_bases = []
    if not args.skip_knockout:
        knockout_bases = sample_base_images(df_pool, args.n_knockout, args.seed,
                                            exclude=layer_bases + alpha_bases + prop_bases)
        sample_knockout = stimuli_for(df_pool, knockout_bases, sweep_conditions)
        print(f"Knockout sample:     {len(sample_knockout)} stimuli "
              f"({len(knockout_bases)} source images × {len(sweep_conditions)} conditions)")

    # ----------------------------------------------------------
    # Load model
    # ----------------------------------------------------------
    model, processor, device = load_model()

    # ----------------------------------------------------------
    # Experiment 1: layer sweep
    # ----------------------------------------------------------
    selection = None
    if not args.skip_layer_sweep:
        df_layers = run_layer_sweep(
            model, processor, device,
            sample_layer, face_directions,
            layer_alpha_scales, args.seed,
        )
        layer_csv = output_dir / "steering_layer_sweep_results.csv"
        df_layers.to_csv(layer_csv, index=False)
        print(f"Raw results saved: {layer_csv}")
        plot_layer_sweep(df_layers, scale_layer=best_layer, output_dir=output_dir)
        selected_layer, selection = select_steering_layer(df_layers)
        print("Direction-specific ΔP(face) for faces (−1× face direction minus random):")
        for li, value in selection.items():
            print(f"  Layer {li:2d}: {value:+.3f}")
        print(f"Selected layer: {selected_layer}")

    # target_layer: which layer to steer for the alpha sweep.
    if args.layer is not None:
        target_layer, src = args.layer, "from --layer"
    elif selection is not None:
        target_layer, src = selected_layer, "selected from the layer sweep"
    else:
        target_layer, src = DEFAULT_ALPHA_SWEEP_LAYER, "fallback default"
    print(f"Alpha sweep target layer ({src}): {target_layer}")

    # Alpha values: ±2× the target layer's own scale in 9 steps
    alpha_scale = layer_alpha_scales[target_layer]
    alpha_values = sorted(set(
        [round(alpha_scale * m, 4)
         for m in [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]]
    ))
    print(f"Alpha sweep range: {min(alpha_values):.1f} to {max(alpha_values):.1f} "
          f"(scale from layer {target_layer} = {alpha_scale:.2f})")

    # ----------------------------------------------------------
    # Experiment 2: alpha sweep
    # ----------------------------------------------------------
    df_sweep = run_alpha_sweep(
        model, processor, device,
        sample_sweep, face_directions,
        target_layer, alpha_values, args.seed,
    )
    sweep_csv = output_dir / f"steering_alpha_sweep_layer_{target_layer}_results.csv"
    df_sweep.to_csv(sweep_csv, index=False)
    print(f"Raw results saved: {sweep_csv}")
    plot_alpha_sweep(df_sweep[df_sweep["steer"] == "face"], alpha_scale, target_layer, output_dir)

    # ----------------------------------------------------------
    # Experiment 3: downstream propagation
    # ----------------------------------------------------------
    if not args.skip_propagation:
        df_prop = run_propagation_experiment(
            model, processor, device,
            sample_prop, face_directions,
            prop_intervention_layers, layer_alpha_scales,
            proj_ref,
        )
        prop_csv = output_dir / "steering_propagation_results.csv"
        df_prop.to_csv(prop_csv, index=False)
        print(f"Raw results saved: {prop_csv}")
        plot_downstream_propagation(df_prop, prop_intervention_layers, output_dir)
        plot_logit_lens_propagation(df_prop, prop_intervention_layers, output_dir)

    # ----------------------------------------------------------
    # Experiment 4: attention knockout
    # ----------------------------------------------------------
    if not args.skip_knockout:
        df_knockout = run_attention_knockout(model, processor, device, sample_knockout)
        knockout_csv = output_dir / "attention_knockout_results.csv"
        df_knockout.to_csv(knockout_csv, index=False)
        print(f"Raw results saved: {knockout_csv}")

    # ----------------------------------------------------------
    # Provenance: which directions, images and layer produced these results
    # ----------------------------------------------------------
    import transformers
    provenance = dict(
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        activations=str(npz_path), prompt=PROMPT,
        face_direction="in-sample (--no-split)" if args.no_split else "calibration half",
        split_seed=args.split_seed, seed=args.seed,
        torch=torch.__version__, transformers=transformers.__version__,
        layer_alpha_scales=layer_alpha_scales,
        alpha_sweep_layer=target_layer, alpha_sweep_layer_source=src,
        layer_selection=None if selection is None else {int(k): float(v) for k, v in selection.items()},
        layer_sweep_base_names=layer_bases, alpha_sweep_base_names=alpha_bases,
        propagation_base_names=prop_bases, knockout_base_names=knockout_bases,
        ran=dict(layer_sweep=not args.skip_layer_sweep, propagation=not args.skip_propagation,
                 knockout=not args.skip_knockout),
    )
    (output_dir / "steering_provenance.json").write_text(json.dumps(provenance, indent=2))

    print(f"\nDone. Figures in: {output_dir}")

if __name__ == "__main__":
    main()
