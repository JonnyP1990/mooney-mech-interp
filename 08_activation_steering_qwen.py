"""
08_activation_steering_qwen.py - Causal test of the face direction via activation steering.

Qwen2.5-VL-7B version of 08_activation_steering.py.

Two experiments:
  1. Alpha sweep — vary steering magnitude at the best layer
  2. Layer sweep — fixed alpha across all layers; shows which layers causally drive output

Usage:
  python 08_activation_steering_qwen.py --activations-file experiment_results/activations_qwen_20260318_105225.npz
  python 08_activation_steering_qwen.py --activations-file ... --skip-layer-sweep
  python 08_activation_steering_qwen.py --activations-file ... --n-per-condition 15
"""

import argparse
import math
import random
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image
from tqdm import tqdm
import torch

warnings.filterwarnings("ignore")

import analysis_utils
from analysis_utils import (
    NUM_LM_LAYERS,
    load_activations,
    compute_face_directions,
    compute_derived_features,
    find_best_layer,
    save_fig,
    print_section,
)

PROJECT_DIR = Path(__file__).parent
STIMULI_DIR = PROJECT_DIR / "mooney_stimuli"

IMAGE_PAD_ID = 151655
PROMPT_TEXT = "Is this a FACE or OBJECT? Answer with one word: FACE or OBJECT."


# ============================================================
# CLI
# ============================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--activations-file", type=str, default=None)
    p.add_argument("--layer", type=int, default=None)
    p.add_argument("--n-per-condition", type=int, default=30)
    p.add_argument("--n-layer-sweep", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-layer-sweep", action="store_true")
    return p.parse_args()


# ============================================================
# MODEL
# ============================================================

def load_model():
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
    processor = AutoProcessor.from_pretrained(model_id)
    load_kwargs = dict(torch_dtype=torch.bfloat16, attn_implementation="eager")
    if device == "cuda":
        load_kwargs["device_map"] = "auto"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **load_kwargs)
    if device != "cuda":
        model = model.to(device)
    model.eval()
    print("Model loaded.\n")
    return model, processor, device


def prepare_inputs(processor, image, device):
    """Prepare model inputs and return (inputs, img_start, img_end)."""
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": PROMPT_TEXT},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(device)
    token_ids = inputs["input_ids"][0].tolist()
    img_positions = [i for i, t in enumerate(token_ids) if t == IMAGE_PAD_ID]
    img_start = img_positions[0]
    img_end = img_positions[-1] + 1
    return inputs, img_start, img_end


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


def get_pface(model, processor, image, device):
    """Single forward pass; returns P(face) scalar (no steering)."""
    inputs, _, _ = prepare_inputs(processor, image, device)
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits[0, -1].float()
    probs = torch.softmax(logits, dim=-1)
    return _extract_pface(probs, processor)


# ============================================================
# STEERING HOOK
# ============================================================

@contextmanager
def steering_hook(model, analysis_layer_idx, direction_tensor, alpha, img_start, img_end):
    """Add alpha * direction to image-token hidden states at analysis_layer_idx.

    Qwen2.5-VL layer mapping:
      0       → embedding output (hooks language_model.embed_tokens)
      1 – N   → decoder layer output (hooks language_model.layers[idx - 1])
    """

    def hook_fn(module, input, output):
        # Decoder layers return a tuple (hidden_states, ...), embedding returns a tensor
        if isinstance(output, tuple):
            hidden = output[0]
            steer = direction_tensor.to(device=hidden.device, dtype=hidden.dtype)
            hidden = hidden.clone()
            hidden[:, img_start:img_end, :] += alpha * steer
            return (hidden,) + output[1:]
        else:
            steer = direction_tensor.to(device=output.device, dtype=output.dtype)
            output = output.clone()
            output[:, img_start:img_end, :] += alpha * steer
            return output

    lm = model.model.language_model
    if analysis_layer_idx == 0:
        target = lm.embed_tokens
    else:
        target = lm.layers[analysis_layer_idx - 1]

    handle = target.register_forward_hook(hook_fn)
    try:
        yield
    finally:
        handle.remove()


def run_steered(model, processor, image, device, layer_idx, direction_tensor, alpha):
    """Forward pass with steering; returns P(face)."""
    inputs, img_start, img_end = prepare_inputs(processor, image, device)
    with steering_hook(model, layer_idx, direction_tensor, alpha, img_start, img_end):
        with torch.no_grad():
            outputs = model(**inputs)
    logits = outputs.logits[0, -1].float()
    probs = torch.softmax(logits, dim=-1)
    return _extract_pface(probs, processor)


# ============================================================
# STIMULUS SAMPLING
# ============================================================

def sample_stimuli(metadata_df, conditions, n_per_condition, seed):
    rng = random.Random(seed)
    rows = []
    for cond in conditions:
        for is_face in [True, False]:
            pool = metadata_df[
                (metadata_df["condition"] == cond) &
                (metadata_df["is_face_stimulus"] == is_face)
            ]
            n = min(n_per_condition, len(pool))
            sampled = pool.sample(n=n, random_state=seed)
            rows.append(sampled)
    return pd.concat(rows, ignore_index=True)


# ============================================================
# EXPERIMENT 1: ALPHA SWEEP
# ============================================================

def run_alpha_sweep(model, processor, device, sample_df, face_directions,
                    target_layer, alpha_values):
    print_section(f"EXPERIMENT 1: ALPHA SWEEP (layer {target_layer})")

    d = face_directions[target_layer]
    d_tensor = torch.tensor(d, dtype=torch.bfloat16).unsqueeze(0).unsqueeze(0)

    results = []
    for _, row in tqdm(list(sample_df.iterrows()), desc="Alpha sweep"):
        output_path = row["output_path"].replace("\\", "/")
        img_path = STIMULI_DIR / output_path
        if not img_path.exists():
            continue
        image = Image.open(img_path).convert("RGB")

        for alpha in alpha_values:
            if alpha == 0.0:
                p = get_pface(model, processor, image, device)
            else:
                p = run_steered(model, processor, image, device,
                                target_layer, d_tensor, alpha)
            results.append({
                "condition": row["condition"],
                "is_face": row["is_face_stimulus"],
                "image_type": "mooney" if row["is_mooney"] else "gray",
                "is_flipped": row["is_flipped"],
                "alpha": alpha,
                "p_face": p,
            })

    return pd.DataFrame(results)


# ============================================================
# EXPERIMENT 2: LAYER SWEEP
# ============================================================

def run_layer_sweep(model, processor, device, sample_df, face_directions,
                    layer_alpha_scales):
    print_section("EXPERIMENT 2: LAYER SWEEP")

    results = []
    for _, row in tqdm(list(sample_df.iterrows()), desc="Layer sweep"):
        output_path = row["output_path"].replace("\\", "/")
        img_path = STIMULI_DIR / output_path
        if not img_path.exists():
            continue
        image = Image.open(img_path).convert("RGB")

        p_baseline = get_pface(model, processor, image, device)

        for layer_idx in range(NUM_LM_LAYERS):
            alpha = layer_alpha_scales[layer_idx]
            d = face_directions[layer_idx]
            d_tensor = torch.tensor(d, dtype=torch.bfloat16).unsqueeze(0).unsqueeze(0)
            p_steered = run_steered(model, processor, image, device,
                                    layer_idx, d_tensor, alpha)
            results.append({
                "condition": row["condition"],
                "is_face": row["is_face_stimulus"],
                "image_type": "mooney" if row["is_mooney"] else "gray",
                "is_flipped": row["is_flipped"],
                "layer": layer_idx,
                "alpha": alpha,
                "p_face_baseline": p_baseline,
                "p_face_steered": p_steered,
                "delta_p_face": p_steered - p_baseline,
            })

    return pd.DataFrame(results)


# ============================================================
# PLOTS (reused from original with NUM_LM_LAYERS fix)
# ============================================================

def plot_alpha_sweep(df, alpha_scale, target_layer, output_dir):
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

    face_conditions = [c for c in conditions if "face" in c[4].lower()]
    obj_conditions = [c for c in conditions if "object" in c[4].lower()]

    fig = make_subplots(rows=1, cols=2, subplot_titles=["Face stimuli", "Object stimuli"],
                        shared_yaxes=True)

    for col_idx, cond_list in enumerate([face_conditions, obj_conditions], start=1):
        is_face_val = (col_idx == 1)
        for img_type, is_flip, color, dash, label in cond_list:
            mask = ((df["is_face"] == is_face_val) &
                    (df["image_type"] == img_type) &
                    (df["is_flipped"] == is_flip))
            sub = df[mask].groupby("alpha_norm")["p_face"].agg(["mean", "sem"]).reset_index()
            if sub.empty:
                continue
            fig.add_trace(go.Scatter(
                x=sub["alpha_norm"], y=sub["mean"],
                error_y=dict(type="data", array=sub["sem"].fillna(0), visible=True,
                             thickness=1, width=3),
                mode="lines+markers", name=label,
                line=dict(color=color, dash=dash, width=2), marker=dict(size=5),
            ), row=1, col=col_idx)

        fig.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.5, row=1, col=col_idx)

    fig.update_xaxes(title_text="Steering magnitude (× natural separation)")
    fig.update_yaxes(title_text="P(face)", range=[0, 1], row=1, col=1)
    fig.update_layout(
        title=f"Activation steering at LM layer {target_layer}: effect on P(face)",
        height=500, width=1050,
        legend=dict(orientation="v", x=1.01, y=0.5),
        margin=dict(t=80, r=160),
    )
    save_fig(fig, output_dir, f"steering_alpha_sweep_layer_{target_layer}")


def plot_layer_sweep(df, scale_layer, output_dir):
    line_specs = [
        (True,  False, "royalblue", "solid", "Face (upright)"),
        (True,  True,  "royalblue", "dash",  "Face (inverted)"),
        (False, False, "tomato",    "solid", "Object (upright)"),
        (False, True,  "tomato",    "dash",  "Object (inverted)"),
    ]

    fig = go.Figure()
    for is_face, is_flip, color, dash, label in line_specs:
        mask = (df["is_face"] == is_face) & (df["is_flipped"] == is_flip)
        sub = df[mask].groupby("layer")["delta_p_face"].agg(["mean", "sem"]).reset_index()
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(
            x=sub["layer"], y=sub["mean"],
            error_y=dict(type="data", array=sub["sem"].fillna(0), visible=True,
                         thickness=1, width=3),
            mode="lines+markers", name=label,
            line=dict(color=color, dash=dash, width=2), marker=dict(size=5),
        ))

    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
    fig.update_layout(
        title="Layer sweep: ΔP(face) from steering at α = 1× per-layer natural separation",
        xaxis_title="Language model layer",
        yaxis_title="ΔP(face)  [steered − baseline]",
        height=480, width=800,
        legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
        margin=dict(t=80, b=100),
    )
    save_fig(fig, output_dir, f"steering_layer_sweep_layer_{scale_layer}")


# ============================================================
# MAIN
# ============================================================

def main():
    args = parse_args()
    random.seed(args.seed)

    global NUM_LM_LAYERS

    # Load activations and face directions
    print_section("LOADING ACTIVATIONS AND FACE DIRECTIONS")
    activations, df_full, npz_path = load_activations(args.activations_file)
    NUM_LM_LAYERS = analysis_utils.NUM_LM_LAYERS

    # Output to qwen dir
    output_dir = npz_path.parent / "configural_analysis_qwen"
    output_dir.mkdir(exist_ok=True)

    # Filter to unscrambled, unwarped
    keep = ~df_full["is_scrambled"].fillna(False).astype(bool) & \
           ~df_full["is_warped"].fillna(False).astype(bool)
    df_filtered = df_full[keep].reset_index(drop=True)
    act_filtered = activations[keep.values]

    face_directions = compute_face_directions(act_filtered, df_filtered)

    df_tmp = compute_derived_features(act_filtered, df_filtered.copy(), face_directions)
    best_layer, _ = find_best_layer(df_tmp)
    print(f"Best layer from analysis: {best_layer}")

    target_layer = args.layer if args.layer is not None else best_layer

    face_mask = df_filtered["is_face_stimulus"].values
    gi_mask = (df_filtered["condition"] == "gray_intact").values

    # Per-layer natural separation
    layer_alpha_scales = {}
    for layer_idx in range(NUM_LM_LAYERS):
        la = act_filtered[:, layer_idx, :]
        la_c = la - la.mean(axis=0)
        projs_l = la_c @ face_directions[layer_idx]
        layer_alpha_scales[layer_idx] = float(
            projs_l[gi_mask & face_mask].mean() - projs_l[gi_mask & ~face_mask].mean()
        )

    alpha_scale = layer_alpha_scales[target_layer]
    alpha_values = sorted(set(
        [round(alpha_scale * m, 4)
         for m in [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]]
    ))
    print(f"Alpha sweep at layer {target_layer}, scale={alpha_scale:.2f}")

    # Sample stimuli
    sweep_conditions = ["gray_intact", "mooney_intact", "gray_flipped", "mooney_flipped"]
    sample_sweep = sample_stimuli(df_filtered, sweep_conditions,
                                  args.n_per_condition, args.seed)
    print(f"Alpha sweep sample: {len(sample_sweep)} stimuli")

    if not args.skip_layer_sweep:
        layer_conditions = ["gray_intact", "gray_flipped"]
        sample_layer = sample_stimuli(df_filtered, layer_conditions,
                                      args.n_layer_sweep, args.seed)
        print(f"Layer sweep sample: {len(sample_layer)} stimuli")

    # Load model
    model, processor, device = load_model()

    # Experiment 1
    df_sweep = run_alpha_sweep(model, processor, device, sample_sweep,
                               face_directions, target_layer, alpha_values)
    plot_alpha_sweep(df_sweep, alpha_scale, target_layer, output_dir)

    sweep_csv = output_dir / f"steering_alpha_sweep_layer_{target_layer}_results.csv"
    df_sweep.to_csv(sweep_csv, index=False)
    print(f"Saved: {sweep_csv}")

    # Experiment 2
    if not args.skip_layer_sweep:
        df_layers = run_layer_sweep(model, processor, device, sample_layer,
                                    face_directions, layer_alpha_scales)
        plot_layer_sweep(df_layers, scale_layer=best_layer, output_dir=output_dir)

        layer_csv = output_dir / f"steering_layer_sweep_layer_{best_layer}_results.csv"
        df_layers.to_csv(layer_csv, index=False)
        print(f"Saved: {layer_csv}")

    print(f"\nDone. Figures in: {output_dir}")


if __name__ == "__main__":
    main()
