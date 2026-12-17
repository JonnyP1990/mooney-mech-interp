"""
03_activations_qwen.py - Explore activations inside Qwen2.5-VL-7B.

Creates visualizations of:
  1. Vision encoder residual stream norms (via hooks)
  2. Language model residual stream norms (image vs text tokens)
  3. MLP activation distributions across layers
  4. Component statistics
"""

import os
import argparse
import math
import webbrowser
from pathlib import Path

import torch
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}")

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--image", type=str, default=None, help="Path to custom image")
args = parser.parse_args()

IMAGE_PAD_ID = 151655


def load_model_and_processor():
    model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
    print(f"Loading {model_id}...")
    processor = AutoProcessor.from_pretrained(model_id)
    load_kwargs = dict(torch_dtype=torch.float16, attn_implementation="eager")
    if device == "cuda":
        load_kwargs["device_map"] = "auto"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **load_kwargs)
    if device != "cuda":
        model = model.to(device)
    print("Model loaded!\n")
    return model, processor


def load_sample_image(custom_path=None):
    if custom_path:
        print(f"Loading custom image: {custom_path}")
        return Image.open(custom_path).convert("RGB")
    test_path = Path(__file__).parent / "test_mooney" / "mooney.png"
    if test_path.exists():
        print(f"Loading test image: {test_path}")
        return Image.open(test_path).convert("RGB")
    raise FileNotFoundError("No image found. Use --image flag.")


model, processor = load_model_and_processor()
image = load_sample_image(args.image)
print(f"Image size: {image.size}\n")

# Process input
messages = [{"role": "user", "content": [
    {"type": "image", "image": image},
    {"type": "text", "text": "Is this a FACE or OBJECT?"},
]}]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[image], return_tensors="pt").to(device)

token_ids = inputs["input_ids"][0].tolist()
img_positions = [i for i, t in enumerate(token_ids) if t == IMAGE_PAD_ID]
num_image_tokens = len(img_positions)
img_start = img_positions[0]
img_end = img_positions[-1] + 1
text_positions = [i for i in range(len(token_ids)) if token_ids[i] != IMAGE_PAD_ID]

# Build token labels
token_strings = []
for i, tid in enumerate(token_ids):
    if tid == IMAGE_PAD_ID:
        token_strings.append(f"img_{i - img_start}")
    else:
        token_strings.append(processor.tokenizer.decode([tid]))

print(f"Total tokens: {len(token_ids)} ({num_image_tokens} image + {len(text_positions)} text)\n")

# --- 1. Vision Encoder Residual Stream ---
print("=" * 60)
print("1. VISION ENCODER RESIDUAL STREAM (via hooks)")
print("=" * 60)

vision_hidden_states = []

def make_vision_hook(layer_idx):
    def hook(module, input, output):
        if isinstance(output, tuple):
            hidden = output[0]
        else:
            hidden = output
        vision_hidden_states.append((layer_idx, hidden.detach().float().cpu()))
    return hook

hooks = []
vision_blocks = model.model.visual.blocks
for i, block in enumerate(vision_blocks):
    h = block.register_forward_hook(make_vision_hook(i))
    hooks.append(h)

# Need a forward pass to trigger vision encoder hooks
with torch.no_grad():
    _ = model(**inputs, output_hidden_states=False)

for h in hooks:
    h.remove()

vision_layer_norms = []
for layer_idx, hidden in vision_hidden_states:
    # hidden shape: (num_patches, hidden_dim) for Qwen
    norms = hidden.norm(dim=-1).numpy()
    avg_norm = norms.mean()
    vision_layer_norms.append(avg_norm)

print(f"Captured {len(vision_hidden_states)} vision encoder layer outputs")

fig1 = go.Figure()
fig1.add_trace(go.Scatter(
    x=list(range(len(vision_layer_norms))),
    y=vision_layer_norms,
    mode="lines+markers",
    name="Avg patch norm",
    line=dict(color="green"),
))
fig1.update_layout(
    title="Vision Encoder: Patch Embedding L2 Norms Across Layers",
    xaxis_title="Layer",
    yaxis_title="Average L2 Norm",
    width=900, height=500,
)

vision_resid_path = OUTPUT_DIR / "vision_residual_norms_qwen.html"
fig1.write_html(str(vision_resid_path))
fig1.write_image(str(OUTPUT_DIR / "vision_residual_norms_qwen.png"), scale=2)
print(f"Saved to: {vision_resid_path}")

# --- 2. Language Model Residual Stream ---
print()
print("=" * 60)
print("2. LANGUAGE MODEL RESIDUAL STREAM")
print("=" * 60)

with torch.no_grad():
    outputs = model(**inputs, output_hidden_states=True)

n_layers = len(outputs.hidden_states) - 1
print(f"Language model layers: {n_layers}")

image_token_norms = []
text_token_norms = []

for layer_idx, hidden in enumerate(outputs.hidden_states):
    hidden = hidden[0].float().cpu()

    # Image tokens
    img_norms = hidden[img_start:img_end].norm(dim=-1).numpy()
    image_token_norms.append(img_norms.mean())

    # Text tokens (all non-image)
    txt_norms = hidden[text_positions].norm(dim=-1).numpy()
    text_token_norms.append(txt_norms.mean())

fig2 = go.Figure()
fig2.add_trace(go.Scatter(
    x=list(range(len(image_token_norms))),
    y=image_token_norms,
    mode="lines+markers",
    name="Image tokens (avg)",
    line=dict(color="blue", width=3),
))
fig2.add_trace(go.Scatter(
    x=list(range(len(text_token_norms))),
    y=text_token_norms,
    mode="lines+markers",
    name="Text tokens (avg)",
    line=dict(color="red", width=3),
))

fig2.update_layout(
    title="Language Model: Residual Stream L2 Norms<br><sub>Image tokens vs text tokens</sub>",
    xaxis_title="Layer (0=embedding)",
    yaxis_title="L2 Norm",
    width=900, height=500,
)

lang_resid_path = OUTPUT_DIR / "language_residual_norms_qwen.html"
fig2.write_html(str(lang_resid_path))
fig2.write_image(str(OUTPUT_DIR / "language_residual_norms_qwen.png"), scale=2)
print(f"Saved to: {lang_resid_path}")

# --- 3. MLP Activation Distributions ---
print()
print("=" * 60)
print("3. MLP ACTIVATION DISTRIBUTIONS (via hooks)")
print("=" * 60)

mlp_activations = {}
layers_to_hook = [0, 7, 14, 21, 27]  # Spread across 28 layers

def make_mlp_hook(layer_idx):
    def hook(module, input, output):
        if isinstance(input, tuple):
            x = input[0]
        else:
            x = input
        mlp_activations[layer_idx] = x.detach().float().cpu()
    return hook

mlp_hooks = []
lm_layers = model.model.language_model.layers
for layer_idx in layers_to_hook:
    mlp_module = lm_layers[layer_idx].mlp
    h = mlp_module.register_forward_hook(make_mlp_hook(layer_idx))
    mlp_hooks.append(h)

with torch.no_grad():
    _ = model(**inputs)

for h in mlp_hooks:
    h.remove()

fig3 = make_subplots(
    rows=len(layers_to_hook), cols=1,
    subplot_titles=[f"Layer {l} MLP input activations" for l in layers_to_hook],
    vertical_spacing=0.06,
)

print("\nMLP activation statistics:")
for i, layer_idx in enumerate(layers_to_hook):
    if layer_idx in mlp_activations:
        values = mlp_activations[layer_idx].numpy().flatten()
        fig3.add_trace(
            go.Histogram(x=values, nbinsx=100, name=f"Layer {layer_idx}", opacity=0.8),
            row=i + 1, col=1,
        )
        print(f"  Layer {layer_idx:2d}: mean={values.mean():.4f}, std={values.std():.4f}, "
              f"min={values.min():.4f}, max={values.max():.4f}")

fig3.update_layout(
    title="MLP Input Activation Distributions Across Layers",
    height=250 * len(layers_to_hook),
    width=900,
    showlegend=False,
)

mlp_path = OUTPUT_DIR / "mlp_activations_qwen.html"
fig3.write_html(str(mlp_path))
fig3.write_image(str(OUTPUT_DIR / "mlp_activations_qwen.png"), scale=2)
print(f"\nSaved to: {mlp_path}")

# --- 4. Component Statistics ---
print()
print("=" * 60)
print("4. COMPONENT STATISTICS")
print("=" * 60)

print("\n[Language Model Layer Outputs]")
key_layers = [0, n_layers // 2, n_layers - 1]
for layer_idx in key_layers:
    hidden = outputs.hidden_states[layer_idx + 1][0].float().cpu()
    values = hidden.numpy()
    print(f"\n  Layer {layer_idx}:")
    print(f"    Shape: {tuple(hidden.shape)}")
    print(f"    Mean:  {values.mean():.6f}")
    print(f"    Std:   {values.std():.6f}")
    print(f"    Min:   {values.min():.6f}")
    print(f"    Max:   {values.max():.6f}")

    # Separate image vs text
    img_vals = hidden[img_start:img_end].numpy()
    txt_vals = hidden[text_positions].numpy()
    print(f"    Image tokens - mean: {img_vals.mean():.6f}, std: {img_vals.std():.6f}, norm: {np.linalg.norm(img_vals.mean(axis=0)):.4f}")
    print(f"    Text tokens  - mean: {txt_vals.mean():.6f}, std: {txt_vals.std():.6f}, norm: {np.linalg.norm(txt_vals.mean(axis=0)):.4f}")

# Open in browser
print("\n" + "=" * 60)
print("Opening visualizations in browser...")
webbrowser.open(vision_resid_path.resolve().as_uri())
webbrowser.open(lang_resid_path.resolve().as_uri())
webbrowser.open(mlp_path.resolve().as_uri())

print("\nDone!")
