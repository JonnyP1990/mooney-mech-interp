"""
03_activations.py - Explore activations inside PaliGemma-3B.

Creates visualizations of:
  1. Vision encoder residual stream norms (via hooks)
  2. Language model residual stream norms (image vs text tokens)
  3. MLP activation distributions across layers
  4. Component statistics

All saved as HTML files and opened in browser.
"""

import os
import argparse
import webbrowser
from pathlib import Path

import torch
import requests
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image
from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor

# Suppress symlink warning on Windows
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Setup
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# Parse CLI args for custom image
parser = argparse.ArgumentParser()
parser.add_argument("--image", type=str, default=None, help="Path to custom image")
args = parser.parse_args()


def load_model_and_processor():
    """Load PaliGemma-3B."""
    model_id = "google/paligemma-3b-mix-224"
    print(f"Loading {model_id}...")
    processor = PaliGemmaProcessor.from_pretrained(model_id)
    model = PaliGemmaForConditionalGeneration.from_pretrained(
        model_id,
        dtype=torch.float16,
        device_map="auto",
        attn_implementation="eager",  # Required for output_attentions=True
    )
    print("Model loaded!\n")
    return model, processor


def load_sample_image(custom_path=None):
    """Load sample image from custom path, cache, or download."""
    if custom_path:
        print(f"Loading custom image: {custom_path}")
        return Image.open(custom_path).convert("RGB")

    cached_path = OUTPUT_DIR / "sample_image.jpg"
    if cached_path.exists():
        print(f"Loading cached image: {cached_path}")
        return Image.open(cached_path).convert("RGB")

    url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/car.jpg"
    print(f"Downloading sample image...")
    response = requests.get(url)
    cached_path.write_bytes(response.content)
    return Image.open(cached_path).convert("RGB")


# Load model and image
model, processor = load_model_and_processor()
image = load_sample_image(args.image)
print(f"Image size: {image.size}\n")

# Process input with <image> token prefix
prompt = "<image>face or object"
print(f"Prompt: \"{prompt}\"")

inputs = processor(text=prompt, images=image, return_tensors="pt").to(device)
input_ids = inputs["input_ids"]

num_image_tokens = 256
num_text_tokens = len(input_ids[0]) - num_image_tokens
token_strings = [processor.tokenizer.decode([tid]) for tid in input_ids[0].tolist()]

print(f"Total tokens: {len(input_ids[0])} ({num_image_tokens} image + {num_text_tokens} text)\n")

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

# Register hooks
hooks = []
vision_encoder = model.vision_tower.vision_model.encoder
for i, layer in enumerate(vision_encoder.layers):
    h = layer.register_forward_hook(make_vision_hook(i))
    hooks.append(h)

# Run vision tower
with torch.no_grad():
    pixel_values = inputs["pixel_values"].to(device)
    vision_outputs = model.vision_tower(pixel_values)

# Remove hooks
for h in hooks:
    h.remove()

# Compute L2 norms across layers
vision_layer_norms = []
for layer_idx, hidden in vision_hidden_states:
    # hidden shape: (batch, num_patches, hidden_dim)
    norms = hidden[0].norm(dim=-1).numpy()  # (num_patches,)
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
    width=900,
    height=500,
)

vision_resid_path = OUTPUT_DIR / "vision_residual_norms.html"
fig1.write_html(str(vision_resid_path))
print(f"Saved to: {vision_resid_path}")

# --- 2. Language Model Residual Stream ---
print()
print("=" * 60)
print("2. LANGUAGE MODEL RESIDUAL STREAM")
print("=" * 60)

# Forward pass with hidden states
with torch.no_grad():
    outputs = model(
        **inputs,
        output_hidden_states=True,
    )

n_layers = len(outputs.hidden_states) - 1  # -1 for embedding layer
print(f"Language model layers: {n_layers}")

# Compute norms for image tokens vs text tokens
image_token_norms = []
text_token_norms_by_token = {i: [] for i in range(num_text_tokens)}

for layer_idx, hidden in enumerate(outputs.hidden_states):
    hidden = hidden[0].float().cpu()  # (seq_len, hidden_dim)

    # Image tokens (first 256)
    image_norms = hidden[:num_image_tokens].norm(dim=-1).numpy()
    image_token_norms.append(image_norms.mean())

    # Text tokens
    for i in range(num_text_tokens):
        token_idx = num_image_tokens + i
        if token_idx < hidden.shape[0]:
            norm = hidden[token_idx].norm().item()
            text_token_norms_by_token[i].append(norm)

fig2 = go.Figure()

# Add image tokens (average)
fig2.add_trace(go.Scatter(
    x=list(range(len(image_token_norms))),
    y=image_token_norms,
    mode="lines+markers",
    name="Image tokens (avg)",
    line=dict(color="blue", width=3),
))

# Add each text token
colors = ["red", "orange", "purple", "brown", "pink", "gray", "olive", "cyan"]
for i in range(min(num_text_tokens, len(colors))):
    token_str = token_strings[num_image_tokens + i] if (num_image_tokens + i) < len(token_strings) else f"tok_{i}"
    fig2.add_trace(go.Scatter(
        x=list(range(len(text_token_norms_by_token[i]))),
        y=text_token_norms_by_token[i],
        mode="lines+markers",
        name=f"'{token_str}'",
        line=dict(color=colors[i]),
    ))

fig2.update_layout(
    title="Language Model: Residual Stream L2 Norms Across Layers<br><sub>Image tokens (avg) vs individual text tokens</sub>",
    xaxis_title="Layer (0=embedding)",
    yaxis_title="L2 Norm",
    width=1000,
    height=600,
    legend_title="Token",
)

lang_resid_path = OUTPUT_DIR / "language_residual_norms.html"
fig2.write_html(str(lang_resid_path))
print(f"Saved to: {lang_resid_path}")

# --- 3. MLP Activation Distributions ---
print()
print("=" * 60)
print("3. MLP ACTIVATION DISTRIBUTIONS (via hooks)")
print("=" * 60)

# Hook into MLP layers to capture pre-activations
mlp_activations = {}
layers_to_hook = [0, 5, 10, 17]  # First, middle, late layers

def make_mlp_hook(layer_idx):
    def hook(module, input, output):
        # Input to the MLP (after gate projection in Gemma)
        # For GemmaMLP, we want the input to the gate_proj
        if isinstance(input, tuple):
            x = input[0]
        else:
            x = input
        mlp_activations[layer_idx] = x.detach().float().cpu()
    return hook

# Register hooks on MLP modules
mlp_hooks = []
for layer_idx in layers_to_hook:
    mlp_module = model.language_model.layers[layer_idx].mlp
    h = mlp_module.register_forward_hook(make_mlp_hook(layer_idx))
    mlp_hooks.append(h)

# Forward pass
with torch.no_grad():
    _ = model(**inputs)

# Remove hooks
for h in mlp_hooks:
    h.remove()

# Create histogram subplots
fig3 = make_subplots(
    rows=len(layers_to_hook), cols=1,
    subplot_titles=[f"Layer {l} MLP input activations" for l in layers_to_hook],
    vertical_spacing=0.08,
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
    height=300 * len(layers_to_hook),
    width=900,
    showlegend=False,
)

mlp_path = OUTPUT_DIR / "mlp_activations.html"
fig3.write_html(str(mlp_path))
print(f"\nSaved to: {mlp_path}")

# --- 4. Component Statistics ---
print()
print("=" * 60)
print("4. COMPONENT STATISTICS")
print("=" * 60)

# Projected image features
print("\n[Projected Image Features]")
# Get the image hidden states by projecting through the multimodal projector
with torch.no_grad():
    # Get vision encoder output
    vision_out = model.vision_tower(inputs["pixel_values"])
    last_hidden = vision_out.last_hidden_state.float().cpu()
    print(f"  Vision encoder output shape: {tuple(last_hidden.shape)}")
    print(f"  Mean:  {last_hidden.mean():.6f}")
    print(f"  Std:   {last_hidden.std():.6f}")
    print(f"  Min:   {last_hidden.min():.6f}")
    print(f"  Max:   {last_hidden.max():.6f}")

    # After projection
    projected = model.multi_modal_projector(vision_out.last_hidden_state).float().cpu()
    print(f"\n  Projected output shape: {tuple(projected.shape)}")
    print(f"  Mean:  {projected.mean():.6f}")
    print(f"  Std:   {projected.std():.6f}")
    print(f"  Min:   {projected.min():.6f}")
    print(f"  Max:   {projected.max():.6f}")

# Language model layer outputs
print("\n[Language Model Layer Outputs]")
key_layers = [0, 8, 17]  # First, middle, last
for layer_idx in key_layers:
    hidden = outputs.hidden_states[layer_idx + 1][0].float().cpu()  # +1 to skip embedding
    values = hidden.numpy()
    print(f"\n  Layer {layer_idx}:")
    print(f"    Shape: {tuple(hidden.shape)}")
    print(f"    Mean:  {values.mean():.6f}")
    print(f"    Std:   {values.std():.6f}")
    print(f"    Min:   {values.min():.6f}")
    print(f"    Max:   {values.max():.6f}")
    print(f"    Norm:  {np.linalg.norm(values):.4f}")

# Open all in browser
print("\n" + "=" * 60)
print("Opening visualizations in browser...")
webbrowser.open(vision_resid_path.resolve().as_uri())
webbrowser.open(lang_resid_path.resolve().as_uri())
webbrowser.open(mlp_path.resolve().as_uri())

print("\nDone!")
