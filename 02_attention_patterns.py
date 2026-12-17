"""
02_attention_patterns.py - Visualize attention patterns from PaliGemma-3B.

Creates three visualizations:
  1. Language model attention heatmap (single layer/head, full sequence)
  2. Spatial attention map (where in image a text token attends)
  3. Cross-modal attention summary (text->image vs text->text across layers)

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
prompt = "<image>face"
print(f"Prompt: \"{prompt}\"")

inputs = processor(text=prompt, images=image, return_tensors="pt").to(device)
input_ids = inputs["input_ids"]

# Get token strings for labeling
token_ids = input_ids[0].tolist()
# Decode each token individually for axis labels
token_strings = [processor.tokenizer.decode([tid]) for tid in token_ids]

# Number of image tokens (256 for 224px with patch_size=14)
num_image_tokens = 256
num_text_tokens = len(token_ids) - num_image_tokens

print(f"Total tokens: {len(token_ids)} ({num_image_tokens} image + {num_text_tokens} text)")
print(f"Text tokens: {token_strings[num_image_tokens:]}\n")

# Forward pass with attention outputs
print("Running forward pass...")
with torch.no_grad():
    outputs = model(
        **inputs,
        output_attentions=True,
    )

# --- 1. Language Model Attention Heatmap ---
print("=" * 60)
print("1. LANGUAGE MODEL ATTENTION HEATMAP")
print("=" * 60)

layer_idx = 9  # Middle layer
head_idx = 0   # First head
attn = outputs.attentions[layer_idx][0, head_idx].float().cpu().numpy()  # (seq, seq)
print(f"Attention pattern shape (Layer {layer_idx}, Head {head_idx}): {attn.shape}")

# Create axis labels: img_0...img_255, then text tokens
axis_labels = [f"img_{i}" for i in range(num_image_tokens)] + token_strings[num_image_tokens:]

# For visualization, show a subset if too large
max_display = 80  # Show last 80 tokens for readability
if len(axis_labels) > max_display:
    start_idx = len(axis_labels) - max_display
    attn_subset = attn[start_idx:, start_idx:]
    labels_subset = axis_labels[start_idx:]
    title_suffix = f" (last {max_display} tokens)"
else:
    attn_subset = attn
    labels_subset = axis_labels
    title_suffix = ""

fig1 = go.Figure(data=go.Heatmap(
    z=attn_subset,
    x=labels_subset,
    y=labels_subset,
    colorscale="Blues",
    zmin=0,
    zmax=float(attn_subset.max()),
))

# Add vertical line at image/text boundary
boundary_idx = max(0, num_image_tokens - (len(axis_labels) - len(labels_subset)))
if boundary_idx > 0 and boundary_idx < len(labels_subset):
    fig1.add_vline(x=boundary_idx - 0.5, line_dash="dash", line_color="red", line_width=2)
    fig1.add_hline(y=boundary_idx - 0.5, line_dash="dash", line_color="red", line_width=2)

fig1.update_layout(
    title=f"Attention Pattern - Layer {layer_idx}, Head {head_idx}{title_suffix}<br><sub>Red line: image/text boundary</sub>",
    xaxis_title="Key (source token)",
    yaxis_title="Query (destination token)",
    xaxis=dict(side="top", tickangle=-45, tickfont=dict(size=8)),
    yaxis=dict(autorange="reversed", tickfont=dict(size=8)),
    width=1000,
    height=900,
)

heatmap_path = OUTPUT_DIR / "attention_heatmap.html"
fig1.write_html(str(heatmap_path))
print(f"Saved to: {heatmap_path}")

# --- 2. Spatial Attention Map ---
print()
print("=" * 60)
print("2. SPATIAL ATTENTION MAP")
print("=" * 60)

# For a text token, show where it attends in the image (reshape to 16x16 grid)
text_token_idx = num_image_tokens + 1  # First real text token after image
text_token_str = token_strings[text_token_idx] if text_token_idx < len(token_strings) else "?"

# Get attention from this text token to all image tokens
# Average across heads for a cleaner visualization
attn_all_heads = outputs.attentions[layer_idx][0].float().cpu().numpy()  # (heads, seq, seq)
attn_to_image = attn_all_heads[:, text_token_idx, :num_image_tokens].mean(axis=0)  # (256,)

# Reshape to 16x16 spatial grid
spatial_attn = attn_to_image.reshape(16, 16)

fig2 = go.Figure(data=go.Heatmap(
    z=spatial_attn,
    colorscale="Viridis",
    zmin=0,
))
fig2.update_layout(
    title=f"Spatial Attention Map<br><sub>Where token '{text_token_str}' (pos {text_token_idx}) attends in the image (Layer {layer_idx}, avg across heads)</sub>",
    xaxis_title="Patch X",
    yaxis_title="Patch Y",
    yaxis=dict(autorange="reversed"),
    width=600,
    height=600,
)

spatial_path = OUTPUT_DIR / "spatial_attention.html"
fig2.write_html(str(spatial_path))
print(f"Text token: '{text_token_str}' (position {text_token_idx})")
print(f"Saved to: {spatial_path}")

# --- 3. Cross-Modal Attention Summary ---
print()
print("=" * 60)
print("3. CROSS-MODAL ATTENTION SUMMARY")
print("=" * 60)

n_layers = len(outputs.attentions)
text_to_image_attn = []
text_to_text_attn = []

for layer in range(n_layers):
    attn_layer = outputs.attentions[layer][0].float().cpu().numpy()  # (heads, seq, seq)

    # Average across heads
    attn_avg = attn_layer.mean(axis=0)  # (seq, seq)

    # Text tokens attending to image tokens
    # Query: text tokens (indices num_image_tokens:)
    # Key: image tokens (indices :num_image_tokens)
    if num_text_tokens > 0:
        t2i = attn_avg[num_image_tokens:, :num_image_tokens].mean()
        t2t = attn_avg[num_image_tokens:, num_image_tokens:].mean()
    else:
        t2i = 0
        t2t = 0

    text_to_image_attn.append(t2i)
    text_to_text_attn.append(t2t)

fig3 = go.Figure()
fig3.add_trace(go.Scatter(
    x=list(range(n_layers)),
    y=text_to_image_attn,
    mode="lines+markers",
    name="Text -> Image",
    line=dict(color="blue"),
))
fig3.add_trace(go.Scatter(
    x=list(range(n_layers)),
    y=text_to_text_attn,
    mode="lines+markers",
    name="Text -> Text",
    line=dict(color="orange"),
))
fig3.update_layout(
    title="Cross-Modal Attention Across Layers<br><sub>Average attention from text tokens to image vs text regions</sub>",
    xaxis_title="Layer",
    yaxis_title="Average Attention Weight",
    width=900,
    height=500,
    legend=dict(x=0.02, y=0.98),
)

crossmodal_path = OUTPUT_DIR / "crossmodal_attention.html"
fig3.write_html(str(crossmodal_path))
print(f"Saved to: {crossmodal_path}")

# Print summary
print(f"\nText->Image attention by layer:")
for i, val in enumerate(text_to_image_attn):
    print(f"  Layer {i:2d}: {val:.4f}")

# Open all in browser
print("\n" + "=" * 60)
print("Opening visualizations in browser...")
webbrowser.open(heatmap_path.resolve().as_uri())
webbrowser.open(spatial_path.resolve().as_uri())
webbrowser.open(crossmodal_path.resolve().as_uri())

print("\nDone!")
