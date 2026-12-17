"""
02_attention_patterns_qwen.py - Visualize attention patterns from Qwen2.5-VL-7B.

Qwen version of 02_attention_patterns.py.
Creates three visualizations:
  1. Language model attention heatmap (single layer/head, full sequence)
  2. Spatial attention map (where in image a text token attends)
  3. Cross-modal attention summary (text->image vs text->text across layers)
"""

import os
import argparse
import math
import webbrowser
from pathlib import Path

import torch
import numpy as np
import plotly.graph_objects as go
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Setup
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}")

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--image", type=str, default=None, help="Path to custom image")
args = parser.parse_args()

# Special token IDs for Qwen2.5-VL
IMAGE_PAD_ID = 151655
VISION_START_ID = 151652
VISION_END_ID = 151653


def load_model_and_processor():
    model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
    print(f"Loading {model_id}...")
    processor = AutoProcessor.from_pretrained(model_id)
    load_kwargs = dict(
        torch_dtype=torch.float16,
        attn_implementation="eager",
    )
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


# Load model and image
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
input_ids = inputs["input_ids"]

# Find image token positions
token_ids = input_ids[0].tolist()
img_positions = [i for i, t in enumerate(token_ids) if t == IMAGE_PAD_ID]
num_image_tokens = len(img_positions)
img_start = img_positions[0]
img_end = img_positions[-1] + 1
grid_side = int(math.sqrt(num_image_tokens))

# Build token labels
token_strings = []
for i, tid in enumerate(token_ids):
    if tid == IMAGE_PAD_ID:
        token_strings.append(f"img_{i - img_start}")
    elif tid == VISION_START_ID:
        token_strings.append("<vis_start>")
    elif tid == VISION_END_ID:
        token_strings.append("<vis_end>")
    else:
        token_strings.append(processor.tokenizer.decode([tid]))

num_text_tokens = len(token_ids) - num_image_tokens
print(f"Total tokens: {len(token_ids)} ({num_image_tokens} image + {num_text_tokens} other)")
print(f"Image tokens: positions {img_start}-{img_end-1} ({grid_side}x{grid_side} grid)")
print()

# Forward pass with attention outputs
print("Running forward pass...")
with torch.no_grad():
    outputs = model(
        **inputs,
        output_attentions=True,
    )

n_layers = len(outputs.attentions)
n_heads = outputs.attentions[0].shape[1]
print(f"Got {n_layers} layers, {n_heads} heads each\n")

# --- 1. Language Model Attention Heatmap ---
print("=" * 60)
print("1. LANGUAGE MODEL ATTENTION HEATMAP")
print("=" * 60)

layer_idx = n_layers // 2  # Middle layer
head_idx = 0
attn = outputs.attentions[layer_idx][0, head_idx].float().cpu().numpy()
print(f"Attention pattern shape (Layer {layer_idx}, Head {head_idx}): {attn.shape}")

fig1 = go.Figure(data=go.Heatmap(
    z=attn,
    x=token_strings,
    y=token_strings,
    colorscale="Blues",
    zmin=0,
    zmax=float(attn.max()),
))

# Add lines at image/text boundaries
fig1.add_vline(x=img_start - 0.5, line_dash="dash", line_color="red", line_width=2)
fig1.add_hline(y=img_start - 0.5, line_dash="dash", line_color="red", line_width=2)
fig1.add_vline(x=img_end - 0.5, line_dash="dash", line_color="red", line_width=2)
fig1.add_hline(y=img_end - 0.5, line_dash="dash", line_color="red", line_width=2)

fig1.update_layout(
    title=f"Attention Pattern - Layer {layer_idx}, Head {head_idx}<br>"
          f"<sub>Red lines: image token boundaries (positions {img_start}-{img_end-1})</sub>",
    xaxis_title="Key (source token)",
    yaxis_title="Query (destination token)",
    xaxis=dict(side="top", tickangle=-45, tickfont=dict(size=7)),
    yaxis=dict(autorange="reversed", tickfont=dict(size=7)),
    width=1000,
    height=900,
)

heatmap_path = OUTPUT_DIR / "attention_heatmap_qwen.html"
fig1.write_html(str(heatmap_path))
print(f"Saved to: {heatmap_path}")

# --- 2. Spatial Attention Map ---
print()
print("=" * 60)
print("2. SPATIAL ATTENTION MAP")
print("=" * 60)

# Use first text token after the image region
post_image_idx = img_end + 1  # skip <vis_end>
if post_image_idx < len(token_ids):
    text_token_str = token_strings[post_image_idx]
else:
    post_image_idx = img_end
    text_token_str = token_strings[post_image_idx]

# Get attention from this token to image tokens, averaged across heads
attn_all_heads = outputs.attentions[layer_idx][0].float().cpu().numpy()
attn_to_image = attn_all_heads[:, post_image_idx, img_start:img_end].mean(axis=0)

# Reshape to spatial grid
spatial_attn = attn_to_image.reshape(grid_side, grid_side)

fig2 = go.Figure(data=go.Heatmap(
    z=spatial_attn,
    colorscale="Viridis",
    zmin=0,
))
fig2.update_layout(
    title=f"Spatial Attention Map<br><sub>Where token '{text_token_str}' (pos {post_image_idx}) "
          f"attends in the image (Layer {layer_idx}, avg across {n_heads} heads)</sub>",
    xaxis_title=f"Patch X ({grid_side} patches)",
    yaxis_title=f"Patch Y ({grid_side} patches)",
    yaxis=dict(autorange="reversed"),
    width=600,
    height=600,
)

spatial_path = OUTPUT_DIR / "spatial_attention_qwen.html"
fig2.write_html(str(spatial_path))
print(f"Text token: '{text_token_str}' (position {post_image_idx})")
print(f"Saved to: {spatial_path}")

# --- 3. Cross-Modal Attention Summary ---
print()
print("=" * 60)
print("3. CROSS-MODAL ATTENTION SUMMARY")
print("=" * 60)

text_to_image_attn = []
text_to_text_attn = []

# "Text" positions = everything outside the image region
text_positions = list(range(0, img_start)) + list(range(img_end, len(token_ids)))

for layer in range(n_layers):
    attn_layer = outputs.attentions[layer][0].float().cpu().numpy()
    attn_avg = attn_layer.mean(axis=0)  # avg across heads

    # Text tokens attending to image tokens
    t2i = attn_avg[np.ix_(text_positions, list(range(img_start, img_end)))].mean()
    # Text tokens attending to text tokens
    t2t = attn_avg[np.ix_(text_positions, text_positions)].mean()

    text_to_image_attn.append(float(t2i))
    text_to_text_attn.append(float(t2t))

fig3 = go.Figure()
fig3.add_trace(go.Scatter(
    x=list(range(n_layers)),
    y=text_to_image_attn,
    mode="lines+markers",
    name="Text → Image",
    line=dict(color="blue"),
))
fig3.add_trace(go.Scatter(
    x=list(range(n_layers)),
    y=text_to_text_attn,
    mode="lines+markers",
    name="Text → Text",
    line=dict(color="orange"),
))
fig3.update_layout(
    title="Cross-Modal Attention Across Layers<br>"
          "<sub>Average attention from non-image tokens to image vs non-image regions</sub>",
    xaxis_title="Layer",
    yaxis_title="Average Attention Weight",
    width=900,
    height=500,
    legend=dict(x=0.02, y=0.98),
)

crossmodal_path = OUTPUT_DIR / "crossmodal_attention_qwen.html"
fig3.write_html(str(crossmodal_path))
print(f"Saved to: {crossmodal_path}")

print(f"\nText→Image attention by layer:")
for i, val in enumerate(text_to_image_attn):
    print(f"  Layer {i:2d}: {val:.4f}")

# Open all in browser
print("\n" + "=" * 60)
print("Opening visualizations in browser...")
webbrowser.open(heatmap_path.resolve().as_uri())
webbrowser.open(spatial_path.resolve().as_uri())
webbrowser.open(crossmodal_path.resolve().as_uri())

print("\nDone!")
