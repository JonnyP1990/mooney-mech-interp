"""
04_compare_images_qwen.py - Compare activations between two images using Qwen2.5-VL-7B.

Usage:
  python 04_compare_images_qwen.py --image1 test_mooney/mooney.png --image2 test_mooney/flipped.png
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
parser.add_argument("--image1", type=str, required=True, help="Path to first image")
parser.add_argument("--image2", type=str, required=True, help="Path to second image")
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


def prepare_inputs(processor, image):
    """Prepare model inputs for a single image."""
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": "Is this a FACE or OBJECT?"},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(device)
    return inputs


def get_image_positions(input_ids):
    """Find image token positions in the sequence."""
    token_ids = input_ids[0].tolist()
    img_positions = [i for i, t in enumerate(token_ids) if t == IMAGE_PAD_ID]
    img_start = img_positions[0]
    img_end = img_positions[-1] + 1
    text_positions = [i for i in range(len(token_ids)) if token_ids[i] != IMAGE_PAD_ID]
    grid_side = int(math.sqrt(len(img_positions)))
    return img_start, img_end, text_positions, grid_side


def get_vision_hidden_states(model, inputs):
    """Run model with hooks to capture vision encoder layer outputs."""
    hidden_states = []

    def make_hook(layer_idx):
        def hook(module, input, output):
            if isinstance(output, tuple):
                hidden = output[0]
            else:
                hidden = output
            hidden_states.append((layer_idx, hidden.detach().float().cpu()))
        return hook

    hooks = []
    for i, block in enumerate(model.model.visual.blocks):
        h = block.register_forward_hook(make_hook(i))
        hooks.append(h)

    with torch.no_grad():
        _ = model(**inputs, output_hidden_states=False)

    for h in hooks:
        h.remove()
    return hidden_states


# Load model
model, processor = load_model_and_processor()

# Load images
print(f"Image 1: {args.image1}")
print(f"Image 2: {args.image2}")
image1 = Image.open(args.image1).convert("RGB")
image2 = Image.open(args.image2).convert("RGB")

# Process inputs
inputs1 = prepare_inputs(processor, image1)
inputs2 = prepare_inputs(processor, image2)

img_start1, img_end1, text_pos1, grid1 = get_image_positions(inputs1["input_ids"])
img_start2, img_end2, text_pos2, grid2 = get_image_positions(inputs2["input_ids"])
num_img1 = img_end1 - img_start1
num_img2 = img_end2 - img_start2
print(f"Image 1: {num_img1} image tokens ({grid1}x{grid1}), {len(text_pos1)} text tokens")
print(f"Image 2: {num_img2} image tokens ({grid2}x{grid2}), {len(text_pos2)} text tokens\n")

# --- 1. Vision Encoder Comparison ---
print("=" * 60)
print("1. VISION ENCODER COMPARISON")
print("=" * 60)

vision_states1 = get_vision_hidden_states(model, inputs1)
vision_states2 = get_vision_hidden_states(model, inputs2)

vision_norms1 = [hidden.norm(dim=-1).mean().item() for _, hidden in vision_states1]
vision_norms2 = [hidden.norm(dim=-1).mean().item() for _, hidden in vision_states2]
vision_diff = [n1 - n2 for n1, n2 in zip(vision_norms1, vision_norms2)]

fig1 = make_subplots(rows=2, cols=1, subplot_titles=["Vision Encoder Norms", "Difference (Upright - Flipped)"])
fig1.add_trace(go.Scatter(x=list(range(len(vision_norms1))), y=vision_norms1, mode="lines+markers", name="Image 1 (upright)", line=dict(color="blue")), row=1, col=1)
fig1.add_trace(go.Scatter(x=list(range(len(vision_norms2))), y=vision_norms2, mode="lines+markers", name="Image 2 (flipped)", line=dict(color="red")), row=1, col=1)
fig1.add_trace(go.Scatter(x=list(range(len(vision_diff))), y=vision_diff, mode="lines+markers", name="Difference", line=dict(color="green"), fill="tozeroy"), row=2, col=1)
fig1.update_layout(title="Vision Encoder: Patch Embedding Norms", height=700, width=900)
fig1.update_xaxes(title_text="Layer", row=2, col=1)

vision_path = OUTPUT_DIR / "compare_vision_qwen.html"
fig1.write_html(str(vision_path))
fig1.write_image(str(OUTPUT_DIR / "compare_vision_qwen.png"), scale=2)
print(f"Saved to: {vision_path}")

# --- 2. Language Model Hidden States ---
print()
print("=" * 60)
print("2. LANGUAGE MODEL HIDDEN STATES COMPARISON")
print("=" * 60)

with torch.no_grad():
    outputs1 = model(**inputs1, output_hidden_states=True, output_attentions=True)
    outputs2 = model(**inputs2, output_hidden_states=True, output_attentions=True)

# Exclude last layer if nan
n_layers_total = len(outputs1.hidden_states)
last_ok = n_layers_total
for i in range(n_layers_total - 1, -1, -1):
    if torch.isnan(outputs1.hidden_states[i]).any() or torch.isnan(outputs2.hidden_states[i]).any():
        last_ok = i
    else:
        break

img_norms1 = [outputs1.hidden_states[i][0, img_start1:img_end1].float().cpu().norm(dim=-1).mean().item() for i in range(last_ok)]
img_norms2 = [outputs2.hidden_states[i][0, img_start2:img_end2].float().cpu().norm(dim=-1).mean().item() for i in range(last_ok)]
img_diff = [n1 - n2 for n1, n2 in zip(img_norms1, img_norms2)]

fig2 = make_subplots(rows=2, cols=1, subplot_titles=["LM Image Token Norms", "Difference (Upright - Flipped)"])
fig2.add_trace(go.Scatter(x=list(range(len(img_norms1))), y=img_norms1, mode="lines+markers", name="Upright", line=dict(color="blue")), row=1, col=1)
fig2.add_trace(go.Scatter(x=list(range(len(img_norms2))), y=img_norms2, mode="lines+markers", name="Flipped", line=dict(color="red")), row=1, col=1)
fig2.add_trace(go.Scatter(x=list(range(len(img_diff))), y=img_diff, mode="lines+markers", name="Difference", line=dict(color="green"), fill="tozeroy"), row=2, col=1)
fig2.update_layout(title="Language Model: Image Token Norms", height=700, width=900)
fig2.update_xaxes(title_text="Layer (0=embedding)", row=2, col=1)

lang_path = OUTPUT_DIR / "compare_language_qwen.html"
fig2.write_html(str(lang_path))
fig2.write_image(str(OUTPUT_DIR / "compare_language_qwen.png"), scale=2)
print(f"Saved to: {lang_path}")

# --- 3. Spatial Attention Comparison ---
print()
print("=" * 60)
print("3. SPATIAL ATTENTION COMPARISON")
print("=" * 60)

# Use middle layer
layer_idx = min(14, len(outputs1.attentions) - 1)
# First text token after image
post_img_idx1 = img_end1 + 1
post_img_idx2 = img_end2 + 1

attn1 = outputs1.attentions[layer_idx][0].float().cpu().numpy()
attn2 = outputs2.attentions[layer_idx][0].float().cpu().numpy()

spatial1 = attn1[:, post_img_idx1, img_start1:img_end1].mean(axis=0).reshape(grid1, grid1)
spatial2 = attn2[:, post_img_idx2, img_start2:img_end2].mean(axis=0).reshape(grid2, grid2)
spatial_diff = spatial1 - spatial2

fig3 = make_subplots(rows=1, cols=3, subplot_titles=["Upright", "Flipped", "Difference (Up - Flip)"], horizontal_spacing=0.08)
fig3.add_trace(go.Heatmap(z=spatial1, colorscale="Viridis", zmin=0, showscale=False), row=1, col=1)
fig3.add_trace(go.Heatmap(z=spatial2, colorscale="Viridis", zmin=0, showscale=False), row=1, col=2)
fig3.add_trace(go.Heatmap(z=spatial_diff, colorscale="RdBu", zmid=0, showscale=True), row=1, col=3)
for i in range(1, 4):
    fig3.update_yaxes(autorange="reversed", row=1, col=i)
fig3.update_layout(title=f"Spatial Attention Comparison (Layer {layer_idx})", height=400, width=1100)

spatial_path = OUTPUT_DIR / "compare_spatial_qwen.html"
fig3.write_html(str(spatial_path))
fig3.write_image(str(OUTPUT_DIR / "compare_spatial_qwen.png"), scale=2)
print(f"Saved to: {spatial_path}")

# --- 4. Activation Distribution Comparison ---
print()
print("=" * 60)
print("4. ACTIVATION DISTRIBUTION COMPARISON")
print("=" * 60)

layers_to_compare = [0, last_ok // 3, 2 * last_ok // 3, last_ok - 1]
fig4 = make_subplots(rows=len(layers_to_compare), cols=1,
    subplot_titles=[f"Layer {l} Image Token Activations" for l in layers_to_compare],
    vertical_spacing=0.08)

for i, l in enumerate(layers_to_compare):
    vals1 = outputs1.hidden_states[l][0, img_start1:img_end1].float().cpu().numpy().flatten()
    vals2 = outputs2.hidden_states[l][0, img_start2:img_end2].float().cpu().numpy().flatten()
    fig4.add_trace(go.Histogram(x=vals1, nbinsx=100, name=f"Upright L{l}", opacity=0.6, marker_color="blue"), row=i+1, col=1)
    fig4.add_trace(go.Histogram(x=vals2, nbinsx=100, name=f"Flipped L{l}", opacity=0.6, marker_color="red"), row=i+1, col=1)
    print(f"Layer {l}: Upright mean={vals1.mean():.4f} std={vals1.std():.4f} | Flipped mean={vals2.mean():.4f} std={vals2.std():.4f}")

fig4.update_layout(title="Activation Distribution Comparison (Image Tokens)", height=250*len(layers_to_compare), width=900, barmode="overlay")

activation_path = OUTPUT_DIR / "compare_activations_qwen.html"
fig4.write_html(str(activation_path))
fig4.write_image(str(OUTPUT_DIR / "compare_activations_qwen.png"), scale=2)
print(f"Saved to: {activation_path}")

# --- 5. Cosine Similarity Across Layers ---
print()
print("=" * 60)
print("5. REPRESENTATION SIMILARITY ACROSS LAYERS")
print("=" * 60)

cosine_sims = []
l2_dists = []
for i in range(last_ok):
    h1 = outputs1.hidden_states[i][0, img_start1:img_end1].float().cpu().mean(dim=0)
    h2 = outputs2.hidden_states[i][0, img_start2:img_end2].float().cpu().mean(dim=0)
    cos = torch.nn.functional.cosine_similarity(h1.unsqueeze(0), h2.unsqueeze(0)).item()
    l2 = (h1 - h2).norm().item()
    cosine_sims.append(cos)
    l2_dists.append(l2)
    if i % 7 == 0 or i == last_ok - 1:
        print(f"  Layer {i:2d}: cosine_sim={cos:.4f}, L2_dist={l2:.2f}")

fig5 = make_subplots(rows=2, cols=1, subplot_titles=[
    "Cosine Similarity (mean-pooled image tokens)",
    "L2 Distance (mean-pooled image tokens)"])
fig5.add_trace(go.Scatter(x=list(range(len(cosine_sims))), y=cosine_sims, mode="lines+markers", line=dict(color="purple")), row=1, col=1)
fig5.add_trace(go.Scatter(x=list(range(len(l2_dists))), y=l2_dists, mode="lines+markers", line=dict(color="orange")), row=2, col=1)
fig5.update_layout(title="Upright vs Flipped: Representation Similarity", height=600, width=900, showlegend=False)
fig5.update_xaxes(title_text="Layer", row=2, col=1)
fig5.update_yaxes(title_text="Cosine Similarity", row=1, col=1)
fig5.update_yaxes(title_text="L2 Distance", row=2, col=1)

sim_path = OUTPUT_DIR / "compare_similarity_qwen.html"
fig5.write_html(str(sim_path))
fig5.write_image(str(OUTPUT_DIR / "compare_similarity_qwen.png"), scale=2)
print(f"Saved to: {sim_path}")

# Open in browser
print("\n" + "=" * 60)
print("Opening visualizations in browser...")
for p in [vision_path, lang_path, spatial_path, activation_path, sim_path]:
    webbrowser.open(p.resolve().as_uri())

print("\nDone!")
