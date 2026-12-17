"""
04_compare_images.py - Compare attention and activations between two images.

Takes two images and visualizes:
  1. Vision encoder residual norm differences
  2. Language model residual norm differences
  3. Cross-modal attention comparison
  4. Spatial attention comparison (where each image attends)
  5. Activation distribution comparison

Usage:
  python 04_compare_images.py --image1 path/to/first.jpg --image2 path/to/second.jpg
"""

import os
import argparse
import webbrowser
from pathlib import Path

import torch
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

# Parse CLI args
parser = argparse.ArgumentParser()
parser.add_argument("--image1", type=str, required=True, help="Path to first image")
parser.add_argument("--image2", type=str, required=True, help="Path to second image")
parser.add_argument("--prompt", type=str, default="describe this image", help="Prompt to use")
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
        attn_implementation="eager",
    )
    print("Model loaded!\n")
    return model, processor


def get_vision_hidden_states(model, pixel_values):
    """Run vision encoder with hooks to capture all layer outputs."""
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
    vision_encoder = model.vision_tower.vision_model.encoder
    for i, layer in enumerate(vision_encoder.layers):
        h = layer.register_forward_hook(make_hook(i))
        hooks.append(h)

    with torch.no_grad():
        model.vision_tower(pixel_values)

    for h in hooks:
        h.remove()

    return hidden_states


def get_activations(model, inputs):
    """Run full model and get hidden states + attentions."""
    with torch.no_grad():
        outputs = model(
            **inputs,
            output_hidden_states=True,
            output_attentions=True,
        )
    return outputs


# Load model
model, processor = load_model_and_processor()

# Load images
print(f"Image 1: {args.image1}")
print(f"Image 2: {args.image2}")
image1 = Image.open(args.image1).convert("RGB")
image2 = Image.open(args.image2).convert("RGB")
print(f"Image 1 size: {image1.size}")
print(f"Image 2 size: {image2.size}\n")

# Process inputs
prompt = f"<image>{args.prompt}"
print(f"Prompt: \"{prompt}\"\n")

inputs1 = processor(text=prompt, images=image1, return_tensors="pt").to(device)
inputs2 = processor(text=prompt, images=image2, return_tensors="pt").to(device)

num_image_tokens = 256
num_text_tokens = len(inputs1["input_ids"][0]) - num_image_tokens

# --- 1. Vision Encoder Comparison ---
print("=" * 60)
print("1. VISION ENCODER COMPARISON")
print("=" * 60)

vision_states1 = get_vision_hidden_states(model, inputs1["pixel_values"])
vision_states2 = get_vision_hidden_states(model, inputs2["pixel_values"])

# Compute norms per layer
vision_norms1 = [hidden[0].norm(dim=-1).mean().item() for _, hidden in vision_states1]
vision_norms2 = [hidden[0].norm(dim=-1).mean().item() for _, hidden in vision_states2]
vision_norm_diff = [n1 - n2 for n1, n2 in zip(vision_norms1, vision_norms2)]

fig1 = make_subplots(rows=2, cols=1, subplot_titles=["Vision Encoder Norms", "Difference (Image1 - Image2)"])

fig1.add_trace(go.Scatter(x=list(range(27)), y=vision_norms1, mode="lines+markers", name="Image 1", line=dict(color="blue")), row=1, col=1)
fig1.add_trace(go.Scatter(x=list(range(27)), y=vision_norms2, mode="lines+markers", name="Image 2", line=dict(color="red")), row=1, col=1)
fig1.add_trace(go.Scatter(x=list(range(27)), y=vision_norm_diff, mode="lines+markers", name="Difference", line=dict(color="green"), fill="tozeroy"), row=2, col=1)

fig1.update_layout(title="Vision Encoder: Patch Embedding Norms Comparison", height=700, width=900)
fig1.update_xaxes(title_text="Layer", row=2, col=1)
fig1.update_yaxes(title_text="Avg L2 Norm", row=1, col=1)
fig1.update_yaxes(title_text="Norm Difference", row=2, col=1)

vision_path = OUTPUT_DIR / "compare_vision.html"
fig1.write_html(str(vision_path))
print(f"Saved to: {vision_path}")

# --- 2. Language Model Comparison ---
print()
print("=" * 60)
print("2. LANGUAGE MODEL HIDDEN STATES COMPARISON")
print("=" * 60)

outputs1 = get_activations(model, inputs1)
outputs2 = get_activations(model, inputs2)

# Image token norms per layer
img_norms1 = [hs[0, :num_image_tokens].float().cpu().norm(dim=-1).mean().item() for hs in outputs1.hidden_states]
img_norms2 = [hs[0, :num_image_tokens].float().cpu().norm(dim=-1).mean().item() for hs in outputs2.hidden_states]
img_norm_diff = [n1 - n2 for n1, n2 in zip(img_norms1, img_norms2)]

fig2 = make_subplots(rows=2, cols=1, subplot_titles=["Language Model Image Token Norms", "Difference (Image1 - Image2)"])

fig2.add_trace(go.Scatter(x=list(range(len(img_norms1))), y=img_norms1, mode="lines+markers", name="Image 1", line=dict(color="blue")), row=1, col=1)
fig2.add_trace(go.Scatter(x=list(range(len(img_norms2))), y=img_norms2, mode="lines+markers", name="Image 2", line=dict(color="red")), row=1, col=1)
fig2.add_trace(go.Scatter(x=list(range(len(img_norm_diff))), y=img_norm_diff, mode="lines+markers", name="Difference", line=dict(color="green"), fill="tozeroy"), row=2, col=1)

fig2.update_layout(title="Language Model: Image Token Norms Comparison", height=700, width=900)
fig2.update_xaxes(title_text="Layer", row=2, col=1)
fig2.update_yaxes(title_text="Avg L2 Norm", row=1, col=1)
fig2.update_yaxes(title_text="Norm Difference", row=2, col=1)

lang_path = OUTPUT_DIR / "compare_language.html"
fig2.write_html(str(lang_path))
print(f"Saved to: {lang_path}")

# --- 3. Cross-Modal Attention Comparison ---
print()
print("=" * 60)
print("3. CROSS-MODAL ATTENTION COMPARISON")
print("=" * 60)

def compute_cross_modal_attention(outputs, num_image_tokens, num_text_tokens):
    """Compute text->image and text->text attention per layer."""
    text_to_image = []
    text_to_text = []
    for attn in outputs.attentions:
        attn_avg = attn[0].float().cpu().numpy().mean(axis=0)  # avg across heads
        if num_text_tokens > 0:
            t2i = attn_avg[num_image_tokens:, :num_image_tokens].mean()
            t2t = attn_avg[num_image_tokens:, num_image_tokens:].mean()
        else:
            t2i, t2t = 0, 0
        text_to_image.append(t2i)
        text_to_text.append(t2t)
    return text_to_image, text_to_text

t2i_1, t2t_1 = compute_cross_modal_attention(outputs1, num_image_tokens, num_text_tokens)
t2i_2, t2t_2 = compute_cross_modal_attention(outputs2, num_image_tokens, num_text_tokens)

fig3 = make_subplots(rows=2, cols=1, subplot_titles=["Text->Image Attention", "Text->Text Attention"])

fig3.add_trace(go.Scatter(x=list(range(len(t2i_1))), y=t2i_1, mode="lines+markers", name="Image 1", line=dict(color="blue")), row=1, col=1)
fig3.add_trace(go.Scatter(x=list(range(len(t2i_2))), y=t2i_2, mode="lines+markers", name="Image 2", line=dict(color="red")), row=1, col=1)
fig3.add_trace(go.Scatter(x=list(range(len(t2t_1))), y=t2t_1, mode="lines+markers", name="Image 1", line=dict(color="blue")), row=2, col=1)
fig3.add_trace(go.Scatter(x=list(range(len(t2t_2))), y=t2t_2, mode="lines+markers", name="Image 2", line=dict(color="red")), row=2, col=1)

fig3.update_layout(title="Cross-Modal Attention Comparison", height=700, width=900, showlegend=True)
fig3.update_xaxes(title_text="Layer", row=2, col=1)
fig3.update_yaxes(title_text="Avg Attention", row=1, col=1)
fig3.update_yaxes(title_text="Avg Attention", row=2, col=1)

crossmodal_path = OUTPUT_DIR / "compare_crossmodal.html"
fig3.write_html(str(crossmodal_path))
print(f"Saved to: {crossmodal_path}")

# --- 4. Spatial Attention Comparison ---
print()
print("=" * 60)
print("4. SPATIAL ATTENTION COMPARISON")
print("=" * 60)

# For a text token, compare where it attends in each image
layer_idx = 9  # middle layer
text_token_idx = num_image_tokens + 1  # first text token after image

attn1 = outputs1.attentions[layer_idx][0].float().cpu().numpy()  # (heads, seq, seq)
attn2 = outputs2.attentions[layer_idx][0].float().cpu().numpy()

# Attention to image patches, averaged across heads
spatial1 = attn1[:, text_token_idx, :num_image_tokens].mean(axis=0).reshape(16, 16)
spatial2 = attn2[:, text_token_idx, :num_image_tokens].mean(axis=0).reshape(16, 16)
spatial_diff = spatial1 - spatial2

fig4 = make_subplots(
    rows=1, cols=3,
    subplot_titles=["Image 1 Attention", "Image 2 Attention", "Difference (1-2)"],
    horizontal_spacing=0.1,
)

fig4.add_trace(go.Heatmap(z=spatial1, colorscale="Viridis", zmin=0, showscale=False), row=1, col=1)
fig4.add_trace(go.Heatmap(z=spatial2, colorscale="Viridis", zmin=0, showscale=False), row=1, col=2)
fig4.add_trace(go.Heatmap(z=spatial_diff, colorscale="RdBu", zmid=0, showscale=True), row=1, col=3)

fig4.update_layout(
    title=f"Spatial Attention Comparison (Layer {layer_idx}, first text token)",
    height=400,
    width=1100,
)
for i in range(1, 4):
    fig4.update_yaxes(autorange="reversed", row=1, col=i)

spatial_path = OUTPUT_DIR / "compare_spatial.html"
fig4.write_html(str(spatial_path))
print(f"Saved to: {spatial_path}")

# --- 5. Activation Distribution Comparison ---
print()
print("=" * 60)
print("5. ACTIVATION DISTRIBUTION COMPARISON")
print("=" * 60)

# Compare hidden state distributions at a few layers
layers_to_compare = [0, 9, 17]

fig5 = make_subplots(
    rows=len(layers_to_compare), cols=1,
    subplot_titles=[f"Layer {l} Hidden State Distribution" for l in layers_to_compare],
    vertical_spacing=0.1,
)

for i, layer_idx in enumerate(layers_to_compare):
    # Image tokens only
    vals1 = outputs1.hidden_states[layer_idx + 1][0, :num_image_tokens].float().cpu().numpy().flatten()
    vals2 = outputs2.hidden_states[layer_idx + 1][0, :num_image_tokens].float().cpu().numpy().flatten()

    fig5.add_trace(go.Histogram(x=vals1, nbinsx=100, name=f"Image 1 L{layer_idx}", opacity=0.6, marker_color="blue"), row=i+1, col=1)
    fig5.add_trace(go.Histogram(x=vals2, nbinsx=100, name=f"Image 2 L{layer_idx}", opacity=0.6, marker_color="red"), row=i+1, col=1)

    print(f"Layer {layer_idx}: Image1 mean={vals1.mean():.4f} std={vals1.std():.4f} | Image2 mean={vals2.mean():.4f} std={vals2.std():.4f}")

fig5.update_layout(
    title="Activation Distribution Comparison (Image Tokens)",
    height=300 * len(layers_to_compare),
    width=900,
    barmode="overlay",
)

activation_path = OUTPUT_DIR / "compare_activations.html"
fig5.write_html(str(activation_path))
print(f"\nSaved to: {activation_path}")

# --- 6. Response Probability Comparison ---
print()
print("=" * 60)
print("6. RESPONSE PROBABILITY COMPARISON")
print("=" * 60)

def get_next_token_probs(model, inputs, processor, top_k=15):
    """Get top-k next token predictions and probabilities."""
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits[0, -1]  # Last token position
        probs = torch.softmax(logits.float(), dim=-1)

    top_probs, top_indices = torch.topk(probs, top_k)

    results = []
    for i in range(top_k):
        token_id = top_indices[i].item()
        token_str = processor.tokenizer.decode([token_id])
        prob = top_probs[i].item()
        logit = logits[token_id].item()
        results.append((token_str, prob, logit))

    return results, probs, logits

# Get predictions for both images
preds1, probs1, logits1 = get_next_token_probs(model, inputs1, processor)
preds2, probs2, logits2 = get_next_token_probs(model, inputs2, processor)

# Print comparison
print("\nTop 10 next-token predictions:")
print(f"{'Rank':<5} {'Image 1':<20} {'Prob 1':>8} {'Image 2':<20} {'Prob 2':>8}")
print("-" * 65)
for i in range(10):
    t1, p1, _ = preds1[i]
    t2, p2, _ = preds2[i]
    print(f"{i+1:<5} {repr(t1):<20} {p1:>8.4f} {repr(t2):<20} {p2:>8.4f}")

# Check specific tokens of interest
print("\nSpecific token probability comparison:")
print(f"{'Token':<15} {'Image 1':>12} {'Image 2':>12} {'Diff':>12}")
print("-" * 55)

# Get tokens that appear in either top prediction or are semantically relevant
interesting_tokens = set()
for t, _, _ in preds1[:10]:
    interesting_tokens.add(t)
for t, _, _ in preds2[:10]:
    interesting_tokens.add(t)

# Sort by max probability across both images
token_data = []
for token in interesting_tokens:
    token_ids = processor.tokenizer.encode(token, add_special_tokens=False)
    if len(token_ids) == 1:
        tid = token_ids[0]
        p1 = probs1[tid].item()
        p2 = probs2[tid].item()
        token_data.append((token, p1, p2, p1 - p2))

token_data.sort(key=lambda x: max(x[1], x[2]), reverse=True)

for token, p1, p2, diff in token_data[:15]:
    diff_str = f"+{diff:.4f}" if diff > 0 else f"{diff:.4f}"
    print(f"{repr(token):<15} {p1:>12.4f} {p2:>12.4f} {diff_str:>12}")

# Create visualization
fig6 = make_subplots(
    rows=1, cols=2,
    subplot_titles=["Image 1 Top Tokens", "Image 2 Top Tokens"],
    horizontal_spacing=0.15,
)

# Bar charts for top 10 tokens
tokens1 = [t for t, _, _ in preds1[:10]]
probs1_top = [p for _, p, _ in preds1[:10]]
tokens2 = [t for t, _, _ in preds2[:10]]
probs2_top = [p for _, p, _ in preds2[:10]]

fig6.add_trace(
    go.Bar(x=probs1_top, y=tokens1, orientation='h', marker_color='blue', name="Image 1"),
    row=1, col=1
)
fig6.add_trace(
    go.Bar(x=probs2_top, y=tokens2, orientation='h', marker_color='red', name="Image 2"),
    row=1, col=2
)

fig6.update_layout(
    title="Next Token Prediction Probabilities",
    height=500,
    width=1000,
    showlegend=False,
)
fig6.update_xaxes(title_text="Probability", row=1, col=1)
fig6.update_xaxes(title_text="Probability", row=1, col=2)
fig6.update_yaxes(autorange="reversed", row=1, col=1)
fig6.update_yaxes(autorange="reversed", row=1, col=2)

response_path = OUTPUT_DIR / "compare_responses.html"
fig6.write_html(str(response_path))
print(f"\nSaved to: {response_path}")

# --- Summary Statistics ---
print()
print("=" * 60)
print("SUMMARY STATISTICS")
print("=" * 60)

# Cosine similarity between image representations at final layer
final_hidden1 = outputs1.hidden_states[-1][0, :num_image_tokens].float().cpu()
final_hidden2 = outputs2.hidden_states[-1][0, :num_image_tokens].float().cpu()

# Mean pooled representations
pooled1 = final_hidden1.mean(dim=0)
pooled2 = final_hidden2.mean(dim=0)
cosine_sim = torch.nn.functional.cosine_similarity(pooled1.unsqueeze(0), pooled2.unsqueeze(0)).item()

print(f"\nFinal layer image representation similarity:")
print(f"  Cosine similarity: {cosine_sim:.4f}")
print(f"  L2 distance: {(pooled1 - pooled2).norm().item():.4f}")

# Vision encoder final layer similarity
vision_final1 = vision_states1[-1][1][0].mean(dim=0)
vision_final2 = vision_states2[-1][1][0].mean(dim=0)
vision_cosine = torch.nn.functional.cosine_similarity(vision_final1.unsqueeze(0), vision_final2.unsqueeze(0)).item()

print(f"\nVision encoder final layer similarity:")
print(f"  Cosine similarity: {vision_cosine:.4f}")
print(f"  L2 distance: {(vision_final1 - vision_final2).norm().item():.4f}")

# Open all in browser
print("\n" + "=" * 60)
print("Opening visualizations in browser...")
webbrowser.open(vision_path.resolve().as_uri())
webbrowser.open(lang_path.resolve().as_uri())
webbrowser.open(crossmodal_path.resolve().as_uri())
webbrowser.open(spatial_path.resolve().as_uri())
webbrowser.open(activation_path.resolve().as_uri())
webbrowser.open(response_path.resolve().as_uri())

print("\nDone!")
