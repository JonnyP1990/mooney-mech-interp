"""
01_load_and_explore_qwen.py - Load Qwen2.5-VL-7B and inspect its internals.

Qwen version of 01_load_and_explore.py to test the pipeline on an ungated model.
Architecture: ViT vision encoder + projector + Qwen2.5-7B decoder.
"""

import sys
import argparse
import warnings
from pathlib import Path

import torch
from PIL import Image

import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Detect device
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}")
if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
print()

# Setup output directory
OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# Parse CLI args
parser = argparse.ArgumentParser()
parser.add_argument("--image", type=str, default=None, help="Path to custom image")
args = parser.parse_args()


def load_model_and_processor():
    """Load Qwen2.5-VL-7B-Instruct."""
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

    model_id = "Qwen/Qwen2.5-VL-7B-Instruct"

    print(f"Loading {model_id}...")
    print("(This may take a few minutes on first run)")

    processor = AutoProcessor.from_pretrained(model_id)
    load_kwargs = dict(
        torch_dtype=torch.float16,
        attn_implementation="eager",  # Required for output_attentions=True
    )
    if device == "cuda":
        load_kwargs["device_map"] = "auto"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **load_kwargs)
    if device != "cuda":
        model = model.to(device)
    print("Model loaded!\n")
    return model, processor


def load_sample_image(custom_path=None):
    """Load a sample image or custom path."""
    if custom_path:
        print(f"Loading custom image: {custom_path}")
        return Image.open(custom_path).convert("RGB")

    # Use a test mooney image if available
    test_path = Path(__file__).parent / "test_mooney" / "mooney.png"
    if test_path.exists():
        print(f"Loading test image: {test_path}")
        return Image.open(test_path).convert("RGB")

    # Fallback: download sample
    import requests
    cached_path = OUTPUT_DIR / "sample_image.jpg"
    if cached_path.exists():
        return Image.open(cached_path).convert("RGB")

    url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/car.jpg"
    print(f"Downloading sample image from: {url}")
    response = requests.get(url)
    response.raise_for_status()
    cached_path.write_bytes(response.content)
    return Image.open(cached_path).convert("RGB")


# Load model and image
model, processor = load_model_and_processor()
image = load_sample_image(args.image)
print(f"Image size: {image.size}\n")

# --- Architecture Summary ---
print("=" * 60)
print("MODEL ARCHITECTURE SUMMARY")
print("=" * 60)

# Vision encoder
vision_config = model.config.vision_config
print("\n[Vision Encoder]")
for key in ['num_hidden_layers', 'num_attention_heads', 'hidden_size',
            'image_size', 'patch_size', 'embed_dim', 'depth', 'in_channels']:
    if hasattr(vision_config, key):
        print(f"  {key}: {getattr(vision_config, key)}")

# Projector / Merger
print("\n[Projector / Merger]")
if hasattr(model, 'multi_modal_projector'):
    for name, param in model.multi_modal_projector.named_parameters():
        print(f"  {name}: {tuple(param.shape)}")
elif hasattr(model.model, 'visual') and hasattr(model.model.visual, 'merger'):
    for name, param in model.model.visual.merger.named_parameters():
        print(f"  merger.{name}: {tuple(param.shape)}")

# Language model
text_config = model.config
print(f"\n[Language Model - Qwen2.5-7B]")
for key in ['num_hidden_layers', 'num_attention_heads', 'num_key_value_heads',
            'hidden_size', 'intermediate_size', 'vocab_size']:
    if hasattr(text_config, key):
        print(f"  {key}: {getattr(text_config, key)}")

# Total parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"\n[Total Parameters: {total_params:,}]")
print()

# --- Generate Response ---
print("=" * 60)
print("GENERATING RESPONSE")
print("=" * 60)

# Qwen2.5-VL uses chat template format
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "Is this a FACE or OBJECT?"},
        ],
    }
]

text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print(f"Formatted prompt (truncated): {text[:200]}...\n")

inputs = processor(
    text=[text],
    images=[image],
    padding=True,
    return_tensors="pt",
).to(device)

print(f"Input token IDs shape: {inputs['input_ids'].shape}")
print(f"Pixel values shape:    {inputs['pixel_values'].shape}")
print()

# Generate
with torch.no_grad():
    output_ids = model.generate(
        **inputs,
        max_new_tokens=100,
        do_sample=False,
    )

# Decode only new tokens
input_len = inputs['input_ids'].shape[1]
generated_text = processor.decode(output_ids[0][input_len:], skip_special_tokens=True)
print(f"Generated: {generated_text}\n")

# --- Cache Activations ---
print("=" * 60)
print("CACHING LANGUAGE MODEL ACTIVATIONS")
print("=" * 60)

with torch.no_grad():
    outputs = model(
        **inputs,
        output_hidden_states=True,
        output_attentions=True,
    )

print("\n[Hidden States] (language model layers + embedding)")
for i, hs in enumerate(outputs.hidden_states):
    print(f"  Layer {i:2d}: {tuple(hs.shape)}")

print("\n[Attention Patterns] (language model layers)")
if outputs.attentions is not None:
    for i, attn in enumerate(outputs.attentions):
        print(f"  Layer {i:2d}: {tuple(attn.shape)}")
else:
    print("  (None - attention outputs not available)")

# --- Vision Encoder Hooks ---
print()
print("=" * 60)
print("VISION ENCODER LAYER OUTPUTS (via hooks)")
print("=" * 60)

vision_hidden_states = []

def make_hook(layer_idx):
    def hook(module, input, output):
        if isinstance(output, tuple):
            hidden = output[0]
        else:
            hidden = output
        vision_hidden_states.append((layer_idx, hidden.detach().cpu()))
    return hook

# Find and hook vision encoder layers
hooks = []
if hasattr(model.model, 'visual') and hasattr(model.model.visual, 'blocks'):
    # Qwen2.5-VL style: model.model.visual.blocks
    vision_encoder_layers = model.model.visual.blocks
    print(f"Found {len(vision_encoder_layers)} vision encoder blocks (model.model.visual.blocks)")
elif hasattr(model, 'vision_tower'):
    vision_encoder_layers = model.vision_tower.vision_model.encoder.layers
    print(f"Found {len(vision_encoder_layers)} vision encoder layers (model.vision_tower)")
else:
    vision_encoder_layers = []
    print("Could not find vision encoder layers — skipping hooks")

for i, layer in enumerate(vision_encoder_layers):
    h = layer.register_forward_hook(make_hook(i))
    hooks.append(h)

if hooks:
    # Run a forward pass to trigger hooks
    with torch.no_grad():
        _ = model(**inputs, output_hidden_states=False)

    # Remove hooks
    for h in hooks:
        h.remove()

    print(f"\nCaptured {len(vision_hidden_states)} vision encoder layer outputs:")
    for layer_idx, hidden in vision_hidden_states:
        print(f"  Layer {layer_idx:2d}: {tuple(hidden.shape)}")

# --- Summary ---
print()
print("=" * 60)
print("SUMMARY")
print("=" * 60)
num_lm_layers = len(outputs.hidden_states) - 1  # subtract embedding
num_lm_hidden = outputs.hidden_states[0].shape[-1]
print(f"Language model: {num_lm_layers} layers, {num_lm_hidden} hidden dim")
print(f"Hidden states available: {len(outputs.hidden_states)} (embedding + {num_lm_layers} layers)")
if vision_hidden_states:
    num_vis = len(vision_hidden_states)
    vis_dim = vision_hidden_states[0][1].shape[-1]
    print(f"Vision encoder: {num_vis} layers, {vis_dim} hidden dim")
print(f"\nDone!")
