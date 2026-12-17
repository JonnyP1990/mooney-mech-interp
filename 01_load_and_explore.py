"""
01_load_and_explore.py - Load PaliGemma-3B and inspect its internals.

Loads the multimodal model (SigLIP vision encoder + Gemma language decoder),
processes a sample image, and explores the architecture and activation shapes.

Requires: huggingface-cli login (gated model)
"""

import sys
import argparse
import warnings
from pathlib import Path

import torch
import requests
from PIL import Image

# Suppress symlink warning on Windows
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

# Parse CLI args for custom image
parser = argparse.ArgumentParser()
parser.add_argument("--image", type=str, default=None, help="Path to custom image")
args = parser.parse_args()


def load_model_and_processor():
    """Load PaliGemma-3B with gated model error handling."""
    from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor

    model_id = "google/paligemma-3b-mix-224"

    try:
        print(f"Loading {model_id}...")
        print("(This may take a few minutes on first run)")

        processor = PaliGemmaProcessor.from_pretrained(model_id)
        load_kwargs = dict(
            dtype=torch.float16,
            attn_implementation="eager",  # Required for output_attentions=True
        )
        if device == "cuda":
            load_kwargs["device_map"] = "auto"
        model = PaliGemmaForConditionalGeneration.from_pretrained(model_id, **load_kwargs)
        if device != "cuda":
            model = model.to(device)
        print("Model loaded!\n")
        return model, processor

    except OSError as e:
        if "gated" in str(e).lower() or "401" in str(e) or "access" in str(e).lower():
            print("\n" + "=" * 60)
            print("ERROR: PaliGemma is a gated model!")
            print("=" * 60)
            print("\nTo access this model, you need to:")
            print("1. Go to https://huggingface.co/google/paligemma-3b-mix-224")
            print("2. Accept the license agreement")
            print("3. Run: huggingface-cli login")
            print("   (Enter your HuggingFace token when prompted)")
            print("\nThen re-run this script.")
            print("=" * 60)
            sys.exit(1)
        else:
            raise


def load_sample_image(custom_path=None):
    """Load sample image from HuggingFace docs or custom path."""
    if custom_path:
        print(f"Loading custom image: {custom_path}")
        return Image.open(custom_path).convert("RGB")

    # Use cached image if available
    cached_path = OUTPUT_DIR / "sample_image.jpg"
    if cached_path.exists():
        print(f"Loading cached image: {cached_path}")
        return Image.open(cached_path).convert("RGB")

    # Download sample image from HuggingFace docs
    url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/car.jpg"
    print(f"Downloading sample image from: {url}")
    response = requests.get(url)
    response.raise_for_status()

    # Save to cache
    cached_path.write_bytes(response.content)
    print(f"Cached to: {cached_path}")

    return Image.open(cached_path).convert("RGB")


# Load model and image
model, processor = load_model_and_processor()
image = load_sample_image(args.image)
print(f"Image size: {image.size}\n")

# --- Architecture Summary ---
print("=" * 60)
print("MODEL ARCHITECTURE SUMMARY")
print("=" * 60)

# Vision encoder (SigLIP)
vision_config = model.config.vision_config
print("\n[Vision Encoder - SigLIP ViT-So400m/14]")
print(f"  Layers:           {vision_config.num_hidden_layers}")
print(f"  Attention heads:  {vision_config.num_attention_heads}")
print(f"  Hidden dim:       {vision_config.hidden_size}")
print(f"  Image size:       {vision_config.image_size}px")
print(f"  Patch size:       {vision_config.patch_size}px")
num_patches = (vision_config.image_size // vision_config.patch_size) ** 2
print(f"  Num patches:      {num_patches}")

# Projector
print("\n[Projector]")
projector = model.multi_modal_projector
for name, param in projector.named_parameters():
    print(f"  {name}: {tuple(param.shape)}")

# Language model (Gemma)
text_config = model.config.text_config
print("\n[Language Model - Gemma-2B]")
print(f"  Layers:           {text_config.num_hidden_layers}")
print(f"  Attention heads:  {text_config.num_attention_heads}")
print(f"  KV heads:         {text_config.num_key_value_heads}")
print(f"  Hidden dim:       {text_config.hidden_size}")
print(f"  Intermediate dim: {text_config.intermediate_size}")
print(f"  Vocab size:       {text_config.vocab_size}")

# Total parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"\n[Total Parameters: {total_params:,}]")
print()

# --- Generate Response ---
print("=" * 60)
print("GENERATING IMAGE DESCRIPTION")
print("=" * 60)

# Use <image> token prefix as expected by PaliGemma
prompt = "<image>describe this image"
print(f"Prompt: \"{prompt}\"\n")

inputs = processor(text=prompt, images=image, return_tensors="pt").to(device)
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

# Decode (skip input tokens)
generated_text = processor.decode(output_ids[0], skip_special_tokens=True)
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

if hasattr(outputs, 'image_hidden_states') and outputs.image_hidden_states is not None:
    print("\n[Image Hidden States] (projected image features)")
    print(f"  Shape: {tuple(outputs.image_hidden_states.shape)}")
else:
    print("\n[Image Hidden States]")
    print("  Not available in model outputs")

# --- Vision Encoder Hooks ---
print()
print("=" * 60)
print("VISION ENCODER LAYER OUTPUTS (via hooks)")
print("=" * 60)

vision_hidden_states = []

def make_hook(layer_idx):
    def hook(module, input, output):
        # SiglipEncoderLayer returns a tuple (hidden_states, ...)
        if isinstance(output, tuple):
            hidden = output[0]
        else:
            hidden = output
        vision_hidden_states.append((layer_idx, hidden.detach().cpu()))
    return hook

# Register hooks on vision encoder layers
hooks = []
vision_encoder = model.vision_tower.vision_model.encoder
for i, layer in enumerate(vision_encoder.layers):
    h = layer.register_forward_hook(make_hook(i))
    hooks.append(h)

# Run vision tower forward pass
with torch.no_grad():
    pixel_values = inputs["pixel_values"].to(device)
    vision_outputs = model.vision_tower(pixel_values)

# Remove hooks
for h in hooks:
    h.remove()

print(f"\nCaptured {len(vision_hidden_states)} vision encoder layer outputs:")
for layer_idx, hidden in vision_hidden_states:
    print(f"  Layer {layer_idx:2d}: {tuple(hidden.shape)}")

print()
print("=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"Input sequence: [{num_patches} image tokens] + [N text tokens]")
print(f"Vision encoder: {vision_config.num_hidden_layers} layers, {vision_config.hidden_size} hidden dim")
print(f"Language model: {text_config.num_hidden_layers} layers, {text_config.hidden_size} hidden dim")
print(f"Projector: {vision_config.hidden_size} -> {text_config.hidden_size}")
print("\nDone!")
