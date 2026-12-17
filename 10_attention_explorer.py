"""
10_attention_explorer.py - Interactive attention pattern explorer for PaliGemma-3B.

Extracts attention weights from both the vision encoder (SigLIP, 27 layers, 16 heads)
and language model (Gemma-2B, 18 layers, 8 heads), then generates a self-contained
HTML file with Canvas-based interactive visualization.

Click on any image patch to see its attention pattern overlaid as a heatmap.
Patches can be locked across images for direct FIE (Face Inversion Effect) comparison.

Usage:
  python 10_attention_explorer.py                                    # Default: 1 face + 1 object, 4 variants each
  python 10_attention_explorer.py --base-name 03007.png              # Specific base image
  python 10_attention_explorer.py --images path/a.png path/b.png     # Custom images
  python 10_attention_explorer.py --device cpu                       # Force CPU (e.g. while SAEs train on GPU)
"""

import os
import io
import csv
import json
import base64
import argparse
import webbrowser
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from tqdm import tqdm

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONSTANTS
# ============================================================

PROJECT_DIR = Path(__file__).parent
STIMULI_DIR = PROJECT_DIR / "mooney_stimuli"
MANIFEST_PATH = STIMULI_DIR / "stimulus_manifest.csv"
OUTPUT_DIR = PROJECT_DIR / "experiment_results"
OUTPUT_DIR.mkdir(exist_ok=True)

NUM_IMAGE_TOKENS = 256
GRID_SIZE = 16
PATCH_SIZE = 14
IMAGE_SIZE = 224
NUM_VISION_LAYERS = 27
NUM_LM_LAYERS_ATTN = 18  # decoder layers (attentions only, no embedding)
PROMPT = "<image>Is this a FACE or OBJECT?"
MODEL_ID = "google/paligemma-3b-mix-224"

# Default vision layers to extract (subsample to keep HTML size manageable)
DEFAULT_VISION_LAYERS = list(range(0, NUM_VISION_LAYERS, 3)) + [NUM_VISION_LAYERS - 1]
# -> [0, 3, 6, 9, 12, 15, 18, 21, 24, 26]  (10 layers)

# ============================================================
# CLI
# ============================================================

parser = argparse.ArgumentParser(
    description="Interactive attention pattern explorer for PaliGemma-3B"
)
parser.add_argument(
    "--images", type=str, nargs="+", default=None,
    help="Paths to specific images (2-8 images)"
)
parser.add_argument(
    "--base-name", type=str, default=None,
    help="Base image name from manifest (e.g. '03007.png'). "
         "Auto-selects gray/mooney x upright/flipped = 4 variants"
)
parser.add_argument(
    "--comparison", type=str, default="fie",
    choices=["fie", "category"],
    help="Preset: 'fie' = 1 face + 1 object with 8 variants each (16 images), "
         "'category' = 2 faces + 2 objects, gray upright only (4 images)"
)
parser.add_argument(
    "--vision-layers", type=int, nargs="+", default=None,
    help=f"Vision encoder layers to include (default: subsample of {NUM_VISION_LAYERS})"
)
parser.add_argument(
    "--lm-layers", type=int, nargs="+", default=None,
    help=f"LM layers to include (default: all {NUM_LM_LAYERS_ATTN})"
)
parser.add_argument(
    "--device", type=str, default=None,
    help="Device override ('cpu' or 'cuda'). Auto-detects if omitted."
)
parser.add_argument(
    "--output", type=str, default=None,
    help="Output HTML path (default: experiment_results/attention_explorer.html)"
)
parser.add_argument(
    "--no-open", action="store_true",
    help="Do not open HTML in browser after saving"
)
args = parser.parse_args()


# ============================================================
# MODEL LOADING
# ============================================================

def load_model(device_override=None):
    """Load PaliGemma-3B with eager attention for weight extraction."""
    if device_override:
        device = device_override
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    print(f"Loading {MODEL_ID}...")
    from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor

    processor = PaliGemmaProcessor.from_pretrained(MODEL_ID)
    model = PaliGemmaForConditionalGeneration.from_pretrained(
        MODEL_ID,
        dtype=torch.float16,
        device_map="auto" if device == "cuda" else device,
        attn_implementation="eager",
    )

    # Verify vision encoder uses eager attention (required for weight capture)
    sample_attn = model.vision_tower.vision_model.encoder.layers[0].self_attn
    attn_impl = getattr(sample_attn.config, '_attn_implementation', None)
    if attn_impl and attn_impl != "eager":
        print(f"Patching vision encoder attention: {attn_impl} -> eager")
        for layer in model.vision_tower.vision_model.encoder.layers:
            layer.self_attn.config._attn_implementation = "eager"

    print("Model loaded!\n")
    return model, processor, device


# ============================================================
# IMAGE SELECTION
# ============================================================

def load_manifest():
    """Load the full stimulus manifest."""
    stimuli = []
    with open(MANIFEST_PATH, "r") as f:
        for row in csv.DictReader(f):
            stimuli.append(row)
    return stimuli


def select_images_fie(stimuli, base_name=None):
    """Select images for FIE comparison: 1 face + 1 object, 4 variants each."""
    faces = [s for s in stimuli if s["source_dir"] == "faces"]
    objects = [s for s in stimuli if s["source_dir"] == "objects"]

    face_bases = sorted(set(s["base_name"] for s in faces))
    obj_bases = sorted(set(s["base_name"] for s in objects))

    if base_name:
        if base_name in face_bases:
            selected_face = base_name
            selected_obj = obj_bases[0]
        elif base_name in obj_bases:
            selected_face = face_bases[0]
            selected_obj = base_name
        else:
            print(f"Warning: base_name '{base_name}' not found, using defaults")
            selected_face = face_bases[0]
            selected_obj = obj_bases[0]
    else:
        selected_face = face_bases[0]
        selected_obj = obj_bases[0]

    target_conditions = [
        {"image_type": "greyscale", "is_flipped": "False", "is_scrambled": "False", "is_warped": "False"},
        {"image_type": "greyscale", "is_flipped": "True",  "is_scrambled": "False", "is_warped": "False"},
        {"image_type": "greyscale", "is_flipped": "False", "is_scrambled": "True",  "is_warped": "False"},
        {"image_type": "greyscale", "is_flipped": "False", "is_scrambled": "False", "is_warped": "True"},
        {"image_type": "mooney",    "is_flipped": "False", "is_scrambled": "False", "is_warped": "False"},
        {"image_type": "mooney",    "is_flipped": "True",  "is_scrambled": "False", "is_warped": "False"},
        {"image_type": "mooney",    "is_flipped": "False", "is_scrambled": "True",  "is_warped": "False"},
        {"image_type": "mooney",    "is_flipped": "False", "is_scrambled": "False", "is_warped": "True"},
    ]

    result = []
    for bn in [selected_face, selected_obj]:
        base_stimuli = [s for s in stimuli if s["base_name"] == bn]
        category = "face" if bn == selected_face else "object"
        for cond in target_conditions:
            matches = [
                s for s in base_stimuli
                if s["image_type"] == cond["image_type"]
                and s["is_flipped"] == cond["is_flipped"]
                and s["is_scrambled"] == cond["is_scrambled"]
                and s["is_warped"] == cond["is_warped"]
            ]
            if matches:
                s = matches[0]
                img_type = "mooney" if s["image_type"] == "mooney" else "gray"
                if s["is_scrambled"] == "True":
                    transform = "scrambled"
                elif s["is_warped"] == "True":
                    transform = "warped"
                elif s["is_flipped"] == "True":
                    transform = "inverted"
                else:
                    transform = "upright"
                result.append({
                    "path": str(STIMULI_DIR / s["output_path"].replace("\\", "/")),
                    "label": f"{img_type}_{transform}_{category}",
                    "base_name": s["base_name"],
                    "source_dir": s["source_dir"],
                    "image_type": img_type,
                    "orientation": transform,
                    "category": category,
                })
    return result


def select_images_category(stimuli):
    """Select images for category comparison: 2 faces + 2 objects, gray upright."""
    result = []
    for source_dir in ["faces", "objects"]:
        subset = [
            s for s in stimuli
            if s["source_dir"] == source_dir
            and s["image_type"] == "greyscale"
            and s["is_flipped"] == "False"
            and s["is_scrambled"] == "False"
            and s["is_warped"] == "False"
        ]
        bases = sorted(set(s["base_name"] for s in subset))
        for bn in bases[:2]:
            matches = [s for s in subset if s["base_name"] == bn]
            if matches:
                s = matches[0]
                category = "face" if source_dir == "faces" else "object"
                result.append({
                    "path": str(STIMULI_DIR / s["output_path"].replace("\\", "/")),
                    "label": f"gray_upright_{category}_{bn}",
                    "base_name": s["base_name"],
                    "source_dir": s["source_dir"],
                    "image_type": "gray",
                    "orientation": "upright",
                    "category": category,
                })
    return result


def select_images(args_obj, stimuli):
    """Select images based on CLI arguments."""
    if args_obj.images:
        result = []
        for i, path in enumerate(args_obj.images):
            result.append({
                "path": path,
                "label": Path(path).stem,
                "base_name": Path(path).name,
                "source_dir": "custom",
                "image_type": "custom",
                "orientation": "unknown",
                "category": "unknown",
            })
        return result

    if args_obj.comparison == "category":
        return select_images_category(stimuli)

    return select_images_fie(stimuli, base_name=args_obj.base_name)


# ============================================================
# ATTENTION EXTRACTION
# ============================================================

def extract_vision_attention(model, pixel_values, layers_to_capture):
    """Extract head-averaged attention from vision encoder via hooks on self_attn.

    SigLIP discards attention weights at the layer level, so we hook directly
    onto each self_attn module to capture them before they are thrown away.

    Returns dict mapping layer_idx -> numpy array of shape (256, 256).
    """
    captured = {}

    def make_hook(layer_idx):
        def hook(module, input, output):
            # SiglipAttention.forward returns (attn_output, attn_weights)
            # attn_weights: (batch, num_heads, 256, 256)
            if isinstance(output, tuple) and len(output) > 1 and output[1] is not None:
                attn_weights = output[1][0].float().cpu().numpy()  # (16, 256, 256)
                captured[layer_idx] = attn_weights.mean(axis=0)  # (256, 256)
        return hook

    handles = []
    encoder = model.vision_tower.vision_model.encoder
    for layer_idx in layers_to_capture:
        h = encoder.layers[layer_idx].self_attn.register_forward_hook(
            make_hook(layer_idx)
        )
        handles.append(h)

    with torch.no_grad():
        model.vision_tower(pixel_values=pixel_values, output_attentions=True)

    for h in handles:
        h.remove()

    if not captured:
        print("  WARNING: No vision attention weights captured. "
              "SigLIP may not support output_attentions with current config.")

    return captured


def extract_lm_attention(model, processor, image, device, lm_layers):
    """Extract head-averaged attention from language model for all prefix tokens.

    Returns:
        attention: dict mapping layer_idx -> numpy array of shape (seq_total, seq_total)
        response_data: dict with prob_face_total, prob_object_total, predicted_class
        text_tokens: list of decoded text token strings
    """
    inputs = processor(text=PROMPT, images=image, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True, output_hidden_states=False)

    # Extract response probabilities
    logits = outputs.logits[0, -1]
    probs = torch.softmax(logits.float(), dim=-1)

    response_data = {}
    for token_text in ["face", "FACE", "Face"]:
        token_ids = processor.tokenizer.encode(token_text, add_special_tokens=False)
        if len(token_ids) == 1:
            response_data[f"prob_{token_text}"] = probs[token_ids[0]].item()
    for token_text in ["object", "OBJECT", "Object"]:
        token_ids = processor.tokenizer.encode(token_text, add_special_tokens=False)
        if len(token_ids) == 1:
            response_data[f"prob_{token_text}"] = probs[token_ids[0]].item()

    face_prob = sum(v for k, v in response_data.items() if "face" in k.lower())
    object_prob = sum(v for k, v in response_data.items() if "object" in k.lower())
    response_data["prob_face_total"] = face_prob
    response_data["prob_object_total"] = object_prob
    response_data["predicted_class"] = "face" if face_prob > object_prob else "object"

    # Decode text token labels
    input_ids = inputs["input_ids"][0]
    text_token_ids = input_ids[NUM_IMAGE_TOKENS:]
    text_tokens = [processor.tokenizer.decode(tid.item()) for tid in text_token_ids]

    # Extract full prefix attention matrix, head-averaged
    attention = {}
    seq_total = NUM_IMAGE_TOKENS + len(text_tokens)
    for layer_idx in lm_layers:
        if layer_idx < len(outputs.attentions):
            attn = outputs.attentions[layer_idx]
            # (batch, heads, seq, seq) -> head-averaged, prefix tokens only
            prefix_attn = attn[0, :, :seq_total, :seq_total]
            attention[layer_idx] = prefix_attn.float().cpu().numpy().mean(axis=0)

    return attention, response_data, text_tokens


def extract_all(model, processor, image_infos, device, vision_layers, lm_layers):
    """Extract attention from both components for all images."""
    all_data = []

    for info in tqdm(image_infos, desc="Extracting attention"):
        image = Image.open(info["path"]).convert("RGB")

        # Prepare pixel values for vision encoder
        inputs = processor(text=PROMPT, images=image, return_tensors="pt").to(device)
        pixel_values = inputs["pixel_values"]

        # Vision encoder attention (hook-based)
        vis_attn = extract_vision_attention(model, pixel_values, vision_layers)

        # Language model attention (full forward pass)
        lm_attn, response, text_tokens = extract_lm_attention(
            model, processor, image, device, lm_layers
        )

        all_data.append({
            "info": info,
            "vision_attention": vis_attn,
            "lm_attention": lm_attn,
            "response": response,
            "text_tokens": text_tokens,
        })

        p_face = response.get("prob_face_total", 0)
        pred = response.get("predicted_class", "?")
        print(f"  {info['label']}: P(face)={p_face:.3f}, predicted={pred}")
        if not vis_attn:
            print(f"  WARNING: No vision attention captured for {info['label']}")

    return all_data


# ============================================================
# DATA ENCODING
# ============================================================

def quantize_attention(attn):
    """Quantize float32 attention matrix to uint8 with per-layer normalization.

    Returns (quantized_uint8, vmin, vmax) so JS can reconstruct approximate values.
    """
    vmin = float(attn.min())
    vmax = float(attn.max())
    if vmax - vmin < 1e-10:
        return np.zeros(attn.shape, dtype=np.uint8), vmin, vmax
    normalized = (attn - vmin) / (vmax - vmin)
    quantized = (normalized * 255).clip(0, 255).astype(np.uint8)
    return quantized, vmin, vmax


def image_to_base64(image_path, size=IMAGE_SIZE):
    """Load an image, resize to model input size, return as base64 PNG data URI."""
    img = Image.open(image_path).convert("RGB")
    img = img.resize((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def encode_attention_layer(attn_matrix):
    """Quantize and base64-encode a single attention matrix."""
    quantized, vmin, vmax = quantize_attention(attn_matrix)
    b64 = base64.b64encode(quantized.tobytes()).decode("ascii")
    return {"data": b64, "rows": quantized.shape[0], "cols": quantized.shape[1],
            "vmin": round(vmin, 6), "vmax": round(vmax, 6)}


def build_js_data(all_data, vision_layers, lm_layers):
    """Package all extracted data into a JSON-serializable structure for HTML embedding."""
    images = []
    for item in all_data:
        info = item["info"]
        resp = item["response"]

        vis_encoded = {}
        for layer_idx, attn in item["vision_attention"].items():
            vis_encoded[str(layer_idx)] = encode_attention_layer(attn)

        lm_encoded = {}
        for layer_idx, attn in item["lm_attention"].items():
            lm_encoded[str(layer_idx)] = encode_attention_layer(attn)

        images.append({
            "label": info["label"],
            "image_b64": image_to_base64(info["path"]),
            "category": info.get("category", "unknown"),
            "image_type": info.get("image_type", "unknown"),
            "orientation": info.get("orientation", "unknown"),
            "p_face": round(resp.get("prob_face_total", 0), 4),
            "p_object": round(resp.get("prob_object_total", 0), 4),
            "predicted": resp.get("predicted_class", "?"),
            "vision_attention": vis_encoded,
            "lm_attention": lm_encoded,
        })

    # Text tokens are identical across images (same prompt); take from first
    text_tokens = all_data[0].get("text_tokens", []) if all_data else []

    return {
        "images": images,
        "config": {
            "grid_size": GRID_SIZE,
            "num_patches": NUM_IMAGE_TOKENS,
            "vision_layers": sorted(vision_layers),
            "lm_layers": sorted(lm_layers),
            "image_size": IMAGE_SIZE,
            "patch_size": PATCH_SIZE,
            "text_tokens": text_tokens,
        },
    }


# ============================================================
# HTML GENERATION
# ============================================================

def generate_html(js_data, output_path):
    """Generate the self-contained interactive HTML file."""

    data_json = json.dumps(js_data, separators=(",", ":"))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>PaliGemma-3B Attention Explorer</title>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        background: #1a1a2e; color: #e0e0e0; padding: 16px; }}
h1 {{ font-size: 20px; margin-bottom: 4px; color: #fff; }}
.subtitle {{ font-size: 13px; color: #888; margin-bottom: 16px; }}
.controls {{ display: flex; flex-wrap: wrap; gap: 16px; align-items: center;
             background: #16213e; padding: 12px 16px; border-radius: 8px;
             margin-bottom: 16px; }}
.control-group {{ display: flex; align-items: center; gap: 6px; }}
.control-group label {{ font-size: 12px; color: #aaa; white-space: nowrap; }}
.control-group select, .control-group input[type=range] {{ font-size: 12px; }}
.control-group select {{ background: #0f3460; color: #e0e0e0; border: 1px solid #444;
                         padding: 4px 8px; border-radius: 4px; }}
.control-group input[type=range] {{ width: 120px; }}
.control-group input[type=checkbox] {{ accent-color: #e94560; }}
#layer-val {{ font-weight: bold; color: #e94560; min-width: 24px; display: inline-block; }}
#opacity-val {{ min-width: 28px; display: inline-block; }}
.image-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
               gap: 12px; }}
.image-panel {{ background: #16213e; border-radius: 8px; padding: 10px;
                text-align: center; }}
.image-panel .title {{ font-size: 13px; font-weight: bold; margin-bottom: 4px; }}
.image-panel .meta {{ font-size: 11px; color: #888; margin-bottom: 6px; }}
.image-panel .meta .pred {{ color: #e94560; }}
.image-panel canvas {{ cursor: crosshair; border-radius: 4px;
                       border: 2px solid transparent; max-width: 100%; }}
.image-panel canvas:hover {{ border-color: #e94560; }}
.text-token-strip {{ display: flex; flex-wrap: wrap; gap: 2px; margin-top: 6px;
                     justify-content: center; }}
.text-token-cell {{ font-family: monospace; font-size: 11px; padding: 2px 5px;
                    border-radius: 3px; cursor: pointer; border: 2px solid transparent;
                    user-select: none; color: #e0e0e0; transition: border-color 0.15s; }}
.text-token-cell:hover {{ border-color: #e94560; }}
.text-token-cell.selected {{ border-color: #ffffff; }}
#info-bar {{ margin-top: 12px; background: #16213e; padding: 10px 16px;
             border-radius: 8px; font-size: 12px; color: #aaa; }}
#info-bar span {{ color: #fff; }}
.legend {{ display: flex; align-items: center; gap: 4px; margin-left: auto; }}
.legend-bar {{ width: 120px; height: 12px; border-radius: 3px; }}
.legend-label {{ font-size: 10px; color: #888; }}
</style>
</head>
<body>

<h1>PaliGemma-3B Attention Explorer</h1>
<p class="subtitle">Click a patch to see its attention pattern. Linked patches highlight
the same spatial position across all images for FIE comparison.</p>

<div class="controls">
  <div class="control-group">
    <label>Component:</label>
    <select id="component">
      <option value="lm" selected>Language Model (Gemma, {NUM_LM_LAYERS_ATTN} layers, 8 heads)</option>
      <option value="vision">Vision Encoder (SigLIP, {NUM_VISION_LAYERS} layers, 16 heads)</option>
    </select>
  </div>
  <div class="control-group">
    <label>Layer:</label>
    <input type="range" id="layer-slider" min="0" max="17" value="9">
    <span id="layer-val">9</span>
  </div>
  <div class="control-group">
    <label>Direction:</label>
    <select id="direction">
      <option value="query">Where patch attends TO</option>
      <option value="key">What attends TO patch</option>
    </select>
  </div>
  <div class="control-group">
    <label>Colormap:</label>
    <select id="colormap">
      <option value="viridis" selected>Viridis</option>
      <option value="hot">Hot</option>
      <option value="blues">Blues</option>
    </select>
  </div>
  <div class="control-group">
    <label>Opacity:</label>
    <input type="range" id="opacity-slider" min="0" max="100" value="80">
    <span id="opacity-val">0.80</span>
  </div>
  <div class="control-group">
    <label>Intensity:</label>
    <input type="range" id="intensity-slider" min="10" max="100" value="40">
    <span id="intensity-val">0.40</span>
  </div>
  <div class="control-group">
    <label><input type="checkbox" id="lock-patches" checked>
    Lock patches across images</label>
  </div>
  <div class="legend">
    <span class="legend-label">Low</span>
    <canvas id="legend-bar" width="120" height="12" class="legend-bar"></canvas>
    <span class="legend-label">High</span>
  </div>
</div>

<div class="image-grid" id="image-grid"></div>

<div id="info-bar">
  Click on a patch in any image to explore attention patterns.
  Use the layer slider to see how attention changes across layers.
</div>

<script>
// === EMBEDDED DATA ===
const DATA = {data_json};

// === STATE ===
const state = {{
  component: "lm",
  layer: 9,
  direction: "query",
  colormap: "viridis",
  opacity: 0.80,
  gamma: 0.40,
  lockPatches: true,
  selectedPatch: null,
}};

// === COLORMAPS (256 entries each, [r,g,b]) ===
function makeViridis() {{
  // Simplified Viridis LUT
  const stops = [
    [0, 68, 1, 84], [32, 72, 35, 116], [64, 62, 74, 137],
    [96, 49, 104, 142], [128, 38, 130, 142], [160, 31, 158, 137],
    [192, 53, 183, 121], [224, 109, 205, 89], [255, 253, 231, 37]
  ];
  return interpolateStops(stops);
}}

function makeHot() {{
  const stops = [
    [0, 0, 0, 4], [42, 52, 0, 60], [85, 128, 0, 64],
    [128, 196, 32, 8], [170, 240, 128, 0], [212, 252, 208, 32],
    [255, 255, 255, 224]
  ];
  return interpolateStops(stops);
}}

function makeBlues() {{
  const stops = [
    [0, 8, 8, 24], [64, 16, 32, 80], [128, 32, 80, 160],
    [192, 80, 148, 220], [255, 180, 220, 255]
  ];
  return interpolateStops(stops);
}}

function interpolateStops(stops) {{
  const lut = new Array(256);
  for (let i = 0; i < 256; i++) {{
    let lo = stops[0], hi = stops[stops.length - 1];
    for (let s = 0; s < stops.length - 1; s++) {{
      if (i >= stops[s][0] && i <= stops[s + 1][0]) {{
        lo = stops[s]; hi = stops[s + 1]; break;
      }}
    }}
    const range = hi[0] - lo[0] || 1;
    const t = (i - lo[0]) / range;
    lut[i] = [
      Math.round(lo[1] + t * (hi[1] - lo[1])),
      Math.round(lo[2] + t * (hi[2] - lo[2])),
      Math.round(lo[3] + t * (hi[3] - lo[3]))
    ];
  }}
  return lut;
}}

const COLORMAPS = {{
  viridis: makeViridis(),
  hot: makeHot(),
  blues: makeBlues(),
}};

// === DECODE CACHE ===
const decodeCache = {{}};

function decodeLayer(imageIdx, component, layerIdx) {{
  const key = imageIdx + "_" + component + "_" + layerIdx;
  if (decodeCache[key]) return decodeCache[key];

  const img = DATA.images[imageIdx];
  const src = component === "vision" ? img.vision_attention : img.lm_attention;
  const layerData = src[String(layerIdx)];
  if (!layerData) return null;

  const binary = atob(layerData.data);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);

  const rows = layerData.rows;
  const cols = layerData.cols;
  const matrix = [];
  for (let r = 0; r < rows; r++) {{
    matrix.push(bytes.slice(r * cols, (r + 1) * cols));
  }}
  const result = {{ matrix, vmin: layerData.vmin, vmax: layerData.vmax }};
  decodeCache[key] = result;
  return result;
}}

function getAttentionVector(decoded, patchIdx, direction) {{
  if (!decoded) return null;
  const n = decoded.matrix.length;
  if (direction === "query") {{
    return decoded.matrix[patchIdx];
  }} else {{
    const col = new Uint8Array(n);
    for (let r = 0; r < n; r++) col[r] = decoded.matrix[r][patchIdx];
    return col;
  }}
}}

// === TEXT TOKEN CONSTANTS ===
const TEXT_TOKENS = DATA.config.text_tokens || [];
const NUM_TEXT = TEXT_TOKENS.length;
const NUM_IMG = DATA.config.num_patches;

// === RENDERING ===
const DISPLAY_SIZE = 336;
const CELL = DISPLAY_SIZE / DATA.config.grid_size;

const canvases = [];
const imageElements = [];
const textStrips = [];

function initUI() {{
  const grid = document.getElementById("image-grid");
  grid.innerHTML = "";

  DATA.images.forEach((img, idx) => {{
    const panel = document.createElement("div");
    panel.className = "image-panel";

    const title = document.createElement("div");
    title.className = "title";
    title.textContent = img.label.replace(/_/g, " ");
    panel.appendChild(title);

    const meta = document.createElement("div");
    meta.className = "meta";
    meta.innerHTML = "P(face)=" + img.p_face.toFixed(3) +
      "  predicted=<span class='pred'>" + img.predicted + "</span>";
    panel.appendChild(meta);

    const canvas = document.createElement("canvas");
    canvas.width = DISPLAY_SIZE;
    canvas.height = DISPLAY_SIZE;
    canvas.dataset.idx = idx;
    canvas.addEventListener("click", onCanvasClick);
    panel.appendChild(canvas);

    const strip = document.createElement("div");
    strip.className = "text-token-strip";
    TEXT_TOKENS.forEach((tok, ti) => {{
      const cell = document.createElement("div");
      cell.className = "text-token-cell";
      cell.textContent = tok;
      cell.dataset.tokenIndex = ti;
      cell.dataset.imgIdx = idx;
      cell.addEventListener("click", onTextTokenClick);
      strip.appendChild(cell);
    }});
    panel.appendChild(strip);
    textStrips.push(strip);

    grid.appendChild(panel);
    canvases.push(canvas);

    const imgEl = new window.Image();
    imgEl.src = img.image_b64;
    imgEl.onload = () => {{ imageElements[idx] = imgEl; renderCanvas(idx); }};
  }});

  updateLayerSlider();
  drawLegend();
}}

function updateLayerSlider() {{
  const slider = document.getElementById("layer-slider");
  const layers = state.component === "vision"
    ? DATA.config.vision_layers : DATA.config.lm_layers;
  slider.min = 0;
  slider.max = layers.length - 1;
  // Find closest index to current layer
  let bestIdx = 0;
  let bestDist = Infinity;
  layers.forEach((l, i) => {{
    const d = Math.abs(l - state.layer);
    if (d < bestDist) {{ bestDist = d; bestIdx = i; }}
  }});
  slider.value = bestIdx;
  state.layer = layers[bestIdx];
  document.getElementById("layer-val").textContent = state.layer;
}}

function drawLegend() {{
  const canvas = document.getElementById("legend-bar");
  const ctx = canvas.getContext("2d");
  const lut = COLORMAPS[state.colormap];
  for (let x = 0; x < 120; x++) {{
    const ci = Math.round(x / 119 * 255);
    const c = lut[ci];
    ctx.fillStyle = "rgb(" + c[0] + "," + c[1] + "," + c[2] + ")";
    ctx.fillRect(x, 0, 1, 12);
  }}
}}

function renderCanvas(idx) {{
  const canvas = canvases[idx];
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const imgEl = imageElements[idx];

  // Clear
  ctx.clearRect(0, 0, DISPLAY_SIZE, DISPLAY_SIZE);

  // Draw base image
  if (imgEl) {{
    ctx.drawImage(imgEl, 0, 0, DISPLAY_SIZE, DISPLAY_SIZE);
  }}

  // Draw attention overlay if a patch is selected
  if (state.selectedPatch !== null) {{
    const decoded = decodeLayer(idx, state.component, state.layer);
    if (decoded) {{
      const attnVec = getAttentionVector(decoded, state.selectedPatch, state.direction);
      if (attnVec) {{
        const lut = COLORMAPS[state.colormap];
        const G = DATA.config.grid_size;
        for (let i = 0; i < G * G; i++) {{
          const row = Math.floor(i / G);
          const col = i % G;
          const val = attnVec[i] / 255.0;
          const ci = attnVec[i];
          const c = lut[ci];
          const alpha = state.opacity * Math.pow(val, state.gamma);
          ctx.fillStyle = "rgba(" + c[0] + "," + c[1] + "," + c[2] + "," + alpha + ")";
          ctx.fillRect(col * CELL, row * CELL, CELL, CELL);
        }}
      }}
    }}

    // Highlight selected patch (only for image patches, not text tokens)
    if (state.selectedPatch < NUM_IMG) {{
      const selRow = Math.floor(state.selectedPatch / DATA.config.grid_size);
      const selCol = state.selectedPatch % DATA.config.grid_size;
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.strokeRect(selCol * CELL + 1, selRow * CELL + 1, CELL - 2, CELL - 2);
    }}
  }}

  // Draw subtle grid
  ctx.strokeStyle = "rgba(255, 255, 255, 0.1)";
  ctx.lineWidth = 0.5;
  const G = DATA.config.grid_size;
  for (let i = 0; i <= G; i++) {{
    ctx.beginPath(); ctx.moveTo(i * CELL, 0); ctx.lineTo(i * CELL, DISPLAY_SIZE); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, i * CELL); ctx.lineTo(DISPLAY_SIZE, i * CELL); ctx.stroke();
  }}
}}

function renderTextStrip(idx) {{
  const strip = textStrips[idx];
  if (!strip) return;

  // Hide strip when vision encoder is selected (no text tokens)
  if (state.component === "vision") {{
    strip.style.display = "none";
    return;
  }}
  strip.style.display = "flex";

  const cells = strip.children;
  if (state.selectedPatch !== null) {{
    const decoded = decodeLayer(idx, state.component, state.layer);
    if (decoded) {{
      const attnVec = getAttentionVector(decoded, state.selectedPatch, state.direction);
      if (attnVec) {{
        const lut = COLORMAPS[state.colormap];
        for (let ti = 0; ti < NUM_TEXT; ti++) {{
          const ci = attnVec[NUM_IMG + ti];
          if (ci !== undefined) {{
            const c = lut[ci];
            const val = ci / 255.0;
            const alpha = state.opacity * Math.pow(val, state.gamma);
            cells[ti].style.background = "rgba(" + c[0] + "," + c[1] + "," + c[2] + "," + alpha + ")";
          }} else {{
            cells[ti].style.background = "transparent";
          }}
          cells[ti].classList.toggle("selected", state.selectedPatch === NUM_IMG + ti);
        }}
        return;
      }}
    }}
  }}
  // No selection or no data: clear all cells
  for (let ti = 0; ti < cells.length; ti++) {{
    cells[ti].style.background = "transparent";
    cells[ti].classList.remove("selected");
  }}
}}

function renderAll() {{
  for (let i = 0; i < canvases.length; i++) {{
    renderCanvas(i);
    renderTextStrip(i);
  }}
}}

// === EVENT HANDLERS ===
function onCanvasClick(e) {{
  const rect = e.target.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  const scaleX = DISPLAY_SIZE / rect.width;
  const scaleY = DISPLAY_SIZE / rect.height;
  const col = Math.floor(x * scaleX / CELL);
  const row = Math.floor(y * scaleY / CELL);
  const G = DATA.config.grid_size;
  if (col < 0 || col >= G || row < 0 || row >= G) return;
  state.selectedPatch = row * G + col;
  updateInfoBar();
  renderAll();
}}

function onTextTokenClick(e) {{
  const ti = parseInt(e.target.dataset.tokenIndex);
  state.selectedPatch = NUM_IMG + ti;
  updateInfoBar();
  renderAll();
}}

function updateInfoBar() {{
  const bar = document.getElementById("info-bar");
  if (state.selectedPatch === null) {{
    bar.innerHTML = "Click on a patch in any image to explore attention patterns.";
    return;
  }}
  const comp = state.component === "vision" ? "Vision Encoder" : "Language Model";
  const dir = state.direction === "query" ? "attends TO" : "is attended BY";

  if (state.selectedPatch >= NUM_IMG) {{
    const ti = state.selectedPatch - NUM_IMG;
    const tok = TEXT_TOKENS[ti] || "?";
    bar.innerHTML = "Text token: <span>&apos;" + tok + "&apos;</span> " +
      "| Token index: <span>" + state.selectedPatch + "</span> " +
      "| " + comp + " layer <span>" + state.layer + "</span> " +
      "| Showing: where this token <span>" + dir + "</span>";
  }} else {{
    const G = DATA.config.grid_size;
    const row = Math.floor(state.selectedPatch / G);
    const col = state.selectedPatch % G;
    bar.innerHTML = "Patch (<span>" + row + "</span>, <span>" + col + "</span>) " +
      "| Token index: <span>" + state.selectedPatch + "</span> " +
      "| " + comp + " layer <span>" + state.layer + "</span> " +
      "| Showing: where this patch <span>" + dir + "</span>";
  }}
}}

document.getElementById("component").addEventListener("change", (e) => {{
  state.component = e.target.value;
  // Reset selection if a text token was selected and we switched to vision
  if (state.component === "vision" && state.selectedPatch !== null && state.selectedPatch >= NUM_IMG) {{
    state.selectedPatch = null;
  }}
  updateLayerSlider();
  updateInfoBar();
  renderAll();
}});

document.getElementById("layer-slider").addEventListener("input", (e) => {{
  const layers = state.component === "vision"
    ? DATA.config.vision_layers : DATA.config.lm_layers;
  state.layer = layers[parseInt(e.target.value)];
  document.getElementById("layer-val").textContent = state.layer;
  updateInfoBar();
  renderAll();
}});

document.getElementById("direction").addEventListener("change", (e) => {{
  state.direction = e.target.value;
  updateInfoBar();
  renderAll();
}});

document.getElementById("colormap").addEventListener("change", (e) => {{
  state.colormap = e.target.value;
  drawLegend();
  renderAll();
}});

document.getElementById("opacity-slider").addEventListener("input", (e) => {{
  state.opacity = parseInt(e.target.value) / 100;
  document.getElementById("opacity-val").textContent = state.opacity.toFixed(2);
  renderAll();
}});

document.getElementById("intensity-slider").addEventListener("input", (e) => {{
  state.gamma = parseInt(e.target.value) / 100;
  document.getElementById("intensity-val").textContent = state.gamma.toFixed(2);
  renderAll();
}});

document.getElementById("lock-patches").addEventListener("change", (e) => {{
  state.lockPatches = e.target.checked;
}});

// === INIT ===
window.addEventListener("load", initUI);
</script>
</body>
</html>"""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"\nSaved: {output_path} ({size_mb:.1f} MB)")
    return output_path


# ============================================================
# MAIN
# ============================================================

def main():
    # Resolve layers
    vision_layers = args.vision_layers or DEFAULT_VISION_LAYERS
    lm_layers = args.lm_layers or list(range(NUM_LM_LAYERS_ATTN))

    # Load manifest and select images
    if args.images:
        stimuli = []
    else:
        print("Loading stimulus manifest...")
        stimuli = load_manifest()
        print(f"Found {len(stimuli)} stimuli")

    image_infos = select_images(args, stimuli)
    print(f"\nSelected {len(image_infos)} images:")
    for info in image_infos:
        print(f"  {info['label']}: {info['path']}")

    # Verify images exist
    missing = [i for i in image_infos if not Path(i["path"]).exists()]
    if missing:
        print("\nERROR: Missing image files:")
        for m in missing:
            print(f"  {m['path']}")
        return

    # Load model
    model, processor, device = load_model(device_override=args.device)

    # Extract attention
    print(f"\nExtracting attention:")
    print(f"  Vision encoder layers: {vision_layers}")
    print(f"  Language model layers: {lm_layers}")
    all_data = extract_all(model, processor, image_infos, device, vision_layers, lm_layers)

    # Build JS data and generate HTML
    print("\nEncoding data for HTML...")
    js_data = build_js_data(all_data, vision_layers, lm_layers)

    output_path = args.output or str(OUTPUT_DIR / "attention_explorer.html")
    html_path = generate_html(js_data, output_path)

    # Open in browser
    if not args.no_open:
        print("Opening in browser...")
        webbrowser.open(str(html_path.resolve()))


if __name__ == "__main__":
    main()
