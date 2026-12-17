"""
05_extract_activations_qwen.py - Extract per-layer activation vectors from Qwen2.5-VL-7B.

Runs Qwen on stimuli from the manifest, extracting full 3584-dim mean-pooled
image token hidden states at all LM layers. Saves activations as NPZ and
metadata as CSV. Supports checkpointing and resume.

Output consumed by 06_run_analysis.py (no GPU needed for analysis).

Usage:
  python 05_extract_activations_qwen.py --limit 10 --random --seed 42   # Sample 10 source images
  python 05_extract_activations_qwen.py                                   # All stimuli
  python 05_extract_activations_qwen.py --resume                          # Resume
"""

import os
import signal
import argparse
import csv
import json
import random
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

# Graceful shutdown flag
_shutdown_requested = False

def _handle_sigint(signum, frame):
    global _shutdown_requested
    if _shutdown_requested:
        print("\nForce quit (second Ctrl+C). Data since last checkpoint may be lost.")
        raise SystemExit(1)
    _shutdown_requested = True
    print("\n\nCtrl+C received — will save and exit after current stimulus...")

signal.signal(signal.SIGINT, _handle_sigint)

import torch
import numpy as np
from PIL import Image

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import warnings
warnings.filterwarnings('ignore')

# Paths
PROJECT_DIR = Path(__file__).parent
STIMULI_DIR = PROJECT_DIR / "mooney_stimuli"
MANIFEST_PATH = STIMULI_DIR / "stimulus_manifest.csv"
OUTPUT_DIR = PROJECT_DIR / "experiment_results"
OUTPUT_DIR.mkdir(exist_ok=True)

# Qwen2.5-VL-7B constants
IMAGE_PAD_ID = 151655
NUM_LM_LAYERS = 28  # 28 transformer layers (we skip embedding, and skip last if nan)
HIDDEN_DIM = 3584

# Parse arguments
parser = argparse.ArgumentParser(description="Extract per-layer activation vectors from Qwen2.5-VL")
parser.add_argument("--limit", type=int, default=None, help="Limit number of source images to process")
parser.add_argument("--random", action="store_true", help="Randomly sample source images (requires --limit)")
parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
parser.add_argument("--resume", action="store_true", help="Resume extraction from last checkpoint")
parser.add_argument("--save-every", type=int, default=500, help="Save checkpoint every N stimuli")
args = parser.parse_args()


# ============================================================
# MODEL LOADING
# ============================================================

def load_model():
    """Load Qwen2.5-VL-7B model."""
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")

    model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
    print(f"Loading {model_id}...")

    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    processor = AutoProcessor.from_pretrained(model_id)

    # Use bfloat16 to avoid NaN overflow in final layer logits
    # (float16 has limited exponent range and overflows in Qwen's last layer)
    load_kwargs = dict(
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    if device == "cuda":
        load_kwargs["device_map"] = "auto"

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **load_kwargs)
    if device != "cuda":
        model = model.to(device)

    print("Model loaded!\n")
    return model, processor, device


def load_manifest(limit=None, random_sample=False, seed=None):
    """Load stimulus manifest CSV.

    When random_sample=True, samples by source image (base_name) so that all
    16 transformation variants per image are included.
    """
    print(f"Loading manifest from {MANIFEST_PATH}...")

    stimuli = []
    with open(MANIFEST_PATH, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            stimuli.append(row)

    total_count = len(stimuli)
    print(f"Found {total_count} total stimuli in manifest")

    if limit:
        if random_sample:
            by_base = {}
            for row in stimuli:
                by_base.setdefault(row["base_name"], []).append(row)
            base_names = sorted(by_base.keys())
            n_images = min(limit, len(base_names))
            if seed is not None:
                random.seed(seed)
                print(f"Using random seed: {seed}")
            selected = random.sample(base_names, n_images)
            stimuli = [row for name in selected for row in by_base[name]]
            print(f"Randomly sampled {n_images} source images -> {len(stimuli)} stimuli")
        elif limit < total_count:
            stimuli = stimuli[:limit]
            print(f"Selected first {len(stimuli)} stimuli")

    return stimuli


# ============================================================
# EXTRACTION
# ============================================================

def get_hidden_states_full(model, processor, image, device):
    """Run model and return full per-layer mean-pooled image token hidden states.

    Returns:
        activations: numpy array of shape (NUM_LM_LAYERS, HIDDEN_DIM), float32
        response_data: dict with prob_face_total, prob_object_total, predicted_class
    """
    # Prepare inputs using chat template
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": "Is this a FACE or OBJECT? Answer with one word: FACE or OBJECT."},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(device)

    # Find image token positions
    token_ids = inputs["input_ids"][0].tolist()
    img_positions = [i for i, t in enumerate(token_ids) if t == IMAGE_PAD_ID]
    img_start = img_positions[0]
    img_end = img_positions[-1] + 1
    num_image_tokens = img_end - img_start

    with torch.no_grad():
        outputs = model(
            **inputs,
            output_hidden_states=True,
            output_attentions=False,
        )

        # Response probabilities
        logits = outputs.logits[0, -1]
        probs = torch.softmax(logits.float(), dim=-1)

        response_data = {}
        for token_text in ["face", "FACE", "Face"]:
            token_ids_enc = processor.tokenizer.encode(token_text, add_special_tokens=False)
            if len(token_ids_enc) == 1:
                response_data[f"prob_{token_text}"] = probs[token_ids_enc[0]].item()

        for token_text in ["object", "OBJECT", "Object"]:
            token_ids_enc = processor.tokenizer.encode(token_text, add_special_tokens=False)
            if len(token_ids_enc) == 1:
                response_data[f"prob_{token_text}"] = probs[token_ids_enc[0]].item()

        face_prob = sum(v for k, v in response_data.items() if "face" in k.lower())
        object_prob = sum(v for k, v in response_data.items() if "object" in k.lower())
        response_data["prob_face_total"] = face_prob
        response_data["prob_object_total"] = object_prob
        response_data["predicted_class"] = "face" if face_prob > object_prob else "object"

        # Extract per-layer mean-pooled image token activations
        # Use layers 0 through NUM_LM_LAYERS-1 from hidden_states
        # hidden_states[0] = embedding, hidden_states[1] = layer 0 output, etc.
        # We take all available layers, skipping any that have nan
        activations = np.zeros((NUM_LM_LAYERS, HIDDEN_DIM), dtype=np.float32)
        for layer_idx in range(NUM_LM_LAYERS):
            hidden = outputs.hidden_states[layer_idx]
            img_hidden = hidden[0, img_start:img_end].float().cpu()
            mean_pooled = img_hidden.mean(dim=0).numpy()
            if np.isnan(mean_pooled).any():
                # Fall back: use previous layer's value
                if layer_idx > 0:
                    activations[layer_idx] = activations[layer_idx - 1]
            else:
                activations[layer_idx] = mean_pooled

    return activations, response_data


def save_extraction(activations_list, metadata_list, npz_path, csv_path):
    """Save extracted activations and metadata atomically."""
    activations = np.stack(activations_list, axis=0)

    tmp_npz = npz_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_npz, activations=activations)
    os.replace(tmp_npz, npz_path)

    if metadata_list:
        tmp_csv = csv_path.with_suffix(".tmp.csv")
        fieldnames = list(metadata_list[0].keys())
        with open(tmp_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(metadata_list)
        os.replace(tmp_csv, csv_path)


def save_extraction_checkpoint(idx, checkpoint_path):
    """Save checkpoint for resuming extraction."""
    checkpoint = {
        "last_idx": idx,
        "timestamp": datetime.now().isoformat(),
    }
    with open(checkpoint_path, "w") as f:
        json.dump(checkpoint, f)


def load_extraction_checkpoint(checkpoint_path):
    """Load extraction checkpoint if exists."""
    if checkpoint_path.exists():
        with open(checkpoint_path, "r") as f:
            return json.load(f)
    return None


def run_extraction(model, processor, stimuli, device, npz_path, csv_path,
                   save_every=500, start_idx=0):
    """Run extraction phase: process all stimuli and save activations."""
    activations_list = []
    metadata_list = []

    checkpoint_path = npz_path.with_suffix(".checkpoint.json")

    # Load existing data if resuming
    if start_idx > 0 and npz_path.exists() and csv_path.exists():
        print(f"Loading existing data for resume...")
        data = np.load(npz_path)
        existing_acts = data["activations"]
        activations_list = [existing_acts[i] for i in range(existing_acts.shape[0])]

        with open(csv_path, "r") as f:
            reader = csv.DictReader(f)
            metadata_list = list(reader)
        print(f"  Loaded {len(activations_list)} existing activations")

    print(f"\nExtraction: processing {len(stimuli)} stimuli...")
    print(f"Starting from index {start_idx}")
    print(f"Saving every {save_every} stimuli to {npz_path}\n")

    for i, stim in enumerate(tqdm(stimuli[start_idx:], initial=start_idx, total=len(stimuli))):
        idx = start_idx + i

        # Handle Windows-style backslash paths from manifest
        output_path = stim["output_path"].replace("\\", "/")
        image_path = STIMULI_DIR / output_path
        if not image_path.exists():
            print(f"\nWarning: Image not found: {image_path}")
            continue

        try:
            image = Image.open(image_path).convert("RGB")
            activations, response_data = get_hidden_states_full(model, processor, image, device)

            activations_list.append(activations)

            metadata = {
                "idx": idx,
                "stim_name": stim["stim_name"],
                "base_name": stim["base_name"],
                "is_warped": stim["is_warped"],
                "is_scrambled": stim["is_scrambled"],
                "is_flipped": stim["is_flipped"],
                "image_type": stim["image_type"],
                "source_dir": stim["source_dir"],
                "output_path": stim["output_path"],
                "prob_face_total": response_data["prob_face_total"],
                "prob_object_total": response_data["prob_object_total"],
                "predicted_class": response_data["predicted_class"],
            }
            metadata_list.append(metadata)

        except Exception as e:
            print(f"\nError processing {image_path}: {e}")
            continue

        # Checkpoint
        if (idx + 1) % save_every == 0:
            save_extraction(activations_list, metadata_list, npz_path, csv_path)
            save_extraction_checkpoint(idx + 1, checkpoint_path)
            print(f"\n  Checkpoint saved at index {idx + 1}")

        # Graceful shutdown on Ctrl+C
        if _shutdown_requested:
            print(f"\nSaving checkpoint at index {idx + 1} before exit...")
            save_extraction(activations_list, metadata_list, npz_path, csv_path)
            save_extraction_checkpoint(idx + 1, checkpoint_path)
            print(f"Saved {len(activations_list)} stimuli. Resume with --resume")
            return np.stack(activations_list), metadata_list

    # Final save
    save_extraction(activations_list, metadata_list, npz_path, csv_path)
    print(f"\nExtraction complete! {len(activations_list)} stimuli saved.")
    print(f"  Activations: {npz_path} (shape: {np.stack(activations_list).shape})")
    print(f"  Metadata: {csv_path}")

    return np.stack(activations_list), metadata_list


# ============================================================
# MAIN
# ============================================================

def main():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.random and not args.limit:
        print("Warning: --random has no effect without --limit")

    npz_path = OUTPUT_DIR / f"activations_qwen_{timestamp}.npz"
    csv_path = OUTPUT_DIR / f"activations_qwen_{timestamp}_metadata.csv"

    # Load model
    model, processor, device = load_model()

    # Load stimuli
    stimuli = load_manifest(limit=args.limit, random_sample=args.random, seed=args.seed)
    if len(stimuli) == 0:
        print("No stimuli to process!")
        return

    # Check for resume
    start_idx = 0
    if args.resume:
        checkpoints = list(OUTPUT_DIR.glob("activations_qwen_*.checkpoint.json"))
        if checkpoints:
            latest_cp = max(checkpoints, key=lambda p: p.stat().st_mtime)
            checkpoint = load_extraction_checkpoint(latest_cp)
            if checkpoint:
                start_idx = checkpoint["last_idx"]
                npz_path = latest_cp.with_suffix("").with_suffix(".npz")
                csv_path = npz_path.with_name(npz_path.stem + "_metadata.csv")
                print(f"Resuming from checkpoint at index {start_idx}")
                print(f"  NPZ: {npz_path}")
                print(f"  CSV: {csv_path}")

    # Run extraction
    run_extraction(
        model, processor, stimuli, device,
        npz_path=npz_path, csv_path=csv_path,
        save_every=args.save_every, start_idx=start_idx,
    )

    print(f"\nDone! Run 06_run_analysis.py to analyze the results.")


if __name__ == "__main__":
    main()
