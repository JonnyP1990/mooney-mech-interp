"""
05_extract_activations.py - Extract per-layer activation vectors from PaliGemma.

Runs PaliGemma on stimuli from the manifest, extracting full 2048-dim mean-pooled
image token hidden states at all 19 LM layers. Saves activations as NPZ and
metadata as CSV. Supports checkpointing and resume.

Output consumed by 06_run_analysis.py (no GPU needed for analysis).

Usage:
  python 05_extract_activations.py --limit 1000 --random --seed 42    # Sample
  python 05_extract_activations.py                                     # All stimuli
  python 05_extract_activations.py --resume                             # Resume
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

# Graceful shutdown flag — set by Ctrl+C handler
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

# Suppress warnings
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import warnings
warnings.filterwarnings('ignore')

# Paths
PROJECT_DIR = Path(__file__).parent
STIMULI_DIR = PROJECT_DIR / "mooney_stimuli"
MANIFEST_PATH = STIMULI_DIR / "stimulus_manifest.csv"
OUTPUT_DIR = PROJECT_DIR / "experiment_results"
OUTPUT_DIR.mkdir(exist_ok=True)

NUM_IMAGE_TOKENS = 256
NUM_LM_LAYERS = 19  # Gemma-2B: 18 layers + embedding = 19 hidden states
HIDDEN_DIM = 2048
PROMPT = "<image>Is this a FACE or OBJECT?"

# Parse arguments
parser = argparse.ArgumentParser(description="Extract per-layer activation vectors from PaliGemma")
parser.add_argument("--limit", type=int, default=None, help="Limit number of stimuli to process")
parser.add_argument("--random", action="store_true", help="Randomly sample stimuli (requires --limit)")
parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
parser.add_argument("--resume", action="store_true", help="Resume extraction from last checkpoint")
parser.add_argument("--save-every", type=int, default=500, help="Save checkpoint every N stimuli")
args = parser.parse_args()


# ============================================================
# MODEL LOADING
# ============================================================

def load_model():
    """Load PaliGemma model."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    model_id = "google/paligemma-3b-mix-224"
    print(f"Loading {model_id}...")

    from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor
    processor = PaliGemmaProcessor.from_pretrained(model_id)
    model = PaliGemmaForConditionalGeneration.from_pretrained(
        model_id,
        dtype=torch.float16,
        device_map="auto",
        attn_implementation="eager",
    )
    print("Model loaded!\n")
    return model, processor, device


def load_manifest(limit=None, random_sample=False, seed=None):
    """Load stimulus manifest CSV.

    When random_sample=True, samples by source image (base_name) so that all
    16 transformation variants per image are included. The --limit value is
    interpreted as the number of *source images* to sample, giving
    limit * 16 total stimuli.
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
            # Group by base_name, sample source images, include all variants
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
        activations: numpy array of shape (19, 2048), float32
        response_data: dict with prob_face_total, prob_object_total, predicted_class
    """
    inputs = processor(text=PROMPT, images=image, return_tensors="pt").to(device)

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

        # Extract per-layer mean-pooled image token activations -> (19, 2048)
        activations = np.zeros((NUM_LM_LAYERS, HIDDEN_DIM), dtype=np.float32)
        for layer_idx, hidden in enumerate(outputs.hidden_states):
            img_hidden = hidden[0, :NUM_IMAGE_TOKENS].float().cpu()  # (256, 2048)
            activations[layer_idx] = img_hidden.mean(dim=0).numpy()

    return activations, response_data


def save_extraction(activations_list, metadata_list, npz_path, csv_path):
    """Replace each extracted data file atomically.

    The pair is not a single transaction: resume validates row counts to
    detect interruptions between replacements.
    """
    if len(activations_list) != len(metadata_list):
        raise ValueError("Activation and metadata row counts differ")
    order = sorted(range(len(metadata_list)), key=lambda i: int(metadata_list[i]["idx"]))
    activations = np.stack([activations_list[i] for i in order], axis=0)
    metadata_list = [metadata_list[i] for i in order]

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


def stimulus_fingerprint(stimuli):
    """Order-sensitive hash of the stimulus list identity.

    Resuming only makes sense if the resumed run rebuilds the *same* ordered
    stimulus list (same manifest, same sampling). We hash the per-row
    output_path in order so a mismatch (different --limit/--random/--seed or a
    changed manifest) can be detected and refused rather than silently writing
    misaligned activations.
    """
    import hashlib
    h = hashlib.sha256()
    h.update(str(len(stimuli)).encode())
    for row in stimuli:
        h.update(b"\x00")
        h.update(str(row["output_path"]).encode())
    return h.hexdigest()


def save_extraction_checkpoint(idx, checkpoint_path, sampling=None, fingerprint=None):
    """Save checkpoint for resuming extraction.

    Also records the sampling arguments and a stimulus-list fingerprint so a
    resume with different flags can be detected (see stimulus_fingerprint).
    """
    checkpoint = {
        "last_idx": idx,
        "timestamp": datetime.now().isoformat(),
        "sampling": sampling,
        "stimulus_fingerprint": fingerprint,
    }
    tmp_checkpoint = checkpoint_path.with_suffix(".tmp.json")
    with open(tmp_checkpoint, "w") as f:
        json.dump(checkpoint, f)
    os.replace(tmp_checkpoint, checkpoint_path)


def load_extraction_checkpoint(checkpoint_path):
    """Load extraction checkpoint if exists."""
    if checkpoint_path.exists():
        with open(checkpoint_path, "r") as f:
            return json.load(f)
    return None


def run_extraction(model, processor, stimuli, device, npz_path, csv_path,
                   save_every=500, start_idx=0, sampling=None):
    """Run extraction phase: process all stimuli and save activations."""
    activations_list = []
    metadata_list = []
    if save_every <= 0:
        raise ValueError("save_every must be positive")
    if not 0 <= start_idx <= len(stimuli):
        raise ValueError("Checkpoint index is outside the stimulus list")

    checkpoint_path = npz_path.with_suffix(".checkpoint.json")
    fingerprint = stimulus_fingerprint(stimuli)

    # Load existing data if resuming
    if start_idx > 0:
        if not npz_path.exists() or not csv_path.exists():
            raise ValueError("Cannot resume: checkpoint activations or metadata are missing")
        print(f"Loading existing data for resume...")
        with np.load(npz_path) as data:
            existing_acts = data["activations"]
        activations_list = [existing_acts[i] for i in range(existing_acts.shape[0])]

        with open(csv_path, "r") as f:
            reader = csv.DictReader(f)
            metadata_list = list(reader)
        if len(metadata_list) != len(activations_list):
            raise ValueError("Cannot resume: activation and metadata row counts differ")
        saved_indices = [int(row["idx"]) for row in metadata_list]
        if saved_indices != sorted(set(saved_indices)):
            raise ValueError("Cannot resume: saved stimulus indices are duplicated or unordered")
        for idx, row in zip(saved_indices, metadata_list):
            if not 0 <= idx < len(stimuli) or row["output_path"] != stimuli[idx]["output_path"]:
                raise ValueError("Cannot resume: saved metadata does not match the stimulus list")
        # The data files may be ahead of the JSON after an interrupted save or
        # a completed run made by older versions. Keep those rows, skip them
        # below, and still retry unsaved indices from the checkpoint onward.
        print(f"  Loaded {len(activations_list)} existing activations")

    saved_indices = {int(row["idx"]) for row in metadata_list}

    print(f"\nExtraction: processing {len(stimuli)} stimuli...")
    print(f"Starting from index {start_idx}")
    print(f"Saving every {save_every} stimuli to {npz_path}\n")

    for i, stim in enumerate(tqdm(stimuli[start_idx:], initial=start_idx, total=len(stimuli))):
        idx = start_idx + i
        if idx in saved_indices:
            continue

        image_path = STIMULI_DIR / Path(stim["output_path"].replace("\\", "/"))
        if not os.path.exists(image_path):
            print(f"\nWarning: Image not found: {image_path}")
            continue

        try:
            image = Image.open(image_path).convert("RGB")
            activations, response_data = get_hidden_states_full(model, processor, image, device)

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
            activations_list.append(activations)
            metadata_list.append(metadata)

        except Exception as e:
            print(f"\nError processing {image_path}: {e}")
            continue

        # Checkpoint
        if (idx + 1) % save_every == 0:
            save_extraction(activations_list, metadata_list, npz_path, csv_path)
            save_extraction_checkpoint(idx + 1, checkpoint_path, sampling, fingerprint)
            print(f"\n  Checkpoint saved at index {idx + 1}")

        # Graceful shutdown on Ctrl+C
        if _shutdown_requested:
            print(f"\nSaving checkpoint at index {idx + 1} before exit...")
            save_extraction(activations_list, metadata_list, npz_path, csv_path)
            save_extraction_checkpoint(idx + 1, checkpoint_path, sampling, fingerprint)
            print(f"Saved {len(activations_list)} stimuli. Resume with --resume")
            return np.stack(activations_list), metadata_list

    # Final save
    if not activations_list:
        raise RuntimeError("No activations extracted; no checkpoint was written")
    # Replayed gaps can have been appended after rows from a newer data save.
    order = sorted(range(len(metadata_list)), key=lambda i: int(metadata_list[i]["idx"]))
    activations_list = [activations_list[i] for i in order]
    metadata_list = [metadata_list[i] for i in order]
    save_extraction(activations_list, metadata_list, npz_path, csv_path)
    save_extraction_checkpoint(len(stimuli), checkpoint_path, sampling, fingerprint)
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

    npz_path = OUTPUT_DIR / f"activations_{timestamp}.npz"
    csv_path = OUTPUT_DIR / f"activations_{timestamp}_metadata.csv"

    # Sampling parameters for this run (recorded in the checkpoint so a resume
    # can rebuild the identical ordered stimulus list).
    sampling = {"limit": args.limit, "random": bool(args.random), "seed": args.seed}

    # Check for resume BEFORE loading the manifest: the resumed run must rebuild
    # the same ordered stimulus list, so we take the sampling from the checkpoint
    # rather than the current CLI flags.
    start_idx = 0
    checkpoint = None
    if args.resume:
        checkpoints = list(OUTPUT_DIR.glob("activations_*.checkpoint.json"))
        if checkpoints:
            latest_cp = max(checkpoints, key=lambda p: p.stat().st_mtime)
            checkpoint = load_extraction_checkpoint(latest_cp)
            if checkpoint:
                start_idx = checkpoint["last_idx"]
                npz_path = latest_cp.with_suffix("").with_suffix(".npz")
                csv_path = npz_path.with_name(npz_path.stem + "_metadata.csv")
                cp_sampling = checkpoint.get("sampling")
                if cp_sampling:
                    if cp_sampling != sampling:
                        print(f"Note: overriding CLI sampling {sampling} with "
                              f"checkpoint sampling {cp_sampling} for resume.")
                    sampling = cp_sampling
                print(f"Resuming from checkpoint at index {start_idx}")
                print(f"  NPZ: {npz_path}")
                print(f"  CSV: {csv_path}")

    # Load stimuli using the (possibly checkpoint-restored) sampling
    stimuli = load_manifest(limit=sampling["limit"],
                            random_sample=sampling["random"],
                            seed=sampling["seed"])
    if len(stimuli) == 0:
        print("No stimuli to process!")
        return

    # If resuming, the rebuilt list must match the one the checkpoint was built
    # from, or the saved activations would be misaligned with the new indices.
    if checkpoint is not None:
        expected_fp = checkpoint.get("stimulus_fingerprint")
        actual_fp = stimulus_fingerprint(stimuli)
        if expected_fp is not None and expected_fp != actual_fp:
            print("ERROR: stimulus list does not match the checkpoint "
                  "(different manifest or sampling). Refusing to resume to avoid "
                  "writing misaligned activations.")
            print(f"  checkpoint fingerprint: {expected_fp[:16]}...")
            print(f"  current    fingerprint: {actual_fp[:16]}...")
            return

    # Load model
    model, processor, device = load_model()

    # Run extraction
    run_extraction(
        model, processor, stimuli, device,
        npz_path=npz_path, csv_path=csv_path,
        save_every=args.save_every, start_idx=start_idx, sampling=sampling,
    )

    print(f"\nDone! Run 06_run_analysis.py to analyze the results.")


if __name__ == "__main__":
    main()
