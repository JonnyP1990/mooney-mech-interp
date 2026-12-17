"""
09_train_sae.py - Train Sparse Autoencoders on pre-extracted PaliGemma activations.

Trains BatchTopK SAEs (one per requested layer) on mean-pooled LM hidden states
from the saved NPZ file. Uses the dictionary_learning library for the SAE
architecture and training mechanics.

No GPU needed for the actual training (activations are pre-extracted), but GPU
accelerates training. Memory requirement is modest (~1.4 GB for 8x expansion).

Usage:
  python 09_train_sae.py                                          # All layers, defaults
  python 09_train_sae.py --layers 8 --steps 5000                  # Single layer, quick test
  python 09_train_sae.py --layers 6 7 8 9 10 --expansion-factor 16
  python 09_train_sae.py --resume                                 # Resume interrupted training
"""

import os
import signal
import argparse
import csv
import json
import time
from pathlib import Path
from datetime import datetime

# Graceful shutdown flag
_shutdown_requested = False

def _handle_sigint(signum, frame):
    global _shutdown_requested
    if _shutdown_requested:
        print("\nForce quit (second Ctrl+C). Progress since last checkpoint may be lost.")
        raise SystemExit(1)
    _shutdown_requested = True
    print("\n\nCtrl+C received -- will save and exit after current step...")

signal.signal(signal.SIGINT, _handle_sigint)

import torch
import numpy as np

from analysis_utils import OUTPUT_DIR, NUM_LM_LAYERS, HIDDEN_DIM, load_activations, print_section
from sae_utils import NpzActivationBuffer

# ============================================================
# CLI
# ============================================================

parser = argparse.ArgumentParser(description="Train Sparse Autoencoders on PaliGemma activations")
parser.add_argument("--activations-file", type=str, default=None,
                    help="Path to saved activations NPZ (auto-detects latest if omitted)")
parser.add_argument("--layers", type=int, nargs="+", default=None,
                    help="Layer indices to train SAEs for (default: all 19)")
parser.add_argument("--expansion-factor", type=int, default=8,
                    help="SAE dictionary size = expansion_factor * hidden_dim (default: 8)")
parser.add_argument("--k", type=int, default=32,
                    help="BatchTopK sparsity target (default: 32)")
parser.add_argument("--batch-size", type=int, default=4096,
                    help="Training batch size (default: 4096)")
parser.add_argument("--steps", type=int, default=30000,
                    help="Total training steps per layer (default: 30000)")
parser.add_argument("--lr", type=float, default=None,
                    help="Learning rate (default: auto-scaled by dict size)")
parser.add_argument("--seed", type=int, default=42,
                    help="Random seed (default: 42)")
parser.add_argument("--save-every", type=int, default=5000,
                    help="Save checkpoint every N steps (default: 5000)")
parser.add_argument("--resume", action="store_true",
                    help="Resume training from last checkpoint")
parser.add_argument("--device", type=str, default=None,
                    help="Device (default: auto-detect CUDA)")
args = parser.parse_args()


# ============================================================
# TRAINING
# ============================================================

def get_device(requested=None):
    if requested:
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def auto_lr(dict_size):
    """Auto-scale learning rate following BatchTopK paper (Bussman et al., 2024)."""
    import math
    return 2e-4 / math.sqrt(dict_size / (2 ** 14))


def save_checkpoint(trainer, layer_dir, step, config, log_rows):
    """Save SAE weights, config, and training log atomically."""
    layer_dir.mkdir(parents=True, exist_ok=True)

    # Save weights
    weights_path = layer_dir / "sae_weights.pt"
    tmp_weights = weights_path.with_suffix(".tmp.pt")
    torch.save(trainer.ae.state_dict(), tmp_weights)
    os.replace(tmp_weights, weights_path)

    # Save config (update with current step)
    config_out = {**config, "last_step": step}
    config_path = layer_dir / "sae_config.json"
    tmp_config = config_path.with_suffix(".tmp.json")
    with open(tmp_config, "w") as f:
        json.dump(config_out, f, indent=2)
    os.replace(tmp_config, config_path)

    # Save training log
    if log_rows:
        log_path = layer_dir / "training_log.csv"
        tmp_log = log_path.with_suffix(".tmp.csv")
        fieldnames = list(log_rows[0].keys())
        with open(tmp_log, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(log_rows)
        os.replace(tmp_log, log_path)


def load_checkpoint(layer_dir):
    """Load checkpoint if it exists. Returns (config, last_step) or (None, 0)."""
    config_path = layer_dir / "sae_config.json"
    weights_path = layer_dir / "sae_weights.pt"

    if config_path.exists() and weights_path.exists():
        with open(config_path) as f:
            config = json.load(f)
        return config, config.get("last_step", 0)
    return None, 0


def count_dead_features(trainer, sample_batch):
    """Count features with zero activation on the sample batch."""
    with torch.no_grad():
        _, features = trainer.ae(sample_batch, output_features=True)
        fired = (features > 0).any(dim=0)  # (dict_size,)
        n_dead = (~fired).sum().item()
    return n_dead


def compute_l0(trainer, sample_batch):
    """Compute mean L0 (number of active features per sample)."""
    with torch.no_grad():
        _, features = trainer.ae(sample_batch, output_features=True)
        l0 = (features > 0).float().sum(dim=-1).mean().item()
    return l0


def train_layer(npz_path, layer_idx, config, device, total_steps, save_every,
                resume_step=0, resume_trainer=None):
    """Train a single SAE for one layer."""
    global _shutdown_requested

    layer_dir = OUTPUT_DIR / "sae_models" / f"layer_{layer_idx:02d}"
    layer_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n  Layer {layer_idx}: d_sae={config['dict_size']}, k={config['k']}, "
          f"lr={config['lr']:.2e}, steps={total_steps}")

    # Create data buffer
    buffer = NpzActivationBuffer(
        npz_path, layer_idx,
        batch_size=config['batch_size'],
        device=device,
    )

    from dictionary_learning.trainers.batch_top_k import BatchTopKTrainer

    if resume_trainer is not None:
        trainer = resume_trainer
        print(f"  Resuming from step {resume_step}")
    else:
        trainer = BatchTopKTrainer(
            steps=total_steps,
            activation_dim=config['activation_dim'],
            dict_size=config['dict_size'],
            k=config['k'],
            layer=layer_idx,
            lm_name="google/paligemma-3b-mix-224",
            lr=config['lr'],
            auxk_alpha=config.get('auxk_alpha', 1/32),
            warmup_steps=min(1000, total_steps // 10),
            seed=config.get('seed', 42),
            device=device,
        )

    # Training log
    log_rows = []
    log_path = layer_dir / "training_log.csv"
    if resume_step > 0 and log_path.exists():
        with open(log_path) as f:
            reader = csv.DictReader(f)
            log_rows = list(reader)
            # Convert numeric fields back
            for row in log_rows:
                for k in row:
                    try:
                        row[k] = float(row[k])
                        if row[k] == int(row[k]):
                            row[k] = int(row[k])
                    except (ValueError, OverflowError):
                        pass

    data_iter = iter(buffer)
    start_time = time.time()
    recent_losses = []

    for step in range(resume_step, total_steps):
        batch = next(data_iter)
        loss = trainer.update(step, batch)
        recent_losses.append(loss)

        # Log periodically
        if (step + 1) % 100 == 0 or step == total_steps - 1:
            avg_loss = np.mean(recent_losses[-100:])

            # Compute L0 from the current batch
            l0 = compute_l0(trainer, batch)
            n_dead = count_dead_features(trainer, batch)
            dead_pct = 100 * n_dead / config['dict_size']

            log_rows.append({
                'step': step + 1,
                'loss': round(avg_loss, 6),
                'l0': round(l0, 1),
                'dead_features': n_dead,
                'dead_pct': round(dead_pct, 2),
                'elapsed_s': round(time.time() - start_time, 1),
            })

        # Print progress
        if (step + 1) % 1000 == 0 or step == total_steps - 1:
            elapsed = time.time() - start_time
            avg_loss = np.mean(recent_losses[-1000:])
            l0 = compute_l0(trainer, batch)
            n_dead = count_dead_features(trainer, batch)
            dead_pct = 100 * n_dead / config['dict_size']
            steps_per_sec = (step + 1 - resume_step) / elapsed if elapsed > 0 else 0
            print(f"    Step {step+1:>6}/{total_steps} | loss={avg_loss:.4f} | L0={l0:.1f} | "
                  f"dead={dead_pct:.1f}% | {steps_per_sec:.1f} steps/s")

        # Checkpoint
        if (step + 1) % save_every == 0:
            save_checkpoint(trainer, layer_dir, step + 1, config, log_rows)

        # Graceful shutdown
        if _shutdown_requested:
            print(f"\n  Saving checkpoint at step {step + 1} before exit...")
            save_checkpoint(trainer, layer_dir, step + 1, config, log_rows)
            print(f"  Resume with --resume to continue training.")
            return trainer, step + 1, log_rows

    # Final save
    save_checkpoint(trainer, layer_dir, total_steps, config, log_rows)
    return trainer, total_steps, log_rows


# ============================================================
# MAIN
# ============================================================

def main():
    global _shutdown_requested

    device = get_device(args.device)
    print(f"Device: {device}")

    # Load activations (just need the path and shape, actual data loaded per-layer)
    activations, df, npz_path = load_activations(args.activations_file)
    n_stimuli = activations.shape[0]
    del activations  # free memory, NpzActivationBuffer loads per-layer

    # Determine layers
    layers = args.layers if args.layers is not None else list(range(NUM_LM_LAYERS))
    for l in layers:
        if l < 0 or l >= NUM_LM_LAYERS:
            print(f"Error: layer {l} out of range [0, {NUM_LM_LAYERS})")
            return

    # Compute hyperparameters
    dict_size = args.expansion_factor * HIDDEN_DIM
    lr = args.lr if args.lr is not None else auto_lr(dict_size)

    config_template = {
        'activation_dim': HIDDEN_DIM,
        'dict_size': dict_size,
        'expansion_factor': args.expansion_factor,
        'k': args.k,
        'batch_size': args.batch_size,
        'lr': lr,
        'auxk_alpha': 1/32,
        'seed': args.seed,
        'n_stimuli': n_stimuli,
        'npz_path': str(npz_path),
        'timestamp': datetime.now().isoformat(),
    }

    print_section("SAE TRAINING CONFIGURATION")
    print(f"  Layers: {layers}")
    print(f"  Activation dim: {HIDDEN_DIM}")
    print(f"  Dictionary size: {dict_size} ({args.expansion_factor}x expansion)")
    print(f"  Sparsity k: {args.k}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Steps per layer: {args.steps}")
    print(f"  Learning rate: {lr:.2e}")
    print(f"  Training samples: {n_stimuli}")
    print(f"  Samples per epoch: ~{n_stimuli // args.batch_size} steps")

    # Train each layer
    summaries = []
    for i, layer_idx in enumerate(layers):
        if _shutdown_requested:
            break

        print_section(f"TRAINING LAYER {layer_idx} ({i+1}/{len(layers)})")

        layer_config = {**config_template, 'layer': layer_idx}

        # Check for resume
        resume_step = 0
        resume_trainer = None
        if args.resume:
            layer_dir = OUTPUT_DIR / "sae_models" / f"layer_{layer_idx:02d}"
            saved_config, saved_step = load_checkpoint(layer_dir)
            if saved_config and saved_step > 0:
                if saved_step >= args.steps:
                    print(f"  Layer {layer_idx} already complete ({saved_step} steps). Skipping.")
                    summaries.append({
                        'layer': layer_idx,
                        'status': 'skipped (complete)',
                        'steps': saved_step,
                    })
                    continue
                resume_step = saved_step
                layer_config = saved_config
                # Rebuild trainer and load weights
                from dictionary_learning.trainers.batch_top_k import BatchTopKTrainer
                resume_trainer = BatchTopKTrainer(
                    steps=args.steps,
                    activation_dim=layer_config['activation_dim'],
                    dict_size=layer_config['dict_size'],
                    k=layer_config['k'],
                    layer=layer_idx,
                    lm_name="google/paligemma-3b-mix-224",
                    lr=layer_config['lr'],
                    auxk_alpha=layer_config.get('auxk_alpha', 1/32),
                    warmup_steps=0,  # already past warmup on resume
                    seed=layer_config.get('seed', 42),
                    device=device,
                )
                weights_path = layer_dir / "sae_weights.pt"
                state_dict = torch.load(weights_path, map_location=device, weights_only=True)
                resume_trainer.ae.load_state_dict(state_dict)

        trainer, final_step, log_rows = train_layer(
            npz_path, layer_idx, layer_config, device,
            total_steps=args.steps,
            save_every=args.save_every,
            resume_step=resume_step,
            resume_trainer=resume_trainer,
        )

        # Collect summary
        if log_rows:
            last = log_rows[-1]
            summaries.append({
                'layer': layer_idx,
                'status': 'complete' if final_step >= args.steps else f'interrupted at {final_step}',
                'steps': final_step,
                'final_loss': last.get('loss', '?'),
                'final_l0': last.get('l0', '?'),
                'dead_pct': last.get('dead_pct', '?'),
            })

    # Print summary
    print_section("TRAINING SUMMARY")
    print(f"\n  {'Layer':>6} {'Status':<25} {'Steps':>7} {'Loss':>8} {'L0':>6} {'Dead%':>7}")
    print("  " + "-" * 65)
    for s in summaries:
        loss_str = f"{s.get('final_loss', '?'):>8.4f}" if isinstance(s.get('final_loss'), (int, float)) else f"{'?':>8}"
        l0_str = f"{s.get('final_l0', '?'):>6.1f}" if isinstance(s.get('final_l0'), (int, float)) else f"{'?':>6}"
        dead_str = f"{s.get('dead_pct', '?'):>6.1f}%" if isinstance(s.get('dead_pct'), (int, float)) else f"{'?':>7}"
        print(f"  {s['layer']:>6} {s['status']:<25} {s['steps']:>7} {loss_str} {l0_str} {dead_str}")

    print(f"\n  Models saved to: {OUTPUT_DIR / 'sae_models'}")
    print(f"  Run 09_analyze_sae_features.py to analyze trained SAEs.")


if __name__ == "__main__":
    main()
