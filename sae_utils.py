"""
sae_utils.py - Shared utilities for SAE training and analysis.

Provides activation buffering from pre-extracted NPZ files and SAE model
loading. Used by 08_train_sae.py and 09_analyze_sae_features.py.
"""

import json
from pathlib import Path

import numpy as np
import torch

from analysis_utils import NUM_LM_LAYERS, HIDDEN_DIM


class NpzActivationBuffer:
    """Iterable that yields shuffled activation batches from a saved NPZ file.

    Loads a single layer's activations into memory, shuffles each epoch,
    and yields (batch_size, hidden_dim) tensors indefinitely. The training
    loop controls when to stop.

    Compatible with dictionary_learning.trainSAE which expects any iterable
    yielding (batch_size, activation_dim) tensors.
    """

    def __init__(self, npz_path, layer_idx, batch_size=4096, device="cpu"):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        npz_path = Path(npz_path)
        with np.load(npz_path) as data:
            all_acts = data["activations"]  # (n_stimuli, n_layers, hidden_dim)

        if layer_idx < 0 or layer_idx >= all_acts.shape[1]:
            raise ValueError(
                f"layer_idx {layer_idx} out of range [0, {all_acts.shape[1]})"
            )

        self.activations = torch.from_numpy(
            all_acts[:, layer_idx, :].astype(np.float32)
        )  # (n_stimuli, hidden_dim)
        self.batch_size = batch_size
        self.device = device
        self.n_samples = self.activations.shape[0]
        if self.n_samples == 0:
            raise ValueError("Cannot train an SAE on an empty activation dataset")
        self.activation_dim = self.activations.shape[1]

    def __iter__(self):
        while True:
            indices = torch.randperm(self.n_samples)
            for i in range(0, self.n_samples, self.batch_size):
                batch_idx = indices[i : i + self.batch_size]
                yield self.activations[batch_idx].to(self.device)


def load_trained_sae(sae_dir, device="cpu"):
    """Load a trained SAE from a layer directory.

    Expects:
      sae_dir/sae_config.json   -- hyperparameters
      sae_dir/sae_weights.pt    -- PyTorch state dict (or ae.pt from trainSAE)

    Returns:
      (sae_model, config_dict)
    """
    sae_dir = Path(sae_dir)

    config_path = sae_dir / "sae_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with open(config_path) as f:
        config = json.load(f)

    # Try our naming first, fall back to trainSAE's default naming
    weights_path = sae_dir / "sae_weights.pt"
    if not weights_path.exists():
        weights_path = sae_dir / "ae.pt"
    if not weights_path.exists():
        raise FileNotFoundError(f"No weights found in {sae_dir}")

    from dictionary_learning.trainers.batch_top_k import BatchTopKSAE

    sae = BatchTopKSAE(
        activation_dim=config["activation_dim"],
        dict_size=config["dict_size"],
        k=config["k"],
    )
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    sae.load_state_dict(state_dict)
    sae.to(device)
    sae.eval()

    return sae, config


def get_sae_feature_activations(sae, activations_np, layer_idx, batch_size=1024,
                                device="cpu"):
    """Encode all stimuli through a trained SAE, returning sparse feature activations.

    Args:
        sae: trained BatchTopKSAE model
        activations_np: numpy array (n_stimuli, n_layers, hidden_dim)
        layer_idx: which layer to encode
        batch_size: processing batch size
        device: torch device

    Returns:
        feature_acts: numpy array (n_stimuli, dict_size) -- sparse feature activations
        reconstructions: numpy array (n_stimuli, hidden_dim) -- reconstructed activations
    """
    acts = torch.from_numpy(
        activations_np[:, layer_idx, :].astype(np.float32)
    )
    n = acts.shape[0]
    dict_size = sae.decoder.weight.shape[1]  # (activation_dim, dict_size)

    all_features = []
    all_recons = []

    sae.eval()
    with torch.no_grad():
        for i in range(0, n, batch_size):
            batch = acts[i : i + batch_size].to(device)
            recon, features = sae(batch, output_features=True)
            all_features.append(features.cpu().numpy())
            all_recons.append(recon.cpu().numpy())

    return np.concatenate(all_features, axis=0), np.concatenate(all_recons, axis=0)
