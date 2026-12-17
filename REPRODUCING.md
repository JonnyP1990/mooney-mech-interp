# Reproducing the paper

Run commands from the repository root. Start with `python verify_paper.py` in a clean checkout. It checks the original files before any scripts overwrite them. The verification reads saved responses and does not estimate uncertainty or rerun the model.

## Which files answer which question?

| Analysis | Inputs and outputs |
|---|---|
| Categorisation and linear decoding | [Unrounded estimates](experiment_results/tables/) and [sample membership](experiment_results/tables/provenance.json). The decoding rows come from [five-fold accuracy estimates](experiment_results/holistic_analysis/cv_accuracy_by_layer.csv). |
| De-alignment | [Behaviour, image scales and offsets](reviewer_checks/runs/jit_meta.csv) and [stage estimates](reviewer_checks/outputs/tier1_jitter_rep.csv). Read the correction below before using these results. |
| Detection | [Recorded plan](docs/analysis-plans/2026-12-04-detection-task-design.md), [results](followups/detection_task/outputs/results.txt), [category costs](followups/detection_task/outputs/category_costs.csv), [all stages](followups/detection_task/outputs/rep_table_values.csv). |
| Scrambling | [Behaviour](experiment_results/tables/scrambled_behaviour.csv), [representations](experiment_results/tables/scrambled_fie.csv), [paired interaction](followups/scrambling_interaction.py). |
| Steering | [Stage sweep](experiment_results/tables/steering_layer_sweep.csv), [dose response](experiment_results/tables/steering_dose_response.csv), [shift estimates](followups/steering_shift/shift_summary.csv) and [sensitivity](followups/steering_shift/slope_summary.csv). |
| Attention knockout | [Individual responses](experiment_results/holistic_analysis/attention_knockout_results.csv). In this raw file the first blocked layer is zero-based. A value of 7 means access through layer 7 in the paper. |

**Correction to archived results.** The original tier 1 representational tests reversed the sign of object costs twice. The FIE estimates in the archived tier 1 output remain usable. Its original `fie_p` and derived adjusted values test loss of separation. See the [correction and bounds for the de-aligned analysis](reviewer_checks/REPORT.md) and [corrected implementation](reviewer_checks/axis_analysis.py). The missing de-aligned activation arrays prevent exact regeneration of those tests from the checkout alone. This issue concerns the tier 1 helper, separate from the main table generator.

## Environments and data

Use a separate working copy for regeneration. Several scripts write into the same paths as the archived results. Keep the original manifests and hashes for comparison.

- For the two follow-up analyses of scrambling and steering with saved activations, install NumPy, pandas and SciPy. For all main scripts use the full requirements file. Install a PyTorch build suitable for your hardware. The steering hooks depend on Transformers 4.57.6.
- Model runs need access to [PaliGemma-3B-mix-224](https://huggingface.co/google/paligemma-3b-mix-224) and the prepared stimuli. Authenticate with Hugging Face before running them. PNG export via Kaleido requires a compatible Chrome installation. Preparing the de-alignment control also requires OpenCV (`opencv-python`).
- The original main run used CUDA and half precision. The de-alignment control used MPS. Small differences in floating-point output across platforms are possible. The requirements file does not reconstruct every package version from the original machines.

```sh
python -m venv .venv
# Activate with .venv\Scripts\Activate.ps1 in PowerShell or source .venv/bin/activate on Linux/macOS.
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## From archived data to figures and tables

The main model archive is `experiment_results/activations_20260212_093919.npz` (about 2.3 GB) with a matching `_metadata.csv`. The CSV is tracked. The NPZ and task-specific activation chunks are not. Use the original archive with its own metadata. A different extraction may order the rows differently.

```sh
# Steering and attention figures from saved CSVs alone
python 13_plot_steering.py --output-dir tmp/figures

# These commands also need the main NPZ
python 11_generate_tables.py --activations-file experiment_results/activations_20260212_093919.npz --output-dir tmp/tables
python 14_plot_axis_positions.py
python followups/scrambling_interaction.py
python followups/steering_shift/shift_analysis.py
```

Script 11 uses existing steering and cross-validation results. Script 14 writes the behavioural and representational panels to `output/pdf/`, using saved detection estimates and category costs. The steering shift script writes beside its source. The scrambling script prints both behavioural measures and the 19 stage comparisons. It pairs all eight unwarped versions of each held-out image, then compares the reduction in Mooney amplification between faces and objects using Welch's test. The stage comparisons have a separate Bonferroni correction.

## From images to activations

Place the prepared images under `mooney_stimuli/` with `stimulus_manifest.csv` and a directory per source image. Extraction samples 1,000 sources with seed 42, then processes 16 versions of each. The main analyses exclude warped images. Stage 0 is the input to the language model. Stages 1–18 are layer outputs. The paper scales positions by the calibration gap. Some exploratory plots use z-scores or alternative metrics.

```sh
python 05_extract_activations.py --limit 1000 --random --seed 42
# Replace RUN with the timestamp emitted by script 05 in each command.
python 06_run_analysis.py --activations-file experiment_results/activations_RUN.npz --split-seed 42
python 08_activation_steering.py --activations-file experiment_results/activations_RUN.npz --seed 42 --split-seed 42
python 11_generate_tables.py --activations-file experiment_results/activations_RUN.npz
```

The layer sweep, dose response and attention knockout each use separate sets of 50 faces and 50 objects. The dose-response stage was chosen by the largest reduction in P(face) for faces relative to random steering. The original run selected stage 7. Check the stage, input filenames and split in the new provenance files before comparing with the paper. Script 14 uses the original archive name explicitly.

### Detection

The two [detection](followups/detection_task/FROZEN.txt) and [category-pair](followups/symmetric_task/FROZEN.txt) records include hashes of the design, scripts and input lists. Their addenda identify later outputs separately. The [category-pair design](docs/analysis-plans/2026-12-03-symmetric-task-design.md) documents the source of the shared stimulus manifest. The plans moved to [docs/analysis-plans](docs/analysis-plans/) without changes to their contents. The original hash records and frozen configuration files retain the old paths. The verifier resolves those paths before checking the recorded hashes. Do not run the freeze scripts again to check an existing record.

For detection inference in a disposable copy, regenerate machine-local image paths with `python followups/detection_task/make_runs.py`. Check that the keys, prompts and splits match the archived list. The path changes will change its hash. Run `python followups/detection_task/run_detection.py` to generate the chunks under `followups/detection_task/outputs/acts/`. The following analyses require the chunks for the internal representations.

```sh
python followups/detection_task/det_analyse.py
python followups/detection_task/make_rep_table.py
python followups/detection_task/rep_amplification.py
```

#### Statistical inference in the detection task

The [analysis plan](docs/analysis-plans/2026-12-04-detection-task-design.md) and [code hashes](followups/detection_task/FROZEN.txt) were recorded before collecting responses. The sole confirmatory test compared the Mooney target cost for faces with the unweighted mean for cars, houses and TVs. Chairs fell below the detection criterion. The [planned analysis](followups/detection_task/det_analyse.py) also tested target separation and representations at the vision encoder output and language model layer 13 as secondary outcomes. Greyscale estimates were descriptive.

For separation, subtract the mean log-odds of a positive response to the four non-target categories from the mean for the target category, separately for each prompt and orientation. The cost is upright minus inverted separation. Apply the same face-minus-mean-object contrast to these costs. Chairs still contribute as non-targets. The [saved results](followups/detection_task/outputs/results.txt) also include comparisons with all four object categories.

The planned tests and exploratory analyses across stages use the same [bootstrap functions](followups/symmetric_task/measures.py).

- Draw 2,000 samples with replacement within category (seed 20261203). Keep all versions and prompts for each source image together. Use 100 images per category for behaviour. For representations, resample only the 50 held-out images per category and keep the fitted axes fixed.
- Use the 2.5th and 97.5th percentiles for 95% confidence intervals. For two-sided p-values, double the smaller of the fractions of draws at or below zero and at or above zero. Bound the result between 1/2,000 and 1.
- For the planned equivalence checks, the 90% interval must fall strictly inside ±0.25 log-odds for behaviour or ±0.0411 of the target–non-target gap for representations. The latter [margin](followups/detection_task/det_config.py) was set at one quarter of the layer 13 representational effect in the [earlier face–object comparison](followups/symmetric_task/outputs/results.txt).
- For the exploratory analyses, multiply each p-value by 20 and cap it at 1. Apply this correction across the vision encoder output and 19 language model stages separately for [Mooney and greyscale effects](followups/detection_task/make_rep_table.py) and the [within-image Mooney minus greyscale contrast](followups/detection_task/rep_amplification.py).

#### Exploratory comparison of Mooney cars and faces

Independently resample the 100 source images in each category 10,000 times with replacement (seed 42). The 95% interval uses the 2.5th and 97.5th percentiles of the difference in mean costs (cars minus faces). To reproduce it from the saved responses without the model, run this Python code from the project root.

```python
import numpy as np
import pandas as pd

d = pd.read_csv("followups/detection_task/outputs/behaviour.csv")
targets = d[d.is_target & d.condition.str.startswith("mooney")]
p = targets.pivot(index=["category", "stem"], columns="condition", values="p_pos")
p = p.clip(1e-6, 1 - 1e-6)
z = np.log(p / (1 - p))
cost = z.mooney_up - z.mooney_inv
rng = np.random.default_rng(42)
car, face = [rng.choice(cost[k], (10000, 100)).mean(axis=1) for k in ("car", "face")]
print(cost["car"].mean() - cost["face"].mean(), np.quantile(car - face, [.025, .975]))
```

### De-alignment

[Stimulus generation](reviewer_checks/make_stimuli.py) uses the source split and the original greyscale images. The archived run lists contain absolute paths from the original computer. Generate a local list for the de-aligned images and write the new results to a separate directory.

```sh
python reviewer_checks/make_stimuli.py
python -c "from pathlib import Path; import pandas as pd; Path('tmp').mkdir(exist_ok=True); d = pd.read_csv('reviewer_checks/stimuli/stimulus_list.csv'); d[d['set']=='jit'].to_csv('tmp/list_jit.csv', index=False)"
python reviewer_checks/run_paligemma.py tmp/list_jit.csv tmp/jit
```

Compare the scales, offsets and responses in `tmp/jit_meta.csv` with `reviewer_checks/runs/jit_meta.csv` by image key. The [tier 1 script](reviewer_checks/tier1_results.py) expects all four runs under `reviewer_checks/runs/` and includes controls outside this paper.

## Other tools

The following scripts support exploration and diagnostics. The paper uses the measures described in the [README](README.md).

### Exploration (01–04)

Single-image and pairwise exploration tools. Each produces interactive HTML visualizations in `output/`. All require a GPU.

| Script | Description |
|--------|-------------|
| `01_load_and_explore.py` | Model architecture inspection and text generation |
| `02_attention_patterns.py` | Attention heatmaps, spatial attention, cross-modal attention |
| `03_activations.py` | Residual stream norms, MLP activation distributions |
| `04_compare_images.py` | Pairwise activation comparison between two images |

```bash
python 01_load_and_explore.py [--image path/to/image.jpg]
python 02_attention_patterns.py [--image path/to/image.jpg]
python 03_activations.py [--image path/to/image.jpg]
python 04_compare_images.py --image1 path1.jpg --image2 path2.jpg [--prompt "text"]
```

### Extraction (05)

**`05_extract_activations.py`** — Batch extraction. Runs PaliGemma on all stimuli with the prompt `"<image>Is this a FACE or OBJECT?"`, saving mean-pooled LM hidden states (19 layers × 2048 dims) as an NPZ array alongside a metadata CSV with per-stimulus response probabilities and predictions.

```bash
python 05_extract_activations.py                                        # All stimuli
python 05_extract_activations.py --limit 1000 --random --seed 42        # Random sample (N source images, all 16 variants each)
python 05_extract_activations.py --resume                               # Resume from checkpoint
```

| Flag | Description |
|------|-------------|
| `--limit N` | Process at most N stimuli (or N source images if `--random`) |
| `--random` | Sample N source images randomly, including all 16 variants per image |
| `--seed S` | Random seed for reproducibility |
| `--resume` | Resume from the most recent checkpoint |
| `--save-every N` | Checkpoint frequency (default: 500) |

Output: `experiment_results/activations_YYYYMMDD_HHMMSS.npz` and matching `_metadata.csv`


### Geometry Visualisation (07)

**`07_face_direction_geometry.py`** — Diagnostic plots for the face direction vector geometry. No GPU needed. This script is a diagnostic *of the projection measure*, not a source of contrast statistics: it deliberately shows the centred cosine next to the raw dot product to expose where the per-stimulus centred norm distorts the measure — the reason 06 uses the raw z-scored projection for all contrasts (see Section F).

```bash
python 07_face_direction_geometry.py                               # Auto-detect latest NPZ
python 07_face_direction_geometry.py --activations-file path/to/file.npz
```

Produces 2 plots in `experiment_results/holistic_analysis/`:

| Plot | Content |
|------|---------|
| `face_direction_dot_vs_cossim` | Per-layer mean centered dot product and cosine similarity for gray intact face vs object stimuli — shows both metrics are positive for faces and negative for objects at every layer after centering |
| `face_direction_geometry_scatter` | Two-component scatter at key layers projecting stimuli onto the face direction (x) and the grand-mean baseline direction (y) — illustrates why the baseline component dominates in early layers and the face signal emerges in later layers |


### Steering implementation

Steering is applied only to image-token positions (0:256). All alpha values are scaled to the natural face–object separation at the relevant layer — a difference of **raw** projections, which is already centring-invariant and carries activation-space units, the correct scale for a vector actually added to the residual stream. Perturbation magnitudes are therefore comparable across layers.

**Split-half discipline.** Face directions, projection reference scalars, and per-layer alpha scales come from the **calibration half** (same `split_base_images` function and seed as 06), and every steered stimulus is drawn from the held-out analysis half — so no stimulus is steered along a direction it helped define. `--no-split` reverts to in-sample.

**Layer-18 capture.** A forward hook on `layers[17]` sees the *unnormed* layer output, but `outputs.hidden_states[18]` — what script 05 saved — is that state **after `model.norm`** (mean norm ~105 vs ~409). The capture therefore applies `language_model.norm` per-token before pooling, at analysis layer 18 only; without it, layer-18 projections are inflated ~4×. The old centred-cosine measure hid this bug, because cosine is scale-invariant. The answer-token activation is stored raw, since the logit lens applies `lm_norm` itself.

**Layer-0 steering.** Analysis layer 0 corresponds to `outputs.hidden_states[0]` — the normalized hidden state that *enters* decoder layer 0, after PaliGemma has merged the projected image features into the sequence. It is steered/captured via a forward **pre-hook on `layers[0]`**, not a hook on `embed_tokens`: PaliGemma overwrites `embed_tokens` output for the image-token positions via `masked_scatter` *after* the embedding call, so a hook on `embed_tokens` output is silently discarded for exactly the positions being steered (this previously made layer-0 steering a no-op, reading as ΔP(face)=0). **Layer 18 is a genuine structural zero**: it is the final hidden state, and steering image tokens there cannot reach the answer token because no attention layer follows to propagate the change.


Script 08 uses PyTorch hooks on the language model's decoder layers: a forward **pre-hook on `layers[0]`** for analysis layer 0 (*not* a hook on `embed_tokens` — see the Layer-0 note above) and forward hooks on `layers[i-1]` for analysis layers 1–18. `model.language_model` in this transformers version is a `GemmaModel` directly, so the layer path is `model.language_model.layers[i]` (not `model.language_model.model.layers[i]`). Decoder layers return a plain tensor (not a tuple) in this version. The steering vector is added only to the 256 image-token positions.

These hook assumptions are version-specific; `requirements.txt` pins `transformers==4.57.6`.


### Sparse autoencoders

For the optional 09 scripts, run `python -m pip install -r requirements-sae.txt` with Git installed.

SAE FIE tests select the top face-selective features on a calibration half of
base images and evaluate on the other half, using image-clustered tests.
`09_analyze_sae_features.py --split-seed 42` uses the same split convention as
06; `sae_fie_metrics.csv` records feature indices, split seed, sample counts,
and test statistics. This holds out feature selection; existing SAE weights
may still have been trained unsupervised on all images. Other SAE plots remain
descriptive analyses of the full dataset.
The SAE/projection comparison recomputes both effects on the same held-out
images, so it does not depend on potentially stale results from script 06.
