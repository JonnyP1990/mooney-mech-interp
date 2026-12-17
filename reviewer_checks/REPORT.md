# Reviewer checks, tier 0 (2026-10-13)

These checks use the per-image metadata and steering CSVs already in the repo
and the stimuli in `mooney_stimuli/`. None of them needs the PaliGemma
activation file, which is not in the repo. Each script runs from the project
root and writes to `reviewer_checks/outputs/`.

| Script | Question |
|---|---|
| `check_scoring_and_separation.py` | Is the answer scoring sound? Does the FIE statistic conflate a common shift with a face-specific one? |
| `steering_logodds.py` | Is the steering inversion effect a consequence of the saturating P(face) readout? |
| `feature_baselines.py` | Do representations without pretrained visual features show the same face-axis inversion profile? |
| `text_edits.md` | Wording changes that follow from the draft and these checks |

## 1. Answer scoring

The six answer tokens (face/FACE/Face, object/OBJECT/Object) are each a
single token, so none was dropped by the `len(token_ids) == 1` check in script
05. (Checked with the Gemma-2 tokenizer, which shares PaliGemma's base
vocabulary.) Together they carry a median of 0.65 to 0.73 of the next-token
probability in every condition, and less than 0.5 for under 1% of greyscale
objects and for no other stimuli. The renormalised P(face) is not hiding very
low answer mass, but a third of the probability goes to other tokens, which
the CSVs do not record. Logging the top few tokens in the next model run would
show what they are.

## 2. FIE versus separation loss

With C_F the shift of faces towards the object end and C_O the shift of
objects towards the face end, the FIE is C_F − C_O and the separation loss is
C_F + C_O. A shift of every stimulus towards "object" increases the FIE
without changing how well faces and objects are separated.

**Representations.** The two measures agree closely at almost every stage for
greyscale and Mooney stimuli (ratio 0.7 to 1.4; all stages significant on
both). Mooney amplification depends on the measure. For separation loss it
is significantly positive (Bonferroni) at stages 6, 8, 13, 14, 15, 17 and 18
and negative at 1 and 11; for the FIE it is positive at 4, 6, 7, 15 and 16
and negative at 0, 11 and 12. Both measures show amplification in the late
layers, but the specific stages should not be emphasised.

**Behaviour.** Inversion also lowers P(correct) for greyscale objects
(C_O = 0.014 in probability, 0.25 in log-odds), so the separation loss is
larger than the FIE for greyscale stimuli.

| | FIE (paper) | Separation loss |
|---|---|---|
| Greyscale, probability | 0.025 | 0.053 |
| Mooney, probability | 0.132 | 0.118 |
| Mooney amplification, probability | 0.107 | 0.066 |
| Greyscale, log-odds | 0.46 | 0.95 |
| Mooney, log-odds | 1.21 | 1.18 |
| Mooney amplification, log-odds | 0.76 | 0.22 (p = .02) |
| Scrambled greyscale, probability | 0.013 | 0.045 |
| Scrambled greyscale, log-odds | 0.21 | 0.74 |

Two consequences for the text. First, about a third of the log-odds Mooney
amplification of the FIE comes from greyscale objects becoming harder to
classify when inverted, not from faces. The face-only amplification is
0.49 log-odds (0.086 in probability) and remains clearly positive. Second,
the claim that scrambling removes about half of the greyscale FIE depends on
the measure. On separation loss, scrambling removes about 15% of the
greyscale effect in probability and about 22% in log-odds. The Mooney result
does not depend on the measure: scrambling removes about 70 to 90% of the
effect on all four measures.

## 3. Steering on the log-odds scale

The probability-scale contrasts reproduce Table A9 exactly, which checks the
re-analysis. At layer 7 and 1× magnitude:

| Contrast (faces) | Probability | Log-odds | Log-odds slope per 1× (|k| ≤ 1) |
|---|---|---|---|
| Inversion, greyscale | 0.209 | 0.94 [0.78, 1.11] | 0.75 [0.65, 0.85] |
| Inversion, Mooney | 0.096 | −0.22 [−0.38, −0.05] | 0.33 [0.18, 0.47] |

For objects, all inversion contrasts are near zero on every scale.

**Greyscale.** The steering inversion effect persists on the log-odds
scale. Inverted greyscale faces have a steeper dose-response slope
(1.30 log-odds per 1×) than upright greyscale faces (0.55). In a regression
of the steering effect on the starting log-odds, inversion and image type
(standard errors clustered by source image), inversion adds 0.70 log-odds
(p < .001) beyond the starting log-odds. This holds at every stage from 0 to
9 in the layer sweep. The saturating readout does not explain it.

**Mooney.** In probability, steering affects inverted Mooney faces more than
upright ones (0.096). On the log-odds scale the 1× effect reverses (−0.22),
and in the layer sweep the Mooney inversion contrast is not reliably positive
at any stage (largest +0.08 at stage 0, p = .06). The dose-response slope
over ±1× remains positive (0.33). The probability-scale Mooney interaction therefore
depends on the scale, and the disagreement between the 1× endpoint and the
slope indicates a curved dose-response. The claim that steering reproduces
the inversion effect should be restricted to greyscale stimuli, with the
Mooney result reported as scale-dependent.

**Remaining caveat.** Starting log-odds stands in for starting position on
the face axis. If the readout is flat over the range of projections where
upright faces sit, upright faces could be less sensitive because of where
they start on the axis rather than because they are upright. Testing this
needs the per-image projections from the activation file (to regress on
projection directly), or a new run that steers upright faces down to the
projections of inverted faces before measuring sensitivity.

## 4. Representations without pretrained visual features

The script repeats the paper's representational analysis (same split, axis
definition, standardisation and tests) on raw pixels, 16×16 block means,
position-averaged random patch features, randomly initialised SigLIP (3
seeds) and the public pretrained SigLIP-so400m-224, mean-pooled as in the
paper. To compare representations with different overall separation, the
costs are also expressed as a fraction of the distance between upright
greyscale faces and objects on the axis.

| Features | Separation d | Face cost, greyscale | Face cost, Mooney | FIE, greyscale | FIE, Mooney | FIE, scrambled greyscale | FIE, scrambled Mooney |
|---|---|---|---|---|---|---|---|
| PaliGemma stage 0 (paper) | 6.39 | 0.17 | 0.14 | 0.18 | 0.13 | 0.06 | 0.01 |
| Pretrained SigLIP, output | 6.93 | 0.13 | 0.14 | 0.12 | 0.13 | 0.06 | 0.01 |
| Raw pixels | 1.44 | 0.39 | 0.90 | 0.31 | 0.74 | 0.02 (n.s.) | 0.03 (n.s.) |
| 16×16 block means | 1.37 | 0.36 | 0.80 | 0.27 | 0.64 | 0.02 (n.s.) | 0.01 (n.s.) |
| Random SigLIP, output (seed 0) | 0.62 | −0.01 | −0.01 | −0.01 | −0.01 | −0.01 | −0.02 |
| Random patch features | 0.46 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Costs and FIEs are fractions of the upright face–object gap. Standardised
values and p-values are in `outputs/feature_baselines.txt`.

**Pretrained SigLIP reproduces PaliGemma's stage 0 closely.** Its separation,
Mooney costs and scrambled FIEs match the paper's values, and its greyscale
FIE is somewhat smaller (0.12 against 0.18 of the gap). This validates the re-implementation and
shows that the stage 0 profile is already present in the off-the-shelf
encoder, before any PaliGemma training.

**Raw pixels show the three main representational signatures.** The pixel
axis is a template fitted to the calibration images, with no pretrained
features. It separates held-out faces from objects with d = 1.4. Inversion
moves faces 39% [34, 46] of the way towards objects for greyscale and 90%
[78, 102] for Mooney images, against 13% [12, 14] and 14% [13, 15] for
pretrained SigLIP, while objects barely move. The FIE is amplified for
Mooney images (p < .001). Scrambling reduces it for both image types in a
direct test of intact against scrambled inversion costs (both p < .001), and
the scrambled FIEs are not significant. The 16×16 block means give almost
the same results, so the coarse layout of light and dark regions is enough.
Pixels do not reproduce the scrambled greyscale FIE or anything about the
layer profile.

For any linear representation in which inversion acts as a reflection R of
the input, the population FIE along a mean-difference axis is

    FIE = (‖μF − RμF‖² − ‖μO − RμO‖²) / (2‖μF − μO‖),

where μF and μO are the category means (Astra's derivation; I checked it).
In pixel space the FIE therefore measures how much more top-to-bottom
asymmetric the average aligned face is than the average object. That FFHQ
faces are aligned and Dollar Street objects are not is enough to produce
it. Why thresholding increases the effect is not established here, although
two-tone images with large uniform regions are a plausible explanation.

**The trained encoder differs from pixels in three ways.** It separates
faces from objects much better. Relative to that separation, it is much less
affected by inversion (faces move 13 to 17% of the gap for greyscale, against
39% in pixels). It also
retains a reliable FIE for scrambled greyscale images, which pixels do not,
consistent with orientation-sensitive local features. At the encoder output
it shows no Mooney amplification, whereas pixels show a large one.

**The random-network baselines are weak controls.** Randomly initialised
SigLIP and averaged random patch features barely separate faces from objects
(d ≈ 0.5), so their near-zero inversion costs say little about the stimuli.
For the patch features and the SigLIP patch embeddings (L0), mean pooling
removes layout exactly, because the pooled vector depends only on the
average patch. The middle SigLIP layer (L13)
also separates categories poorly after mean pooling and is not used.

**Implications.** The representational FIE, its Mooney amplification and its
reduction by scrambling are not specific to learned holistic processing,
because a pixel template of these stimuli shows all three, and shows them
more strongly relative to its face–object separation than the model does.
This does not show that the model's effects arise in the same way. The informative comparisons are
between the model and such baselines: the model's tolerance to inversion
relative to its face–object separation, the scrambled greyscale FIE that
pixels lack, and the Mooney amplification that appears in the late layers of the
language model (stages 15 and 16 on the FIE, 13 to 18 on separation loss)
although it is absent from the pretrained encoder and reversed at stage 0. The behavioural and steering results are not directly
affected, since they require the model, but the same stimulus property could
contribute to them. The matched-stimulus control (unaligned faces, or an
aligned object category) is now the most important next experiment.

## Second opinion

Astra (gpt-6-astra) reviewed this report and the baseline script. It found
no bug in the pixel pipeline and agreed that normalisation cannot produce the
pixel signatures (z-scoring and the gap ratio only rescale). The changes it
asked for (non-specificity rather than mechanism, the direct scrambling test,
bootstrap intervals, cache row checks, narrower steering wording) are
incorporated above. Its further suggestions, not yet done: bootstrap the
calibration split and refit the axis, and visualise the reflection-odd part
of the pixel template, (w − Rw)/2.

# Tier 1 (2026-10-13)

New stimuli and PaliGemma runs, all on this machine (Apple M5 Pro, MPS, half
precision). Scripts: `make_stimuli.py` (stimulus sets), `run_paligemma.py`
(behaviour plus pooled LM and encoder activations, matching script 05),
`tier1_results.py` (analysis), `mediation_patch.py` and
`mediation_results.py`. Output: `outputs/tier1_results.txt` and
`outputs/tier1_*.csv`. Runs and stimuli are in `runs/` and `stimuli/`
(activation files are git-ignored).

## 0. The local run reproduces the paper

On the paper's own stimuli, P(face) correlates r = 0.99998 with the paper's
values (largest difference 0.025, classification agreement 99.98%), and the
representational FIE matches Table A3 to within 0.002 at every stage.

## 1. Rotation gives the same results as reflection

On the analysis half, 180° rotation and vertical reflection give the same
behavioural FIE (greyscale 0.023 vs 0.025; Mooney 0.134 vs 0.132; log-odds
differences p = .61 and .81) and the same representational FIE at every
stage. Per-image face costs under the two transforms correlate r = 0.91 to
0.97. The Methods can describe the reflection and mention the check.

## 2. Scrambling order does not matter

Shuffling the tiles of the finished Mooney image (with the same permutation as
the scrambled greyscale image) gives the same result as the paper's order.
The behavioural Mooney FIE falls from 0.141 (regenerated intact Mooney) to
0.044 when the Mooney image is scrambled and to 0.023 with the paper's order.
On the log-odds scale the two orders do not differ reliably (0.12, p = .08),
and both reductions are large (1.04 and 1.15, p < 10⁻²⁴). The representational
Mooney FIE is at most 0.07 after scrambling at every stage, against 0.12 to
0.51 intact, and the reduction is significant at all 19 stages for both
orders.

## 3. De-aligned faces and objects

Each greyscale image, face or object, was shrunk to a random 45 to 80% of its
size and placed at a random position on a canvas of its own mean luminance,
then made into a Mooney image and reflected. The pixel axis still separates
upright greyscale faces from objects (d = 0.51). Inversion moves greyscale
faces 2.5% and Mooney faces 1.3% of the way to objects. Neither pixel FIE
is reliable (two-sided Welch tests, greyscale p = .314, Mooney p = .335).

**Correction to the archived tier 1 outputs.** The original
`axis_analysis.contrast` reversed the object cost a second time in its
Welch test. The saved `fie_p` and corresponding adjusted values from that
function test separation loss. The reported cost and FIE estimates are
unaffected. The pixel tests above were recomputed from the original
greyscale images using the scales and offsets in `runs/jit_meta.csv`.
The original model activations for this control are unavailable here.
The corrected model tests still pass at all 19 stages for both image types.
In `outputs/tier1_jitter_rep.csv` all original p-values are below
1.54e-13, implying absolute t above 6.8 for 248–498 Welch degrees of
freedom. Changing the sign leaves the standard error and degrees of
freedom unchanged. The smallest ratio of FIE to separation loss is
0.4897, so even using 248 degrees of freedom the corrected two-sided
p-values multiplied by 19 are below .020.

**Behaviour.** All de-aligned greyscale images are still categorised
correctly (mean P(face) 0.954 upright and 0.933 inverted for faces, 0.076
and 0.093 for objects). The greyscale FIE disappears (0.003, p = .53; log-odds 0.03,
p = .70). Inversion still lowers P(correct), but equally for faces and
objects (separation loss 0.70 log-odds). The Mooney FIE remains and is
larger than for the original stimuli (0.167; 1.09 log-odds). Accuracy for
Mooney faces falls from 85% upright to 65% inverted, while accuracy for Mooney
objects is unchanged (90% and 92%). Mooney amplification is 1.07 log-odds
(p < 10⁻¹⁸).

**Representations.** With the axis fitted on de-aligned calibration images,
inversion moves de-aligned faces 6 to 22% of the face–object gap towards
objects (greyscale) and 7 to 17% (Mooney), comparable to the original
stimuli, and the FIE survives Bonferroni correction at every stage for both
image types. Mooney amplification of the representational FIE does not
survive. It is negative after correction at stages 0, 11, 12 and 18 and
positive at none.

## 4. PaliGemma's own vision encoder

On the original stimuli the representational FIE is zero at the patch
embeddings (as it must be, since pooled linear patch features have no
layout). At block 9 it is clear for greyscale images (10% of the
face–object gap) and small for Mooney images (1.5%). From block 18 it is
clear for both, reaching 11 to 15% of the gap at the encoder output.
Mooney amplification is positive at encoder blocks 18 and 27 (+0.07 and
+0.06, p < .01) but negative at LM stage 0 (−0.127), which is the same
representation after the linear projector. The sign of the representational
amplification therefore depends on which linear space the axis is fitted
in, which, together with section 3, makes it the least reliable result in
the paper.

## 5. The model's per-image costs do not follow the pixel template

Regressing each image's model inversion cost on category and on that image's
pixel-template cost gives pixel slopes between −0.02 and 0.03 at stages 0, 3,
7, 10, 13 and 16, and leaves the FIE unchanged (for example stage 13
greyscale: 0.446 raw, 0.453 adjusted). The pixel template explains the
population-level signatures on aligned stimuli but not which images the
model treats as most affected by inversion.

## 6. Steering effects controlling for starting projection

Using the local stage-7 projections for the paper's steering images, the
inversion effect on steering (greyscale and Mooney faces pooled, log-odds)
remains 0.66 (p < .001) after controlling for each image's starting
projection and starting log-odds. Among greyscale faces whose upright and
inverted starting projections overlap (z from 0.24 to 1.61), the 1× steering
effect is 2.23 log-odds for inverted and 1.34 for upright faces (p < 10⁻¹³).
The remaining caveat in section 3 of tier 0 is resolved.

## 7. The unscored probability

Beyond the six answer tokens, the most probable next tokens are "yes"
(0.009 on average), "neither" (0.006), " FACE" with a leading space (0.003),
"no", "objects" and "both". The remaining third of the probability is spread
thinly over many tokens.

## 8. Mediation: how much of the inversion cost travels along the face axis?

For 100 faces and 99 objects not used in the paper's steering or knockout
experiments, each inverted image was run with its pooled projection onto the
face direction moved back to its upright version's value, at one stage at a
time (all image tokens shifted equally). The converse moved upright images to
the inverted projection. Controls used the same magnitude along a random
orthogonal direction. Values are in log-odds of P(correct); the natural
inversion cost is 0.78 (greyscale faces) and 1.10 (Mooney faces).

| Stage | Greyscale faces, fraction of cost restored | Mooney faces, fraction restored | Mooney faces, fraction reproduced by the converse |
|---|---|---|---|
| 0 | 0.07 [0.06, 0.09] | 0.14 [0.11, 0.17] | 0.08 |
| 3 | 0.05 [0.03, 0.06] | 0.07 [0.05, 0.09] | 0.05 |
| 5 | 0.05 [0.04, 0.06] | 0.06 [0.05, 0.07] | 0.05 |
| 7 | 0.08 [0.07, 0.10] | 0.14 [0.12, 0.17] | 0.11 |
| 9 | 0.05 [0.03, 0.06] | 0.07 [0.06, 0.08] | 0.07 |
| 13 | −0.00 | 0.01 | 0.02 |

Random-direction controls restored essentially nothing (|effect| ≤ 0.005
log-odds), and the face-direction restoration exceeded them at every stage
up to 9 (p < .001). For objects, which barely move along the axis, nothing
changed.

The face axis therefore carries a reliable but small part of the natural
inversion cost, at most about 8% for greyscale and 14% for Mooney faces at
any single stage, and none after the information has reached the text
tokens. The paper's steering experiment shows that the axis can change the
model's answers when the displacement is large (1× at stage 7 is 10 to 13
times the natural inversion shift there). It does not show that inversion
impairs categorisation through this axis. Most of the inversion cost was
not recovered by this single-stage, uniform-shift intervention; whether that
is because other directions carry it, because the uniform shift misses the
spatial pattern across tokens, or because later layers compensate is not
yet known.

This patch shifts every image token equally. A token-wise patch, which
restores each token's face-axis component from the corresponding token of
the upright image (row r of the inverted grid maps to row 15 − r), and a
full token-wise replacement as a ceiling, would show whether the uniform
shift understates the axis's role. That is the obvious next experiment.

## 8b. Token-wise restoration (`mediation_tokenwise.py`, `mediation_tokenwise_controls.py`)

The uniform shift moves every image token by the same amount. Here each
inverted token's face-axis component is set to that of the upright token
showing the same content (row r of the inverted grid to row 15 − r of the
upright grid; the mapping was checked on token similarity). Controls assign
the same upright values to the wrong tokens (same grid position without the
reflection, or a random permutation), or apply the per-token amounts along a
random orthogonal direction. A benchmark replaces every image token with the
upright run's. At stage 0 the benchmark reproduced the upright run exactly
on every image, which checks the hooks.

For objects, the content-matched restoration sometimes raised P(face), so
recovery is measured as the fraction of the lost face–object separation the
intervention restores, r = (f − o) / (c_F + c_O). Here f and o are the mean
shifts in log-odds P(face) for faces and objects, and c_F + c_O is the loss
of mean log-odds separation caused by inversion. This cancels any shift
common to both categories. Intervals are 95% bootstraps over source images.

| Stage | Greyscale: content-matched | Greyscale: same position | Mooney: content-matched | Mooney: same position | Uniform shift (grey / Mooney) | Benchmark (grey / Mooney) |
|---|---|---|---|---|---|---|
| 0 | 0.18 [0.13, 0.24] | 0.04 | 0.17 [0.13, 0.21] | 0.14 | 0.06 / 0.13 | 1.00 / 1.00 |
| 3 | 0.19 [0.12, 0.26] | −0.12 | 0.25 [0.20, 0.32] | 0.19 | 0.04 / 0.07 | 1.06 / 0.99 |
| 5 | 0.16 [0.11, 0.21] | −0.05 | 0.14 [0.11, 0.17] | 0.09 | 0.04 / 0.06 | 1.33 / 1.02 |
| 7 | 0.02 [−0.04, 0.07] | −0.31 | 0.20 [0.16, 0.24] | 0.12 | 0.07 / 0.15 | 1.20 / 0.98 |
| 9 | −0.06 [−0.10, −0.03] | −0.11 | 0.13 [0.10, 0.15] | 0.09 | 0.04 / 0.07 | 0.73 / 0.60 |
| 13 | −0.02 | −0.04 | 0.00 | 0.00 | 0.00 / 0.01 | 0.30 / 0.23 |

Random-direction token-wise controls restored nothing (|r| ≤ 0.03).
Shuffled assignments reduced separation further (r from −0.09 to −0.86 for
greyscale).

- **How much the axis accounts for.** Content-matched restoration of the
  face-axis component recovers 16 to 19% of the lost separation at
  greyscale stages 0 to 5 and 13 to 25% at Mooney stages 0 to 9. This is
  1.3 to 4.8 times the uniform-shift estimate, but a minority of the cost.
  For greyscale, recovery disappears at stage 7 and reverses at stage 9. The
  apparent 25% recovery for greyscale faces at stage 7 was matched by a
  similar shift towards "face" for objects.
- **Assignment to tokens matters.** For greyscale images, content matching
  beats same-position assignment by 0.14 to 0.33 at stages 0 to 7 (paired
  bootstrap intervals exclude zero), and shuffling is harmful. For Mooney
  images the advantage is smaller (0.03 to 0.08). These results show that
  how the correction is distributed across tokens affects this intervention.
  They do not by themselves show a natural spatial mechanism, since
  shuffled corrections may simply be more disruptive.
- **Where the cost is.** The benchmark restores all of the lost separation
  through stage 7, 60 to 73% at stage 9 and 23 to 30% at stage 13,
  consistent with the information passing to the text tokens between stages
  7 and 13. The benchmark is a hybrid computation and can exceed 1.
- **Limits.** Setting one component while keeping the rest of each token can
  break natural correlations between features (off-manifold effects). The
  shuffled control uses one permutation per image and stage, and all
  computation is in half precision.

# Tier 2 (2026-10-14): difficulty matching and canonically oriented objects

The design, predictions and decision rules are in `tier2/PREDICTIONS.md`,
whose hashes were recorded in `tier2/FROZEN.txt` before any analysis data
were collected. Astra reviewed the design before the run, and v2 adopts its
points. Code: `tier2/make_stimuli_tier2.py`, `tier2/run_behaviour.py` and
`tier2/tier2_results.py`. Outputs: `tier2/outputs/`.

All 1,460 sources are new: 400 faces, 400 objects from all 50 categories,
400 mono-oriented objects (20 categories) and 260 poly-oriented objects
(13 categories). Every image is de-aligned as in tier 1. The primary
inversion is an in-place 180° rotation of the pasted image, so its placement
does not change. The run has 28,220 images. Costs are in log-odds of
P(correct). Bootstrap intervals resample objects by category and then image.
"p < .001" means that none of the 2,000 bootstrap draws crossed zero.

The primary measure is the separation loss L, which is face cost plus
object cost. It does not count a shift in P(face) that inversion produces for
every image. The paper's FIE is face cost minus object cost.

## A. Making greyscale faces as hard to detect as Mooney faces

| Stimulus | Face acc. up / inv | Object acc. up / inv | Face cost | Object cost | FIE | L | AUC up / inv |
|---|---|---|---|---|---|---|---|
| Greyscale | 1.00 / 1.00 | 1.00 / 1.00 | 0.37 | 0.36 | 0.01 | 0.73 | 1.000 / 1.000 |
| Noise sd 40 | 1.00 / 0.95 | 0.97 / 0.97 | 0.73 | 0.41 | 0.31 | 1.14 | 0.998 / 0.992 |
| **Noise sd 90** (matched) | 0.90 / 0.65 | 0.95 / 0.95 | 1.52 | 0.16 | 1.37 | 1.68 | 0.970 / 0.884 |
| Noise sd 120 | 0.71 / 0.50 | 0.94 / 0.94 | 0.91 | 0.07 | 0.85 | 0.98 | 0.893 / 0.799 |
| Noise sd 160 | 0.47 / 0.37 | 0.94 / 0.91 | 0.28 | 0.02 | 0.26 | 0.30 | 0.790 / 0.712 |
| Mooney | 0.85 / 0.73 | 0.89 / 0.88 | 0.82 | 0.12 | 0.70 | 0.95 | 0.935 / 0.888 |

- **A1 (confirmatory) holds.** At the preregistered matched level (noise sd
  90), L is larger than for undegraded greyscale. The increase is 0.95
  [0.74, 1.16], p < .001, Holm-adjusted p < .002.
- **A2 holds.** L at noise sd 90 is 1.68 [1.52, 1.85], which is 1.8
  [1.5, 2.2] times the Mooney L.
- **Exploratory: the greyscale FIE appears.** For undegraded greyscale, every
  category loses about 0.37 log-odds under inversion, without any change in
  accuracy or AUC. The FIE is 0.01 [−0.13, 0.15], equivalent to zero within
  ±0.25. At noise sd 90 the FIE is 1.37 [1.19, 1.53], an increase of 1.35
  [1.13, 1.57]. The extra cost falls almost entirely on faces: inverted face
  accuracy drops from 90% to 65%, while object accuracy stays at 95%. This is
  the same pattern as for Mooney faces.
- **The other degradations agree.** In each family, the inversion cost
  increases with degradation, peaks at an intermediate level and then
  declines (L peaks at contrast 0.11, 1.96, and at blur sigma 4, 2.43; table
  in `tier2/outputs/tier2_levels.csv`). These are descriptive results, not a
  tested inverted-U.
- The undegraded greyscale result reproduces tier 1, where the de-aligned
  separation loss was 0.70, so the tier-1 greyscale null was a ceiling.
  Inversion lowers the model's confidence for every category, but faces are
  hit disproportionately only when detection is hard.

## B. Objects with a canonical upright orientation (Mooney, in-place rotation)

| | Faces | Mono-oriented objects | Poly-oriented objects |
|---|---|---|---|
| Accuracy up / inv | 0.85 / 0.73 | 0.92 / 0.91 | 0.87 / 0.87 |
| Inversion cost | 0.82 | 0.09 | 0.08 |

- **B1 (confirmatory) holds.** T = 0.88 [0.56, 1.24], p < .001,
  Holm-adjusted p < .002. Without the poly-object bias correction, which
  assumes the poly shift is pure bias, the raw face minus mono-object cost
  is 0.73 [0.57, 0.90] (exploratory).
- **B2 holds.** After 1:1 matching of 265 faces to mono objects on upright
  accuracy from an independent jitter realisation, T = 0.86 [0.53, 1.22].
  Balance is good on the matching variable (SMD 0.02) but imperfect on the
  outcome images' own upright scores (SMD 0.23).
- **B3, the manipulation check, fails.** Mono and poly objects lose the same
  amount under inversion: the difference is 0.02 [−0.17, 0.20], equivalent
  to zero within ±0.25. Under the preregistered rule, the mono objects
  therefore count as a weak control, and the licensed claim is only that
  inverted Mooney faces lose more than these objects. The model shows no
  orientation effect for objects that people would probably call
  mono-oriented (cars, houses, sofas), although the groups were rated by two
  AI models and not by people.
- Whole-canvas reflection, the paper's operation, gives the same result:
  face cost 0.99, mono −0.03, poly 0.01.
- For greyscale, all three categories lose a similar amount (faces 0.37,
  mono 0.35, poly 0.42). The greyscale T (0.86) comes from the bias
  correction (T = C_F − C_M + 2C_P) and is not evidence of a face-specific
  cost.

## Checks

- **Pixel baseline.** A 32×32 logistic classifier, trained on tier-1
  calibration images, shows neither the A1 increase (−0.04 [−0.30, 0.22])
  nor B1 (−0.19 [−2.96, 2.69]). The classifier is weak (upright AUC about
  0.59), so its failure rules out little. Its A1 interval is not equivalent
  to zero.
- **Answer mass.** The six answer tokens get about 0.65 of the probability
  in the key conditions (greyscale, noise sd 90, Mooney), the same upright
  and inverted. "face" or "object" is always the top token. Only the
  heaviest blur and contrast levels drop to about 0.5.
- **Clipped pixels.** Clipping affects 22% of pixels at noise sd 90 and 45%
  at sd 160, so the noise levels also change the effective contrast.

## Astra on the results

Astra agreed that A1 and B1 pass, and narrowed the wording:

- A1 shows that noise increases the inversion-related separation loss. On
  its own it does not show that a face-specific effect "first appears". The
  exploratory FIE analysis makes that point and should be labelled
  exploratory.
- With B3 failing, the only allowable claim is "faces exceed these object
  controls".
- Equivalence in B3 means that the mono and poly costs differ negligibly
  within the margin. It does not mean that the model has no
  canonical-orientation effect at all.
- Difficulty matching is approximate: test-set upright face accuracy is 0.90
  at noise sd 90 against 0.85 for Mooney, and the B2 balance is imperfect.
- Bootstrap p-values should be reported as p < 1/2000, never as 0.

# Tier 3 (2026-10-14): Thatcher, identity, prompts and a second model

The design, predictions and decision rules are in `tier3/PREDICTIONS.md`,
whose hashes were recorded in `tier3/FROZEN.txt` before any analysis data
were collected. Two amendments (940 texture pairs; a layout-check subset of
100 same and 100 different pairs) were logged before data collection.
Astra reviewed the design, and v2 adopts its points. Code:
`tier3/make_stimuli_tier3.py`, `tier3/run_prompts.py`, `tier3/qwen_score.py`
and `tier3/tier3_results.py`. Outputs: `tier3/outputs/`. Bootstrap intervals
use 10,000 draws over sources, and a confirmatory test is supported when the
lower bound of its CI, at the Holm-adjusted level, exceeds zero.

## A. Thatcher illusion (400 screened FFHQ faces, 200 objects)

The eyes and mouth were rotated by 180° in place. The prompt was "Is this
face distorted? Answer yes or no." ("Is this image distorted?" for objects).
The score is the AUC for manipulated against normal images.

| | PaliGemma up / inv | cost | Qwen up / inv | cost |
|---|---|---|---|---|
| Thatcherised faces | 0.94 / 0.54 | 0.41 | 0.89 / 0.60 | 0.29 |
| Region-blur faces (sigma 2) | 0.96 / 0.64 | 0.32 | 0.79 / 0.57 | 0.22 |
| Same rotation on objects | 0.72 / 0.70 | 0.02 | 0.65 / 0.63 | 0.03 |

- **T3a-1 holds in both models.** Detection of the Thatcher manipulation
  depends on orientation (PaliGemma cost 0.41 [0.39, 0.43], Qwen 0.29
  [0.27, 0.32]).
- **T3a-2 holds in both models.** The Thatcher cost exceeds the blur cost by
  0.085 [0.05, 0.12] in PaliGemma and 0.075 [0.04, 0.11] in Qwen. Most of the
  Thatcher cost is shared with the blur control, however, and the blur
  control was calibrated on PaliGemma, so in Qwen it starts lower (0.79
  against 0.89 upright). The Qwen contrast compares tasks at different
  points of a bounded scale.
- **Objects (exploratory direct contrast).** The face minus object Thatcher
  cost is 0.38 [0.35, 0.42] in PaliGemma and 0.27 [0.23, 0.31] in Qwen
  (`tier3/outputs/tier3_extra.csv`, 2,000 draws). The object task starts
  close to chance (AUC 0.65 to 0.72), so it is a weak control.
- **Representations (PaliGemma, descriptive).** The distance between normal
  and Thatcherised faces (1 − cosine of mean-pooled activations) is 2.7 to
  3.6 times larger upright than inverted, from SigLIP block 27 through LM
  stages 0, 6, 12 and 18. For the blur control the ratio is 0.95 to 1.36. The
  representation of the Thatcher change therefore depends on orientation from
  the encoder output onwards, while the blur change does not, so the
  behavioural blur cost looks like an effect of the readout.

## B. Same/different matching of side-by-side pairs

Pairs: all 1,000 LFW View 1 test pairs (same person), 1,000 Stanford Cars
pairs (same make, model and year) and 940 DTD pairs (same texture class).
Inversion rotated each tile in place. The score is the AUC for same against
different pairs.

| | PaliGemma up / inv | cost | Qwen up / inv | cost |
|---|---|---|---|---|
| Faces | 0.94 / 0.75 | 0.18 | 0.96 / 0.63 | 0.32 |
| Cars | 0.94 / 0.59 | 0.34 | 0.96 / 0.56 | 0.40 |
| Textures | 0.86 / 0.86 | 0.005 | 0.85 / 0.85 | 0.008 |

- **T3b-1 and T3b-2 hold in both models.** Faces show an inversion cost, and
  it is larger than for textures.
- **T3b-3: cars exceed faces in both models** (face minus car −0.16
  [−0.21, −0.12] in PaliGemma, −0.08 [−0.13, −0.03] in Qwen). Upright AUCs
  are nearly equal for faces and cars, so this is not a difficulty
  difference. The identity inversion cost is therefore not face-specific.
  An orientation cost shared by categories with a canonical orientation is
  one explanation, but the design does not vary canonical orientation
  independently of category, and the three tasks differ in what "same"
  means.
- **Layout check.** Rotating the whole canvas, which also swaps left and
  right, gives costs close to those for in-place tile rotation (PaliGemma
  face 0.71, car 0.59, texture 0.86 canvas-rotated AUC; Qwen 0.66, 0.56,
  0.87).
- **Pixel correlation** separates same from different face pairs (AUC 0.69)
  but not car or texture pairs (0.51), identically in both orientations by
  construction. Stratifying PaliGemma face pairs by pixel correlation leaves
  the face cost at 0.20 and the car cost at 0.34 (exploratory), so the
  low-level cue does not explain cars exceeding faces.

## C. Prompt robustness (PaliGemma, tier-2 stimuli)

All six tests are supported under Holm. L at noise sd 90 and the raw Mooney
face minus mono-object cost are positive under every wording:

| Prompt | Answer mass | L noise sd 90 | Mooney C_F − C_M |
|---|---|---|---|
| Is this a FACE or OBJECT? (original) | 0.67 | 1.68 | 0.73 |
| Is there a face in this image? Answer yes or no. | 0.91 | 1.37 | 0.72 |
| Answer with one word: face or object? | 0.85 | 2.77 | 1.46 |
| Does this picture show a face or an object? | 0.74 | 3.80 | 1.54 |

The direction is the same for every prompt. The magnitude depends on the
wording by a factor of up to 2.3, and no equivalence claim is made.

## D. Replication in Qwen2.5-VL-7B-Instruct

**Competence gate passed.** Balanced accuracy on upright Mooney calibration
images was 0.80 (faces 0.85, objects 0.75), above the 0.65 gate. Answer mass
was 0.99 to 1.00 for every prompt.

Holm family over six:

| Test | Estimate [95% CI] | Decision |
|---|---|---|
| B1, Mooney faces vs mono-oriented objects | 0.97 [0.52, 1.43] | Supported |
| T3a-1, Thatcher inversion cost | 0.29 [0.27, 0.32] | Supported |
| T3a-2, Thatcher minus blur | 0.075 [0.04, 0.11] | Supported |
| T3b-1, face identity cost | 0.32 [0.29, 0.36] | Supported |
| T3b-2, face minus texture identity cost | 0.31 [0.27, 0.35] | Supported |
| A1, L at noise sd 90 minus L greyscale | −2.90 [−3.41, −2.41] | Not supported (reversed) |

- **B1** holds, but the raw face minus mono-object cost is smaller than in
  PaliGemma: 0.29 [0.04, 0.53] against 0.73.
- **A1 is reversed.** Qwen's separation loss for undegraded greyscale is
  4.37 log-odds, against 0.73 in PaliGemma, without any loss of AUC (1.00 in
  both orientations). Under noise, L falls monotonically (3.31, 1.47, 0.76,
  0.15 for sd 40, 90, 120, 160). Mild blur (sigma 2, L 5.15) and contrast
  reduction (0.3, L 4.60) raise it before it falls, so the reversal is not
  uniform across degradations. Clipping of P(face) affects at most 0.1% of
  images, so the large greyscale L is not an artefact of the logit.
- **The preregistered noise level is not matched for Qwen.** At noise sd 90
  Qwen detects 98% of upright faces (Mooney 85%) and calls 58% of objects
  faces. The plan fixed the PaliGemma level in advance, so the A1 test is
  valid as a test of that prediction, and the failure stands. It does not
  test a Qwen-matched level.
- **L and FIE disagree in Qwen.** From greyscale to noise sd 90, L falls from
  4.37 to 1.47 while the FIE rises from 0.90 to 1.19. The FIE peaks at
  intermediate degradation in every family (noise sd 40 1.99, contrast 0.3
  2.37, blur sigma 4 2.77), as in PaliGemma. The face-selective part of the
  inversion cost, then, grows with moderate degradation in both models, but
  the total separation loss does not.

## Astra on the results

Astra agreed with the reading and corrected it in four places:

- The Thatcher result is the strongest and replicated finding. It does not
  show holistic or configural processing. The blur contrast holds for these
  particular controls only, because Qwen's upright performance differs
  between them; inversion removes most of Thatcher's upright advantage over
  blur.
- A significant face cost next to a non-significant object cost is not a
  face–object difference. The direct contrast (added above) is now
  reported, but the object task's low upright AUC makes it a weak control.
- "A general cost for canonically oriented categories" is a hypothesis.
  Cars exceeding faces should be reported prominently.
- I had written that greyscale shows the largest separation loss in Qwen
  and that L falls monotonically with degradation. Both were wrong: blur
  sigma 2 and contrast 0.3 exceed greyscale, and the monotone fall is only
  for noise. Astra also asked that L and FIE be named separately wherever an
  inversion effect is reported, and that A1 be described as a failed
  replication of the preregistered prediction, without attributing the
  PaliGemma result to its confidence scaling.

Its suggested follow-up is a Thatcher experiment whose blur and object
controls are calibrated separately for each model to the upright Thatcher
AUC, on held-out stimuli.

# Tier 4 (2026-10-14): Thatcher with landmark-placed regions

Looking at the tier-3 Thatcher stimuli showed several flaws: patches at
fixed positions, clear glasses allowed through the screen, a mouth patch
that sat high enough to leave a "moustache" artefact, and some occluded or
turned heads. A post-hoc flag (`tier3/thatcher_qc_posthoc.csv`) marked 82 of
the 400 faces (70 glasses, 6 occluded, 6 turned). On the remaining 318
faces the Thatcher minus blur cost was 0.13 in PaliGemma and 0.10 in Qwen,
and on the glasses faces alone it was negative (−0.14 and −0.05), so the
tier-3 contrast depends on which faces are included. The identity stimuli
had no rendering failures, but LFW faces are celebrities, some car photos
carry dealer text, and the DTD "freckled" class contains faces.

Tier 4 rebuilt the experiment and preregistered it again
(`tier4/PREDICTIONS.md` v2, frozen 2026-10-14T14:57:45Z with file and model
hashes in `tier4/FROZEN.txt`, after two Astra reviews of the plan).

- **Stimuli.** New FFHQ faces (candidate ranks 500 to 1299), with eye and
  mouth regions placed from per-face landmarks (`face-alignment`, SFD). An
  automatic screen on inter-ocular distance, yaw and roll, then a visual
  screen (155 exclusions, including 122 for glasses or sunglasses), gave 85
  calibration faces and 400 main faces. The objects were 300 Dollar Street
  images of mono-oriented categories not used before (100 calibration, 200
  main).
- **Formats.** In the forced-choice format, the normal and manipulated
  versions of one face are shown side by side and the model is asked which
  is altered. The side is counterbalanced, and both tiles are rotated in
  place for the inverted condition. In the single-image format, the model is
  asked "Is this face distorted?" as in tier 3.
- **Measure.** Within-source paired accuracy: for each face, whether the
  model scores the manipulated version as more altered than the normal one
  (ties count 0.5). The cost is upright minus inverted accuracy.
- **Calibration.** On the 85 calibration faces, the blur strength and the
  object patch scale were chosen to match the upright Thatcher accuracy for
  each model and format, with a preregistered extension of the grid if no
  level came within 0.05.
- **Tests.** One-sided paired t-tests (Welch for faces against objects),
  Holm over 8 (4 per model). Their null familywise error rate was 0.026 to
  0.045 in simulation (`tier4/outputs/tier4_validation.txt`).

## Calibration

| | PaliGemma | Qwen |
|---|---|---|
| Upright Thatcher target, forced choice / single | 0.99 / 1.00 (ceiling) | 0.94 / 0.99 |
| Blur sigma, forced choice / single | 10 / 1.5 | 3 / 4 |
| Object patch scale k (accuracy reached) | 1.75 (0.92) | 2.0 (0.89) |

The extension fired in both models because the objects could not reach the
face target. PaliGemma is at ceiling in both formats, so its upright scores
cannot discriminate between conditions.

## Results (400 faces, 200 objects)

Paired accuracy, upright / inverted (cost):

| | PaliGemma | Qwen |
|---|---|---|
| Thatcher, forced choice | 0.995 / 0.383 (0.61) | 0.960 / 0.603 (0.36) |
| Blur, forced choice | 0.998 / 0.675 (0.32) | 0.888 / 0.353 (0.54) |
| Objects, forced choice | 0.885 / 0.795 (0.09) | 0.845 / 0.755 (0.09) |
| Thatcher, single image | 0.998 / 0.563 (0.44) | 0.988 / 0.698 (0.29) |
| Blur, single image | 0.978 / 0.710 (0.27) | 0.993 / 0.458 (0.54) |

| Test | PaliGemma | Qwen |
|---|---|---|
| H1 Thatcher cost, forced choice | 0.61 [0.56, 0.66] supported | 0.36 [0.30, 0.41] supported |
| H2 Thatcher − blur cost, forced choice | 0.29 [0.23, 0.35] supported | −0.18 [−0.25, −0.10] not supported |
| H3 face Thatcher − object cost | 0.52 [0.44, 0.60] supported | 0.27 [0.17, 0.36] supported |
| H4 Thatcher − blur cost, single image | 0.17 [0.10, 0.23] supported | −0.25 [−0.31, −0.18] not supported |

All supported tests have Holm-adjusted p < 10⁻⁶. The realised upright
match (90% CI of the upright difference within ±0.05) held for the
Thatcher–blur comparison in PaliGemma in both formats and in Qwen in the
single-image format. It failed for Qwen's forced-choice blur (0.07 lower
upright) and for the objects in both models (0.11 lower upright).

- **The Thatcher inversion cost replicates** in both models and both formats
  with the new stimuli.
- **Specificity against the blur control depends on the model.** In
  PaliGemma the Thatcher cost exceeds the blur cost in both formats. In
  Qwen the blur cost is larger in both formats, and the CIs exclude zero in
  the reverse direction. This is a descriptive reversal, since the
  preregistered tests were one-sided. The single-image comparison is
  matched upright (0.99 vs 0.99), so the failed forced-choice match does not
  explain it. Tier 3 found a positive Qwen contrast (0.075), but the patch
  placement and the blur strength (sigma 2 there, 3 to 4 here) both changed,
  so the difference cannot be attributed to either alone.
- **PaliGemma's blur match holds on accuracy only.** Both conditions are at
  ceiling, and on the forced-choice log-odds scale the blur is much more
  detectable upright (mean paired log-odds 5.7 vs 2.2, pooled AUC 1.00 vs
  0.98), so it has more margin before inversion brings accuracy down. In
  the single-image format the upright AUC instead favours Thatcher (0.98 vs
  0.89), so a "blur was easier" account does not cover both formats.
  PaliGemma's specificity holds on the preregistered accuracy scale and is
  not shown to be independent of difficulty.
- **Faces lose more than objects**, but the objects start lower (0.85 to
  0.89 upright against 0.96 to 1.00), and category, patch content and
  orientation statistics are confounded, so H3 shows a larger cost for faces
  than for these objects, not face specificity in general.
- **Below-chance inverted accuracy.** Inverted, PaliGemma picks the normal
  face as the altered one on most faces (forced choice 0.38), although the
  preference is weak (mean paired log-odds −0.11). An inverted
  Thatcherised face has upright eyes and mouth, so this fits a judgement
  based on the orientation of local features, although unfamiliarity of
  inverted faces and orientation-dependent reading of the task are also
  possible. Qwen's inverted blur is also below chance (0.35). In the
  single-image format both models call inverted normal faces distorted
  (mean P(yes) 0.75 and 0.68), so the inverted scores there mainly show lost
  discrimination plus a general tendency to answer "distorted".
- **Response biases.** Both models favour "right" in the forced-choice
  format (mean P(left) 0.26 to 0.38). Within-source pairing and
  counterbalancing remove this from paired accuracy, but paired accuracy,
  pooled AUC and mean probabilities are different estimands and are not
  interchangeable.

## Astra on the results

Astra agreed that both models show a robust Thatcher inversion cost, and
that PaliGemma's Thatcher-minus-blur result is the strongest evidence of
specificity, while Qwen's is a clear reversal. It asked for four
qualifications, all adopted above. The PaliGemma below-chance result is
consistent with local feature orientation but does not identify it. The
ceiling match is on accuracy, not on latent difficulty. The tier-3 to
tier-4 change in Qwen cannot be attributed to the landmarks. H3 compares
faces with these objects only. It also noted that separate per-model
results are not a tested model-by-condition interaction, and that none of
this establishes configural processing.

# Summary of what holds

| Claim in the draft | Status |
|---|---|
| A face–object axis separates held-out faces from objects | Holds |
| Behavioural FIE for greyscale stimuli | At ceiling with de-aligned stimuli (FIE 0.01, equivalent to zero), because inversion costs every category the same; appears when greyscale faces are degraded to Mooney-like difficulty (FIE 1.37 at noise sd 90, tier 2) |
| The Mooney face inversion cost exceeds that of objects with a canonical orientation | Holds (0.82 vs 0.09 log-odds; also after difficulty matching), but the model shows no orientation effect for these objects either, so they are a weak control |
| Behavioural FIE for Mooney stimuli, and its amplification | Holds, and is larger with de-aligned stimuli |
| Representational FIE | Holds with de-aligned stimuli and is unrelated to the per-image pixel-template cost, although a pixel template shows the same signature on the aligned set |
| Representational Mooney amplification | Unreliable: its sign depends on the stimuli and on the linear space |
| Scrambling removes most of the Mooney FIE | Holds for both scrambling orders (difference between orders not significant) |
| Scrambling halves the greyscale FIE | Depends on the measure (15 to 22% on separation loss) |
| Steering reproduces the FIE | Holds for greyscale after controlling for starting projection; not for Mooney |
| The face axis causally mediates the inversion effect | Token-wise restoration of its component recovers 13 to 25% of the lost face–object separation (greyscale only at stages 0 to 5); a minority of the cost |
| Inversion method (reflection) | Same results as 180° rotation |
| Mooney or degraded faces show a larger inversion effect than greyscale faces | PaliGemma only: in Qwen the separation loss for greyscale (4.37) exceeds that at the noise level matched in PaliGemma (1.47); the FIE peaks at intermediate degradation in both models |
| Thatcher-like orientation dependence (tiers 3 and 4, new) | The Thatcher inversion cost holds in both models, both formats and with landmark-placed regions, and exceeds an object control (not matched upright). It exceeds a matched blur control in PaliGemma (at ceiling) but not in Qwen, where the blur cost is larger. It appears in PaliGemma's representations from the encoder output |
| Identity-matching inversion effect for faces (tier 3, new) | Holds in both models but is larger for cars than for faces, and absent for textures, so it is not face-specific |
| Prompt wording (tier 3) | Same direction under four prompts; magnitude varies by up to 2.3× |

## Third opinion (on the revisions)

Astra reviewed `text_edits.md` against these results and flagged overclaims,
all corrected: "no longer distinguished" (d = 0.51 is reduced, not zero),
"removed" for "substantially reduced", "the same result" from a
non-significant difference, "not reliably positive" for a reliably negative
Mooney steering contrast, and "carried by other directions" from a
uniform-shift patch. It also asked for the de-alignment manipulation to be
described as compound (scale, background and thresholding change with
alignment), which the revisions now state.
