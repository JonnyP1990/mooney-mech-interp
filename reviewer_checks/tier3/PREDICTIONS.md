# Tier 3 predictions, v2 (frozen 2026-10-14, before any tier-3 analysis data were collected)

Tier 3 asks whether the model shows behavioural signatures that, in people,
are associated with face expertise beyond detection: the Thatcher illusion,
and an identity-matching inversion effect that is larger for faces than for
other categories. It also checks robustness to prompt wording and
replication in a second model. These tests can show signatures consistent
with expertise. They cannot establish expertise or configural processing.

Pilot results, on images the confirmatory analyses do not use:

- **Thatcher (v2, corrected 180° feature rotation).** 40 faces, prompt "Is
  this face distorted? Answer yes or no." (`pilot_thatcher_v2.csv`). The AUC
  for Thatcherised vs normal faces was 0.94 upright and 0.49 inverted. The
  region-blur control at sigma 2, 3, 4, 6 and 8 gave 0.95, 0.99, 0.99, 1.00
  and 0.99 upright, and 0.61, 0.58, 0.57, 0.57 and 0.50 inverted. Sigma 2
  best matches the Thatcher upright AUC and is the control. Because the blur
  control also loses most of its detectability when inverted, we now expect
  T3a-2 to be small.
- **Identity, side-by-side pairs, 30 same and 30 different each.**
  - LFW train faces: AUC 0.95 upright, 0.66 inverted.
  - Stanford Cars test shard 0: 0.97 upright, 0.62 inverted.
  - DTD train textures: 0.86 upright, 0.85 inverted.
- **Qwen2.5-VL-7B.** On 60 tier-1 calibration images, greyscale accuracy was
  1.0 and Mooney accuracy was 0.5 to 0.7.
- v1 of this file used a vertical reflection of the features and fewer
  controls. Astra reviewed v1 before any data were collected, and v2 adopts
  its points (see "Changes from v1").

## Common rules

- **Units and resampling.** The unit is the stimulus source: a face, an
  object or a pair. Bootstrap draws (10,000) resample sources, and all
  conditions of a source move together.
- **Decisions.** Directional hypotheses use one-sided tests. A confirmatory
  hypothesis is supported if the lower bound of its percentile CI exceeds 0
  at the Holm-adjusted level. For k tests, the CIs are taken in order of
  their one-sided bootstrap tail proportion: the first at level 1 − α/k, the
  next at 1 − α/(k − 1), and so on, stopping at the first failure, with
  α = .05. Bootstrap tail proportions are reported as descriptive, not
  calibrated, p-values.
- **Equivalence.** The margins are ±0.05 AUC and ±0.25 log-odds. 0.05 AUC is
  about one sixth of the pilot face identity cost (0.29) and of the pilot
  Thatcher cost (0.44). Equivalence uses 90% CIs and is unadjusted; with
  about 1,000 pairs, a difference of two AUC costs has a CI half-width of
  about 0.06, so equivalence tests may be underpowered and can come out
  inconclusive.
- **Model.** PaliGemma-3B-mix-224 (fp16, MPS) unless stated otherwise.
  P(answer) is normalised over the listed single tokens, by summed
  probabilities (`score.py`). Tokenisation of every answer word is checked
  and logged.
- **Inversion.** An inverted image is a 180° rotation.

## T3a. Thatcher illusion

**Stimuli.** New FFHQ faces: not in the paper, tier 2 or the pilot. Seed
20261015 orders the candidates. The images are the aligned greyscale 256×256
originals, not jittered.

- **Model-blind quality screen**, done by Claude from contact sheets before
  any model run: a face is excluded if an eye or the mouth falls outside its
  mask, or is occluded (sunglasses, hands), or the head is in profile.
  Candidates are screened in seed order until 400 pass, and the exclusions
  are logged in `thatcher_qc.csv`.
- **Conditions:**
  - normal;
  - Thatcherised: the eyes and mouth each rotated by 180° in place, with
    feathered elliptical masks (`thatcher.py`);
  - blur control: the same masks with Gaussian blur at sigma 2, calibrated on
    the pilot faces to match the upright Thatcher AUC.
- Each condition is shown upright and rotated by 180°.
- **Object control.** 200 tier-2-unused Dollar Street objects, 4 per
  category, greyscale 256×256, given the same region rotation. Prompt:
  "<image>Is this image distorted? Answer yes or no."

**Measure.** P(yes) for "<image>Is this face distorted? Answer yes or no.",
over the tokens yes/Yes/YES vs no/No/NO. AUC(manipulated vs normal) is
computed separately upright and inverted.

**Confirmatory tests** (Holm over 2).
- T3a-1: AUC_Thatcher,up − AUC_Thatcher,inv > 0.
- T3a-2: the Thatcher inversion cost minus the blur-control inversion cost
  > 0.

**Secondary.**
- The object-control inversion cost. If inverted objects also lose
  detectability, the loss partly reflects how the model answers about
  inverted images, not anything face-specific.
- Paired log-odds discrimination.
- Representational distance between normal and manipulated images (1 −
  cosine of the mean-pooled activations at SigLIP block 27 and LM stages 0,
  6, 12 and 18, under the face/object prompt), descriptive only.

**Interpretation.**
- T3a-1 alone: the model's detection of this manipulation depends on
  orientation.
- T3a-2: specificity relative to the blur control. A failure of T3a-2 is
  inconclusive about mechanism.
- Rotation preserves the norm of the pixel difference between corresponding
  images. That is the only pixel-level invariance claimed, and it does not
  rule out low-level explanations in general.

## T3b. Identity and category matching

**Stimuli.** Each image is preprocessed first: greyscale; faces and cars
letterboxed to square with their own mean luminance; textures centre-cropped;
then resized to 112×112 (LANCZOS). The two images are placed side by side,
at rows 56 to 168 of a 224×224 canvas of grey 128. Inversion rotates each
tile by 180° in place. Left/right order is randomised per pair (seed
20261015) and is the same upright and inverted.

- **Faces.** All 1,000 pairs of the LFW View 1 test set
  (`fetch_lfw_pairs(subset='test', funneled=True)`), as published.
  Identities can recur across LFW pairs, so this is a limitation.
- **Cars.** 1,000 pairs from Stanford Cars test shard 1 (not the pilot
  shard): 500 same class (make, model and year) and 500 different class. No
  image is used more than once.
- **Textures.** 940 pairs from the DTD test split (not the pilot split),
  built the same way: 470 same and 470 different class. The split has only
  1,880 images, so 1,000 pairs without image reuse were impossible. This was
  amended before any data were collected.
- **Layout check.** For the first 100 same and first 100 different pairs of
  each category, whole-canvas 180° rotation, which also swaps left and
  right. This was amended before data collection: "the first 200 pairs" were
  all same pairs, so the AUC could not be computed. The fix was found by
  testing the analysis code on synthetic data.

**Prompts.**
- Faces: "<image>Are these two photos of the same person? Answer yes or no."
- Cars: "<image>Are these two photos of the same car model? Answer yes or
  no."
- Textures: "<image>Are these two photos of the same kind of texture? Answer
  yes or no."

**Measure.** The inversion cost is AUC_up − AUC_inv, with P(yes) as the
score.

**Confirmatory tests** (Holm over 2).
- T3b-1: face cost > 0.
- T3b-2: face cost − texture cost > 0. Textures mostly lack a canonical
  orientation, so this rules out a general cost of inverting pairs, not a
  general cost for canonically oriented categories.

**Secondary: face vs cars (T3b-3), with explicit branches.**
- Face cost > car cost: the 95% CI of the difference is above 0.
- Car cost > face cost: the 95% CI is below 0.
- Equivalent: the 90% CI is inside ±0.05.
- Otherwise: inconclusive.

Faces, cars and textures are matched at different levels (individual,
model, texture class), so T3b-3 compares categories and does not isolate
face identity. A face cost equal to the car cost would be consistent with an
orientation-dependent effect shared by canonically oriented, well-learned
categories, but it would not show "expertise" for cars.

**Also reported.**
- Upright AUCs.
- Separation in log-odds.
- The layout check.
- Pixel-correlation AUC, which is invariant to joint rotation by construction.
- SigLIP-only identity (cosine of PaliGemma's encoder embeddings of each
  image separately), descriptive.

## T3c. Prompt robustness of the tier-2 detection result

The stimuli are tier-2 F, O and M: Mooney upright and rotated in place, and
noise sd 90 upright and rotated in place (F and O only). The original
tier-2 prompt is re-scored in the same pipeline, alongside three new
prompts:

- "<image>Is there a face in this image? Answer yes or no." (yes vs no)
- "<image>Does this picture show a face or an object?" (face vs object
  tokens)
- "<image>Answer with one word: face or object?" (face vs object tokens)

**Per new prompt** (Holm over 6):
- L at noise sd 90 > 0;
- raw Mooney C_F − C_M > 0.

Robustness here means the effect has the same direction for every prompt.
Magnitudes are reported, without an equivalence claim. The test is about
generalisation across wordings, not a stimulus replication.

## T3d. Replication in Qwen2.5-VL-7B-Instruct

**Set-up.** fp16 with SDPA attention, and a chat template with the image
first. The processor's min_pixels = max_pixels = 256×256; the effective
image grid is logged. Answer tokens are checked, and the face/object
question adds " Answer with one word."

**Competence gate.** Balanced accuracy on upright Mooney images from the
tier-1 jittered calibration split (500 sources) is computed before the
tier-2 run. If it is below 0.65, the Mooney-based results are reported but
labelled as limited by competence.

**Confirmatory tests** (Holm over 6):
- tier-2 A1 (the noise-matched separation loss), using the tier-2 matched
  level (noise sd 90), not a Qwen-matched level;
- tier-2 B1 (Mooney faces vs mono-oriented objects);
- T3a-1;
- T3a-2;
- T3b-1;
- T3b-2.

Every test is reported whatever the gate shows.

## Known limitations

- LFW, Stanford Cars and DTD differ in image statistics and difficulty.
  Upright AUCs are reported, and the inversion costs are not
  difficulty-matched.
- The side-by-side layout and its 112-pixel tiles are specific to this
  study.
- The Thatcher regions are fixed positions, not per-face landmarks, with a
  model-blind screen.
- Manipulations can leave seams. Seams are orientation-free, so they should
  not produce an orientation effect by themselves.

## Not changing after seeing data

The stimuli, screens, levels, tests and decision rules above are fixed,
and manifests are saved before any model run. Anything else is labelled
exploratory.

## Changes from v1 (Astra review, before data)

- Thatcherisation: features are rotated by 180° (v1 reflected them).
- The blur control is calibrated on pilot faces, and an object control is
  added.
- Thatcher stimuli get a model-blind quality screen.
- Identity pairs: no image reuse, counterbalanced left/right order and a
  layout check.
- Decisions use Holm-level CIs with 10,000 draws.
- Face vs car has explicit branches.
- Qwen: all six claims, Holm over six, and a competence gate based on
  balanced accuracy.
- The interpretations are narrowed.
