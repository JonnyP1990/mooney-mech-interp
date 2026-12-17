# Tier 4 predictions, v2 (2026-10-14, before any tier-4 model run)

v1 was reviewed by Astra before any model run; v2 adopts its points (see
"Changes from v1" at the end).

Tier 3 found that both models detect Thatcherised faces much better upright
than inverted. Two problems limit that result.

- **Inverted faces read as distorted.** With the single-image question "Is
  this face distorted?", both models gave high P(yes) to inverted *normal*
  faces (PaliGemma 0.18 upright vs 0.75 inverted; Qwen 0.05 vs 0.71), and
  much less so for inverted objects (0.19 vs 0.35; 0.15 vs 0.35). A shift
  common to all images would not change the AUC, but inversion raised P(yes)
  for normal faces almost to the level of Thatcherised faces (PaliGemma 0.76,
  Qwen 0.77 inverted), so the single-image task leaves little room to
  separate them once a face is inverted. The forced choice below removes the
  shared orientation cue for choosing one alternative. It does not isolate
  response bias as the cause of any difference between the two tasks, which
  also differ in scale, crop and prompt.
- **Stimulus and control quality.** The tier-3 patches were at fixed
  positions; a post-hoc look found 70 of 400 faces with glasses and some
  occlusions, and excluding them raised the Thatcher-minus-blur contrast
  (0.085 to 0.13 in PaliGemma, 0.075 to 0.10 in Qwen; exploratory). The
  blur control was calibrated on PaliGemma only (Qwen upright blur AUC 0.79
  vs Thatcher 0.89), and the object control was close to chance upright.

Tier 4 addresses both with (a) a two-alternative forced choice in which the
normal and the manipulated version of the same face are shown side by side,
both in the same orientation, so that inversion cannot raise the answer for
one side over the other, (b) landmark-placed manipulations on faces screened
without glasses, and (c) controls calibrated separately for each model on
held-out stimuli. These tests can show orientation-dependent detection of
the Thatcher manipulation beyond matched controls. They cannot by themselves
establish configural or holistic processing.

## Stimuli

**Faces.** FFHQ aligned 256×256 greyscale images, new to this project:
candidates from `tier3/thatcher_candidates.csv` at seed ranks 500 onwards
(tier 3 screened ranks 0 to 499).

- **Landmarks.** 68-point landmarks (`face_alignment` 1.5.0, SFD detector;
  `landmarks.py`), the face nearest the image centre.
- **Automatic screen.** Inter-ocular distance 50 to 75 px, yaw asymmetry
  ≤ 0.45, |roll| ≤ 12°, patches in bounds and not overlapping
  (`auto_screen.csv`): 702 of 800 pass.
- **Visual screen (model-blind)**, of the rendered Thatcherised images at
  180 px in seed order (`qc_visual.csv`). A face is excluded for any glasses
  or sunglasses, an object, hand, microphone or food at the mouth or eyes,
  face paint, or a turned head that misplaces a patch. 640 were screened,
  155 excluded (106 glasses, 16 sunglasses, 16 occlusions, 8 microphones,
  6 turned heads, 3 face paint). The first 85 included faces are the
  calibration set and the next 400 the main set.
- **Thatcherisation** (`thatcher4.py`). Eye width is the horizontal range
  (max x − min x) of the eye's six landmarks (36 to 41, 42 to 47); mouth
  width and height are the horizontal and vertical ranges of the 12
  outer-lip landmarks (48 to 59). Each eye patch is centred on the centroid
  of its landmarks, with width 1.8 × eye width and height 0.6 × patch width.
  The mouth patch is centred on the lip centroid, with width 1.4 × mouth
  width and height max(0.55 × patch width, 2 × mouth height). Sizes are
  rounded down to even pixels. Each
  patch is rotated by 180° about its centre, with the feathered elliptical
  masks of tier 3.
- **Blur control.** The same patches, Gaussian-blurred with sigma from
  {1, 1.5, 2, 3, 4, 6}, calibrated per model and per task (below).

**Objects.** Dollar Street images from the 20 mono-oriented categories of
tier 2 that were not used in the paper, tier 2 or tier 3, in seed order
(seed 20261016): the first 100 for calibration and the next 200 for the
main set. **Patch rotation:** the three tier-3 fixed regions, with positions and
sizes scaled about (128, 140) by k from {1, 1.25, 1.5, 1.75}, each rotated
by 180° in place, with k calibrated per model.

## Tasks and prompts

- **Forced choice (afc).** Two 112×112 tiles side by side in rows 56 to 168
  of a 224×224 canvas of grey 128. Face tiles show the region x 32 to 224,
  y 40 to 232 of the 256 image; object tiles the whole image. One tile is
  normal and the other manipulated (same source), and every source appears
  twice per orientation, with the manipulation on the left and on the right.
  Inversion rotates each tile by 180° in place, so the sides are kept.
  - Faces: "One of these two faces has been altered. Which one is altered?
    Answer left or right."
  - Objects: "One of these two images has been altered. Which one is
    altered? Answer left or right."
  - Score: P(left) normalised over left/Left/LEFT vs right/Right/RIGHT (all
    single tokens in both models).
- **Single image (single).** The 256×256 image, normal, Thatcherised or
  blurred, upright or rotated by 180°. "Is this face distorted? Answer yes
  or no.", scored as P(yes) over yes/Yes/YES vs no/No/NO.

PaliGemma gets "<image>" + question. Qwen gets the image then the question
in a user turn of its chat template (no suffix), at 256×256 pixels, as in
tier 3.

**Primary measure: within-source paired accuracy** (`paired.py`). For the
forced choice, a source scores 1 in a condition and orientation if P(left)
is higher when the manipulation is on the left than when it is on the
right, 0.5 if they are equal, and 0 otherwise. For the single image, a
source scores 1 if P(yes) is higher for its manipulated version than for its
normal version in the same orientation, with the same tie rule. Each
comparison is within one source, so differences between sources in
position bias or score spread do not enter. The inversion cost is the
paired accuracy upright minus inverted. Pooled AUCs (tier 3's measure) are
secondary.

## Calibration (per model, upright only, calibration stimuli)

Run before the main stimuli are built (`calibrate.py`). With upright
paired accuracy on the 85 calibration faces and 100 calibration objects:

- afc blur sigma: the sigma whose afc blur accuracy is closest to the afc
  Thatcher accuracy;
- single-image blur sigma: the same with the single-image accuracies;
- object k: the k whose object afc accuracy is closest to the face afc
  Thatcher accuracy.

Ties go to the smaller level. **Extension rule:** if any chosen level misses
its target by more than 0.05, the grids are extended once, on the
calibration stimuli only (sigma 0.5, 8 and 10; k 0.75 and 2.0;
`make_stimuli_tier4.py calibration_ext`), and the choice is repeated over
the full grid. No further tuning is done, and nothing is tuned on the main
set. The levels go to `calibration_<model>.json`, marked final only once
any required extension has been run (an extension run that the rule did not
trigger is an error), and the main stimuli are then built with
`make_stimuli_tier4.py main <model>`, which refuses a calibration that is
not final. If the calibration
Thatcher accuracy exceeds 0.97, matching is ceiling-limited, which is
recorded.

**Matched or not.** A control counts as matched in upright difficulty only
if, in the main set, the 90% CI of the upright difference (Thatcher minus
control) lies within ±0.05. Otherwise H2, H3 or H4 for that model is still
tested and reported, but as an operational contrast between these
manipulations, without the claim that the control was equally difficult.

## Confirmatory tests (Holm over 8: four per model)

For each of PaliGemma and Qwen, all in paired accuracy:

- **H1.** afc Thatcher inversion cost > 0.
- **H2.** afc Thatcher cost − afc blur cost > 0.
- **H3.** afc face Thatcher cost − afc object patch-rotation cost > 0.
- **H4.** single-image Thatcher cost − single-image blur cost > 0, with the
  blur calibrated for that model.

**Tests** (`tier4_results.py`). H1, H2 and H4 are means of per-face
differences, tested with one-sided one-sample t-tests. H3 is a difference
between the face mean and the object mean, tested with a one-sided Welch
test. Ordinary Holm is applied to the eight one-sided p-values, and a test
is supported if its Holm-adjusted p is below .05. The family is fixed at
eight, so the confirmatory output needs both models. 95% and 90% t intervals
are reported. If a contrast has zero standard error (every source identical, as can
happen at ceiling), its intervals collapse to the estimate, and its p is 0 if
the estimate is positive and 1 otherwise.

**Validation** (`validate_tests.py`, `outputs/tier4_validation.txt`, run
before any model data). Under a simulated complete null with shared source
difficulty and 2% ties, the familywise rejection rate over 1,000 simulated
studies was 0.038, 0.045 and 0.026 at paired accuracies of about 0.59, 0.94
and 0.99. A planted inverted-Thatcher effect was recovered in every test.
**Power** (simulated, upright accuracy about 0.94): an afc Thatcher cost of
0.03 is detected at the strictest Holm levels for H1 and H2 together with
probability 0.14, a cost of 0.08 with 0.82 and a cost of 0.13 with 0.99.
The smallest effect of interest is 0.08 paired accuracy; smaller effects
can be missed.

## Secondary (reported, not tested for confirmation)

- Paired accuracy for every condition, and the realised upright match
  between Thatcher and each control in the main set (with 90% CIs).
- Pooled AUCs and the mean paired log-odds difference, for comparison with
  tier 3.
- The single-image Thatcher inversion cost (tier-3 T3a-1 replication with
  clean stimuli).
- Inversion reading as distortion: mean P(yes) for normal faces upright vs
  inverted, and the same for the afc mean P(left) (position bias) by
  orientation.
- Answer mass (no exclusions are made on it).

## Interpretation

- H1 supported: detection of the Thatcher manipulation in a side-by-side
  comparison depends on orientation, in a task where inversion applies to
  both alternatives. H1 not supported, while the single-image cost is
  present, is compatible with a task-dependent contribution to the tier-3
  effect, but it is not evidence that the afc effect is absent and does not
  diagnose response bias.
- H2 and H4: specificity relative to a blur of the same regions, matched in
  upright difficulty only if the matching criterion above is met.
- H3: these landmark-placed face manipulations against these particular
  patch rotations on objects. Faces and objects also differ in crop,
  feature scale, the relevance of what is rotated, image population and
  prompt, so H3 does not support a general claim of face specificity.
- Failures of H2 to H4 are inconclusive about mechanism.
- The two tiles differ only in the manipulated regions, so the task can be
  done by comparing the tiles. Rotation preserves the pixel difference
  between them, so any orientation dependence is not explained by the size
  of that difference, though it does not rule out other low-level accounts.
- Near ceiling, paired accuracy is insensitive to differences in
  difficulty, so an apparent upright match can hide a real one, and
  per-source differences become sparse. The calibration records ceiling,
  and the validation shows the tests keep their error rate there.

## Known limitations

- 112-pixel tiles; the face region is cropped, and objects are shown whole.
- Landmarks come from one detector, and the visual screen was done by one
  rater (Claude) on rendered images.
- Calibration uses 85 faces and 100 objects (a paired-accuracy standard
  error of about 0.03 at 0.9), so the chosen levels are noisy; the realised
  match in the main set decides whether a control counts as matched.
- Models: PaliGemma `google/paligemma-3b-mix-224` revision
  d1d8734c9c3ad0ccfeea4afc270faa356c2ba515 (fp16, eager attention, MPS) and
  Qwen `Qwen/Qwen2.5-VL-7B-Instruct` revision
  cc594898137f460bfe9f0759e9844b3ce807cfb5 (fp16, SDPA, MPS; a 20×20 patch
  grid). `smoke_test.py` checks the rendered prompts, scored position,
  answer token ids, input size and determinism
  (`outputs/tier4_smoke_*.txt`).
- The object patch positions are arbitrary relative to object structure.

## Not changing after seeing data

The stimuli, screens, calibration rule, tests and decision rules above are
fixed. The analysis code (`tier4_results.py`) is written and tested on
synthetic data before the main run. Anything else is labelled exploratory.

## Changes from v1 (Astra review, before any model run)

- The primary measure is within-source paired accuracy; pooled AUC, which
  compares scores across sources, is secondary.
- Calibration sets are larger (85 faces, 100 objects), with a one-time
  grid extension and a main-set criterion for calling a control matched;
  unmatched contrasts are reported as operational contrasts.
- Inference uses t-tests on per-source differences with ordinary Holm over
  a fixed family of eight, validated by null simulation, with a power
  simulation and a stated smallest effect of interest.
- Narrower interpretations: the observed response shift does not by itself
  explain an AUC loss, a failed H1 does not diagnose response bias, and H3
  is limited to these manipulations.
- The analysis code validates each run against its manifest, keys sources
  by group, filters conditions explicitly and fails on duplicates; model
  revisions and a pipeline smoke test are recorded.
- After a second Astra review of v2 (no-go on code grounds): the face and
  object tables are built separately and checked for completeness; runs are
  checked against the manifest's metadata, not only its keys, and
  incomplete pairs fail before scoring; the extension is triggered by the
  rule, not by file presence; degenerate cases are defined; and an
  end-to-end synthetic test (`test_e2e.py`) runs the whole pipeline,
  including rejection of corrupted runs.
