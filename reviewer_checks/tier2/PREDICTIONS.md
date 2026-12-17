# Tier 2 predictions (frozen 2026-10-14, before any tier-2 analysis data were collected)

When this file was frozen, the only data collected were the calibration-split
pilot (`pilot_degradation.py` and `pilot_degradation.csv`: 40 faces and 40
objects, upright only, tier-1 calibration images) and the tier-1 calibration
Mooney accuracy. Both were used only to choose degradation levels.

Version 1 of this file was reviewed by Astra (gpt-6-astra) before any data
were collected, and version 2 adopts most of its points. The main changes are
listed under "Changes from v1" at the end.

## Why

With de-aligned (jittered) stimuli, greyscale images are classified at 100%
accuracy, upright and inverted, faces and objects, so a detection task cannot
show a greyscale inversion effect at that difficulty. Two questions bear on a
"face-specific" framing:

- A. Does a greyscale inversion effect appear when greyscale faces are made
  about as hard to detect as Mooney faces?
- B. Is the Mooney inversion cost larger for faces than for objects that have
  a canonical upright orientation?

The defensible claim, if the tests succeed, is an orientation-dependent
face/object classification asymmetry under these stimulus controls. It is not
evidence of a face-specialised mechanism or of human-like processing.

## Stimuli (all new sources; none of the paper's 1,000 images)

Sources, drawn at random from unused images with seed 20261014:
- F: 400 faces.
- O: 400 objects, 8 from each of the 50 categories (used in A).
- M: 400 mono-oriented objects, 20 from each of 20 categories.
- P: 260 poly-oriented objects, 20 from each of 13 categories.
O, M and P do not overlap.

The groups come from independent 1-5 ratings by Claude and Astra
(`orientation_groups.csv`, Spearman 0.91). M needed a rating of at least 4
from both raters and P at most 2 from both; 17 categories are excluded.

Construction, in this order:
1. The source greyscale image (256×256) is resized to scale s ~ U(0.45, 0.8)
   (INTER_AREA) and pasted at a random position on a 256×256 canvas filled with
   the source's mean luminance (realisation 1). A second, independent
   realisation is drawn for every source.
2. Greyscale degradation (`degrade.py`) is applied to the whole canvas. The
   noise seed is crc32(source, family, level), and clipping is to 0-255.
3. A Mooney image is made from the undegraded realisation-1 canvas (13-px
   Gaussian blur, then a threshold at the mean of the central 40%), as in
   tier 1.
4. Inversion:
   - Primary: in-place 180° rotation. The pixel block that holds the pasted
     image ([y, y+n) × [x, x+n)) of the final image is rotated by 180°, so
     placement, background and pixel histogram are unchanged.
   - Secondary (B only): vertical reflection of the whole canvas, which is the
     paper's operation.

Conditions:
- F and O, inverted by in-place rotation, upright and inverted:
  - greyscale, undegraded;
  - Mooney;
  - greyscale with noise sd 40, 90, 120, 160 (primary family);
  - greyscale with contrast 0.3, 0.15, 0.11, 0.08 and noise sd 8;
  - greyscale with blur sigma 2, 4, 6, 8.
- F, M and P: greyscale and Mooney, each upright, rotated in place, and
  canvas-reflected; plus realisation-2 Mooney upright (used only for
  difficulty matching).

Matched level, chosen on calibration data: the pilot noise level whose upright
face accuracy is closest to the calibration Mooney upright face accuracy
(0.829) is sd 90 (0.850; sd 100 gives 0.800).

## Measures

Let z = log-odds of normalised P(face), the six-token answer normalisation as
in the paper, with P clipped to [1e-6, 1 − 1e-6]. For each source image and
condition, Δ = z_upright − z_inverted. The unit is the source image.

- Bias-free separation loss (primary): L = mean Δ_F − mean Δ_ref. Any shift in
  z that inversion produces for every image cancels. In A the reference is O;
  in B it is P, which is assumed to have no canonical orientation. L equals
  the sum of the face and object inversion costs, C_F + C_O, in log-odds
  P(correct).
- Also reported: the paper's FIE (C_F − C_O), accuracy at 0.5 for each class
  and orientation, mean P(correct), and the AUC of z for faces vs the
  reference upright minus the same AUC inverted.

Inference uses 2,000 bootstrap draws. Faces are resampled by image; objects
are resampled in two stages, categories first and then images within a
category. All conditions of a source move together. p-values are two-sided
bootstrap p-values.

The smallest effect of interest is 0.25 log-odds, about a quarter of the
tier-1 Mooney effect. A null claim needs the 90% CI to lie inside ±0.25.

Confirmatory family: A1 and B1, Holm-corrected at α = .05. All other tests
are secondary.

## Experiment A: face-accuracy matching (noise family confirmatory)

- A1 (confirmatory): L at noise sd 90 > L for undegraded greyscale. This is a
  paired difference over the same images.
- A2: L at noise sd 90 > 0. Its ratio to the Mooney L is reported with a CI.
- Levels are treated as categories, and L is reported at every level of each
  family. No monotonic trend is assumed.

Interpretation:
- If A1 and A2 hold, the face inversion cost appears in greyscale once
  detection is made about as hard as for Mooney faces.
- If L at sd 90 is equivalent to 0 (90% CI inside ±0.25) while the Mooney L
  is positive, the effect is specific to two-tone images.
- Anything else is inconclusive.

Contrast and blur are secondary. Disagreements with noise are reported.

## Experiment B: canonically oriented objects (Mooney, in-place rotation)

- B3 (manipulation check): Δ_P − Δ_M > 0. This means inversion makes mono
  objects look less like objects than it does poly objects. It is bias-free,
  and the subtraction does not depend on P being orientation-free.
- B1 (confirmatory): the bias-corrected face cost exceeds the bias-corrected
  mono-object cost: T = (Δ_F − Δ_P) − (Δ_P − Δ_M) > 0.
- B2: T recomputed after matching faces to mono objects on realisation-2
  upright Mooney log-odds P(correct). Realisation 2 is independent of the
  outcome images, which avoids coupling between the change score and its
  covariate. Matching is 1:1 nearest-neighbour without replacement, with a
  caliper of 0.5 log-odds. B2 is "unsupported" if fewer than 100 pairs
  match. Balance (standardised mean difference of the matching variable and of
  realisation-1 upright log-odds) is reported.
- The same quantities are reported for canvas reflection and for greyscale,
  descriptively.

Interpretation:
- If B1 holds and B3 holds, faces lose more under inversion than objects that
  the model does treat as orientation-dependent. B2 then says whether
  difficulty explains the difference.
- If B1 holds but B3 fails, the mono objects are a weak control, and we say
  "faces exceed these objects" only.
- If T is equivalent to 0 and B3 holds, the model shows a general
  canonical-orientation effect, and "face-specific" is dropped.

## Pixel baseline (run on everything)

LogisticRegression (C = 1, lbfgs, max_iter 5000) on standardised 32×32
INTER_AREA-downsampled pixels. It is trained on tier-1 jittered calibration
images (greyscale and Mooney, upright intact, faces vs objects) and not tuned
on tier 2. Its decision function stands in for z, and L, T and the B3
statistic are computed the same way. If the baseline shows an effect, a
low-level classifier can produce that effect. That does not show that
PaliGemma uses the same mechanism, and if the baseline fails, that rules out
little.

## Also reported

- The fraction of clipped pixels at each noise level.
- Answer mass at each level.

## Known limitations (not addressed by this design)

- The orientation groups rest on two AI raters, not human raters, and are not
  checked image by image.
- Faces (FFHQ) and objects (Dollar Street) come from different datasets, and
  jitter does not remove all dataset signatures.
- One model and one prompt.

## Not changing after seeing data

The stimuli, levels, groups, tests, margins and decision rules above are
fixed. Anything else is labelled exploratory.

## Changes from v1 (after Astra's review, before data)

- Primary measure: changed from FIE to the bias-free separation loss, because
  FIE counts a common inversion shift in P(face) as an effect.
- Inversion: in-place 180° rotation is primary, and whole-canvas reflection is
  secondary, because canvas reflection also moves jittered content.
- A1: changed from a linear slope to a categorical paired contrast at a level
  fixed on calibration data.
- B: difficulty matching now uses an independent jitter realisation, with a
  caliper and a minimum number of pairs.
- Added equivalence margins, category-clustered bootstrap, Holm correction,
  AUC and accuracy reporting, and clipping and answer-mass checks.
- Noise level 80 replaced by 90, the calibration-matched level.
