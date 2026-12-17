# Category detection task: design and predictions

Status: draft for approval (2026-12-04). Once approved, this file, the
config, the measures and the analysis script are hashed into `FROZEN.txt`
before any data are collected.

## Why

The paper measures the face inversion effect (FIE) with "Is this a FACE or
OBJECT?". "Object" is a catch-all, so it can act as the default answer, and
the task has no object-versus-object condition to compare against. The
category-pair follow-up (`2026-12-03-symmetric-task-design.md`) tried to
remove the default by pairing faces with named categories ("Is this a FACE
or CHAIR?"). It created new asymmetries instead:

- In the face pairs, "face" became the default for Mooney images. Mooney
  faces sat at P ≈ 0.99, and Mooney objects were often called "face".
- The preregistered log-odds FIE (0.61) and the probability-scale FIE
  (−0.04) had confidence intervals on opposite sides of zero.
- A post-hoc decomposition into per-category losses had to treat whatever
  happens to the partner's images as response bias. In face pairs, that
  bias term can absorb orientation effects of the face system itself.

Question: when every category gets the same task, does inversion hurt
detecting Mooney faces more than it hurts detecting Mooney objects?

## Goals, non-goals, anti-goals

- Goal: a balanced test of the behavioural Mooney FIE. Every category gets
  the same question, the same answer options, the same default, and an
  equivalent set of non-target images.
- Goal: decide whether the paper's behavioural Mooney FIE claim stands,
  needs qualifying, or should be dropped in favour of the representational
  result.
- Non-goal: a test of the greyscale FIE. It is reported but not tested.
  Greyscale has been at ceiling and unstable across every control (it
  vanished with de-alignment and reversed sign across scales), so a null
  here supports treating it as unreliable.
- Non-goals: new stimuli, scrambling, de-alignment, steering, a second
  model.
- Anti-goal: a design that creates a new asymmetry between faces and
  objects, or whose outcome depends on choices made after the data are
  seen. Every test, rule and margin is fixed below.

## Approaches considered

1. **Yes/no detection for each category (chosen).** "Is there a FACE in
   this image?", and the same for car, house, chair and TV. Every image is
   shown under all five prompts. Every category gets the same task and the
   same "no" default, and its non-targets are the other four categories.
2. **Target versus catch-all** ("Is this a CAR or OBJECT?"). This keeps
   the paper's format, but a car is an object, so the question is
   ill-posed for every category except faces. Rejected.
3. **N-way naming** ("What is in this image?" scored over five names).
   This is balanced, but scoring five answers is less comparable to the
   paper's two-way scoring, and Mooney objects at five-way may be near
   floor. Rejected.

The images are the 500 from the category-pair run, so results can be
compared within image across the three tasks (face–object, category-pair,
detection). A fresh sample was considered and rejected: nothing here is
fitted on behaviour, so reusing the images costs nothing.

## Stimuli

- The sources are `followups/symmetric_task/outputs/manifest.csv`: 100
  faces (FFHQ, not among the paper's 502) and 100 each of cars, houses,
  armchairs and TVs (Dollar Street), with the same 50/50
  calibration/analysis split (seed 20261203).
- Conditions per source: greyscale upright, greyscale inverted, Mooney
  upright, Mooney inverted. Inversion is the paper's vertical reflection.
- Object images may contain other target categories, e.g. a chair in a TV
  image. This does not affect the confirmatory measure, which uses only
  each category's own images. For the false-alarm measure, such images
  contribute the same content when upright and inverted, so they mostly
  cancel in the cost. No exclusions are made.

## Prompts and runs

- Five tasks: `<image>Is there a FACE in this image?`, and the same with
  CAR, HOUSE, CHAIR and TV. Capitals follow the paper's prompt.
- Every task is run on all 500 sources × 4 conditions: 10,000 forward
  passes, about 45 minutes on the local RTX 4070.
- Answer tokens: yes / Yes / YES and no / No / NO. All six must be single
  Gemma tokens, checked before the freeze.
- P(yes) = P(yes tokens) / (P(yes tokens) + P(no tokens)). Answer mass is
  the six tokens' share of next-token probability.
- The model, precision, eager attention, preprocessing and saved
  activations are as in `followups/symmetric_task/run_symmetric.py`: LM
  stages 0–18 and SigLIP blocks 0/9/18/27, mean-pooled over image tokens,
  stored as float16.

## Measures

The unit is the source image. Write z = log-odds of P(yes), with P clipped
to [1e-6, 1 − 1e-6].

- **Hit cost** of category k: mean over k's images of z_upright −
  z_inverted, in task k. Positive means inversion made the model less
  willing to say a k image contains a k.
- **False-alarm cost** of task k: mean over the 400 non-k images of
  z_inverted − z_upright, in task k. Positive means inversion made
  non-targets more likely to be called k, i.e. worse.
- **Separation loss** of category k = hit cost + false-alarm cost. A shift
  of every image towards "no" (or "yes") under inversion cancels in it.
- **Hit-cost FIE** (confirmatory): hit cost(face) − mean of hit
  cost(object category) over the object categories that pass the
  manipulation check.
- **Separation FIE** (secondary): the same contrast on separation loss.

**Representational measures** (secondary):
- For task k and each site, the axis is the unit vector of mean(k) −
  mean(non-k), computed on calibration greyscale upright images, with
  activations from task k's prompt.
- Projections are scaled as fractions of separation: non-k calibration
  mean at 0, k at 1.
- Representational hit cost of k = projection upright − inverted for k's
  analysis-half images. Representational FIE = face − mean of passing
  objects.
- Sites: LM layer 13 (the paper's peak) and SigLIP block 27. SigLIP
  activations do not depend on the prompt, so only the axis differs
  between tasks there. All LM layers are reported descriptively.

## Inference

- Bootstrap with 2,000 draws. Sources are resampled within category, and
  each draw is shared by all tasks, conditions and measures, so an image's
  rows move together. A category's non-targets in a draw are the other
  categories' resampled images.
- p-values are two-sided bootstrap p-values, floored at 1/2000.
- Smallest effect of interest: 0.25 log-odds, as in tier 2 and the
  category-pair spec. A null claim needs the 90% CI inside ±0.25.
- Behaviour uses all 100 sources per category. Representations use the
  analysis half.
- There is one confirmatory test (H1), at α = .05.

## Manipulation check (fixed now)

A category must be detectable as an upright Mooney image in its own task:
AUROC of z for its images against its 400 non-targets ≥ 0.75. AUROC is
used because it does not depend on the model's yes/no bias.

- If faces fail, H1 is "unsupported: Mooney faces not detected".
- If fewer than two object categories pass, H1 is "unsupported: Mooney
  objects not detected".
- The H1 statistic averages only the passing object categories. The mean
  over all four is reported as a sensitivity analysis.
- Mean answer mass is reported per task and condition, and any cell below
  0.3 is flagged.

## Pre-freeze checks

1. Single-token check for the six answer tokens.
2. Answer mass on 10 faces and 10 objects that are in neither the manifest
   nor the paper's sample: upright greyscale only, all five prompts. The
   four target categories are used in full by the manifest, so the 10
   objects come from other Dollar Street categories (e.g. sofas, wall
   clocks). That is enough for a check that only asks whether the model
   answers with yes/no tokens. Only
   answer mass and the top-5 tokens are inspected; no costs or accuracy.
   If mass is below 0.3, the prompt wording is revised (e.g. adding
   "Answer yes or no.") and the check repeated, before the freeze.
3. The analysis script is written and tested on synthetic data, then
   frozen with the spec. Unlike the category-pair run, the analysis is not
   written after the data are in.

## Hypotheses

- **H1 (confirmatory).** Mooney hit-cost FIE > 0.
- **H2 (secondary).** Mooney separation FIE > 0.
- **H3 (secondary).** Mooney representational FIE at LM layer 13 > 0; the
  same at SigLIP block 27 is reported alongside.
- **Greyscale** (reported, not tested): the hit-cost FIE and separation
  FIE with CIs, plus the equivalence reading against ±0.25.

Also reported:
- each category's hit cost, false-alarm cost and separation loss;
- AUROC and d′ per task, upright and inverted;
- the face cost against each object category separately;
- within-image comparisons with the face–object task (both answer orders)
  and the category-pair task on the same images.

## Interpretation (fixed now)

The H1 verdict is exactly one of the following five, checked in this order.
"Significant" means two-sided bootstrap p < .05. "Inside ±0.25" means the
90% CI lies entirely within (−0.25, 0.25).

1. **Holds** (significant, estimate > 0, CI not inside ±0.25): inversion
   hurts detecting Mooney faces more than detecting Mooney objects, in a
   task where every category has the same default. The paper keeps its
   behavioural Mooney FIE and cites this as the control for the
   asymmetric task.
   - If the face cost is below any single passing object category's cost,
     the paper says faces exceed the average orientation-dependent object,
     not every one.
2. **Significant but negligible** (significant, estimate > 0, CI inside
   ±0.25): a face-specific effect exists but is smaller than the smallest
   effect of interest. The paper reports it as a small effect, makes no
   headline behavioural FIE claim, and leads with the representational
   result (if H3 holds).
3. **Reversed** (significant, estimate < 0): inversion hurts detecting
   Mooney objects more than detecting Mooney faces. The paper drops the
   behavioural FIE claim, attributes the face–object FIE to the asymmetric
   task, and reports that orientation-dependent objects pay the larger
   inversion cost once the task is balanced. It leads with the
   representational result (if H3 holds).
4. **Equivalent to zero** (not significant, CI inside ±0.25): no
   behavioural Mooney FIE once the task is balanced. The face–object FIE
   is attributed to the asymmetric task. The paper drops the behavioural
   FIE claim and leads with the representational result (if H3 holds).
5. **Inconclusive** (anything else): reported as such, with the estimate
   and CI.
- **H2 disagreeing with H1** is reported, with the hit and false-alarm
  costs shown separately, so the reader can see which side drives the
  difference. H2 does not overturn H1.
- **H3** gets the same five verdicts against its own margin: 0.25 × the
  face-object reference representational FIE at layer 13 on these images
  (0.165 from the category-pair run, so ±0.041).
- **Greyscale** gets the same five labels, descriptively. A "reversed",
  "equivalent" or "inconclusive" greyscale result supports describing the
  greyscale behavioural FIE as unreliable.

## Known limitations

- Four object categories, all chosen for having a canonical upright. This
  is the comparison the human FIE is defined against, but it is a small
  set.
- Faces (FFHQ, aligned) and objects (Dollar Street) come from different
  datasets. De-alignment is not crossed with this task.
- One model, one prompt template.
- Yes/no questions may carry a general yes or no bias. It is common to all
  five tasks, so it cannot favour faces, and the separation measure
  removes it within each task.
- The images were seen by the analyst in the category-pair run. Nothing is
  fitted on behaviour, so this does not bias the tests.

## Left to the builder

- Code and outputs go in `followups/detection_task/`. It imports `forward`
  / `load_model` from `followups/symmetric_task/run_symmetric.py` and the
  measures and bootstrap from `followups/symmetric_task/measures.py`,
  extended where needed.
- Resume from chunks, as in the category-pair runner.
- Run order within the job (e.g. by task or by image) and chunk size.
- The `numpy<2` pin must hold.
