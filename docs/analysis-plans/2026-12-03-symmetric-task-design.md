# Symmetric categorisation task: design and predictions

Status: draft for approval (2026-12-03). Once approved, this file is hashed
into `FROZEN.txt` before any data are collected, as in John's tiers 2–4.

## Why

The paper's task is "Is this a FACE or OBJECT?". "Face" is a specific
category and "object" is a catch-all, so "object" can act as the default
answer when the model is unsure. Any manipulation that removes face evidence
then pushes faces towards "object" and leaves objects where they are. This
gives a positive FIE (face cost minus object cost) whether or not the model
treats faces specially.

The existing results fit this account:
- Under heavy noise (tier 2, sd 160), face accuracy falls to 0.47 while
  object accuracy stays at 0.94.
- Mono-oriented objects (cars, houses, sofas) show no Mooney inversion cost
  (0.09 log-odds).
- John's bias-free separation loss (C_F + C_O) removes only a shift that is
  common to all images. It does not remove a fallback to the default that
  happens only when evidence is lost.

The representational FIE has the same structure. The face direction is the
mean face minus the mean of a 50-category object mixture. Inverting a car can
make it less car-like along directions orthogonal to that axis, so the axis
cannot register an object cost.

Question: does the face inversion effect survive in a task where neither
answer is a default?

## Goals, non-goals, anti-goals

- Goal: estimate the behavioural and representational FIE in two-way choices
  between faces and specific object categories, and compare them with the
  same images under the paper's prompt.
- Goal: decide whether the paper's behavioural (and representational) FIE
  claims need qualifying, before v1 is posted.
- Non-goals: scrambling, de-alignment, steering, a second model, or the
  target-swap task ("Is this a CAR or OBJECT?", option 2). That is a possible
  follow-up and uses the same images.
- Anti-goal: a design whose outcome cannot be read without post-hoc choices.
  Every test, margin and decision rule below is fixed before data.

## Approaches considered

1. **Two-way choice between named categories (chosen).** Example: "Is this a
   FACE or CAR?", plus object–object pairs such as "Is this a CAR or HOUSE?".
   Neither answer is a fallback. The object pairs show how much inversion
   costs an upright-dependent category when it is a named target.
2. **Target swap** ("Is this a CAR or OBJECT?"). This keeps the paper's
   format but keeps a default, and asking whether a car is an object is
   ill-posed. Deferred as a follow-up.
3. **N-way naming** across about 10 labels. Every category is treated
   symmetrically in one pass, but Mooney objects at 10-way are likely near
   floor. Rejected.

## Stimuli

The stimuli use the paper's aligned format: the existing `mooney_stimuli/`
files, with no new stimulus generation.

| Category | Source folder | Answer word (single token, 3 cases) | Orientation rating (Claude/Astra) |
|---|---|---|---|
| face | faces (FFHQ) | face / FACE / Face | – |
| car | `cars_*` | car / CAR / Car | 5 / 5 |
| house | `homes_*` | house / HOUSE / House | 5 / 5 |
| chair | `armchairs_*` | chair / CHAIR / Chair | 5 / 5 |
| tv | `tvs_*` | tv / TV / Tv | 5 / 5 |

All 15 answer tokens were checked as single Gemma tokens on 2026-12-03.

- Objects: all 100 images per category. About 40 per category are unused
  elsewhere, about 10 appeared in the paper, and the rest appeared in John's
  tiers. Reuse is acceptable because nothing here is fitted on behaviour and
  the prompt is new. A sensitivity analysis drops the paper's images.
- Faces: 100 drawn at random (seed 20261203) from the 4,498 face folders not
  among the paper's 502. Some may have appeared in John's checks. As with
  the objects, that does not matter, because nothing is fitted on behaviour.
  The same 100 faces appear in every face pair. The source list for every
  category is written to `manifest.csv` and hashed in `FROZEN.txt`.
- Conditions per source: `gray.png` (greyscale upright), `flipped_gray.png`
  (greyscale inverted), `mooney.png` (Mooney upright), `flipped.png` (Mooney
  inverted). Inversion is vertical reflection, the paper's operation.
- Calibration/analysis split: 50/50 per category, seed 20261203. It is used
  only for the representational axes. Behaviour uses all 100.

## Prompts and runs

The model, precision, eager attention, image preprocessing and scoring are
the same as in `reviewer_checks/run_paligemma.py`.

- Face pairs (4): face–car, face–house, face–chair, face–tv. Each is run on
  the face and partner images.
- Object pairs (2): car–house, chair–tv. Each object category appears in one
  face pair and one object pair.
- Answer order is counterbalanced: every pair is run as "Is this a A or B?"
  and as "Is this a B or A?". The capitalisation follows the paper ("Is this
  a FACE or CAR?"). The two orders are averaged in log-odds per image, and
  the order effect is reported.
- Reference run: the paper's prompt "Is this a FACE or OBJECT?" on the same
  500 sources. It gives the asymmetric-task FIE on identical images.

Forward passes: 6,400 (face pairs) + 3,200 (object pairs) + 2,000
(reference) = 11,600. This is about 30–60 minutes on the local RTX 4070.

Each pass saves:
- the six answer-token probabilities, answer mass and top-5 tokens;
- the image-token-pooled LM hidden states (19 × 2048);
- the SigLIP states (4 × 1152), as in `run_paligemma.py`.

Activations are stored as float16.

## Measures

For pair (A, B) and an image of category A, P(correct) is P(A tokens) /
(P(A tokens) + P(B tokens)). Then:
- z is its log-odds, with P clipped to [1e-6, 1 − 1e-6] and averaged over
  the two answer orders;
- the inversion cost of a source is C = z_upright − z_inverted;
- the unit is the source image.

- **Symmetric behavioural FIE** for face pair X: S_X = mean C_face − mean
  C_X. The primary statistic is S = mean of S_X over the face pairs that pass
  the manipulation check.
- **Reference FIE**: C_face − C_obj under the paper's prompt, using the same
  face images and the same pooled object images.
- **Object-pair costs**: the C for each object category in its object pair.
- **The partner's own cost, C_X: the test for a fallback answer.** In a
  two-way task, the three accounts differ in what inversion does to the
  partner:
  - **Generic orientation cost:** inversion loses evidence for both
    categories, so C_X ≈ C_face > 0 and S ≈ 0.
  - **Face-specific cost:** only face evidence is lost, so C_face > 0 and
    C_X ≈ 0.
  - **Partner becomes the fallback:** inverted images of every kind drift
    towards the partner's answer, so C_face > 0 and C_X < 0. The partner
    gets *better* when inverted.

  S cannot separate these accounts on its own, because a fallback inflates
  it. So C_X is tested against zero for each pair. A pair with C_X < 0
  (95% CI excluding 0) is flagged as "partner acts as fallback". In S, it is
  replaced by the bounded contrast S'_X = C_face − max(C_X, 0), and both S
  and S' are reported.
- **Separation loss**: L_X = C_face + C_X, reported descriptively.

**Representational measures.** For each pair (A, B) and each layer:
- The axis is the unit vector of mean(A) − mean(B), computed on calibration
  greyscale upright images. This is the paper's recipe
  (`compute_face_directions`), with B in place of "object".
- Activations come from the run with that pair's own prompt, in order A
  first. SigLIP activations do not depend on the prompt.
- The projection is expressed as a fraction of the category separation on
  that axis: (proj − m_B) / (m_A − m_B). Here m_A and m_B are the mean
  projections of the calibration greyscale upright images of A and B, so A
  sits at 1 and B at 0. This makes costs comparable across axes: a cost of
  0.3 means an inverted image moves 30% of the way towards the other
  category. Like the paper's z-scoring, it is affine per layer, so p-values
  are unchanged.
- The representational cost is proj_upright − proj_inverted for A, with the
  sign reversed for B. The representational FIE is C_A − C_B on the
  analysis half.
- The confirmatory layer is LM layer 13, the paper's peak (from
  `provenance.json`). All layers and SigLIP blocks 0/9/18/27 are reported
  descriptively.
- **Reference representational FIE.** This uses the paper's own face–object
  axis: the stored recipe on the paper's activation file and seed-42
  calibration half, i.e. the exact axis under question. It is applied to
  this experiment's reference-run activations, so the prompt is the paper's
  prompt. The axis is rescaled to fractions of separation with m_face and
  m_object from the paper's calibration greyscale upright images. The
  confirmatory layer is 13.

## Inference

- Bootstrap with 2,000 draws:
  - faces are resampled by image, jointly across all face pairs, because the
    same faces appear in each;
  - objects are resampled by image within category;
  - all conditions and runs of a source move together.
- p-values are two-sided bootstrap p-values, reported as p < 1/2000, never 0.
- Smallest effect of interest, behaviour: 0.25 log-odds, as in tier 2. A null
  claim needs the 90% CI inside ±0.25.
- Smallest effect of interest, representation: a quarter of the reference
  representational FIE at layer 13, in fractions of separation. Its point
  estimate is fixed as the margin once the reference run is in, before any
  face-pair representational result is computed. A null claim needs the 90%
  CI inside ±margin.
- Ratio R = S / reference FIE: Mooney, behaviour, with the same faces and
  the reference run's objects from the four categories. Its CI comes from
  the same bootstrap. R_rep is defined the same way for representations.
- Confirmatory family, Holm-corrected at α = .05: H1 and H3.

## Manipulation check

A face pair enters S only if upright Mooney accuracy (P(correct) > 0.5) is
at least 0.6 for both faces and the partner in that pair. A failing pair is
reported but excluded. If fewer than two face pairs pass, H1 is
"unsupported: task too hard", and greyscale-only results are reported.
The same check applies to the object pairs. If neither object pair passes,
H2 is "unsupported", because near-floor object costs would make it pass
trivially.

Answer mass (the six tokens' share of next-token probability) is reported per
pair and condition. Any cell below 0.3 is flagged.

## Hypotheses

- **H1 (confirmatory, behaviour).** The Mooney S > 0.
- **H2 (secondary).** The Mooney face cost (mean over face pairs) exceeds the
  mean Mooney object cost in the object pairs.
- **H3 (confirmatory, representation).** The Mooney representational FIE at
  layer 13, averaged over face pairs that pass the check, is > 0.
- **H4 (secondary).** The same quantity in SigLIP block 27 is > 0. This is
  the prompt-free version.
- **H5 (secondary).** Mooney amplification: S(Mooney) − S(greyscale) > 0,
  and the same for the representational FIE.

Also reported:
- S and the representational FIE per pair;
- greyscale results;
- S as a ratio of the reference FIE, with a CI;
- drift towards the partner;
- order effects;
- results with the paper's images dropped.

## Interpretation (fixed now)

These readings are applied to S'. They are applied to S only if no pair is
flagged as a fallback.

- **H1 holds and the lower 90% CI of R is ≥ 0.5:** the behavioural FIE is
  not mainly a product of the asymmetric question. The paper keeps its claim
  and adds this result.
- **H1 holds and the upper 90% CI of R is < 0.5:** the asymmetric question
  inflates the effect, though a face-specific part remains. The paper
  reports both and qualifies the size.
- **H1 holds and the CI of R straddles 0.5:** a face-specific effect is
  present, but its size relative to the paper's task is undetermined. R's
  point estimate is reported.
- **S' is equivalent to zero:** the paper's behavioural FIE is attributed to
  the task format. The behavioural claims are reframed accordingly.
- **Anything else:** inconclusive, reported as such.
- **Any pair flagged as fallback** (C_X < 0) is reported as evidence that a
  two-way prompt can itself create a default. If most pairs are flagged, the
  symmetric task has not removed the default, and H1 is reported as
  inconclusive whatever S' is.
- **H3:** the same reading for the representational FIE, with R_rep and the
  representational margin. The fallback flag uses the partner's
  representational cost.
  - If H3 holds and H1 fails, the paper's framing shifts to "inverted faces
    are encoded as less face-like even when behaviour shows no
    face-specific cost".
  - If H3 fails, the representational FIE claim needs the same
    qualification as the behavioural one.

## Known limitations

- Four partner categories, one model, one prompt template per pair.
- Faces (FFHQ) and objects (Dollar Street) come from different datasets.
- Partner categories were chosen for having a canonical upright, using AI
  ratings, not human ratings. Tier 2 found no inversion cost for such
  categories under the asymmetric task, which is exactly what this
  experiment reinterprets.
- A face–X prompt names the partner, so the representations are conditioned
  on a different question than the paper's. SigLIP (H4) and the reference
  run cover this.

## Implementation notes (left to the builder)

- Code and outputs go in a new folder, `followups/symmetric_task/`, which
  imports `reviewer_checks/run_paligemma.py` (`load`) and generalises its
  scoring to arbitrary answer-token sets, following
  `reviewer_checks/tier3/run_prompts.py`.
- Resume from checkpoints as in `tier2/run_behaviour.py`.
- Run the sanity check before the main run: the reference prompt on 20 paper
  images must reproduce the stored P(face) (r > 0.999).
- The `numpy<2` pin must hold, because `opencv-python-headless` upgrades it
  otherwise.
