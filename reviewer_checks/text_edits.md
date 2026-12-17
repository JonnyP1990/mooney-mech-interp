# Proposed revisions to the draft

These revisions follow from `REPORT.md` (tiers 0 to 4). For each section the
current claim is summarised, then replacement or additional text is given.
Numbers come from `reviewer_checks/outputs/`. New supplementary material is
listed at the end.

## Title

Current: *Face expertise in a Vision Language Model*

Proposed: *Face inversion effects in vision–language models*

Inversion disproportionately impairs the categorisation of Mooney faces and
the detection of Thatcherised faces in two models (tiers 2 to 4). It also
impairs identity matching of faces, but it impairs matching of cars more, so
the effect that in people is most closely tied to face expertise is not
specific to faces in these models. "Face expertise" therefore claims more
than the data show, although the Introduction and Discussion can keep it as
motivation. The plural reflects the Qwen replication; if the paper keeps
PaliGemma as the only main model, *a vision–language model* with Qwen in a
replication section also works.

## Abstract (currently empty)

Human face perception shows a disproportionate cost of inversion that is
larger for two-tone Mooney faces and is reduced by scrambling. We tested for
these effects in PaliGemma-3B, a vision–language model, using face/object
categorisation, and ran preregistered follow-up experiments with new images,
alternative prompts and a second model, Qwen2.5-VL-7B. Inversion impaired
the categorisation of Mooney faces more than that of objects, including
objects with a canonical upright orientation, and scrambling substantially
reduced this effect. The effect remained when a pixel template barely
distinguished faces from objects. Both models detected Thatcherised faces
much better upright than inverted, and this cost exceeded that for the
same manipulation applied to objects, but it exceeded the cost for a blur
control only in PaliGemma.
Inversion also impaired same/different matching of faces in both models, but
it impaired matching of cars more. Degrading greyscale faces increased their
inversion cost in PaliGemma but not in Qwen. In PaliGemma, restoring the
displacement that inversion produced along a face–object direction recovered
13 to 25% of the lost face–object separation. Face-selective inversion
effects in these models therefore depend on the task, appearing in
categorisation and in Thatcher detection but not in identity matching.

## Introduction

- Final paragraph: replace "a representative vision–language model" with
  "a vision–language model".
- Replace the closing summary with: "We identify a direction in the model's
  activation space that separates faces from objects and show that the model
  exhibits a face inversion effect for Mooney stimuli in its responses and
  in its representations. The behavioural effect survives de-alignment of
  the stimuli and is substantially reduced by scrambling, which is consistent
  with sensitivity to the configuration of the face. Shifting
  representations along the face direction changes the model's responses,
  although restoring the displacement produced by inversion recovers only a
  minority of its behavioural cost."

## Results, "The behavioural face inversion effect"

Keep the greyscale and Mooney results, then add:

"Inversion also lowered P(correct) for greyscale objects (0.25 log-odds), so
a measure of the loss of separation between faces and objects (face cost
plus object cost) gives a larger greyscale effect (0.95 log-odds) and a
smaller Mooney amplification (0.22 log-odds, p = .02) than the FIE. The
amplification of the face cost alone was 0.49 log-odds."

## Results, new subsection: "De-aligned stimuli"

Place after the scrambling subsection.

"The faces in our stimulus set were aligned and centred, whereas the objects
were not. A face–object axis computed from raw pixels in the same way as
from the model's activations showed an inversion cost for faces but not for
objects, a larger cost for Mooney faces and a reduction of that cost by
scrambling (Table S1), so these signatures could arise from the alignment of
the faces alone. We therefore repeated the experiment with de-aligned
stimuli, in which every greyscale image was shrunk to a random 45 to 80% of
its size and placed at a random position on a uniform background of its own
mean luminance before the Mooney transformation and inversion. On these
images the pixel axis separated faces from objects much less well
(d = 0.51, against 1.44 for the original stimuli), inversion moved faces
only 3% (greyscale) and 1% (Mooney) of the distance towards objects, and
the pixel-level Mooney FIE was not significant.

The model categorised de-aligned greyscale images without error, and
inversion lowered P(correct) by similar amounts for faces and objects, so
there was no greyscale FIE (Δ = 0.003, p = .53; 0.03 log-odds, p = .70),
although inversion still had a cost common to both categories (0.70
log-odds loss of separation). Because accuracy was at ceiling, this null does
not show that greyscale faces escape the inversion effect, and we test it at
matched difficulty below. For Mooney images the FIE
remained and was larger than for the original stimuli (Δ = 0.167, 1.09
log-odds, p < .001). Accuracy for Mooney faces fell from 85% upright to 65%
inverted, while accuracy for Mooney objects was 90% and 92%. Along the face
axis, fitted to de-aligned calibration images, inversion displaced
de-aligned faces by 6 to 22% (greyscale) and 7 to 17% (Mooney) of the
distance between upright faces and objects, and the representational FIE was significant at every stage for
both image types. No positive Mooney amplification of the representational
FIE survived correction, and the contrast was significantly negative at
stages 0, 11, 12 and 18.

De-alignment changes several properties at once. Shrinking changes
resolution and the number of patches a face occupies, the uniform
background changes clutter and boundaries, and thresholding the whole
composite can change which features survive in the Mooney image.
Separate controls for translation, scale and background would be needed to
attribute these results to the removal of alignment alone."

## Results, new subsection: "A preregistered replication: difficulty and canonical orientation"

Place after "De-aligned stimuli".

"We tested two explanations of the Mooney result in a preregistered
experiment with 1,460 new source images, all de-aligned as above, using an
in-place 180° rotation that kept the position of each image on the canvas.
The analysis plan, including the measures, the matched difficulty level and
the decision rules, was fixed before data collection (Supplementary Methods).
Because inversion can shift P(face) for every image, the primary measure was
the loss of face–object separation, the face cost plus the object cost, in
log-odds of P(correct).

The first explanation is that the greyscale FIE was absent only because
greyscale images were classified without error. We added Gaussian pixel
noise to greyscale images, at a level chosen on calibration images to match
the upright detection accuracy of Mooney faces (noise s.d. 90 on a 0–255
scale). Inversion then reduced the accuracy for faces from 90% to 65%, while
the accuracy for objects remained at 95%. The separation loss increased from
0.73 log-odds for undegraded greyscale images to 1.68 (difference 0.95, 95%
CI [0.74, 1.16], p < .001 after Holm correction). In an exploratory analysis,
the greyscale FIE was 0.01 log-odds (95% CI [−0.13, 0.15]) without noise and
1.37 ([1.19, 1.53]) with it. Reduced contrast and blur gave the same pattern,
with the largest effects at intermediate levels of degradation (Table S7).
Undegraded greyscale images, then, lose a similar amount of confidence for
faces and objects under inversion, but faces are affected disproportionately
once they are hard to detect, as with Mooney faces. This increase in the
separation loss did not replicate in a second model (see "Thatcher, identity
matching and a second model"), although the FIE increased with moderate
degradation in both models.

The second explanation is that the model is sensitive to inversion for any
category that is usually seen upright. We compared Mooney faces with objects
from 20 categories with a canonical upright orientation, such as cars, sofas
and houses, and 13 categories without one, such as cutlery and rugs. The
inversion cost was 0.82 log-odds for faces, 0.09 for mono-oriented objects
and 0.08 for poly-oriented objects. The preregistered contrast was 0.88
(95% CI [0.56, 1.24], p < .001 after Holm correction), and it was 0.86
([0.53, 1.22]) after matching faces and mono-oriented objects on upright
accuracy. The costs for mono-oriented and poly-oriented objects did not
differ (0.02, [−0.17, 0.20]), however, so the model was not sensitive to the
canonical orientation of these objects, and they do not test whether a
general orientation sensitivity would produce a cost as large as that for
faces. A pixel-level classifier showed neither effect, although it was too
weak to rule out a low-level explanation on its own."

## Results, new subsection: "Thatcher, identity matching and a second model"

Place after "A preregistered replication: difficulty and canonical
orientation". The plans were preregistered as for tier 2
(`tier3/PREDICTIONS.md`, `tier4/PREDICTIONS.md`).

"Categorisation tests whether a face is detected, which in people is
relatively robust to inversion for photographs. We therefore tested two
effects that in people are associated with the processing of individual
faces, and repeated the main analyses in a second model,
Qwen2.5-VL-7B-Instruct.

In the Thatcher illusion, the eyes and mouth of an upright face are rotated
by 180°, which looks grotesque upright and much less so inverted. We
Thatcherised 400 new faces, placing the eye and mouth regions from facial
landmarks and excluding faces with glasses, occlusions or turned heads. Each
model saw the normal and Thatcherised versions of a face side by side and was
asked which was altered, and, separately, saw each version alone and was
asked whether the face was distorted. We scored, for each face, whether the
model rated the Thatcherised version as more altered than the normal one.
Upright, PaliGemma did so for 99.5% of faces and Qwen for 96%. Inverted,
these fell to 38% and 60% (inversion cost 0.61, 95% CI [0.56, 0.66], and
0.36, [0.30, 0.41]), with similar costs in the single-image format. As a
control, we blurred the same regions, at a strength calibrated on separate
faces to match the upright Thatcher accuracy in each model. In PaliGemma
the Thatcher cost exceeded the blur cost in both formats (by 0.29, [0.23,
0.35], side by side, and 0.17, [0.10, 0.23], single image), although both
manipulations were detected almost perfectly upright, so the match holds
for accuracy but not necessarily for difficulty. In Qwen the blur cost was
larger than the Thatcher cost in both formats (by 0.18, [0.10, 0.25], and
0.25, [0.18, 0.31]), including the single-image format, where upright
accuracy was matched (0.99 for both). The same rotation applied to the
corresponding regions of 200 objects lost much less under inversion (cost
0.09 in both models) than faces did (difference 0.52, [0.44, 0.60], and
0.27, [0.17, 0.36]), although the objects were harder upright (0.85 to
0.89). An earlier version of this experiment, with regions at fixed
positions and a less strict screen, gave the same pattern for faces and
objects and a small Thatcher advantage over the blur in both models
(Supplementary Table S8). In PaliGemma, the distance between the
representations of normal and Thatcherised faces in that experiment was 2.7
to 3.6 times larger upright than inverted from the output of the vision
encoder onwards, whereas for the blur control it was similar in both
orientations.

To test identity processing, we showed two photographs side by side and asked
whether they showed the same person (1,000 LFW pairs), the same car model
(1,000 Stanford Cars pairs) or the same kind of texture (940 DTD pairs).
Both models matched faces and cars with similar accuracy upright (AUC 0.94
to 0.96). Inverting both photographs reduced the AUC for faces by 0.18 in
PaliGemma and 0.32 in Qwen, and for cars by 0.34 and 0.40, while it did not
affect textures. The inversion cost was larger for cars than for faces in
both models (difference 0.16, 95% CI [0.12, 0.21], and 0.08, [0.03, 0.13]).
The identity inversion cost is therefore not specific to faces in these
models.

The categorisation results did not depend on the wording of the question.
With three alternative prompts, the noise-matched separation loss and the
difference between the Mooney face and mono-oriented object costs were
positive in every case, with magnitudes that varied by a factor of up to
2.3. In Qwen, which passed a preregistered competence check on upright
Mooney images (balanced accuracy 0.80), Mooney faces again lost more than
mono-oriented objects under inversion (contrast 0.97, 95% CI [0.52, 1.43]).
The effect of degradation was different, however. Qwen's separation loss
was 4.37 log-odds for undegraded greyscale images, against 1.47 at the noise
level matched for PaliGemma, so the preregistered prediction failed. At that
level Qwen detected 98% of upright faces and called 58% of objects faces,
so it was not matched in difficulty for Qwen. The FIE, the face cost minus
the object cost, rose from 0.90 for greyscale to between 1.19 and 2.77 at
intermediate levels of noise, contrast reduction and blur, as in PaliGemma.
Moderate degradation therefore increased the face-selective part of the
inversion cost in both models, but it increased the total loss of
face–object separation only in PaliGemma."

## Results, "Is the face inversion effect reflected in the model's internal representations?"

- Replace the Mooney amplification paragraph with: "Amplification of the
  representational FIE for Mooney faces varied in sign across stages (Table
  A4). After Bonferroni correction it was positive at stages 4, 6, 7, 15 and
  16 and negative at stages 0, 11 and 12. Its sign also depended on the
  linear space in which the axis was fitted, since at the output of the
  vision encoder, one linear map before stage 0, amplification was positive
  (Table S3), and for de-aligned stimuli it was negative or absent at every
  stage. We therefore do not
  treat the representational amplification as a reliable result."
- Add at the end: "The representational FIE was already present in the
  vision encoder. It was absent at the patch embeddings, which contain no
  information about layout once pooled, was clear by encoder block 9 for
  greyscale images and by block 18 for Mooney images, and was 11 to 15% of
  the face–object distance at the encoder output (Table S3)."
- Add: "A pixel-level axis also showed these signatures on the original
  stimuli (Table S1), but the model's per-image inversion costs were
  unrelated to those of the pixel axis (regression slopes between −0.02 and
  0.03), and the representational FIE remained when the stimuli were
  de-aligned."

## Results, scrambling

- Behaviour, after "around half the size of the effect for intact stimuli":
  "Because inversion also lowered P(correct) for greyscale objects, scrambling
  reduced the loss of face–object separation for greyscale stimuli only from
  0.053 to 0.045, whereas it reduced it for Mooney stimuli from 0.118 to
  0.035."
- Add: "Because thresholding a scrambled greyscale image changes the local
  content of each tile, we also scrambled the finished Mooney images with the
  same tile permutations. Both procedures substantially reduced the Mooney
  FIE (0.044 and 0.023, against 0.141 for intact images), and the difference
  between them was not significant (p = .08)."

## Results, steering

- After the Table A9 contrasts: "Because P(face) saturates near its
  extremes, we repeated these contrasts on the log-odds scale. For greyscale
  faces the effect of inversion on steering persisted (0.94 log-odds at 1×,
  95% CI [0.78, 1.11]), and it remained among upright and inverted faces
  with overlapping starting projections (2.23 against 1.34 log-odds,
  p < .001), and it was 0.66 log-odds after controlling for both the starting
  projection and the starting log-odds in a regression. For Mooney faces the
  contrast reversed on the log-odds scale (−0.22 [−0.38, −0.05])."
- Change "Steering thus reproduces the face inversion effect" to "For
  greyscale faces, steering thus had a larger effect on inverted than on
  upright faces".

## Results, new subsection: "How much of the inversion cost is carried by the face axis?"

"Steering shows that displacements along the face axis can change the
model's responses, but the displacement used (1× at stage 7) was 10 to 13
times larger than the displacement produced by inversion. To test whether
inversion impairs categorisation through this axis, we patched inverted
images at one stage at a time, using 100 faces and 99 objects not used in the
steering or attention knockout experiments. In the main patch, the
face-axis component of each image token was set to that of the upright
image's token showing the same content (row r of the inverted token grid
corresponds to row 15 − r of the upright grid), leaving the rest of each
token unchanged. Because this patch sometimes made objects more face-like,
we measured recovery as the fraction of the inversion-induced loss of
face–object separation, in log-odds, that the patch restored, which cancels
any shift common to both categories.

Restoring the face-axis component recovered 16 to 19% of the lost separation
at greyscale stages 0 to 5 and 13 to 25% at Mooney stages 0 to 9 (Table S4).
For greyscale stimuli recovery disappeared at stage 7 and reversed at stage
9. The same per-token amounts along a random orthogonal direction restored
nothing (at most 0.03), and assigning the upright values to tokens at the
same grid position, without the reflection, restored less (by 0.14 to 0.33
for greyscale stimuli and 0.03 to 0.08 for Mooney stimuli). Shifting all
tokens by the same amount restored 4 to 15%. Replacing every image token
with the upright image's restored all of the lost separation up to stage 7,
60 to 73% at stage 9 and 23 to 30% at stage 13, so the inversion cost was
carried by the image tokens until stage 7 and had largely passed to the text
tokens by stage 13. The face axis therefore accounts for a reliable minority
of the inversion cost while that cost is still carried by the image tokens.
Because the patch changes one component and keeps the rest of each token,
it can break natural correlations between features, so these fractions
describe this intervention rather than a unique mediated share."

## Discussion

- Replace "These behavioural effects could be traced to an identifiable
  internal representation" and the sentences that follow with: "Inversion
  displaced faces, but not objects, along a single direction that separated
  faces from objects almost as well as a linear probe. This displacement was
  present from the output of the vision encoder onwards, and it remained when
  the stimuli were de-aligned so that a pixel-level axis showed no such
  effect. Shifting representations along this direction changed the model's
  responses, and restoring each image token's position along it recovered
  13 to 25% of the face–object separation lost to inversion, while the image
  tokens still carried the inversion cost. The direction is therefore a
  partial account of how inversion affects the model, and most of the cost
  was not recovered by restoring this direction alone."
- Replace the timing sentence ("by around layer 10") with: "the text tokens
  had acquired enough information to categorise every face correctly once
  attention was left intact up to layer 7 (Table A10), although blocking
  attention from later layers still changed the model's confidence."
- Add a paragraph on greyscale and Mooney stimuli: "For undegraded greyscale
  stimuli the model detected faces and objects without error in both
  orientations, as people do, and inversion reduced its confidence by similar
  amounts for both categories. When greyscale faces were made as hard to
  detect as Mooney faces, inversion impaired them, and not objects, by at
  least as much as it impaired Mooney faces. In Qwen, inversion reduced the
  confidence for undegraded greyscale images much more than in PaliGemma,
  without any errors, and degradation did not increase the loss of
  face–object separation, so the relation between difficulty and the size of
  the inversion effect differs between models. Similarly, people readily
  detect inverted photographs of faces as faces but often fail to see a face
  in an inverted Mooney image [references needed], and their inversion effect
  for photographs appears mainly in recognising individual faces, which we
  tested only with same/different matching (below). The behavioural
  effect for Mooney faces was substantially reduced by scrambling, whereas
  the steering contrast for Mooney faces reversed on the log-odds scale."
- Add to the limitations: "The objects with a canonical orientation did not
  show an inversion cost themselves, so our data do not show that faces lose
  more than objects to which the model is orientation-sensitive. The
  orientation groups were defined by ratings from two language models rather
  than human raters, and faces and objects came from different datasets."
- Add a paragraph on the Thatcher and identity results: "In people, the
  inversion effects most closely tied to face expertise concern individual
  faces. Both models detected Thatcherised features much better in upright
  faces, as people do, and this orientation dependence appeared in
  PaliGemma's representations from the vision encoder onwards. For identity
  matching, the models were impaired by inversion, but more for cars than
  for faces, whereas in people the inversion effect is usually larger for
  faces than for other categories, although car experts can show inversion
  effects for cars [references needed]. We did not vary canonical orientation independently of
  category, and the three matching tasks differ in what counts as the same,
  so these data do not show why cars were affected more."
- Add to the limitations: "The Thatcher result does not by itself show
  configural processing. Its specificity relative to a blur control differed
  between the models, PaliGemma was near ceiling upright, and the object
  control was harder upright than the faces, so the Thatcher effect is not
  shown to be specific to faces or to the rotation of features. Inverted,
  PaliGemma tended to choose the normal face as altered, which would follow
  if it judged the orientation of individual features, since these are
  upright in an inverted Thatcherised face. The Qwen replication used
  the degradation level matched for PaliGemma."
- Add to the limitations: "Representational signatures of holistic
  processing can be produced by the stimuli. A face–object axis in pixel
  space showed all of them for aligned faces, so representational results of
  this kind should be compared with a pixel-level baseline. Neither
  scrambling nor de-alignment isolates configuration, since each changes
  other properties of the image, so these results are consistent with
  configural processing without uniquely identifying it."
- Remove "our results suggest that it originates in the vision encoder,
  which we did not examine", since the encoder is now examined.

## Methods

- Behavioural responses: "The six answer tokens are single tokens in the
  model's vocabulary and together received a median of 0.65 to 0.73 of the
  next-token probability in every condition (minimum 0.31). The most probable
  other tokens were 'yes', 'neither' and 'FACE' preceded by a space."
- Inversion: "Inverted stimuli were produced by reflecting each image about
  its horizontal midline, which is equivalent to a 180° rotation followed by
  a left–right mirror reversal. Rotating the analysis images by 180° instead
  gave the same behavioural and representational results (Table S2)."
- Qwen2.5-VL-7B-Instruct: "Images were given to Qwen at 256×256 pixels
  (min_pixels = max_pixels) in a chat turn before the question, in half
  precision with SDPA attention, and ' Answer with one word.' was appended to
  the face/object questions. The answer tokens received 0.99 to 1.00 of the
  next-token probability."
- Add a paragraph on the de-aligned stimuli, the Mooney-first scrambling,
  the pixel baseline, the encoder measurements and the restoration
  experiment, following `REPORT.md`. Note that these experiments were run
  with the same model and code on an Apple M5 Pro (MPS backend, half
  precision), which reproduced the original P(face) values (r = 0.99998)
  and representational FIEs (within 0.002).

## New supplementary material

- Table S8 and Supplementary Methods: Thatcher, identity, prompt and Qwen
  experiments, with the frozen plans (`tier3/PREDICTIONS.md`,
  `tier4/PREDICTIONS.md`, `tier4/FROZEN.txt`), the tier-4 Thatcher tests and
  calibration (`tier4/outputs/tier4_*.csv`, `tier4/calibration_*.json`), all tier-3 tests
  (`tier3/outputs/tier3_paligemma.csv`, `tier3/outputs/tier3_qwen.csv`), the
  exploratory direct contrasts (`tier3/outputs/tier3_extra.csv`) and the
  representational distances (`tier3/outputs/tier3_thatcher_representation.csv`).

- Table S1: pixel-level, random-network and pretrained-SigLIP baselines
  (`outputs/feature_baselines.txt`).
- Table S2: rotation against reflection (`outputs/tier1_rotation_*.csv`).
- Table S3: inversion effects in PaliGemma's vision encoder
  (`outputs/tier1_encoder.csv`).
- Table S4: restoration experiments (`outputs/mediation_category_specific.csv`,
  `outputs/mediation_intervention_contrasts.csv`, `outputs/mediation_summary.csv`).
- Table S5: de-aligned stimuli, behaviour and representations
  (`outputs/tier1_jitter_*.csv`), with example stimuli.
- Table S7 and Supplementary Methods: the preregistered replication, with
  the frozen plan (`tier2/PREDICTIONS.md`), inversion costs at every
  degradation level (`tier2/outputs/tier2_levels.csv`) and all tests
  (`tier2/outputs/tier2_tests.csv`, `tier2/outputs/tier2_exploratory.csv`).
- Table S6: FIE and separation loss side by side
  (`outputs/behaviour_fie_vs_separation.csv`,
  `outputs/representation_fie_vs_separation.csv`).
