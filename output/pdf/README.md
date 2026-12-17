# All-layer representational inversion figures

Run `python 12_plot_representational_fie.py` from the project root. Source
contrasts can be refreshed with
`python experiment_results/representational_metric_comparison/recompute.py`.

## Main figure: category costs and face-cost amplification

`representational_fie_all_layers.pdf` is a four-panel hybrid figure:

- A and B: category-specific costs for greyscale and Mooney stimuli. Solid
  lines denote faces; dashed lines denote objects.
- C: face costs from A and B on a common axis.
- D: Mooney-minus-greyscale face cost, paired within source image. Filled
  markers indicate two-sided one-sample t tests surviving Bonferroni correction
  across 19 stages. Positive effects indicate amplification; negative effects
  indicate attenuation.

Panels C and D concern faces only and are not the FIE. The representational
FIE is face cost - object cost, visible in A and B as the gap between the face
and object curves and plotted in the companion figure. All 19 stages are shown;
no peak is selected. The figure is 17.8 cm
wide and 14.4 cm high, with embedded PDF fonts, editable SVG and 600-dpi PNG
versions. The manuscript caption is `representational_fie_caption.tex`.

The width follows the PNAS research-report template's two-column figure format:
https://www.overleaf.com/latex/templates/template-for-preparing-your-research-report-submission-to-pnas-using-overleaf-2025/whbdryzwztnd

## Supplementary category costs

Run `python 11_generate_tables.py` to generate
`experiment_results/tables/representational_category_costs.tex` and its full-
precision CSV companion. The LaTeX table spans both columns (`table*`) and
requires `booktabs`. It reports greyscale and Mooney costs for faces and
objects at all stages, with pointwise 95% confidence intervals.

Face cost = face upright projection minus face inverted projection.
Object cost = object inverted projection minus object upright projection.
With these signs, the representational FIE = face cost - object cost. Costs
do not measure object identity information; they describe changes along the
face axis.

## Companion figure: representational FIE

`representational_fie_metric_comparison.pdf` shows the FIE for greyscale and
Mooney stimuli (A) and its Mooney amplification (B), with filled markers for
Welch tests surviving Bonferroni correction. Its SVG and PNG versions and text
caption are included. Separation loss (face cost + object cost) is still saved
in `contrasts.csv` but is no longer plotted.

## Scrambled control

`scrambled_control_all_layers.pdf` uses tile-shuffled versions of the same
held-out images, projected onto the axis defined from unscrambled calibration
images. A and B show category-specific costs for scrambled greyscale and
Mooney stimuli; C and D compare the FIE for intact (solid) and scrambled
(dashed) stimuli, with filled squares where the scrambled FIE survives
Bonferroni correction across 19 stages. The manuscript caption is
`scrambled_control_caption.tex`.

## Steering summary

Run `python 13_plot_steering.py` to produce `steering_summary.pdf` from the
saved results of `08_activation_steering.py` (no GPU needed). A and B show the
change in P(face) when each stage is steered at 1x the calibration face-object
separation (faces towards objects, objects towards faces; upright and inverted
greyscale stimuli). C and D show P(face) against steering magnitude at layer 7
for greyscale and Mooney stimuli. The manuscript caption is
`steering_summary_caption.tex`. Only the layer sweep, the layer-7 alpha sweep
and the propagation results use the calibration-half face direction; the other
saved alpha sweeps predate the split and are not used.

## Statistical interpretation

Shading is pointwise, unadjusted 95% confidence intervals (one-sample t intervals
throughout the main figure; Welch intervals in the companion), not simultaneous
confidence bands. Exclusion of zero is not equivalent to the Bonferroni criterion
shown by filled markers in main panel D. The same 500 held-out source images
are used at each stage. Input is stage 0, before the 18 language-model layers.
Paired source-image differences are computed before comparing categories.

Each stage uses its own calibration projection SD. Within-stage comparisons
share a common scale; cross-stage heights are standardised relative to that
stage's reference distribution, not absolute changes on one raw scale.
Separation here is a difference between category means, not a direct measure of
classification accuracy or full-distribution overlap.

Source and script hashes, dimensions, plotting-library version and significance
conventions are in `representational_fie_figure_provenance.json`.
