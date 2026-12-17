# Face inversion effects in a vision–language model

This repository contains the experiments and analyses for *Face inversion effects in a vision–language model*. We asked PaliGemma-3B to distinguish faces from objects, detect individual categories, and respond to images after we changed their internal representations.

## Check the results from a fresh checkout

From the repository root, run the following command with Python 3.10 or later. It uses only the standard library and reads the saved data without changing them. No GPU, model weights, photographs or activation archives are needed.

```sh
python verify_paper.py
```

The check compares archived inputs with their recorded SHA-256 hashes, reports any LF/CRLF conversions separately, and recomputes selected point estimates from individual responses. It exits with an error on a mismatch. The [full guide](REPRODUCING.md) explains how to rerun inference, reproduce the statistical tests and trace the figures to their inputs.

| Check | Expected result |
|---|---:|
| Greyscale face inversion effect, intact images | 0.456 log-odds |
| Mooney face inversion effect, intact images | 1.213 log-odds |
| Reduction in the difference between these effects after scrambling | 0.836 log-odds |
| Mooney detection effect relative to the mean of cars, houses and TVs | 0.749 log-odds |
| Change in mean P(face) for faces steered one unit towards objects at stage 7 | −0.248 |
| Face responses with image access through layer 7 | 200/200 face presentations and 28/200 object presentations |

## What the experiments show

Inversion impaired categorisation disproportionately for Mooney faces. This effect survived changes in image size and position. The smaller greyscale effect depended on the stimulus set. Scrambling reduced the effect more for Mooney images than for greyscale photographs.

The detection experiment asked the same yes/no question about each category in turn. The inversion cost for Mooney faces exceeded the average cost for the comparison categories. Mooney cars also showed a large cost. Chairs failed the prespecified upright Mooney detection check and remained in the non-target pool.

A single direction at each processing stage distinguished faces from objects with a mean cross-validated accuracy of 95.6%, compared with 97.6% for a full linear classifier. Steering along this direction could change the model's answer. At stage 7 the displacement caused by inversion accounted for only part of the difference in steering required to change its answer.

## Measures and samples

- **Categorisation.** For each source image the inversion cost is the upright minus inverted probability of the correct answer, or the corresponding difference in log-odds. The face inversion effect (FIE) is the mean face cost minus the mean object cost. Amplification is the Mooney FIE minus the greyscale FIE.
- **Representations.** The upright greyscale calibration means define 0 for objects and 1 for faces. The cost for faces is the fall in axis position on inversion. For objects it is the rise. The paper compares these two costs by subtraction. Their sum measures loss of separation, a separate quantity reported in some earlier analyses. The difference between the Mooney and greyscale representational FIEs changes sign across stages.
- **Sampling.** The main experiment used 1,000 source images. Each half contained 251 faces and 249 objects. All versions of a source image stayed together. The eight unwarped versions crossed greyscale or Mooney, upright or inverted, and intact or scrambled. The five-fold decoding comparison used all 4,000 intact, unwarped images and refitted the axis within each training fold.
- **Detection.** The detection task used 500 source images under five prompts in four conditions. The [design](docs/analysis-plans/2026-12-04-detection-task-design.md) and [hash record](followups/detection_task/FROZEN.txt) distinguish the planned tests from subsequent analyses.

## Where to look

| Question | Saved evidence | Analysis |
|---|---|---|
| What changed with inversion, de-alignment or scrambling? | [Paper tables](experiment_results/tables/) | [Table generator](11_generate_tables.py), [scrambling interaction](followups/scrambling_interaction.py) |
| What changed with the comparison categories? | [Detection results](followups/detection_task/outputs/results.txt) | [Detection analysis](followups/detection_task/det_analyse.py) |
| When did image information matter for the response? | [Steering and knockout data](experiment_results/holistic_analysis/) | [Interventions](08_activation_steering.py) |
| How far did a face have to move to change the answer? | [Crossing points](followups/steering_shift/crossings.csv) | [Steering analysis](followups/steering_shift/shift_analysis.py) |

The working repository also contains exploratory experiments and earlier versions of the analysis. The [reproduction guide](REPRODUCING.md) identifies which outputs accompany this paper. The manuscript is maintained separately on Overleaf.

## Licence

The [MIT licence](LICENSE) covers the original code in this repository. It does not grant rights to the source photographs, derived stimuli, model weights or third-party software.

## Data access

The source photographs come from [Flickr-Faces-HQ](https://github.com/NVlabs/ffhq-dataset) and [Dollar Street](https://www.gapminder.org/dollar-street/). Consult the original sources for attribution and reuse terms. The full stimulus collection, model weights and large activation archives are outside Git. For stimulus identifiers, derived data or questions about reproducing the analyses, contact [Jonathan Prunty](mailto:jep84@cam.ac.uk).
