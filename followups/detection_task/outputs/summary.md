# Detection task: qualified verdicts

Written 2026-12-04, after the run and the final code review. This file is not part of the freeze. It restates the
frozen verdicts in `results.txt` with the qualifiers the spec requires; no number differs from `results.txt`.

## Confirmatory

**H1 (Mooney hit-cost FIE): holds**, 0.749 log-odds [0.524, 0.991], 90% CI [0.556, 0.954], p < .001.
Faces exceed the *average* of the passing object categories (car, house, TV), **not every one**: the car hit cost
(1.763 [1.379, 2.132]) is higher than the face hit cost (1.566 [1.396, 1.744]). This follows the spec's sub-rule:
the paper must not say inversion hurts Mooney faces more than every object category.

- Chair failed the manipulation check (upright Mooney AUROC 0.729 < 0.75). With all four objects, the FIE is 0.855
  [0.650, 1.084].

## Secondary

- **H2 (Mooney separation FIE): holds**, 0.827 [0.603, 1.071].
- **H3 (Mooney representational FIE, LM layer 13): holds**, 0.065 [0.036, 0.092] (margin ±0.0411). Faces and cars
  have the same representational hit cost at layer 13 (0.135 vs 0.137); the FIE comes from house, chair and TV.
- SigLIP block 27: inconclusive, 0.026 [−0.002, 0.050].

## Greyscale (descriptive)

The hit-cost FIE is labelled "holds" (0.267 [0.112, 0.420]), but this depends on the object set:

- The label uses the Mooney pass set, which excludes chair. Greyscale chairs are detectable (AUROC 0.903), and their
  hit cost (1.261) exceeds the face cost (1.054). TV (1.368) also exceeds it.
- With all four objects, the FIE is 0.149 [−0.021, 0.310], which would be inconclusive.
- The separation FIE is inconclusive, 0.126 [−0.068, 0.319].
- The representational FIE is reversed at layer 13 (−0.042) and at SigLIP 27 (−0.099).

Read together, these support describing the greyscale FIE as unreliable, as in earlier controls.
