# Public BM4D rounding estimate

This rule applies only to the standalone estimate. Automatic filtering uses
its own noise profile. The profile level reported by the run may differ.

## Support

Use the following tests on the input in working precision. If any fails,
keep the ordinary estimate. No reference volume or supplied blur is available.

1. Require integer samples in [0, 255] with at least 16 distinct levels
   outside the plateaus. An anchor is a level occupying at least eight
   constant disjoint 4 × 4 × 4 cubes on the grid starting at the origin.
   Require at least two anchors. Incomplete cubes supply no anchors.
2. For each axial line, consider consecutive anchor samples whose levels
   differ by at least 32. Keep monotone crossings, including ties.
   Let C be the endpoint contrast and D the largest adjacent change along
   the crossing. Require at least 32 crossings. The effective width is
   the smallest C / (√(2π) D) across them. Require **1.2 to 1.8 voxels**
   inclusive. A Gaussian step has peak derivative C / (√(2π) σ).
   The steepest observed crossing reduces broadening by obliquity.
   The observed width can differ from the generating σ.
3. Reject any anchor with both positive and negative isolated deviations.
   Count a deviation when both immediate neighbors equal that anchor along
   at least two axes, using in-bounds neighbor pairs only. Also reject
   an interior voxel differing from six equal face neighbors.
4. Reject local excess fine-scale variation anywhere, including interiors
   that have no anchor. Take the alternating sum over each adjacent
   2 × 2 × 2 cube (first difference along each of the three axes).
   Reject an absolute sum above 6 or a mean squared sum divided by 8 above
   0.20 within any 8 × 8 × 8 window. Use windows at stride 8 from the origin
   plus a final window flush with each far face. Require all dimensions ≥8.
   The division normalizes the energy for independent errors. Uniform
   unit-step rounding has variance 1/12. This screen allows variation in
   rounding phase and residual curvature. It cannot identify noise erased
   by rounding.

## Estimate

Count each non-anchor voxel and each of its in-bounds face neighbors once.
For union size T and volume size N return √(T / (12 N)) in input units.
The model assigns the variance of unit-step rounding to the transition
and its one-voxel shell, with zero variance elsewhere.

## Accuracy check

For each supported rounding-only development volume require relative error
at most **10%** against the whole-volume population SD of rounded minus
clean input and strictly smaller absolute error than the ordinary estimate.
Require support for the 64³ rounded four-level phantom at Gaussian σ = 1.5.
Check σ = 0, 0.3, 0.45, 0.6, 0.75, 1, 1.25, 1.5, 1.75, 2, 3, 4 and 5.
Require the ordinary estimate outside the effective width interval.

Require rejection of the three-level sphere with core noise SD 2 and
of the rounded σ = 1.5 phantom with independent Gaussian noise of SD 0.35
and 2 added before rounding inside a centered 16³ cube (NumPy default
generator, seed 91423). Apply every check in float32 and float64. Retain
all existing release checks and limits.
