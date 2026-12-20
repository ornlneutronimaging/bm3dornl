# Public BM4D rounding estimate

This rule applies only to the standalone estimate. Automatic filtering uses
its own noise profile. The profile level reported by the run may differ.

## Model

The clean volume is piecewise constant at integer plateau levels, blurred by
a Gaussian of SD σ, then rounded to integers. Rounding adds an error uniform
on a unit step, of variance 1/12, wherever the clean value sweeps across
levels, and nothing inside the plateaus.

## Support

Use the following tests on the input in working precision. If any fails,
keep the ordinary estimate. No reference volume or supplied blur is available.

1. Require integer samples in [0, 255] and all dimensions ≥ 17.
   - [0, 255] is the 8-bit range the model covers.
   - Dimensions of 17 let every axis hold one sixteenth difference of test 7.
2. An anchor is a level occupying at least eight constant disjoint
   4 × 4 × 4 cubes on the grid starting at the origin. Incomplete cubes
   supply no anchors. Require at least two anchors and at least 16 distinct
   levels outside the anchors.
   - Eight cubes separate plateau levels from levels met only in transitions.
   - Two anchors are the plateaus on both sides of a transition.
   - Sixteen transition levels make the rounding phase sweep the unit step.
3. For each axial line, consider consecutive anchor samples whose levels
   differ by at least 32. The first must equal its in-bounds predecessor and
   the last its in-bounds successor. Keep monotone crossings, including ties.
   Let C be the endpoint contrast and D the largest adjacent change along
   the crossing. Require at least 32 crossings. The effective width is
   the smallest C / (√(2π) D) across them. Require **1.1 to 2.5 voxels**
   inclusive.
   - Inside a transition the slope exceeds one level per voxel, so an anchor
     level met there is a single sample, not a plateau run.
   - A Gaussian step has peak derivative C / (√(2π) σ). Along any line the
     clean profile is a Gaussian of SD σ applied to another profile, so a
     single step gives the steepest crossing of a given contrast. The
     steepest crossing removes broadening by obliquity.
   - Contrast 32 keeps the steepest step at five levels or more up to width 2.5.
   - Thirty-two crossings include near-axial ones on curved surfaces.
   - Below 1.1 voxels a 255-level edge leaks more than half the noise
     allowance of test 5 into its energy, so rounding alone can fail it.
   - Above 2.5 voxels the estimate's bias on planar edges of contrast 32
     exceeds 5%, half the accuracy tolerance.
4. Reject any anchor with both positive and negative isolated deviations.
   Count a deviation when both immediate neighbors equal that anchor along
   at least two axes, using in-bounds neighbor pairs only.
   - Rounding a blurred field leaves one-sided tails beside a plateau.
     Deviations on both sides are noise.
   - No single-voxel test applies outside anchors. A smooth extremum near a
     half-integer rounds to one voxel differing from six equal neighbors.
5. Reject excess fine-scale energy over the volume. Take the second
   difference along each of the three axes in turn, the 27-point stencil
   with weights (1, −2, 1) per axis, at every voxel with in-bounds
   neighbors. Let M be the sum of its squares. Let S be the non-anchor
   voxels and their in-bounds face neighbors. The model predicts the sum
   P of each voxel of S times its squared stencil weights over the
   stencils covering it, divided by 12. Reject M above **1.21 P**.
   - The stencil passes under 4% of a 1.25-voxel edge's own energy.
   - Variance beyond 1.21 times the rounding prediction would put the true
     SD more than 10% above the estimate.
   - Rounding alone gives M / P from about 0.8 to 1.05. Shapes centered on
     lattice symmetry points correlate their errors and can exceed 1.2.
   - The test bounds hidden variance in total. It cannot identify noise
     erased by rounding or confined to a small part of the volume.
   - The stencil vanishes on any pattern constant along an axis. Tests 6 and
     7 cover those.
6. Require diverse rounding phases. The signature of a voxel is its level
   with the levels of its six face neighbors in sorted order, taking the
   voxel itself past the volume edge. Let n_s count the voxels of S with
   signature s. Require m = (Σ n_s)² / Σ n_s² of **at least 80**.
   - Voxels with equal clean values share one rounding error. Equal
     signatures stand in for equal clean values, and m counts independent
     errors with their weights.
   - The mean squared error of m independent unit-step errors has relative
     standard error 0.894 / √m, so the SD has 0.447 / √m. Eighty keeps two
     standard errors within 10%.
   - An axis-aligned planar face gives one signature per layer.
7. Reject variation along a single axis. For each axis, let Q_i be the sum
   of the volume over plane i across the axis and T_i the number of voxels
   of S in that plane. Take the sixteenth difference of Q_i, with weights
   (−1)^(16−j) C(16, j). Let E be the sum of its squares, w_i the sum of the
   squared weights over the differences covering plane i, and V the total
   variation Σ |Q_(i+1) − Q_i|. Let L be the largest energy of the sixteenth
   difference of a unit step blurred by a Gaussian of SD equal to the
   effective width, sampled at phases j / 64 for j < 64, with each sample
   integrated over its voxel by 8-point Gauss–Legendre quadrature. Reject E
   above **V² L + Σ w_i T_i / 12 + 0.21 Σ w_i T_i² / 12**.
   - The plane sums of the clean volume are a Gaussian of SD σ applied to a
     bounded profile of total variation about V, so their sixteenth
     difference has energy at most V² L.
   - Σ w_i T_i / 12 is the rounding term. The last term is the energy of
     white noise on every voxel of S at 21% of the rounding variance.
   - Plane sums keep a pattern constant along the other two axes at full
     strength and average rounding down.
   - At width 1.1 the sixteenth difference of a unit step leaks 3 × 10⁻⁵ of
     its noise gain, against 1.9 × 10⁻⁴ at order 8 and 9 × 10⁻⁶ at order 32.
   - Variation slower than the blur passes as structure. Patterns constant
     along exactly one axis are not tested, because rounding of shapes
     extruded along that axis is constant along it too.

## Estimate

Count each voxel of S once. For S of size T and volume size N return
√(T / (12 N)) in input units. The model assigns the variance of unit-step
rounding to the transition and its one-voxel shell, with zero variance
elsewhere.

## Accuracy check

For each supported rounding-only development volume require relative error
at most **10%** against the whole-volume population SD of rounded minus
clean input and strictly smaller absolute error than the ordinary estimate.
Check σ = 0, 0.3, 0.45, 0.6, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4 and 5
on the rounded four-level phantom at 64³, 96³, 96 × 128 × 128, 128³ and
256³. Require support for σ = 1.25 to 2 at every size. Require the ordinary
estimate outside the effective width interval. Require support for a
Gaussian-blurred ball of level 200 in level 10, 48³, radius 16, σ = 1.5.

Require rejection of the three-level sphere with core noise SD 2 and
of the rounded σ = 1.5 phantom with independent Gaussian noise of SD 0.35
and 2 added before rounding inside a centered 16³ cube (NumPy default
generator, seed 91423). Require rejection of the 96³ volume at level 10 for
x < 32, 100 for x < 64 and 250 beyond, blurred along x with σ = 1.5 and
rounded; of the 64³ step from 10 to 250 at x = 32, blurred along x with
σ = 2.4, rounded, with −5 and +5 alternating over the first 16 x-planes;
and of the σ = 1.5 ball with −a and +a alternating along any one axis,
added before rounding, for a = 0.1, 0.2, 0.3, 0.5 and 5. For local Gaussian noise patches added before
rounding, an accepted volume may not be farther from truth than the
ordinary estimate. Apply every check in float32 and float64. Retain all
existing release checks and limits.
