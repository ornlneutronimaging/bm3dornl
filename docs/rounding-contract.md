# Rounding noise estimate (opt-in)

The rounding estimate runs only when the caller asks for it:
`estimate_noise_sigma_3d_with(volume, true)` or
`Bm4dOptions::rounded_integers` in Rust, `rounded_integers=True` in
`bm4d_denoise` or `bm3d_rust.estimate_noise_sigma_3d_rust`, or
**Rounded integer data** in GUI Expert mode. Without it, every estimate,
run record and output is the ordinary one.

## Premise

The caller asserts that the volume holds integers rounded from a smooth,
noiseless clean volume: plateaus joined by blurred boundaries, with no
other noise. Only one part can be checked from the data: every value must
be a finite integer from 0 to 255 in a non-empty volume. Otherwise the
ordinary estimate is used and the reason is reported: `rounding_fallback`
in Rust and in run information, a `RuntimeWarning` in Python, and a note
under **Last result** in the GUI.

## Estimate

A plateau level fills at least eight constant 4 × 4 × 4 cubes on the grid
starting at the origin. Let S be the voxels off plateau levels and their
in-bounds face neighbors, and N the number of voxels. The estimate is
√(|S| / (12 N)) in input units: each voxel of S carries the variance 1/12
of unit-step rounding, and plateau voxels carry none.

In filtering, the estimate replaces automatic noise estimation as a white
noise level. Strength scales it. Run information records
`"rounded_integers": true` and `"sigma_source": "rounding"`.

## When it reads wrong

The estimate counts only rounding. Real noise, rings, stripes, gradients,
plateau levels that were not integers before rounding and structure
finer than one level all add error it does not see, so it reads low.
Volumes that are identical after rounding can have different true
errors, so no check on the data can rule these cases out. Use the option
only for data known to be noiseless before rounding.

## Release check

`scripts/verify_bm4d_estimator.py` sets the option only for the rounded
four-level phantom at blur 1.5 with no added noise, the one case whose
error comes from rounding alone. Every other case runs the default.
