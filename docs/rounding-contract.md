# Rounding noise estimate (opt-in)

The rounding estimate runs only when the caller asks for it:
`estimate_noise_sigma_3d_with(volume, true)` or
`Bm4dOptions::rounded_integers` in Rust, `rounded_integers=True` in
`bm4d_denoise` or `bm3d_rust.estimate_noise_sigma_3d_rust`, or
**Rounded integer data** in GUI Expert mode. Without it, every estimate,
run record and output is the ordinary one.

## When to use it

Use it for smooth, noiseless data rounded to integers 0-255. The caller
asserts that premise. The check tests only the working values: every value
must be a finite integer from 0 to 255 in a non-empty volume, in working
precision after Python converts the input to float32 or float64. Noisy
integers can pass without warning and read low or high.

With automatic sigma, finite values outside that integer grid trigger
ordinary estimation and a reported reason: `rounding_fallback` on
`NoiseEstimate`, `Bm4dRun` and run information, a `RuntimeWarning` in Python, a note under **Last
result** and in the region preview in the GUI, and a line in batch output.
Filtering rejects empty or non-finite volumes before the option matters. A
positive sigma overrides the request without a fallback warning.

## Estimate

A plateau level fills at least eight constant 4 × 4 × 4 cubes on the grid
starting at the origin. Let S be the voxels off plateau levels together
with their in-bounds face neighbors, which include plateau voxels next to
a boundary, and let N be the number of voxels. The estimate is
√(|S| / (12 N)) in input units: each voxel of S carries the variance 1/12
of unit-step rounding, and other plateau voxels carry none.

In filtering, the estimate replaces automatic noise estimation as a white
noise level, in the streaming and reference paths alike. Strength scales
it, and the binned multiscale guide is skipped, as for a supplied sigma.
Run information records `"rounded_integers": true` (1 in HDF5 attributes)
and `"sigma_source": "rounding"`. A fallback filters exactly as without
the option, binned guide included. To repeat a rounding run, keep sigma
automatic and reuse the option and strength.

## When it reads wrong

The estimate counts only rounding, and noisy integers pass the check
without warning. Real noise, rings, stripes, gradients,
plateau levels that were not integers before rounding and structure finer
than one level all add error it does not see, so it can read low. It can
read high when noise or a small crop leaves too few constant cubes: no level
counts as a plateau and every voxel carries 1/12. Volumes that are identical after rounding
can have different true errors, so no check on the data can rule these
cases out.

## Release check

`scripts/verify_bm4d_estimator.py` sets the option only for the rounded
four-level phantom at blur 1.5 with no added noise. The rounding-only cases
at blur 0.3 to 1.0 pass with the default estimate. On the blur 1.5 input it also checks that the
default estimate equals next's in both precisions. Every other case runs
the default.
