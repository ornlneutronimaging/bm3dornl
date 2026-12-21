use std::ops::Range;

use ndarray::{Array2, Array3, ArrayView3, s};

use super::noise::estimate_noise_sigma_3d;
use crate::Bm3dFloat;

// A plateau level fills this many constant 4x4x4 cubes on the origin-aligned grid.
const MIN_PLATEAU_CUBES: u32 = 8;
const UNMET: &str = "values are not all integers from 0 to 255";

/// Noise SD from [`estimate_noise_sigma_3d_with`].
#[derive(Clone, Debug, PartialEq)]
pub struct NoiseEstimate<F> {
    /// Noise SD in input units.
    pub sigma: F,
    /// Why the requested rounding estimate was replaced by the ordinary estimate.
    pub rounding_fallback: Option<String>,
}

/// Estimate noise SD, optionally as the rounding error of rounded integer data.
///
/// With `rounded_integers`, values must be integers from 0 to 255 rounded from a smooth,
/// noiseless volume. Real noise, rings, gradients, fractional plateaus or hidden structure
/// make that estimate read low. Other volumes get the ordinary estimate and a fallback reason.
///
/// # Arguments
///
/// * `volume` - Volume in input units.
/// * `rounded_integers` - Use the rounding estimate when the values allow it.
///
/// # Returns
///
/// Noise SD in input units, with the reason when the rounding estimate does not apply.
pub fn estimate_noise_sigma_3d_with<F: Bm3dFloat>(
    volume: ArrayView3<F>,
    rounded_integers: bool,
) -> NoiseEstimate<F> {
    let mut read = |range: Range<usize>| Ok(volume.slice(s![range, .., ..]).to_owned());
    let rounding = rounded_integers.then(|| rounding_sigma(volume.dim(), &mut read));
    match rounding {
        Some(Ok(Ok(sigma))) => NoiseEstimate {
            sigma: F::from_f64_c(sigma),
            rounding_fallback: None,
        },
        Some(Ok(Err(reason)) | Err(reason)) => NoiseEstimate {
            sigma: estimate_noise_sigma_3d(volume),
            rounding_fallback: Some(reason),
        },
        None => NoiseEstimate {
            sigma: estimate_noise_sigma_3d(volume),
            rounding_fallback: None,
        },
    }
}

/// SD of unit-step rounding on voxels off plateau levels and their face neighbors.
///
/// A plateau level fills at least `MIN_PLATEAU_CUBES` constant 4x4x4 cubes on the
/// origin-aligned grid. Each counted voxel carries the unit-step rounding variance 1/12.
///
/// # Errors
///
/// Returns `read` errors. The inner `Err` names the unmet premise.
pub(crate) fn rounding_sigma<F: Bm3dFloat>(
    (depth, rows, cols): (usize, usize, usize),
    read: &mut impl FnMut(Range<usize>) -> Result<Array3<F>, String>,
) -> Result<Result<f64, String>, String> {
    let voxels = depth * rows * cols;
    if voxels == 0 {
        return Ok(Err("the volume is empty".into()));
    }
    let mut planes = |range: Range<usize>| -> Result<Option<Vec<Array2<u8>>>, String> {
        let slab = read(range)?;
        let level = |v: &F| {
            let v = v.to_f64()?;
            ((0.0..=255.0).contains(&v) && v.fract() == 0.0).then_some(v as u8)
        };
        Ok(slab
            .outer_iter()
            .map(|plane| {
                let levels: Option<Vec<u8>> = plane.iter().map(level).collect();
                levels.map(|data| Array2::from_shape_vec((rows, cols), data).unwrap())
            })
            .collect())
    };

    let mut cubes = [0_u32; 256];
    for start in (0..depth).step_by(4) {
        let Some(block) = planes(start..(start + 4).min(depth))? else {
            return Ok(Err(UNMET.into()));
        };
        if block.len() < 4 {
            continue;
        }
        for cy in 0..rows / 4 {
            for cx in 0..cols / 4 {
                let first = block[0][[4 * cy, 4 * cx]];
                let constant = block.iter().all(|p| {
                    p.slice(s![4 * cy..4 * cy + 4, 4 * cx..4 * cx + 4])
                        .iter()
                        .all(|&v| v == first)
                });
                if constant {
                    cubes[first as usize] = cubes[first as usize].saturating_add(1);
                }
            }
        }
    }
    let plateau = cubes.map(|n| n >= MIN_PLATEAU_CUBES);

    // Off-plateau masks of the previous, current and next planes along axis 0.
    let mut off_plane = |z: usize| -> Result<Array2<bool>, String> {
        let plane = planes(z..z + 1)?.ok_or(UNMET)?.remove(0);
        Ok(plane.mapv(|v| !plateau[v as usize]))
    };
    let mut current = off_plane(0)?;
    let mut previous: Option<Array2<bool>> = None;
    let mut counted = 0_usize;
    for z in 0..depth {
        let next = if z + 1 < depth {
            Some(off_plane(z + 1)?)
        } else {
            None
        };
        for ((y, x), &off) in current.indexed_iter() {
            let near = off
                || (y > 0 && current[[y - 1, x]])
                || (y + 1 < rows && current[[y + 1, x]])
                || (x > 0 && current[[y, x - 1]])
                || (x + 1 < cols && current[[y, x + 1]])
                || previous.as_ref().is_some_and(|p| p[[y, x]])
                || next.as_ref().is_some_and(|n| n[[y, x]]);
            counted += usize::from(near);
        }
        previous = Some(current);
        match next {
            Some(n) => current = n,
            None => break,
        }
    }
    Ok(Ok((counted as f64 / voxels as f64 / 12.0).sqrt()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bm4d::{
        Bm4dOptions, Bm4dRun, bm4d_denoise_reference_with_adaptation,
        bm4d_denoise_streaming_with_info, bm4d_denoise_with_adaptation,
    };
    use ndarray::{Array3, Axis};

    // Separable Gaussian blur of SD `sigma`, truncated at four SD, edge values repeated.
    fn blur(volume: Array3<f64>, sigma: f64) -> Array3<f64> {
        let radius = (4.0 * sigma).ceil() as isize;
        let kernel: Vec<f64> = (-radius..=radius)
            .map(|i| (-0.5 * (i as f64 / sigma).powi(2)).exp())
            .collect();
        let total: f64 = kernel.iter().sum();
        let mut out = volume;
        for axis in 0..3 {
            let src = out.clone();
            for (mut dst, line) in out
                .lanes_mut(Axis(axis))
                .into_iter()
                .zip(src.lanes(Axis(axis)))
            {
                let n = line.len() as isize;
                for (i, v) in dst.iter_mut().enumerate() {
                    *v = (-radius..=radius)
                        .zip(&kernel)
                        .map(|(k, w)| w * line[(i as isize + k).clamp(0, n - 1) as usize])
                        .sum::<f64>()
                        / total;
                }
            }
        }
        out
    }

    // Ball of level 200 in level 10 centered at `center`, blurred with SD `sigma`.
    fn ball_in(n: usize, center: [f64; 3], radius: f64, sigma: f64) -> Array3<f64> {
        let sharp = Array3::from_shape_fn((n, n, n), |(z, y, x)| {
            let d2: f64 = [z, y, x]
                .iter()
                .zip(center)
                .map(|(&i, c)| (i as f64 - c).powi(2))
                .sum();
            if d2.sqrt() < radius { 200.0 } else { 10.0 }
        });
        blur(sharp, sigma)
    }

    // The fixture ball shared with the Python binding tests.
    fn ball(sigma: f64) -> Array3<f64> {
        ball_in(48, [23.3, 23.6, 23.4], 16.0, sigma)
    }

    fn run(volume: &Array3<f64>, rounded_integers: bool) -> Bm4dRun<f64> {
        let options = Bm4dOptions::<f64> {
            rounded_integers,
            ..Default::default()
        };
        let (config, adaptation) = options.resolve();
        let read = |r: Range<usize>| Ok(volume.slice(s![r, .., ..]).to_owned());
        bm4d_denoise_streaming_with_info(volume.dim(), &config, adaptation, None, read, |_, _| {
            Ok(())
        })
        .unwrap()
    }

    #[test]
    fn rounded_ball_reports_the_rounding_sd_in_both_precisions() {
        let clean = ball(1.5);
        let volume = clean.mapv(f64::round);
        let estimate = estimate_noise_sigma_3d_with(volume.view(), true);
        assert_eq!(estimate.rounding_fallback, None);
        let truth = (&volume - &clean).std(0.0);
        assert!(
            (estimate.sigma - truth).abs() < 0.1 * truth,
            "{} vs {truth}",
            estimate.sigma
        );
        let single = volume.mapv(|v| v as f32);
        let estimate32 = estimate_noise_sigma_3d_with(single.view(), true);
        assert_eq!(estimate32.sigma, estimate.sigma as f32);
        assert_eq!(estimate32.rounding_fallback, None);
    }

    #[test]
    fn default_is_the_ordinary_estimate() {
        let volume = ball(1.5).mapv(f64::round);
        let estimate = estimate_noise_sigma_3d_with(volume.view(), false);
        assert_eq!(estimate.sigma, estimate_noise_sigma_3d(volume.view()));
        assert_eq!(estimate.rounding_fallback, None);
    }

    #[test]
    fn values_off_the_premise_fall_back_to_the_ordinary_estimate() {
        let volume = ball(1.5).mapv(f64::round);
        for case in [
            &volume / 255.0,
            &volume + 0.5,
            &volume + 100.0,
            &volume - 11.0,
        ] {
            let estimate = estimate_noise_sigma_3d_with(case.view(), true);
            assert_eq!(estimate.sigma, estimate_noise_sigma_3d(case.view()));
            assert_eq!(estimate.rounding_fallback.as_deref(), Some(UNMET));
            let single = case.mapv(|v| v as f32);
            let estimate = estimate_noise_sigma_3d_with(single.view(), true);
            assert_eq!(estimate.sigma, estimate_noise_sigma_3d(single.view()));
            assert_eq!(estimate.rounding_fallback.as_deref(), Some(UNMET));
        }
        let mut nan = volume;
        nan[[0, 0, 0]] = f64::NAN;
        let estimate = estimate_noise_sigma_3d_with(nan.view(), true);
        assert_eq!(estimate.rounding_fallback.as_deref(), Some(UNMET));
    }

    #[test]
    fn filtering_uses_the_rounding_sd_only_when_requested() {
        let volume = ball_in(32, [15.3, 15.6, 15.4], 10.0, 1.5).mapv(f64::round);
        let expected = estimate_noise_sigma_3d_with(volume.view(), true).sigma;
        let rounded = run(&volume, true);
        assert!(rounded.rounding && rounded.rounding_fallback.is_none());
        assert!(
            (rounded.sigma / expected - 1.0).abs() < 1e-12,
            "{} vs {expected}",
            rounded.sigma
        );
        let ordinary = run(&volume, false);
        assert!(!ordinary.rounding && ordinary.rounding_fallback.is_none());
        let shifted = &volume + 0.5;
        let fallback = run(&shifted, true);
        assert!(!fallback.rounding);
        assert_eq!(fallback.rounding_fallback.as_deref(), Some(UNMET));
        assert_eq!(fallback.sigma, run(&shifted, false).sigma);
        let constant = Array3::from_elem((4, 4, 4), 7.0);
        let expected = estimate_noise_sigma_3d_with(constant.view(), true).sigma;
        let passed = run(&constant, true);
        assert!(passed.rounding);
        assert_eq!(passed.sigma, expected);
    }

    fn outputs<F: Bm3dFloat + Default>(
        volume: &Array3<F>,
        rounded_integers: bool,
    ) -> [Array3<F>; 2] {
        let options = Bm4dOptions::<F> {
            rounded_integers,
            ..Default::default()
        };
        let (config, adaptation) = options.resolve();
        let streamed = bm4d_denoise_with_adaptation(volume.view(), &config, adaptation, None);
        let reference =
            bm4d_denoise_reference_with_adaptation(volume.view(), &config, adaptation, None);
        [streamed.unwrap(), reference.unwrap()]
    }

    #[test]
    fn reference_and_streaming_apply_the_option_alike() {
        // Each level fills four 4x4x4 cubes, too few for a plateau, so every voxel counts.
        let volume = Array3::from_shape_fn((8, 8, 8), |(_, _, x)| if x < 4 { 1.0 } else { 2.0 });
        let estimate = estimate_noise_sigma_3d_with(volume.view(), true);
        assert_eq!(estimate.sigma, (1.0_f64 / 12.0).sqrt());
        assert_eq!(estimate_noise_sigma_3d(volume.view()), 0.0);
        let [streamed, reference] = outputs(&volume, true);
        assert!(
            streamed
                .iter()
                .zip(&reference)
                .all(|(a, b)| (a - b).abs() < 1e-6)
        );
        assert_ne!(streamed, volume);
        assert_eq!(outputs(&volume, false), [volume.clone(), volume.clone()]);
        let shifted = &volume + 0.5;
        assert_eq!(outputs(&shifted, true), outputs(&shifted, false));
    }

    #[test]
    #[ignore = "multiscale volume; run with --ignored"]
    fn fallback_keeps_the_default_binned_guide() {
        // Fractional pairs cancel in each 2x2x2 bin, so the binned guide holds integers.
        let volume = Array3::from_shape_fn((32, 128, 128), |(z, y, x)| {
            let level = if z < 8 && y < 8 && x < 8 { 2.0 } else { 1.0 };
            let pair = match (z % 4, y % 4, x % 4) {
                (1, 1, 0) => 0.5,
                (1, 1, 1) => -0.5,
                _ => 0.0,
            };
            level + pair
        });
        let (config, adaptation) = Bm4dOptions::<f64>::default().resolve();
        assert!(crate::bm4d::reference::multiscale_applies(
            &config,
            adaptation,
            volume.dim()
        ));
        assert_eq!(outputs(&volume, true), outputs(&volume, false));
        let single = volume.mapv(|v| v as f32);
        assert_eq!(outputs(&single, true), outputs(&single, false));
        // Accepted rounding equals a supplied sigma in both engines: one level, no guide.
        let integers = volume.mapv(f64::round);
        let rounded = run(&integers, true);
        assert!(rounded.rounding);
        assert_eq!(
            rounded.primary.unwrap().hard.search_window,
            config.hard.search_window
        );
        let sigma = estimate_noise_sigma_3d_with(integers.view(), true).sigma;
        assert_eq!(outputs(&integers, true), supplied(&integers, sigma));
        let single = integers.mapv(|v| v as f32);
        let sigma = estimate_noise_sigma_3d_with(single.view(), true).sigma;
        assert_eq!(outputs(&single, true), supplied(&single, sigma));
    }

    fn supplied<F: Bm3dFloat + Default>(volume: &Array3<F>, sigma: F) -> [Array3<F>; 2] {
        let options = Bm4dOptions::<F> {
            sigma: Some(sigma),
            ..Default::default()
        };
        let (config, adaptation) = options.resolve();
        let streamed = bm4d_denoise_with_adaptation(volume.view(), &config, adaptation, None);
        let reference =
            bm4d_denoise_reference_with_adaptation(volume.view(), &config, adaptation, None);
        [streamed.unwrap(), reference.unwrap()]
    }
}
