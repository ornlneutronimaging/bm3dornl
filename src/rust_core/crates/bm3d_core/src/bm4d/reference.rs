use ndarray::{Array3, Array4, ArrayView3, Zip};

use crate::{
    Bm3dFloat,
    pipeline::{Bm3dMode, reference_positions},
};

use super::{
    Bm4dConfig, Bm4dStageParams, check_haar_cube, check_nonnegative, estimate_noise_sigma_3d,
    matching::{Origin, group_origins},
    transforms::{dct, haar, transform},
};

pub type ProgressCallback<'a> = dyn Fn(usize, usize) -> Result<(), String> + 'a;

/// Denoise a volume using the two BM4D stages in §II-B.
/// A zero noise estimate leaves the input unchanged. Exact-zero padding can
/// produce this estimate even when the volume contains noise. In that case,
/// supply a positive sigma in input units.
///
/// Progress counts completed reference cubes across both stages. An error cancels the run.
pub fn bm4d_denoise<F: Bm3dFloat>(
    volume: ArrayView3<F>,
    config: &Bm4dConfig<F>,
    progress: Option<&ProgressCallback<'_>>,
) -> Result<Array3<F>, String> {
    denoise_with(volume, config, progress, run_bm4d_stage)
}

pub(super) fn denoise_with<F: Bm3dFloat>(
    volume: ArrayView3<F>,
    config: &Bm4dConfig<F>,
    progress: Option<&ProgressCallback<'_>>,
    stage: impl Fn(
        ArrayView3<F>,
        ArrayView3<F>,
        Bm3dMode,
        F,
        &Bm4dStageParams<F>,
        F,
        Option<&ProgressCallback<'_>>,
    ) -> Result<Array3<F>, String>,
) -> Result<Array3<F>, String> {
    config.validate()?;
    let hard_grid = reference_grid(volume, &config.hard)?;
    let wiener_grid = reference_grid(volume, &config.wiener)?;
    let hard_count = reference_count(&hard_grid);
    let total = hard_count + reference_count(&wiener_grid);

    let (min, max) =
        volume
            .iter()
            .try_fold((F::infinity(), F::neg_infinity()), |(min, max), &value| {
                if !value.is_finite() {
                    return Err("volume must contain only finite values".to_string());
                }
                Ok((min.min(value), max.max(value)))
            })?;
    if max == min {
        return identity(volume, total, progress);
    }
    let (origin, range) = match config.signal_range {
        Some(range) => (F::zero(), range),
        None => robust_normalization(volume, min, max),
    };
    if !range.is_finite() {
        return Err("volume intensity range must be finite".into());
    }
    let noisy = volume.mapv(|value| (value - origin) / range);
    let sigma = if config.sigma == F::zero() {
        estimate_noise_sigma_3d(noisy.view())
    } else {
        config.sigma / range
    };
    check_nonnegative(sigma, "normalized sigma")?;
    if sigma == F::zero() {
        return identity(volume, total, progress);
    }

    let hard_progress = |completed, _| report_progress(progress, completed, total);
    let wiener_progress = |completed, _| report_progress(progress, hard_count + completed, total);
    let basic = stage(
        noisy.view(),
        noisy.view(),
        Bm3dMode::HardThreshold,
        sigma,
        &config.hard,
        config.threshold,
        Some(&hard_progress),
    )?;
    let estimate = stage(
        noisy.view(),
        basic.view(),
        Bm3dMode::Wiener,
        sigma,
        &config.wiener,
        config.threshold,
        Some(&wiener_progress),
    )?;
    finite_estimate(estimate.mapv(|value| value * range + origin))
}

fn robust_normalization<F: Bm3dFloat>(volume: ArrayView3<F>, min: F, max: F) -> (F, F) {
    let trim = (volume.len() - 1) / 100;
    if trim == 0 {
        return (min, max - min);
    }

    let mut values: Vec<_> = volume.iter().copied().collect();
    let upper_rank = values.len() - 1 - trim;
    let compare = |a: &F, b: &F| a.partial_cmp(b).expect("finite input values");
    let (_, low, above) = values.select_nth_unstable_by(trim, compare);
    let (_, high, _) = above.select_nth_unstable_by(upper_rank - trim - 1, compare);
    let span = *high - *low;
    if span == F::zero() {
        (min, max - min)
    } else {
        (*low, span)
    }
}

/// Filter a volume on its current intensity scale, with sigma on that scale.
/// Hard thresholding uses the noisy volume for matching and filtering. Wiener
/// uses the pilot for matching and shrinkage, and filters the noisy cubes.
pub fn run_bm4d_stage<F: Bm3dFloat>(
    noisy: ArrayView3<F>,
    pilot: ArrayView3<F>,
    mode: Bm3dMode,
    sigma: F,
    params: &Bm4dStageParams<F>,
    threshold: F,
    progress: Option<&ProgressCallback<'_>>,
) -> Result<Array3<F>, String> {
    params.validate()?;
    check_nonnegative(sigma, "sigma")?;
    check_nonnegative(threshold, "threshold")?;
    let matching_volume = match mode {
        Bm3dMode::HardThreshold => {
            check_haar_cube(params.cube_size)?;
            noisy
        }
        Bm3dMode::Wiener => {
            if noisy.dim() != pilot.dim() {
                return Err("pilot dimensions must match the noisy volume".into());
            }
            pilot
        }
    };
    let grid = reference_grid(noisy, params)?;
    let total = reference_count(&grid);
    if noisy
        .iter()
        .chain(matching_volume.iter())
        .any(|value| !value.is_finite())
    {
        return Err("stage inputs must contain only finite values".into());
    }
    if sigma == F::zero() {
        return identity(noisy, total, progress);
    }

    let size = params.cube_size;
    // §III-A. Haar is used along the group axis in both stages.
    let spatial = match mode {
        Bm3dMode::HardThreshold => haar(size),
        Bm3dMode::Wiener => dct(size),
    };
    let mut numerator = Array3::<F>::zeros(noisy.dim());
    let mut denominator = Array3::<F>::zeros(noisy.dim());
    let mut completed = 0;
    let [zs, ys, xs] = &grid;
    for &z in zs {
        for &y in ys {
            for &x in xs {
                let origins = group_origins(matching_volume, [z, y, x], params, mode);
                let group_basis = haar(origins.len());
                let mut group = extract_group(noisy, &origins, size);
                transform(&mut group, &spatial, &group_basis, false);
                let weight = match mode {
                    Bm3dMode::HardThreshold => hard_threshold(&mut group, threshold * sigma),
                    Bm3dMode::Wiener => {
                        let mut pilot_group = extract_group(pilot, &origins, size);
                        transform(&mut pilot_group, &spatial, &group_basis, false);
                        wiener_filter(&mut group, &pilot_group, sigma)
                    }
                };
                // Eq. 6 and 11.
                transform(&mut group, &spatial, &group_basis, true);

                // Eq. 7. Every voxel in a cube has the same group weight.
                for ((index, dz, dy, dx), &value) in group.indexed_iter() {
                    let [z, y, x] = origins[index];
                    let position = [z + dz, y + dy, x + dx];
                    numerator[position] += weight * value;
                    denominator[position] += weight;
                }
                completed += 1;
                report_progress(progress, completed, total)?;
            }
        }
    }
    if denominator.iter().any(|weight| !weight.is_finite()) {
        return Err("BM4D produced a nonfinite aggregation weight".into());
    }
    finite_estimate(
        Zip::from(&numerator)
            .and(&denominator)
            .and(noisy)
            .map_collect(|&sum, &weight, &observed| {
                if weight > F::zero() {
                    sum / weight
                } else {
                    observed
                }
            }),
    )
}

pub(super) fn finite_estimate<F: Bm3dFloat>(estimate: Array3<F>) -> Result<Array3<F>, String> {
    if estimate.iter().any(|value| !value.is_finite()) {
        return Err("BM4D produced a nonfinite estimate".into());
    }
    Ok(estimate)
}

pub(super) fn reference_grid<F: Bm3dFloat>(
    volume: ArrayView3<F>,
    params: &Bm4dStageParams<F>,
) -> Result<[Vec<usize>; 3], String> {
    if volume
        .shape()
        .iter()
        .any(|&extent| extent < params.cube_size)
    {
        return Err(format!(
            "volume dimensions must be at least cube_size ({})",
            params.cube_size
        ));
    }
    Ok([0, 1, 2]
        .map(|axis| reference_positions(volume.shape()[axis], params.cube_size, params.step_size)))
}

pub(super) fn reference_count(grid: &[Vec<usize>; 3]) -> usize {
    grid.iter().map(Vec::len).product()
}

pub(super) fn report_progress(
    progress: Option<&ProgressCallback<'_>>,
    completed: usize,
    total: usize,
) -> Result<(), String> {
    progress.map_or(Ok(()), |report| report(completed, total))
}

fn identity<F: Bm3dFloat>(
    volume: ArrayView3<F>,
    total: usize,
    progress: Option<&ProgressCallback<'_>>,
) -> Result<Array3<F>, String> {
    report_progress(progress, total, total)?;
    Ok(volume.to_owned())
}

pub(super) fn extract_group<F: Bm3dFloat>(
    volume: ArrayView3<F>,
    origins: &[Origin],
    size: usize,
) -> Array4<F> {
    Array4::from_shape_fn((origins.len(), size, size, size), |(index, dz, dy, dx)| {
        let [z, y, x] = origins[index];
        volume[[z + dz, y + dy, x + dx]]
    })
}

// Eq. 5 and 8. The common 1/σ² factor cancels in Eq. 7 in both stages.
pub(super) fn hard_threshold<F: Bm3dFloat>(group: &mut Array4<F>, cutoff: F) -> F {
    let mut retained = 1;
    for coefficient in group.iter_mut().skip(1) {
        if coefficient.abs() < cutoff {
            *coefficient = F::zero();
        } else if *coefficient != F::zero() {
            retained += 1;
        }
    }
    F::one() / F::usize_as(retained)
}

// Eq. 10–12.
pub(super) fn wiener_filter<F: Bm3dFloat>(group: &mut Array4<F>, pilot: &Array4<F>, sigma: F) -> F {
    let mut squared_gain = F::zero();
    for (observed, &estimate) in group.iter_mut().zip(pilot) {
        let amplitude = estimate.abs();
        let scale = amplitude.max(sigma);
        let signal = (amplitude / scale).powi(2);
        let noise = (sigma / scale).powi(2);
        let gain = signal / (signal + noise);
        *observed *= gain;
        squared_gain += gain * gain;
    }
    let negligible_weight = F::from_f64_c(1e-20);
    if squared_gain <= negligible_weight {
        group.fill(F::zero());
        // A positive fallback preserves zero wherever only negligible groups contribute.
        return negligible_weight;
    }
    F::one() / squared_gain
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};
    use rand_distr::{Distribution, StandardNormal};

    fn lean_config<F: Bm3dFloat>() -> Bm4dConfig<F> {
        let mut config = Bm4dConfig::default();
        for stage in [&mut config.hard, &mut config.wiener] {
            stage.search_window = 5;
            stage.step_size = 4;
            stage.max_matches = 2;
        }
        config
    }

    fn white_noise(size: usize, sigma: f64) -> Array3<f64> {
        let mut rng = StdRng::seed_from_u64(12);
        Array3::from_shape_simple_fn((size, size, size), || {
            let sample: f64 = StandardNormal.sample(&mut rng);
            sigma * sample
        })
    }

    #[test]
    fn hard_threshold_retains_dc_and_weights_nonzero_coefficients() {
        let mut group = Array4::from_shape_vec((1, 1, 1, 4), vec![0.5, 0.25, -1.5, 2.0]).unwrap();
        let relative_weight = hard_threshold(&mut group, 1.0);
        assert_eq!(group.as_slice().unwrap(), &[0.5, 0.0, -1.5, 2.0]);
        assert_eq!(relative_weight, 1.0 / 3.0);
    }

    #[test]
    fn wiener_weight_uses_squared_gains() {
        let pilot = Array4::from_shape_vec((1, 1, 1, 3), vec![0.0, -2.0, 4.0]).unwrap();
        let mut group = Array4::from_elem(pilot.dim(), 10.0);
        let sigma = 2.0_f64;
        let relative_weight = wiener_filter(&mut group, &pilot, sigma);
        assert_eq!(group.as_slice().unwrap(), &[0.0, 5.0, 8.0]);
        assert!((relative_weight - 100.0 / 89.0).abs() < 1e-14);
    }

    #[test]
    fn wiener_approaches_identity_with_vanishing_noise() {
        let noisy = white_noise(16, 1.0);
        let params = lean_config().wiener;
        let estimate = run_bm4d_stage(
            noisy.view(),
            noisy.view(),
            Bm3dMode::Wiener,
            1e-10,
            &params,
            0.0,
            None,
        )
        .unwrap();
        assert!(
            estimate
                .iter()
                .zip(&noisy)
                .all(|(a, b)| (a - b).abs() < 1e-11)
        );
    }

    #[test]
    fn wiener_aggregates_equal_estimates_with_full_boundary_coverage() {
        let noisy = Array3::from_elem((17, 18, 19), 1.0);
        let mut params = lean_config().wiener;
        params.max_matches = 1;
        let estimate = run_bm4d_stage(
            noisy.view(),
            noisy.view(),
            Bm3dMode::Wiener,
            8.0,
            &params,
            0.0,
            None,
        )
        .unwrap();
        assert!(estimate.iter().all(|value| (value - 0.5_f64).abs() < 1e-13));
    }

    #[test]
    fn constant_volume_is_preserved_even_with_explicit_noise() {
        let volume = Array3::from_elem((16, 16, 16), -7.0);
        let mut config = lean_config();
        assert_eq!(bm4d_denoise(volume.view(), &config, None).unwrap(), volume);
        config.sigma = 0.4;
        assert_eq!(bm4d_denoise(volume.view(), &config, None).unwrap(), volume);
    }

    #[test]
    fn hard_threshold_preserves_constant_cubes_in_groups() {
        let volume = Array3::from_elem((16, 16, 16), 0.3_f64);
        let params = Bm4dStageParams {
            max_matches: 16,
            step_size: 4,
            search_window: 5,
            ..Bm4dStageParams::default()
        };
        let result = run_bm4d_stage(
            volume.view(),
            volume.view(),
            Bm3dMode::HardThreshold,
            0.1,
            &params,
            2.7,
            None,
        )
        .unwrap();
        assert!(result.iter().all(|value| (value - 0.3).abs() < 1e-12));
    }

    #[test]
    fn modified_profile_filters_with_different_cube_sizes() {
        let volume = white_noise(16, 0.12);
        let mut config = Bm4dConfig::modified_profile();
        for stage in [&mut config.hard, &mut config.wiener] {
            stage.step_size = stage.cube_size;
            stage.search_window = 5;
            stage.max_matches = 4;
        }
        let estimate = bm4d_denoise(volume.view(), &config, None).unwrap();
        assert_eq!(estimate.dim(), volume.dim());
        assert!(estimate.iter().all(|value| value.is_finite()));
        assert_ne!(estimate, volume);
    }

    #[test]
    fn f32_f64_parity_with_sigma_in_data_units() {
        let volume = white_noise(16, 0.12);
        let config = Bm4dConfig {
            sigma: 0.12,
            ..lean_config()
        };
        let expected = bm4d_denoise(volume.view(), &config, None).unwrap();
        let float_volume = volume.mapv(|x| (7.0 * x + 2.0) as f32);
        let float_config = Bm4dConfig {
            sigma: 7.0 * 0.12,
            ..lean_config()
        };
        let float_result = bm4d_denoise(float_volume.view(), &float_config, None).unwrap();
        assert!(
            expected
                .iter()
                .zip(&float_result)
                .all(|(a, &b)| (a - (f64::from(b) - 2.0) / 7.0).abs() < 1e-5)
        );
    }

    #[test]
    fn axis_permutation_is_near_equivariant() {
        let volume = white_noise(16, 0.12);
        let config = lean_config();
        let expected = bm4d_denoise(volume.view(), &config, None).unwrap();
        let permuted = bm4d_denoise(volume.view().permuted_axes([2, 0, 1]), &config, None)
            .unwrap()
            .permuted_axes([1, 2, 0]);
        assert!(
            expected
                .iter()
                .zip(&permuted)
                .all(|(a, b)| (a - b).abs() < 1e-10)
        );
    }

    #[test]
    fn noise_variance_drops_in_flat_regions() {
        let mut volume = white_noise(16, 0.07);
        for ((_, _, x), value) in volume.indexed_iter_mut() {
            if x >= 8 {
                *value += 1.0;
            }
        }
        let estimate = bm4d_denoise(volume.view(), &lean_config(), None).unwrap();
        for (range, signal) in [(0..4, 0.0), (12..16, 1.0)] {
            let input = volume.slice(ndarray::s![.., .., range.clone()]);
            let output = estimate.slice(ndarray::s![.., .., range]);
            let variance = |values: ArrayView3<f64>| {
                let mean = values.mean().unwrap();
                assert!((mean - signal).abs() < 0.03);
                values.mapv(|x| (x - mean).powi(2)).mean().unwrap()
            };
            assert!(variance(output) < 0.25 * variance(input));
        }
    }

    #[test]
    fn sigma_estimator_is_within_ten_percent() {
        let sigma = 0.3;
        let volume = white_noise(32, sigma);
        assert!((estimate_noise_sigma_3d(volume.view()) / sigma - 1.0).abs() < 0.1);
    }

    #[test]
    fn negligible_wiener_gain_does_not_mask_a_signal_bearing_neighbor() {
        let noisy = Array3::from_elem((2, 2, 3), 1.0_f64);
        let params = Bm4dStageParams {
            cube_size: 2,
            max_matches: 1,
            step_size: 1,
            ..Bm4dStageParams::default()
        };
        for background in [0.0, 1e-12] {
            let pilot =
                Array3::from_shape_fn((2, 2, 3), |(_, _, x)| if x == 2 { 1.0 } else { background });
            let estimate = run_bm4d_stage(
                noisy.view(),
                pilot.view(),
                Bm3dMode::Wiener,
                1.0,
                &params,
                0.0,
                None,
            )
            .unwrap();
            assert_eq!(estimate[[0, 0, 0]], 0.0);
            assert!((estimate[[0, 0, 1]] - 2.0 / 3.0).abs() < 1e-11);
        }
    }

    #[test]
    fn stage_rejects_nonfinite_estimates_from_finite_input() {
        let volume = Array3::from_elem((4, 4, 4), 1e38_f32);
        let params = Bm4dStageParams {
            max_matches: 1,
            ..Bm4dStageParams::default()
        };
        let result = run_bm4d_stage(
            volume.view(),
            volume.view(),
            Bm3dMode::HardThreshold,
            1.0,
            &params,
            2.7,
            None,
        );
        assert_eq!(result.unwrap_err(), "BM4D produced a nonfinite estimate");
    }

    #[test]
    fn wiener_rejects_nonfinite_weights_from_finite_input() {
        let volume = Array3::from_elem((4, 4, 4), 1e308_f64);
        let params = Bm4dStageParams {
            max_matches: 1,
            ..Bm4dStageParams::default()
        };
        let result = run_bm4d_stage(
            volume.view(),
            volume.view(),
            Bm3dMode::Wiener,
            1.0,
            &params,
            0.0,
            None,
        );
        assert_eq!(
            result.unwrap_err(),
            "BM4D produced a nonfinite aggregation weight"
        );
    }

    #[test]
    fn fixed_signal_range_isolates_a_distant_outlier() {
        let volume = white_noise(16, 0.12);
        let mut config = Bm4dConfig {
            sigma: 0.12,
            signal_range: Some(1.0),
            ..lean_config()
        };
        config.hard.match_threshold = 0.01;
        config.wiener.match_threshold = 0.0004;

        let baseline = bm4d_denoise(volume.view(), &config, None).unwrap();
        let distant = ndarray::s![12.., 12.., 12..];
        for extreme in [-20.0, 20.0] {
            let mut outlier = volume.clone();
            outlier[[0, 0, 0]] = extreme;
            let estimate = bm4d_denoise(outlier.view(), &config, None).unwrap();
            assert_eq!(baseline.slice(distant), estimate.slice(distant));
        }
    }

    #[test]
    fn inferred_signal_range_ignores_an_isolated_extreme() {
        let mut volume = Array3::from_shape_fn((16, 16, 16), |(_, _, x)| x as f64);
        let baseline = robust_normalization(volume.view(), 0.0, 15.0);
        assert_eq!(baseline, (0.0, 15.0));
        volume[[0, 0, 0]] = 20.0;
        assert_eq!(robust_normalization(volume.view(), 0.0, 20.0), baseline);
        volume[[0, 0, 0]] = -20.0;
        assert_eq!(robust_normalization(volume.view(), -20.0, 15.0), baseline);
        for range in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let config = Bm4dConfig {
                signal_range: Some(range),
                ..lean_config()
            };
            assert!(config.validate().is_err());
        }
    }

    #[test]
    fn zero_mad_leaves_nonconstant_input_unchanged() {
        let mut volume = Array3::zeros((16, 16, 16));
        volume[[0, 0, 0]] = 0.2_f64;
        assert_eq!(estimate_noise_sigma_3d(volume.view()), 0.0);
        assert_eq!(
            bm4d_denoise(volume.view(), &lean_config(), None).unwrap(),
            volume
        );
    }

    #[test]
    fn rejects_invalid_inputs_and_propagates_cancellation() {
        let volume = white_noise(16, 0.2);
        let config = lean_config();
        assert!(bm4d_denoise(volume.slice(ndarray::s![..3, .., ..]), &config, None).is_err());
        for bad_step in [0, 5] {
            let mut config = config;
            config.hard.step_size = bad_step;
            assert!(bm4d_denoise(volume.view(), &config, None).is_err());
        }
        let mut invalid_volume = volume.clone();
        invalid_volume[[0, 0, 0]] = f64::NAN;
        assert!(bm4d_denoise(invalid_volume.view(), &config, None).is_err());

        let cancel = |completed, total| {
            assert_eq!((completed, total), (1, 128));
            Err("cancelled".to_string())
        };
        assert_eq!(
            bm4d_denoise(volume.view(), &config, Some(&cancel)).unwrap_err(),
            "cancelled"
        );
    }

    #[test]
    fn defaults_match_table_i() {
        let normal = Bm4dConfig::<f64>::default();
        let modified = Bm4dConfig::<f64>::modified_profile();
        for config in [normal, modified] {
            assert_eq!(config.sigma, 0.0);
            assert_eq!(config.signal_range, None);
            assert_eq!(config.slab_depth, 32);
        }
        assert_eq!(normal.hard, Bm4dStageParams::default());
        assert_eq!(normal.threshold, 2.7);
        assert_eq!(modified.threshold, 2.8);
        for (stage, size, cap, tau) in [
            (normal.hard, 4, 16, 2.9),
            (normal.wiener, 4, 32, 0.4),
            (modified.hard, 4, 32, 24.6),
            (modified.wiener, 5, 32, 6.7),
        ] {
            assert_eq!((stage.cube_size, stage.max_matches), (size, cap));
            assert_eq!((stage.step_size, stage.search_window), (3, 11));
            assert!((stage.match_threshold * 65.025 - tau).abs() < 1e-12);
        }
    }
}
