use ndarray::{Array2, Array3, Array4, ArrayView3, Zip, s};

use crate::{
    Bm3dFloat,
    pipeline::{Bm3dMode, reference_positions},
};

use super::{
    Bm4dAdaptation, Bm4dConfig, Bm4dStageParams, check_haar_cube, check_nonnegative,
    matching::{MatchContext, Origin, group_origins},
    noise::{MIN_PLANE_BLOCKS, NoiseProfile, SpatialNoiseField},
    pyramid::{MIN_PYRAMID_EDGE, bin2, coarse_residual, upsample2},
    rounding::rounding_sigma,
    transforms::{dct, haar, kaiser_window_3d, transform},
};

pub type ProgressCallback<'a> = dyn Fn(usize, usize) -> Result<(), String> + 'a;

const KAISER_BETA: f64 = 2.0;
// Largest pair-correlation table: 64 MiB of f32.
const MAX_PAIR_ENTRIES: usize = 1 << 24;

/// Denoise a volume using the two BM4D stages in §II-B and §II-C.
/// A zero noise estimate leaves the input unchanged.
///
/// Progress counts completed reference cubes across both stages. An error cancels the run.
pub fn bm4d_denoise<F: Bm3dFloat>(
    volume: ArrayView3<F>,
    config: &Bm4dConfig<F>,
    progress: Option<&ProgressCallback<'_>>,
) -> Result<Array3<F>, String> {
    bm4d_denoise_with_adaptation(volume, config, Bm4dAdaptation::default(), progress)
}

/// Denoise a volume with explicit control over automatic high-noise parameter adaptation.
pub fn bm4d_denoise_with_adaptation<F: Bm3dFloat>(
    volume: ArrayView3<F>,
    config: &Bm4dConfig<F>,
    adaptation: Bm4dAdaptation,
    progress: Option<&ProgressCallback<'_>>,
) -> Result<Array3<F>, String> {
    denoise_with(
        volume,
        config,
        adaptation,
        progress,
        &run_bm4d_stage_with_noise,
    )
}

/// Stage runner: noisy, pilot, mode, noise, adaptive matching, parameters, threshold, progress.
pub(super) type StageFn<'a, F> = dyn Fn(
        ArrayView3<F>,
        ArrayView3<F>,
        Bm3dMode,
        &NoiseProfile<F>,
        bool,
        &Bm4dStageParams<F>,
        F,
        Option<&ProgressCallback<'_>>,
    ) -> Result<Array3<F>, String>
    + 'a;

pub(super) fn denoise_with<F: Bm3dFloat>(
    volume: ArrayView3<F>,
    config: &Bm4dConfig<F>,
    adaptation: Bm4dAdaptation,
    progress: Option<&ProgressCallback<'_>>,
    stage: &StageFn<'_, F>,
) -> Result<Array3<F>, String> {
    config.validate()?;
    let hard_grid = reference_grid(volume, &config.hard)?;
    let wiener_grid = reference_grid(volume, &config.wiener)?;
    let hard_count = reference_count(&hard_grid);
    let total = hard_count + reference_count(&wiener_grid);

    if config.detail > 0.0 && config.detail < 1.0 {
        // Only the smooth endpoint can enlarge its Wiener cube during adaptation.
        let fine_count = total;
        let first_count = std::cell::Cell::new(0);
        let first = |done, total: usize| {
            first_count.set(total);
            report_progress(progress, done, total + fine_count)
        };
        let second = |done, total| {
            let offset = first_count.get();
            report_progress(progress, offset + done, offset + total)
        };
        let smooth = Bm4dConfig {
            detail: 0.0,
            ..*config
        };
        let fine = Bm4dConfig {
            detail: 1.0,
            ..*config
        };
        let mut result = denoise_with(volume, &smooth, adaptation, Some(&first), stage)?;
        let other = denoise_with(volume, &fine, adaptation, Some(&second), stage)?;
        blend(&mut result, &other, config.detail);
        return finite_estimate(result);
    }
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
    if noisy.iter().any(|value| !value.is_finite()) {
        return Err("normalized volume intensities must be finite".into());
    }
    let depth = noisy.dim().0;
    let mut read_slice = |planes: std::ops::Range<usize>| {
        Ok(noisy
            .slice(s![planes, .., ..])
            .as_standard_layout()
            .into_owned())
    };
    let rounding = if config.sigma == F::zero() && config.rounded_integers {
        let mut read =
            |planes: std::ops::Range<usize>| Ok(volume.slice(s![planes, .., ..]).to_owned());
        rounding_sigma(volume.dim(), &mut read)?
            .ok()
            .map(F::from_f64_c)
    } else {
        None
    };
    // An accepted rounding estimate filters at most one level.
    let adaptation = Bm4dAdaptation {
        binned_levels: if rounding.is_some() {
            0
        } else {
            adaptation.binned_levels
        },
        ..adaptation
    };
    let mut noise =
        if let Some(sigma) = rounding.or((config.sigma > F::zero()).then_some(config.sigma)) {
            NoiseProfile::white(
                depth,
                sigma / range,
                config.hard.cube_size,
                config.wiener.cube_size,
            )
        } else {
            NoiseProfile::estimate_streaming(
                noisy.dim(),
                config.slab_depth.min(depth),
                config.hard.cube_size,
                config.wiener.cube_size,
                &mut read_slice,
            )?
        };
    check_nonnegative(noise.sigma_global, "normalized sigma")?;
    if noise.sigma_global == F::zero() {
        return identity(volume, total, progress);
    }

    let adapted =
        config.adapted_for_noise(noise.sigma_global, noisy.dim(), noise.colored, adaptation);
    noise.apply_strength(config.strength)?;
    noise.set_wiener_size(noisy.dim(), adapted.wiener.cube_size, &mut read_slice)?;
    let wiener_grid = reference_grid(volume, &adapted.wiener)?;
    let total = hard_count + reference_count(&wiener_grid);
    let adapt_hard = adaptation.adapt_hard_match_threshold;
    let adapt_wiener = adaptation.adapt_wiener_match_threshold;

    let mut columns = None;
    let coarse = if multiscale_applies(config, adaptation, noisy.dim()) {
        let waiting = |_: usize, _: usize| report_progress(progress, 0, total);
        let binned = bin2(noisy.view()).mapv_into(|value| value * range + origin);
        let coarser = adaptation.for_binned_level();
        let guide = config.binned_guide();
        let coarse = denoise_with(binned.view(), &guide, coarser, Some(&waiting), stage)?;
        let coarse = coarse.mapv_into(|value| (value - origin) / range);
        columns = super::columns::ColumnMeans::estimate(
            binned.view(),
            coarse.view(),
            &noise,
            range,
            adaptation.binned_levels,
            config.detail == 1.0,
        );
        (config.detail == 0.0).then_some(coarse)
    } else {
        None
    };

    if config.detail == 1.0 {
        noise = noise.fine_profile(&adapted);
    }
    // With a coarse level the last count waits for the recomposition.
    let pending = usize::from(coarse.is_some());
    let hard_progress = |completed, _| report_progress(progress, completed, total);
    let wiener_progress = |completed: usize, _| {
        let done = (hard_count + completed).min(total.saturating_sub(pending));
        report_progress(progress, done, total)
    };
    let basic = stage(
        noisy.view(),
        noisy.view(),
        Bm3dMode::HardThreshold,
        &noise,
        adapt_hard,
        &adapted.hard,
        adapted.threshold,
        Some(&hard_progress),
    )?;
    let estimate = stage(
        noisy.view(),
        basic.view(),
        Bm3dMode::Wiener,
        &noise,
        adapt_wiener,
        &adapted.wiener,
        adapted.threshold,
        Some(&wiener_progress),
    )?;
    let (depth, rows, cols) = noisy.dim();
    let mut estimate = match coarse {
        Some(mut correction) => {
            coarse_residual(
                correction.view_mut(),
                estimate.view(),
                adaptation.binned_levels >= 2,
            );
            estimate + upsample2(correction.view(), 0..depth, rows, cols)
        }
        None => estimate,
    };
    if let Some(mut columns) = columns {
        estimate = columns.apply(0, estimate, true).1;
    }
    let estimate = finite_estimate(estimate.mapv(|value| value * range + origin))?;
    if pending == 1 {
        report_progress(progress, total, total)?;
    }
    Ok(estimate)
}

// A fixed convex mixture cannot introduce matches unique to an intermediate setting.
// Squaring the slider value keeps more range available near the quieter endpoint.
pub(super) fn blend<F: Bm3dFloat>(smooth: &mut Array3<F>, fine: &Array3<F>, detail: f64) {
    let weight = F::from_f64_c(detail * detail);
    Zip::from(smooth).and(fine).for_each(|a, &b| {
        *a = (F::one() - weight) * *a + weight * b;
    });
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

/// Filter a volume on its current intensity scale, with white-noise sigma on that scale.
/// Hard thresholding uses the noisy volume for matching and filtering. Wiener
/// uses the pilot for matching and shrinkage, and filters the noisy cubes.
struct StagePreflight<'a, F> {
    matching_volume: ArrayView3<'a, F>,
    grid: [Vec<usize>; 3],
    total: usize,
}

pub fn run_bm4d_stage<F: Bm3dFloat>(
    noisy: ArrayView3<F>,
    pilot: ArrayView3<F>,
    mode: Bm3dMode,
    sigma: F,
    params: &Bm4dStageParams<F>,
    threshold: F,
    progress: Option<&ProgressCallback<'_>>,
) -> Result<Array3<F>, String> {
    let preflight = validate_stage_preflight(noisy, pilot, mode, sigma, params, threshold)?;
    if sigma == F::zero() {
        return identity(noisy, preflight.total, progress);
    }
    let noise = NoiseProfile::white(noisy.dim().0, sigma, params.cube_size, params.cube_size);
    run_bm4d_stage_validated(
        noisy, pilot, &preflight, mode, &noise, false, params, threshold, progress,
    )
}

pub(super) fn run_bm4d_stage_with_noise<F: Bm3dFloat>(
    noisy: ArrayView3<F>,
    pilot: ArrayView3<F>,
    mode: Bm3dMode,
    noise: &NoiseProfile<F>,
    adaptive_threshold: bool,
    params: &Bm4dStageParams<F>,
    threshold: F,
    progress: Option<&ProgressCallback<'_>>,
) -> Result<Array3<F>, String> {
    let preflight =
        validate_stage_preflight(noisy, pilot, mode, noise.sigma_global, params, threshold)?;
    if noise.sigma_global == F::zero() {
        return identity(noisy, preflight.total, progress);
    }
    run_bm4d_stage_validated(
        noisy,
        pilot,
        &preflight,
        mode,
        noise,
        adaptive_threshold,
        params,
        threshold,
        progress,
    )
}

fn validate_stage_preflight<'a, F: Bm3dFloat>(
    noisy: ArrayView3<'a, F>,
    pilot: ArrayView3<'a, F>,
    mode: Bm3dMode,
    sigma: F,
    params: &Bm4dStageParams<F>,
    threshold: F,
) -> Result<StagePreflight<'a, F>, String> {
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
    Ok(StagePreflight {
        matching_volume,
        grid,
        total,
    })
}

fn run_bm4d_stage_validated<F: Bm3dFloat>(
    noisy: ArrayView3<F>,
    pilot: ArrayView3<F>,
    preflight: &StagePreflight<'_, F>,
    mode: Bm3dMode,
    noise: &NoiseProfile<F>,
    adaptive_threshold: bool,
    params: &Bm4dStageParams<F>,
    threshold: F,
    progress: Option<&ProgressCallback<'_>>,
) -> Result<Array3<F>, String> {
    let matching_volume = preflight.matching_volume;
    let grid = &preflight.grid;
    let total = preflight.total;
    let size = params.cube_size;
    // §III-A and Dabov et al. (2007) Table I: 3D DCT spatially, 1D Haar along the group axis.
    let spatial = dct(size);
    let window = kaiser_window_3d(size, KAISER_BETA);
    let cube_sigmas = noise.cube_sigmas(size);
    let psd = noise.psd(mode == Bm3dMode::Wiener);
    let ctx = MatchContext {
        spatial: &spatial,
        cube_sigmas: &cube_sigmas,
        spatial_noise: &noise.spatial,
        psd,
        autocorr: &noise.autocorr,
        colored: noise.colored,
        adaptive_threshold,
    };
    let pairs = PairCorrelation::for_stage(noise.colored, &noise.autocorr, params);

    let mut numerator = Array3::<F>::zeros(noisy.dim());
    let mut denominator = Array3::<F>::zeros(noisy.dim());
    let mut gamma = Vec::new();
    let mut local_psd = Vec::new();
    let mut excess = Vec::new();
    let mut column = Vec::new();
    let mut completed = 0;
    let [zs, ys, xs] = &grid;
    for &z in zs {
        for &y in ys {
            for &x in xs {
                let origins = group_origins(matching_volume, [z, y, x], params, mode, &ctx);
                let group_basis = haar(origins.len());
                group_gains(&origins, pairs.as_ref(), &mut gamma);
                let (sigma_g, rel_sigma) = group_sigma(
                    &origins,
                    &cube_sigmas,
                    &noise.spatial,
                    size,
                    noise.sigma_global,
                );
                let mut group = extract_group(noisy, &origins, size);
                transform(&mut group, &spatial, &group_basis, false);
                noise
                    .spatial
                    .local_psd(psd, size, origins[0], &mut local_psd);
                excess.clear();
                excess.extend(
                    origins
                        .iter()
                        .map(|&o| noise.spatial.column_excess(o, size)),
                );
                group_column_variances(&origins, &excess, &spatial, &mut column);
                let group_noise = GroupNoise {
                    gamma: &gamma,
                    psd: &local_psd,
                    column: &column,
                    first_order: F::from_f64_c(1.0 / (1.0 + excess[0])),
                };
                let weight = match mode {
                    Bm3dMode::HardThreshold => hard_threshold_colored(
                        &mut group,
                        sigma_g,
                        rel_sigma,
                        threshold,
                        &group_noise,
                    ),
                    Bm3dMode::Wiener => {
                        let mut pilot_group = extract_group(pilot, &origins, size);
                        transform(&mut pilot_group, &spatial, &group_basis, false);
                        wiener_filter_colored(
                            &mut group,
                            &pilot_group,
                            sigma_g,
                            rel_sigma,
                            noise.background,
                            &group_noise,
                        )
                    }
                };
                // Eq. 6 and 11.
                transform(&mut group, &spatial, &group_basis, true);

                // Eq. 7 with separable 3D Kaiser window (Dabov et al. 2007, Eq. 10).
                for ((index, dz, dy, dx), &value) in group.indexed_iter() {
                    let [z, y, x] = origins[index];
                    let position = [z + dz, y + dy, x + dx];
                    let w = weight * window[[dz, dy, dx]];
                    numerator[position] += w * value;
                    denominator[position] += w;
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

/// Whether a 2x binned level is filtered first and contributes to the result.
pub(super) fn multiscale_applies<F: Bm3dFloat>(
    config: &Bm4dConfig<F>,
    adaptation: Bm4dAdaptation,
    shape: (usize, usize, usize),
) -> bool {
    // At full detail the guide only locates noisy columns, which a white model does not have.
    let unused = config.sigma > F::zero() && config.detail == 1.0;
    !unused && binned_level_fits(config, adaptation, shape)
}

/// Whether the policy and shape admit a 2x binned level.
///
/// Requires at least 32 voxels per input axis, room for the stage cubes after binning
/// and at least 256 disjoint 4×4 blocks per output plane of the 2× binning.
pub(super) fn binned_level_fits<F: Bm3dFloat>(
    config: &Bm4dConfig<F>,
    adaptation: Bm4dAdaptation,
    (depth, rows, cols): (usize, usize, usize),
) -> bool {
    let edge = depth.min(rows).min(cols);
    let cube = config.hard.cube_size.max(config.wiener.cube_size).max(5);
    adaptation.binned_levels > 0
        && edge >= MIN_PYRAMID_EDGE
        && edge / 2 >= cube
        && (rows / 8) * (cols / 8) >= MIN_PLANE_BLOCKS
}

pub(super) fn kaiser_beta() -> f64 {
    KAISER_BETA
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

pub(super) fn group_sigma<F: Bm3dFloat>(
    origins: &[Origin],
    cube_sigmas: &[F],
    spatial: &SpatialNoiseField<F>,
    size: usize,
    sigma_global: F,
) -> (F, F) {
    let at = |o: Origin| cube_sigmas[o[0]] * spatial.at_cube(o, size);
    if origins.len() <= 1 {
        let s = at(origins[0]);
        let rel = if sigma_global > F::zero() {
            s / sigma_global
        } else {
            F::one()
        };
        return (s, rel);
    }
    let first = at(origins[0]);
    if !spatial.is_enabled() && origins.iter().all(|o| cube_sigmas[o[0]] == first) {
        let rel = if sigma_global > F::zero() {
            first / sigma_global
        } else {
            F::one()
        };
        return (first, rel);
    }
    let max_abs = origins.iter().fold(0.0_f64, |acc, &o| {
        acc.max(at(o).to_f64().unwrap_or(0.0).abs())
    });
    let sigma_g = if max_abs == 0.0 {
        F::zero()
    } else if !max_abs.is_finite() {
        F::infinity()
    } else {
        let mean_scaled_sq = origins
            .iter()
            .map(|&o| (at(o).to_f64().unwrap_or(0.0) / max_abs).powi(2))
            .sum::<f64>()
            / origins.len() as f64;
        F::from_f64_c(max_abs * mean_scaled_sq.sqrt())
    };
    let rel = if sigma_global > F::zero() {
        sigma_g / sigma_global
    } else {
        F::one()
    };
    (sigma_g, rel)
}

/// Correlation of each cube mode between two cubes, by their displacement.
///
/// # References
///
/// Mäkinen, Azzari and Foi 2020, IEEE TIP 29, Eq. 15–17.
pub(super) struct PairCorrelation<F: Bm3dFloat> {
    extent: usize,
    modes: usize,
    // `extent^3 x modes`, indexed by the absolute displacement along z, y and x.
    values: Vec<F>,
}

impl<F: Bm3dFloat> PairCorrelation<F> {
    /// Upper bound on bytes of a table for `params`, including its construction scratch.
    pub fn estimated_bytes(params: &Bm4dStageParams<F>) -> u64 {
        let n = params.cube_size as u64;
        let extent = (n + 4).min(params.search_window as u64);
        let modes = n.saturating_pow(3);
        let entries = extent.saturating_pow(3).saturating_mul(modes);
        if params.max_matches < 2 || params.search_window < 2 || entries > MAX_PAIR_ENTRIES as u64 {
            return 0;
        }
        // Per-axis folds and the mode variances are f64.
        let scratch = n * extent * 25 + n * n * extent * extent * 5 + modes;
        entries
            .saturating_mul(size_of::<F>() as u64)
            .saturating_add(scratch.saturating_mul(8))
    }

    /// Table for the groups of one stage in noise with autocorrelation `autocorr`.
    ///
    /// `None` for white noise, for groups of one cube and where the table would exceed
    /// `MAX_PAIR_ENTRIES`; the cubes of a group then count as independent.
    pub fn for_stage(
        colored: bool,
        autocorr: &[[[F; 5]; 5]; 5],
        params: &Bm4dStageParams<F>,
    ) -> Option<Self> {
        let n = params.cube_size;
        // Two cubes of a group are at most `search_window - 1` voxels apart on each axis.
        let extent = (n + 4).min(params.search_window);
        let entries = extent.checked_pow(3)?.checked_mul(n.checked_pow(3)?)?;
        let single = params.max_matches < 2 || params.search_window < 2;
        if !colored || single || entries > MAX_PAIR_ENTRIES {
            return None;
        }
        let spatial = dct::<F>(n);
        // Autocorrelation of each basis vector at lags 0..n.
        let basis: Vec<f64> = (0..n * n)
            .map(|index| {
                let (mode, lag) = (index / n, index % n);
                (0..n - lag)
                    .map(|i| {
                        (spatial[[mode, i]] * spatial[[mode, i + lag]])
                            .to_f64()
                            .unwrap_or(0.0)
                    })
                    .sum()
            })
            .collect();
        // Sum over the lags of one axis: `source(lag)` is zero from lag `limit` on.
        let fold = |mode: usize, shift: usize, limit: usize, source: &dyn Fn(usize) -> f64| {
            (0..2 * n - 1)
                .map(|tap| {
                    let lag = (shift + tap).abs_diff(n - 1);
                    if lag < limit {
                        basis[mode * n + tap.abs_diff(n - 1)] * source(lag)
                    } else {
                        0.0
                    }
                })
                .sum::<f64>()
        };
        let at = |lz: usize, ly: usize, lx: usize| autocorr[lz][ly][lx].to_f64().unwrap_or(0.0);
        // Along x: [kx][dx][lz][ly].
        let mut along_x = vec![0.0_f64; n * extent * 25];
        for (index, slot) in along_x.iter_mut().enumerate() {
            let (kx, dx, lz, ly) = (
                index / (extent * 25),
                index / 25 % extent,
                index / 5 % 5,
                index % 5,
            );
            *slot = fold(kx, dx, 5, &|lag| at(lz, ly, lag));
        }
        // Along y: [ky][kx][dy][dx][lz].
        let plane = extent * extent * 5;
        let mut along_y = vec![0.0_f64; n * n * plane];
        for (index, slot) in along_y.iter_mut().enumerate() {
            let (ky, kx) = (index / (n * plane), index / plane % n);
            let (dy, dx, lz) = (index / (extent * 5) % extent, index / 5 % extent, index % 5);
            *slot = fold(ky, dy, 5, &|lag| {
                along_x[((kx * extent + dx) * 5 + lz) * 5 + lag]
            });
        }
        let modes = n * n * n;
        let mut values = vec![F::zero(); extent * extent * extent * modes];
        let mut variance = vec![0.0_f64; modes];
        for (index, slot) in values.iter_mut().enumerate() {
            let (shift, mode) = (index / modes, index % modes);
            let (dz, dy, dx) = (
                shift / (extent * extent),
                shift / extent % extent,
                shift % extent,
            );
            let (kz, ky, kx) = (mode / (n * n), mode / n % n, mode % n);
            let covariance = fold(kz, dz, 5, &|lag| {
                along_y[(((ky * n + kx) * extent + dy) * extent + dx) * 5 + lag]
            });
            if shift == 0 {
                variance[mode] = covariance;
            }
            let correlation = if variance[mode] > 1e-6 {
                covariance / variance[mode]
            } else {
                // White noise: the shared voxels alone.
                [(kz, dz), (ky, dy), (kx, dx)]
                    .iter()
                    .map(|&(k, d)| if d < n { basis[k * n + d] } else { 0.0 })
                    .product()
            };
            *slot = F::from_f64_c(correlation.clamp(-1.0, 1.0));
        }
        Some(Self {
            extent,
            modes,
            values,
        })
    }

    // Correlations of all modes between cubes at `a` and `b`, or `None` where they vanish.
    #[inline]
    fn between(&self, a: Origin, b: Origin) -> Option<&[F]> {
        let mut shift = 0;
        for axis in 0..3 {
            let distance = a[axis].abs_diff(b[axis]);
            if distance >= self.extent {
                return None;
            }
            shift = shift * self.extent + distance;
        }
        Some(&self.values[shift * self.modes..(shift + 1) * self.modes])
    }
}

/// Noise SD of every group-axis Haar row over that of a single cube, per row or per row and mode.
///
/// Without `pairs` the cubes count as independent and each row gets 1. With it `out` holds
/// `rows x modes` values, floored at 0.5.
///
/// # References
///
/// Mäkinen, Azzari and Foi 2020, IEEE TIP 29, Eq. 15–17.
pub(super) fn group_gains<F: Bm3dFloat>(
    origins: &[Origin],
    pairs: Option<&PairCorrelation<F>>,
    out: &mut Vec<F>,
) {
    let k = origins.len();
    out.clear();
    let Some(pairs) = pairs else {
        out.resize(k, F::one());
        return;
    };
    let modes = pairs.modes;
    out.resize(k * modes, F::zero());
    // Row `g` first collects the correlations between the two halves of its block.
    for a in 0..k {
        for b in a + 1..k {
            let Some(correlation) = pairs.between(origins[a], origins[b]) else {
                continue;
            };
            let width = 2 << (a ^ b).ilog2();
            let row = k / width + a / width;
            for (sum, &value) in out[row * modes..(row + 1) * modes]
                .iter_mut()
                .zip(correlation)
            {
                *sum += value;
            }
        }
    }
    // Summed correlations inside each block, from single cubes up to the whole group.
    let mut within = vec![F::one(); k * modes];
    let two = F::from_f64_c(2.0);
    let mut width = 2;
    while width <= k {
        let scale = F::one() / F::usize_as(width);
        for block in 0..k / width {
            let row = k / width + block;
            let (kept, right) = within[block * modes..].split_at_mut((block + 1) * modes);
            let left_start = block * modes;
            for mode in 0..modes {
                let halves = kept[left_start + mode] + right[mode];
                let across = two * out[row * modes + mode];
                out[row * modes + mode] = (halves - across) * scale;
                kept[mode] = halves + across;
            }
        }
        width *= 2;
    }
    let scale = F::one() / F::usize_as(k);
    for (mean, &total) in out[..modes].iter_mut().zip(&within[..modes]) {
        *mean = total * scale;
    }
    let floor = F::from_f64_c(0.25);
    for value in out.iter_mut() {
        *value = value.max(floor).sqrt();
    }
}

// Variance of Haar row `g` of a group of `k` cubes with covariance `r`, row-major.
fn haar_row_variance(r: &[f64], k: usize, g: usize) -> f64 {
    if g == 0 {
        return r.iter().sum::<f64>() / k as f64;
    }
    let level = 1 << g.ilog2();
    let width = k / level;
    let start = (g - level) * width;
    let half = width / 2;
    let mut sum = 0.0_f64;
    for da in 0..width {
        let sa = if da < half { 1.0 } else { -1.0 };
        let row = &r[(start + da) * k + start..(start + da) * k + start + width];
        for (db, &rab) in row.iter().enumerate() {
            let sb = if db < half { 1.0 } else { -1.0 };
            sum += sa * sb * rab;
        }
    }
    sum / width as f64
}

/// Column variance relative to background variance per group-axis row and z mode.
///
/// Column noise is assumed independent across planes and perfectly correlated between
/// affected cubes within each plane. `excess[a]` gives cube `a`'s in-plane mean SD ratio.
/// `out` holds `rows x size` values or stays empty for unit ratios.
///
/// # References
///
/// Covariance propagation only, Mäkinen, Azzari and Foi 2020, IEEE TIP 29, Eq. 15–17.
pub(super) fn group_column_variances<F: Bm3dFloat>(
    origins: &[Origin],
    excess: &[f64],
    spatial: &Array2<F>,
    out: &mut Vec<F>,
) {
    out.clear();
    if excess.iter().all(|&ratio| ratio <= 1.0) {
        return;
    }
    let (k, size) = (origins.len(), spatial.nrows());
    let amplitude: Vec<f64> = excess
        .iter()
        .map(|&ratio| (ratio * ratio - 1.0).max(0.0).sqrt())
        .collect();
    out.resize(k * size, F::zero());
    let mut covariance = vec![0.0_f64; k * k];
    let mut overlap = vec![0.0_f64; size];
    for kz in 0..size {
        // Covariance of z mode `kz` between windows `shift` planes apart, for white noise.
        for (shift, slot) in overlap.iter_mut().enumerate() {
            *slot = (0..size - shift)
                .map(|i| {
                    (spatial[[kz, i]] * spatial[[kz, i + shift]])
                        .to_f64()
                        .unwrap_or(0.0)
                })
                .sum();
        }
        for a in 0..k {
            for b in 0..k {
                let shift = origins[a][0].abs_diff(origins[b][0]);
                covariance[a * k + b] = if shift < size {
                    amplitude[a] * amplitude[b] * overlap[shift]
                } else {
                    0.0
                };
            }
        }
        for g in 0..k {
            let variance = haar_row_variance(&covariance, k, g).max(0.0);
            out[g * size + kz] = F::from_f64_c(variance);
        }
    }
}

/// Noise SD of the coefficients of a group over the group sigma.
pub(super) struct GroupNoise<'a, F: Bm3dFloat> {
    /// Gain of each row, or of each row and mode as `rows x modes`.
    pub gamma: &'a [F],
    /// Root-PSD of the cube modes.
    pub psd: &'a [F],
    /// Variance of the column term per row and z mode as `rows x size`, or empty.
    pub column: &'a [F],
    /// Share of the column variance in the first-order in-plane modes.
    pub first_order: F,
}

impl<F: Bm3dFloat> GroupNoise<'_, F> {
    // SD of mode `k` of row `g` over the group sigma and the mode root-PSD, in a group of `rows`.
    #[inline]
    fn gain(&self, rows: usize, g: usize, k: usize) -> F {
        let base = if self.gamma.len() == rows {
            self.gamma[g]
        } else {
            self.gamma[g * self.psd.len() + k]
        };
        if self.column.is_empty() {
            return base;
        }
        // The column term acts on the in-plane mean and first-order modes.
        let size = self.column.len() / rows;
        let (kz, ky, kx) = (k / (size * size), k / size % size, k % size);
        if ky > 1 || kx > 1 {
            return base;
        }
        let share = if ky + kx == 0 {
            F::one()
        } else {
            self.first_order
        };
        (base * base + share * self.column[g * size + kz]).sqrt()
    }
}

#[cfg(test)]
pub(super) fn hard_threshold<F: Bm3dFloat>(group: &mut Array4<F>, cutoff: F) -> F {
    let k = group.dim().0;
    let cube_len = group.len() / k.max(1);
    let gamma = vec![F::one(); k];
    let psd = vec![F::one(); cube_len];
    let noise = GroupNoise {
        gamma: &gamma,
        psd: &psd,
        column: &[],
        first_order: F::zero(),
    };
    hard_threshold_colored(group, cutoff, F::one(), F::one(), &noise)
}

// Eq. 5, 8 and 14 (Maggioni et al. 2013).
pub(super) fn hard_threshold_colored<F: Bm3dFloat>(
    group: &mut Array4<F>,
    sigma_group: F,
    rel_sigma: F,
    threshold: F,
    noise: &GroupNoise<'_, F>,
) -> F {
    let cube_len = noise.psd.len();
    let rows = group.dim().0;
    let values = group.as_slice_mut().expect("contiguous 4D group");
    let mut retained = 1_usize;
    let base = threshold * sigma_group;
    for (g, cube) in values.chunks_exact_mut(cube_len).enumerate() {
        let skip = usize::from(g == 0);
        for (k, (coeff, &p)) in cube.iter_mut().zip(noise.psd).enumerate().skip(skip) {
            if coeff.abs() < base * noise.gain(rows, g, k) * p {
                *coeff = F::zero();
            } else if *coeff != F::zero() {
                retained += 1;
            }
        }
    }
    let inv = F::one() / F::usize_as(retained);
    if rel_sigma == F::one() || rel_sigma <= F::zero() {
        inv
    } else {
        inv / (rel_sigma * rel_sigma)
    }
}

/// Whether any coefficient besides the group mean exceeds rounding error and 0.001 sigma.
///
/// A group without fluctuation is constant padding, which the noise model does not describe.
fn has_fluctuation<F: Bm3dFloat>(coefficients: &[F], sigma: F) -> bool {
    let Some((mean, rest)) = coefficients.split_first() else {
        return false;
    };
    let rounding = F::from_f64_c(64.0) * F::epsilon() * mean.abs();
    let floor = (F::from_f64_c(1e-3) * sigma).max(rounding);
    rest.iter().any(|value| value.abs() > floor)
}

#[cfg(test)]
pub(super) fn wiener_filter<F: Bm3dFloat>(group: &mut Array4<F>, pilot: &Array4<F>, sigma: F) -> F {
    let k = group.dim().0;
    let cube_len = group.len() / k.max(1);
    let gamma = vec![F::one(); k];
    let psd = vec![F::one(); cube_len];
    let noise = GroupNoise {
        gamma: &gamma,
        psd: &psd,
        column: &[],
        first_order: F::zero(),
    };
    wiener_filter_colored(group, pilot, sigma, F::one(), None, &noise)
}

// Eq. 10–12 and 15–16 (Maggioni et al. 2013).
pub(super) fn wiener_filter_colored<F: Bm3dFloat>(
    group: &mut Array4<F>,
    pilot: &Array4<F>,
    sigma_group: F,
    rel_sigma: F,
    background: Option<F>,
    noise: &GroupNoise<'_, F>,
) -> F {
    let k = group.dim().0;
    let cube_len = noise.psd.len();
    // Group-mean coefficient at the background level: the prior mean of the
    // linear MMSE estimate (Lee 1980, IEEE PAMI 2(2)).
    let obs_slice = group.as_slice_mut().expect("contiguous noisy group");
    let pil_slice = pilot.as_slice().expect("contiguous pilot group");
    let mean_target = background
        .filter(|_| has_fluctuation(obs_slice, sigma_group))
        .map(|level| level * F::from_f64_c(((k * cube_len) as f64).sqrt()));
    let unit_rel = rel_sigma == F::one();
    let mut weighted_gain_sq = F::zero();
    for ((g, obs_cube), pil_cube) in obs_slice
        .chunks_exact_mut(cube_len)
        .enumerate()
        .zip(pil_slice.chunks_exact(cube_len))
    {
        for (k_idx, ((observed, &estimate), &p)) in
            obs_cube.iter_mut().zip(pil_cube).zip(noise.psd).enumerate()
        {
            let gg = noise.gain(k, g, k_idx);
            let row_sigma = sigma_group * gg;
            let row_rel = rel_sigma * gg;
            let target = if g == 0 && k_idx == 0 {
                mean_target
            } else {
                None
            };
            let shift = target.unwrap_or(F::zero());
            let sigma_gk = row_sigma * p;
            let amplitude = (estimate - shift).abs();
            let scale = amplitude.max(sigma_gk);
            if scale == F::zero() {
                *observed = shift;
                continue;
            }
            let noise_power = (sigma_gk / scale).powi(2);
            let power = (amplitude / scale).powi(2);
            // Stage one keeps the noisy group mean, so its power is debiased as in the
            // positive-part James-Stein rule (Efron and Morris 1973, JASA 68).
            let signal = if target.is_some() {
                (power - noise_power).max(F::zero())
            } else {
                power
            };
            let gain = signal / (signal + noise_power);
            *observed = shift + gain * (*observed - shift);
            if unit_rel && gg == F::one() && p == F::one() {
                weighted_gain_sq += gain * gain;
            } else {
                let rel_gk = row_rel * p;
                weighted_gain_sq += (rel_gk * gain).powi(2);
            }
        }
    }
    let negligible_weight = F::from_f64_c(1e-20);
    if weighted_gain_sq <= negligible_weight {
        group.fill(F::zero());
        if let Some(target) = mean_target {
            group[[0, 0, 0, 0]] = target;
        }
        return negligible_weight;
    }
    F::one() / weighted_gain_sq
}

#[cfg(test)]
mod beads;
#[cfg(test)]
mod supplied;
#[cfg(test)]
mod tests {
    use super::*;
    use crate::bm4d::estimate_noise_sigma_3d;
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
    fn mixed_progress_counts_both_wiener_grids() {
        let white = white_noise(26, 0.3);
        let volume = Array3::from_shape_fn(white.dim(), |(z, y, x)| {
            white[[z, y, x]] + 0.5 * white[[z, y, x.saturating_sub(1)]]
        });
        let config = Bm4dConfig {
            signal_range: Some(1.0),
            detail: 0.5,
            ..Bm4dConfig::default()
        };
        let updates = std::cell::RefCell::new(Vec::new());
        let report = |done, total| {
            updates.borrow_mut().push((done, total));
            Ok(())
        };
        denoise_with(
            volume.view(),
            &config,
            Bm4dAdaptation::normal_defaults(),
            Some(&report),
            &|v, _, _, _, _, params, _, progress| {
                let n = reference_count(&reference_grid(v, params)?);
                report_progress(progress, n, n)?;
                Ok(v.to_owned())
            },
        )
        .unwrap();
        let updates = updates.into_inner();
        // At stride 3, cubes of size 4 and 5 give 9 and 8 positions per axis.
        let expected = 3 * 9_usize.pow(3) + 8_usize.pow(3);
        assert_eq!(updates.last(), Some(&(expected, expected)));
        assert!(updates.iter().all(|&(_, total)| total == expected));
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

    fn estimates<F: Bm3dFloat>(input: &Array3<f64>) -> ([f64; 2], NoiseProfile<F>) {
        let v = input.mapv(F::from_f64_c);
        let min = v.iter().copied().fold(F::infinity(), F::min);
        let max = v.iter().copied().fold(F::neg_infinity(), F::max);
        let (origin, span) = robust_normalization(v.view(), min, max);
        let profile = NoiseProfile::estimate_streaming(v.dim(), 8, 4, 4, &mut |zs| {
            Ok(v.slice(s![zs, .., ..]).mapv(|a| (a - origin) / span))
        })
        .unwrap();
        let sigmas = [
            estimate_noise_sigma_3d(v.view()),
            profile.sigma_global * span,
        ];
        (sigmas.map(|s| s.to_f64().unwrap()), profile)
    }

    fn check_estimates(input: &Array3<f64>, expected: [f64; 2], tolerance: f64) {
        for actual in [estimates::<f32>(input).0, estimates::<f64>(input).0] {
            for (s, target) in actual.into_iter().zip(expected) {
                assert!(
                    (s - target).abs() <= tolerance,
                    "{actual:?} vs {expected:?}"
                );
            }
        }
    }

    #[test]
    fn material_boundary_evidence() {
        super::beads::boundary_cases(&|name, _, input, _| {
            let sigma = match name {
                "outer_face" | "inner_face" => (2.0_f64 / 64.).sqrt(),
                "blocks_one_flip" => (1.0_f64 / (16. * 4. * 4. * 12.)).sqrt(),
                "layer_with_gap" | "coherent_blocks" => 0.,
                _ => unreachable!(),
            };
            check_estimates(input, [sigma; 2], 1e-7);
        });
    }

    #[test]
    fn noise_on_nested_materials() {
        for levels in 3..=5 {
            let v = Array3::from_shape_fn((32, 32, 32), |(z, y, x)| {
                let radius = [z, y, x]
                    .map(|i| (i as f64 - 15.5).powi(2))
                    .iter()
                    .sum::<f64>()
                    .sqrt();
                10.0 + 40.0
                    * (0..levels - 1)
                        .filter(|&k| radius < 14.0 - 3.0 * k as f64)
                        .count() as f64
            });
            check_estimates(&v, [0.0; 2], 0.0);
            check_estimates(&v.mapv(|a| a / 255.0), [0.0; 2], 0.0);
            let noise = white_noise(32, 0.2).mapv(f64::round);
            check_estimates(&(&v + &noise), [noise.std(0.0); 2], 0.04);
        }
    }

    #[test]
    fn isolated_label_changes_on_a_sphere() {
        let sphere = Array3::from_shape_fn((64, 64, 64), |(z, y, x)| {
            let r2 = [z, y, x]
                .map(|i| (i as f64 - 31.5).powi(2))
                .iter()
                .sum::<f64>();
            f64::from(r2 < 26.0_f64.powi(2))
        });
        check_estimates(&sphere, [0.0; 2], 0.0);
        let noisy = super::beads::flips(&sphere, &[0., 1.], 0.02);
        check_estimates(&noisy, [0.225; 2], 0.001);
    }

    #[test]
    fn paired_label_changes_on_spheres() {
        for (levels, direction, expected) in [
            (&[0., 100.][..], [1, 1, 0], 20.3554),
            (&[10., 100., 200.][..], [0, 0, 1], 24.0164),
        ] {
            let (_, input) = super::beads::grouped_flips(levels, &[[0; 3], direction], 0.005);
            check_estimates(&input, [expected; 2], 0.001);
        }
    }

    #[test]
    fn run_on_cube_seams() {
        let mut v = Array3::from_shape_fn((32, 32, 32), |(z, _, _)| f64::from(z >= 16));
        check_estimates(&v, [0.0; 2], 0.0);
        v.slice_mut(s![8, 8, 12..20]).fill(1.0);
        check_estimates(&v, [(8.0 / v.len() as f64).sqrt(); 2], 1e-6);
    }

    #[test]
    fn noise_on_coated_beads() {
        for (radius, coat) in [(10., 3.), (6., 5.)] {
            let packed = super::beads::beads(64, radius, coat, 3, [10., 100., 200.], 12);
            check_estimates(&packed, [0.0; 2], 0.0);
        }
        let (clean, _) = super::beads::random_beads(1007);
        check_estimates(&clean, [0.0; 2], 0.0);
        let (_, noisy) = super::beads::random_beads(1035);
        check_estimates(&noisy, [0.092; 2], 0.005);
    }

    #[test]
    fn noise_confined_to_one_material() {
        let mut rng = StdRng::seed_from_u64(21);
        let noise = Array3::from_shape_simple_fn((64, 64, 64), || {
            let x: f64 = StandardNormal.sample(&mut rng);
            x
        });
        for (sd, expected) in [(0.001, 0.0012), (0.5, 0.663)] {
            let v = Array3::from_shape_fn(noise.dim(), |p @ (z, y, x)| {
                let r2 = [x, y, z]
                    .map(|i| (i as f64 - 31.5).powi(2))
                    .iter()
                    .sum::<f64>();
                let level = if r2 < 18.0_f64.powi(2) {
                    200.0
                } else if r2 < 26.0_f64.powi(2) {
                    100.0
                } else {
                    10.0
                };
                let n = if level == 100.0 { sd * noise[p] } else { 0.0 };
                if sd < 0.5 {
                    level / 255.0 + n
                } else {
                    (level + n).round()
                }
            });
            check_estimates(&v, [expected; 2], 0.1 * expected);
        }
    }

    #[test]
    fn uniform_layers_have_no_noise() {
        let levels = [
            10., 10., 10., 10., 200., 200., 200., 200., 100., 101., 100., 200., 200., 200., 200.,
            200.,
        ];
        let v = Array3::from_shape_fn((68, 16, 16), |(_, _, x)| levels[x]);
        check_estimates(&v, [0.0; 2], 0.0);
    }

    #[test]
    fn noise_in_less_than_one_cube() {
        let mut v = Array3::zeros((24, 24, 24));
        v.slice_mut(s![12.., .., ..]).fill(100.0);
        for ((z, y, x), a) in v.slice_mut(s![9..11, 9..11, 9..11]).indexed_iter_mut() {
            *a = 50.0 + if (x + y + z) % 2 == 0 { 0.1 } else { -0.1 };
        }
        for values in [estimates::<f32>(&v).0, estimates::<f64>(&v).0] {
            assert!(values.into_iter().all(|s| s > 0.0 && s < 0.1), "{values:?}");
        }
    }

    #[test]
    fn noise_on_rounded_blurred_interfaces() {
        let noise = white_noise(40, 0.2);
        for width in [0.6, 1.0] {
            let mut v = Array3::from_shape_fn((40, 40, 40), |(z, y, x)| {
                let r2 = [x, y, z]
                    .map(|i| (i as f64 - 19.5).powi(2))
                    .iter()
                    .sum::<f64>();
                if r2 < 16.5_f64.powi(2) { 100.0 } else { 10.0 }
            });
            let kernel = (-4..=4)
                .map(|k| (-0.5 * (k as f64 / width).powi(2)).exp())
                .collect::<Vec<_>>();
            let mass = kernel.iter().sum::<f64>();
            for axis in 0..3 {
                let source = v.clone();
                for ((z, y, x), a) in v.indexed_iter_mut() {
                    let mut i = [z, y, x];
                    let center = i[axis];
                    *a = kernel
                        .iter()
                        .enumerate()
                        .map(|(k, w)| {
                            i[axis] = (center + k).saturating_sub(4).min(39);
                            w * source[i]
                        })
                        .sum::<f64>()
                        / mass;
                }
            }
            check_estimates(&v.mapv(f64::round), [0.0; 2], 0.2);
            check_estimates(&(v + &noise).mapv(f64::round), [0.2; 2], 0.15);
        }
    }

    #[test]
    fn noise_on_superposed_harmonics() {
        let v = Array3::from_shape_fn((12, 32, 32), |(z, y, x)| {
            let t = std::f64::consts::TAU * (x + 2 * y + 3 * z) as f64 / (57.0 * 14.0_f64.sqrt());
            0.5 + 0.2 * t.sin() + 0.1 * (2.0 * t).sin()
        });
        check_estimates(&v, [0.0; 2], 2e-5);
        let blob = Array3::from_shape_fn((32, 32, 32), |(z, y, x)| {
            let r2 = [z, y, x]
                .map(|i| (i as f64 - 15.5).powi(2))
                .iter()
                .sum::<f64>();
            (-r2 / 800.).exp()
        });
        check_estimates(&blob, [0.0; 2], 2e-5);
    }

    #[test]
    fn noise_on_smooth_sinusoids() {
        for oblique in [false, true] {
            let v = Array3::from_shape_fn((12, 32, 32), |(z, y, x)| {
                let [a, b, c] = [x, y, z].map(|i| std::f64::consts::TAU * i as f64 / 57.0);
                if oblique {
                    0.5 + 0.45 * ((a + 2.0 * b + 3.0 * c) / 14.0_f64.sqrt()).sin()
                } else {
                    0.5 + 0.15 * (a.sin() + (b + 1.0).sin() + (c + 2.0).sin())
                }
            });
            check_estimates(&v, [0.0; 2], 2e-5);
            check_estimates(&v.mapv(|a| a as f32 as f64), [0.0; 2], 2e-5);
            let noise = white_noise(32, 1e-8);
            check_estimates(&(v + noise.slice(s![..12, .., ..])), [1e-8; 2], 2e-5);
        }
    }

    #[test]
    fn noise_free_polynomials() {
        for degree in 1..=3 {
            let volume = Array3::from_shape_fn((12, 64, 64), |(z, y, x)| {
                let [a, b, c] = [z, y, x].map(|v| v as f64 / 32.0 - 1.0);
                a.powi(degree) + b.powi(degree) + c.powi(degree)
            });
            check_estimates(&volume, [0.0; 2], 1e-6);
        }
    }

    #[test]
    fn unresolved_mixed_modes_use_the_third_difference_scale() {
        let mut v = white_noise(16, 1e-5);
        for ((_, _, x), a) in v.indexed_iter_mut() {
            *a += if (x + x / 4) % 2 == 0 { 1.0 } else { -1.0 };
        }
        let sigma = 8.0 / (20.0_f64.sqrt() * 0.6745);
        check_estimates(&v, [sigma; 2], 1e-3);
    }

    #[test]
    fn noise_on_smooth_wave() {
        let mut v = white_noise(64, 0.01).slice_move(s![..12, .., ..]);
        for ((z, y, x), a) in v.indexed_iter_mut() {
            *a += 0.5
                + 0.5
                    * (std::f64::consts::TAU * (x + 2 * y + 3 * z) as f64
                        / (57.0 * 14.0_f64.sqrt()))
                    .sin();
        }
        check_estimates(&v, [0.01; 2], 0.001);
    }

    #[test]
    fn noise_on_flat_interior_with_texture() {
        let mut v = Array3::from_elem((24, 24, 24), 0.0);
        v.slice_mut(s![4..20, 4..20, 4..20]).fill(100.0);
        let raw = white_noise(24, 0.2);
        v.slice_mut(s![8..16, 8..16, 8..16]).assign(
            &raw.slice(s![8..16, 8..16, 8..16])
                .mapv(|x| 100.0 + 90.0 * x.signum()),
        );
        check_estimates(&v, [0.0; 2], 0.0);
        v += &raw.mapv(f64::round);
        check_estimates(&v, [0.11; 2], 0.03);
    }

    #[test]
    fn noise_on_offset_gradient() {
        let mut v = white_noise(24, 0.01);
        for ((z, y, x), a) in v.indexed_iter_mut() {
            *a += 100_000.0 + 0.25 * (z + y + x) as f64;
        }
        for [public, internal] in [estimates::<f32>(&v).0, estimates::<f64>(&v).0] {
            assert!((public - 0.01).abs() < 0.001);
            assert!((public - internal).abs() < 1e-5);
        }
    }

    #[test]
    fn noise_on_all_three_axes_keeps_correlations() {
        fn check<F: Bm3dFloat>(v: &Array3<f64>) {
            let (sigmas, profile) = estimates::<F>(v);
            let measured = v.std(0.0);
            for sigma in sigmas {
                assert!(
                    (sigma / measured - 1.0).abs() < 0.10,
                    "{sigma} vs {measured}"
                );
            }
            assert!(profile.colored);
            let rho = profile.autocorr;
            for lag in [rho[1][0][0], rho[0][1][0], rho[0][0][1]] {
                assert!(lag > F::from_f64_c(0.3), "{lag:?}");
            }
        }
        fn smooth(v: &mut Array3<f64>) {
            let shape = v.dim();
            for axis in 0..3 {
                let n = [shape.0, shape.1, shape.2][axis];
                let before = v.clone();
                for (idx, a) in v.indexed_iter_mut() {
                    let mut i = [idx.0, idx.1, idx.2];
                    let center = i[axis];
                    i[axis] = (center + n - 1) % n;
                    let left = before[i];
                    i[axis] = (center + 1) % n;
                    *a = (left + 2.0 * *a + before[i]) / 6.0_f64.sqrt();
                }
            }
        }
        let mut v = white_noise(32, 0.01);
        smooth(&mut v);
        check::<f32>(&v);
        check::<f64>(&v);

        let mut strong = v.clone();
        for _ in 0..4 {
            smooth(&mut strong);
        }
        check::<f32>(&strong);
        check::<f64>(&strong);

        let mut rng = StdRng::seed_from_u64(779);
        let mut field = Array3::from_shape_simple_fn((32, 64, 64), || {
            let x: f64 = StandardNormal.sample(&mut rng);
            x * 0.01
        });
        for _ in 0..9 {
            smooth(&mut field);
        }
        check_estimates(&field, [189.59454, 184.83825], 0.01);
        assert!(estimates::<f64>(&field).1.colored);
        assert!(estimates::<f32>(&field).1.colored);

        let sigma = v.std(0.0);
        for ((z, y, x), a) in v.indexed_iter_mut() {
            let phase = (x + y + z) as f64 / (40.0 * 3.0_f64.sqrt());
            *a += 0.5 * (std::f64::consts::TAU * phase).sin();
        }
        check_estimates(&v, [sigma; 2], 0.1 * sigma);
    }

    #[test]
    fn noise_on_sparse_counts() {
        let mut rng = StdRng::seed_from_u64(64);
        for rate in [0.02, 0.05] {
            let counts = rand_distr::Poisson::new(rate).unwrap();
            let v = Array3::from_shape_simple_fn((24, 24, 24), || counts.sample(&mut rng));
            let measured = v.std(0.0);
            check_estimates(&v, [measured; 2], 0.1 * measured);
        }
    }

    #[test]
    fn noise_on_adjacent_counts_uses_the_spectrum() {
        for (width, expected) in [(1, 0.1875), (2, 0.131724)] {
            let v = Array3::from_shape_fn((8, 8, 8), |(z, y, x)| {
                if z % 4 == 1 && y % 4 == 1 && (1..=width).contains(&(x % 4)) {
                    1.0 + (z / 4) as f64
                } else {
                    0.0
                }
            });
            check_estimates(&v, [expected; 2], 1e-6);
        }
    }

    #[test]
    fn noise_free_step_crossing_cube_boundaries() {
        let sphere = Array3::from_shape_fn((16, 16, 16), |(z, y, x)| {
            let r2 = [z, y, x]
                .map(|v| (v as f64 - 8.0).powi(2))
                .iter()
                .sum::<f64>();
            if r2 < 25.0 { 200.0 } else { 40.0 }
        });
        check_estimates(&sphere, [0.0; 2], 0.0);
    }

    #[test]
    fn noise_at_a_plateau_boundary() {
        let v = Array3::from_shape_fn((8, 8, 8), |(z, y, x)| {
            let level = if x % 4 < 2 { 0.0 } else { 1.0 };
            if (z % 4, y % 4, x % 4) == (1, 1, 2) {
                level + 1.0
            } else {
                level
            }
        });
        check_estimates(&v, [0.125; 2], 1e-6);
    }

    #[test]
    fn noise_inside_a_shell_between_sampled_slabs() {
        let mut v = Array3::zeros((80, 28, 28));
        v.slice_mut(s![36..76, 4..24, 4..24]).fill(50.0);
        v.slice_mut(s![40..72, 8..20, 8..20]).fill(0.0);
        for z in [41, 49, 61] {
            for y in [9, 17] {
                v[[z, y, 9]] = 1.0;
                v[[z, y, 17]] = -1.0;
            }
        }
        for values in [estimates::<f32>(&v).0, estimates::<f64>(&v).0] {
            assert!(values.into_iter().all(|s| s > 0.0 && s < 0.1));
        }
    }

    #[test]
    fn noise_on_correlated_ct() {
        let raw = white_noise(66, 1.0);
        for (rho, scale, expected) in [
            (0.186_f64, 0.65, [0.713505, 0.690011]),
            (0.533, 0.20, [0.218336, 0.217565]),
        ] {
            let c = (1.0 - (1.0 - 2.0 * rho * rho).sqrt()) / (2.0 * rho);
            let v = Array3::from_shape_fn((12, 64, 64), |(z, y, x)| {
                let line = |j| raw[[z, j, x + 1]] + c * (raw[[z, j, x]] + raw[[z, j, x + 2]]);
                let noise = (line(y + 1) + c * (line(y) + line(y + 2))) / (1.0 + 2.0 * c * c);
                if (12..52).contains(&x) && (12..52).contains(&y) {
                    0.8 + 1.22 * scale * noise
                } else {
                    scale * noise
                }
            });
            check_estimates(&v, expected, 0.01 * scale);
        }
    }

    #[test]
    fn sigma_estimator_is_within_ten_percent_even_with_circular_zero_padding() {
        let sigma = 0.3;
        let mut volume = white_noise(32, sigma);
        assert!((estimate_noise_sigma_3d(volume.view()) / sigma - 1.0).abs() < 0.1);
        for ((_, y, x), v) in volume.indexed_iter_mut() {
            let dy = y as f64 - 15.5;
            let dx = x as f64 - 15.5;
            if dy * dy + dx * dx > 15.5 * 15.5 {
                *v = 0.0;
            }
        }
        assert!((estimate_noise_sigma_3d(volume.view()) / sigma - 1.0).abs() < 0.1);
    }

    #[test]
    fn sigma_estimator_recovers_total_sd_of_correlated_noise() {
        let raw = white_noise(48, 1.0);
        let mut corr = Array3::<f64>::zeros((44, 44, 44));
        for z in 0..44 {
            for y in 0..44 {
                for x in 0..44 {
                    corr[[z, y, x]] = 0.6 * raw[[z + 1, y + 1, x + 1]]
                        + 0.2
                            * (raw[[z + 1, y + 1, x]]
                                + raw[[z + 1, y + 1, x + 2]]
                                + raw[[z + 1, y, x + 1]]
                                + raw[[z + 1, y + 2, x + 1]]);
                }
            }
        }
        let mean = corr.mean().unwrap();
        let true_sd = corr.mapv(|v| (v - mean).powi(2)).mean().unwrap().sqrt();
        let est = estimate_noise_sigma_3d(corr.view());
        assert!((est / true_sd - 1.0).abs() < 0.12, "{est} vs {true_sd}");
    }

    #[test]
    fn correlated_noise_is_suppressed_without_explicit_sigma() {
        let raw = white_noise(20, 0.15);
        let mut volume = Array3::<f64>::zeros((16, 16, 16));
        for z in 0..16 {
            for y in 0..16 {
                for x in 0..16 {
                    let signal = if x >= 8 { 1.0 } else { 0.0 };
                    volume[[z, y, x]] = signal
                        + 0.6 * raw[[z + 1, y + 1, x + 1]]
                        + 0.25 * (raw[[z + 1, y + 1, x]] + raw[[z + 1, y + 1, x + 2]]);
                }
            }
        }
        let mut config = Bm4dConfig::<f64>::default();
        for stage in [&mut config.hard, &mut config.wiener] {
            stage.search_window = 5;
            stage.max_matches = 8;
        }
        let denoised = bm4d_denoise(volume.view(), &config, None).unwrap();
        for (range, target) in [(0..4, 0.0), (12..16, 1.0)] {
            let in_sub = volume.slice(ndarray::s![.., .., range.clone()]);
            let out_sub = denoised.slice(ndarray::s![.., .., range]);
            let in_mse = in_sub.mapv(|v| (v - target).powi(2)).mean().unwrap();
            let out_mse = out_sub.mapv(|v| (v - target).powi(2)).mean().unwrap();
            assert!(out_mse < 0.25 * in_mse, "{out_mse} vs {in_mse}");
        }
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
    fn stage_rejects_oversized_cube_before_psd_allocation() {
        let volume = Array3::zeros((4, 4, 4));
        let params = Bm4dStageParams {
            cube_size: 1_048_576,
            step_size: 1,
            ..Bm4dStageParams::<f64>::default()
        };
        let err = run_bm4d_stage(
            volume.view(),
            volume.view(),
            Bm3dMode::HardThreshold,
            0.0,
            &params,
            2.7,
            None,
        )
        .unwrap_err();
        assert!(err.contains("cube_size"));
    }

    #[test]
    fn large_finite_homogeneous_sigma_matches_streaming_without_overflow() {
        let mut volume = Array3::zeros((4, 4, 4));
        volume[[0, 0, 0]] = 1.0_f64;
        let mut config = lean_config();
        config.sigma = 1e155;
        config.signal_range = Some(1.0);
        config.hard.max_matches = 1;
        config.wiener.max_matches = 1;
        let reference = bm4d_denoise(volume.view(), &config, None).unwrap();
        let streaming = crate::bm4d::bm4d_denoise(volume.view(), &config, None).unwrap();
        assert!(reference.iter().all(|v| v.is_finite()));
        assert_eq!(reference, streaming);
    }

    #[test]
    fn extreme_finite_dct_overflow_returns_err_and_nan_without_panic() {
        let mut volume = Array3::from_elem((16, 16, 16), 1e308_f64);
        volume[[0, 0, 0]] = f64::from_bits(1e308_f64.to_bits() - 1);
        assert!(estimate_noise_sigma_3d(volume.view()).is_nan());
        let mut config = lean_config();
        config.signal_range = Some(1.0);
        assert!(bm4d_denoise(volume.view(), &config, None).is_err());
        assert!(crate::bm4d::bm4d_denoise(volume.view(), &config, None).is_err());
    }

    #[test]
    fn single_cube_volume_uses_haar_fallback_to_estimate_noise() {
        let volume = Array3::from_shape_fn((4, 4, 4), |(z, y, x)| {
            let amp = ((z / 2) * 4 + (y / 2) * 2 + (x / 2) + 1) as f64;
            let sign = if (z + y + x) % 2 == 0 { 1.0 } else { -1.0 };
            sign * amp
        });
        assert!(estimate_noise_sigma_3d(volume.view()) > 0.0);
        assert_ne!(
            bm4d_denoise(volume.view(), &lean_config(), None).unwrap(),
            volume
        );
    }

    #[test]
    fn periodic_identical_dct_cubes_fall_back_to_haar_estimator() {
        let volume = Array3::from_shape_fn((4, 8, 16), |(z, y, x)| {
            let (lz, ly, lx) = (z % 4, y % 4, x % 4);
            let amp = ((lz / 2) * 4 + (ly / 2) * 2 + (lx / 2) + 1) as f64;
            let sign = if (lz + ly + lx) % 2 == 0 { 1.0 } else { -1.0 };
            sign * amp
        });
        assert!(estimate_noise_sigma_3d(volume.view()) > 0.0);
        assert_ne!(
            bm4d_denoise(volume.view(), &lean_config(), None).unwrap(),
            volume
        );
    }

    #[test]
    fn haar_overflow_in_f32_returns_nan_sentinel() {
        let volume = Array3::from_shape_fn((2, 2, 4), |(z, y, x)| {
            let flip = ((z + y + x) % 2 == 0) ^ (x >= 2);
            if flip { f32::MAX } else { -f32::MAX }
        });
        assert!(estimate_noise_sigma_3d(volume.view()).is_nan());
    }

    #[test]
    fn sparse_active_region_inside_heavy_zero_padding_is_estimated_and_denoised() {
        let mut volume = Array3::zeros((16, 64, 64));
        let noise = white_noise(16, 0.25);
        volume
            .slice_mut(ndarray::s![.., 0..12, 0..12])
            .assign(&noise.slice(ndarray::s![.., 0..12, 0..12]));
        let est = estimate_noise_sigma_3d(volume.view());
        assert!((est / 0.25 - 1.0).abs() < 0.25, "got {est}");
        let denoised = crate::bm4d::bm4d_denoise(volume.view(), &lean_config(), None).unwrap();
        assert_ne!(
            denoised.slice(ndarray::s![.., 0..12, 0..12]),
            volume.slice(ndarray::s![.., 0..12, 0..12])
        );
    }

    // Unit-step signal and 1.55x noise SD inside the central square of each plane.
    fn center_amplified(depth: usize, side: usize, sigma: f64, correlated: bool) -> Array3<f64> {
        let raw = white_noise(side.max(depth) + 2, sigma);
        let inner = side * 3 / 10..side * 7 / 10;
        Array3::from_shape_fn((depth, side, side), |(z, y, x)| {
            let noise = if correlated {
                0.6 * raw[[z, y, x + 1]] + 0.25 * (raw[[z, y, x]] + raw[[z, y, x + 2]])
            } else {
                raw[[z, y, x]]
            };
            if inner.contains(&y) && inner.contains(&x) {
                1.0 + 1.55 * noise
            } else {
                noise
            }
        })
    }

    fn estimate_profile(volume: &Array3<f64>) -> NoiseProfile<f64> {
        let mut read =
            |r: std::ops::Range<usize>| Ok(volume.slice(ndarray::s![r, .., ..]).to_owned());
        NoiseProfile::estimate_streaming(volume.dim(), 16, 4, 4, &mut read).unwrap()
    }

    #[test]
    fn noise_field_recovers_a_local_noise_amplification() {
        let profile = estimate_profile(&center_amplified(32, 120, 0.20, false));
        assert!(profile.spatial.is_enabled());
        let inside = profile.spatial.at_cube([12, 56, 56], 4);
        let outside = profile.spatial.at_cube([12, 8, 8], 4);
        let ratio = inside / outside;
        assert!(
            (ratio - 1.55).abs() < 0.155,
            "{inside} / {outside} = {ratio}"
        );
    }

    #[test]
    fn noise_field_stays_uniform_for_stationary_noise_over_a_step() {
        let mut volume = white_noise(120, 0.20)
            .slice(ndarray::s![0..32, .., ..])
            .to_owned();
        volume
            .slice_mut(ndarray::s![.., 36..84, 36..84])
            .mapv_inplace(|v| v + 1.0);
        let profile = estimate_profile(&volume);
        assert!(!profile.spatial.is_enabled());
        assert_eq!(profile.spatial.at_cube([12, 56, 56], 4), 1.0);
    }

    #[test]
    fn fast_path_matches_the_oracle_with_a_noise_field_and_adapted_cube() {
        let volume = center_amplified(16, 64, 0.60, true);
        let profile = estimate_profile(&volume);
        assert!(profile.spatial.is_enabled());
        let mut config = lean_config();
        config.hard.search_window = 3;
        config.wiener.search_window = 3;
        let auto = Bm4dAdaptation::normal_defaults();
        assert!(profile.colored);
        let adapted = config.adapted_for_noise(profile.sigma_global, volume.dim(), true, auto);
        assert_eq!(adapted.wiener.cube_size, 5);
        let fast =
            crate::bm4d::bm4d_denoise_with_adaptation(volume.view(), &config, auto, None).unwrap();
        let oracle = bm4d_denoise_with_adaptation(volume.view(), &config, auto, None).unwrap();
        assert!(fast.iter().zip(&oracle).all(|(a, b)| (a - b).abs() < 1e-10));
    }

    #[test]
    fn color_decision_does_not_depend_on_lag_table_samples() {
        // 8 planes give four 8-voxel cubes, too few for the lag table; 7 planes skip it.
        let volume = center_amplified(8, 16, 0.6, true);
        let shallow = volume.slice(ndarray::s![0..7, .., ..]).to_owned();
        assert!(estimate_profile(&shallow).colored);
        let profile = estimate_profile(&volume);
        assert!(profile.colored);
        assert_eq!(profile.autocorr[0][0][1], 0.0);
    }

    #[test]
    fn strength_scales_the_binned_estimate() {
        use crate::bm4d::bm4d_denoise_with_adaptation as filter;

        let mut rng = StdRng::seed_from_u64(233);
        let volume = Array3::from_shape_simple_fn((32, 128, 128), || {
            let sample: f64 = StandardNormal.sample(&mut rng);
            0.5 + 0.1 * sample
        });
        let mut config = lean_config();
        config.signal_range = Some(1.0);
        config.strength = 0.7;
        for stage in [&mut config.hard, &mut config.wiener] {
            stage.search_window = 1;
            stage.max_matches = 1;
        }
        let single = Bm4dAdaptation::default();
        let binned = Bm4dAdaptation {
            binned_levels: 1,
            ..single
        };
        assert_eq!(config.binned_levels(binned, [32, 128, 128]), 1);
        let fine = filter(volume.view(), &config, single, None).unwrap();
        let half = bin2(volume.view());
        let combine = |strength| {
            let guide = Bm4dConfig { strength, ..config };
            let coarse = filter(half.view(), &guide, single, None).unwrap();
            let residual = coarse - bin2(fine.view());
            &fine + upsample2(residual.view(), 0..32, 128, 128)
        };
        let expected = combine(config.strength);
        let unscaled = combine(1.0);
        let actual = filter(volume.view(), &config, binned, None).unwrap();
        assert!(
            expected
                .iter()
                .zip(&unscaled)
                .any(|(a, b)| (a - b).abs() > 1e-5)
        );
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| (a - b).abs() < 1e-10)
        );
    }

    #[test]
    fn fast_path_matches_the_oracle_with_a_coarse_level() {
        let mut volume = center_amplified(32, 128, 0.30, false);
        volume
            .slice_mut(ndarray::s![15, 64, ..])
            .mapv_inplace(|v| v - 3.0);
        let mut config = lean_config();
        config.hard.search_window = 1;
        config.wiener.search_window = 1;
        config.slab_depth = 5;
        let auto = Bm4dAdaptation::normal_defaults();
        assert!(multiscale_applies(&config, auto, volume.dim()));
        let mut wide = config;
        wide.hard.cube_size = 32;
        assert!(!multiscale_applies(&wide, auto, volume.dim()));
        // A binned plane of 60 x 60 voxels has 225 blocks, too few for the noise model.
        assert!(!multiscale_applies(&config, auto, (32, 120, 120)));
        // The second binned level is the last one.
        let second = auto.for_binned_level();
        assert!(multiscale_applies(&config, second, (64, 256, 256)));
        assert!(!multiscale_applies(
            &config,
            second.for_binned_level(),
            (64, 256, 256)
        ));
        // Only one level fits, so the policies differ only in edge protection.
        assert!(!multiscale_applies(&config, second, (16, 64, 64)));
        let unprotected =
            bm4d_denoise_with_adaptation(volume.view(), &config, second, None).unwrap();
        let oracle = bm4d_denoise_with_adaptation(volume.view(), &config, auto, None).unwrap();
        assert!((0..128).any(|x| (oracle[[14, 64, x]] - unprotected[[14, 64, x]]).abs() > 1e-10));
        let fast =
            crate::bm4d::bm4d_denoise_with_adaptation(volume.view(), &config, auto, None).unwrap();
        assert!(fast.iter().zip(&oracle).all(|(a, b)| (a - b).abs() < 1e-10));
        let single = Bm4dAdaptation {
            binned_levels: 0,
            ..auto
        };
        let plain = crate::bm4d::bm4d_denoise_with_adaptation(volume.view(), &config, single, None)
            .unwrap();
        assert_ne!(fast, plain);

        config.detail = 0.5;
        let mixed =
            crate::bm4d::bm4d_denoise_with_adaptation(volume.view(), &config, auto, None).unwrap();
        let oracle = bm4d_denoise_with_adaptation(volume.view(), &config, auto, None).unwrap();
        assert!(
            mixed
                .iter()
                .zip(&oracle)
                .all(|(a, b)| (a - b).abs() < 1e-10)
        );
    }

    #[test]
    fn local_spectrum_follows_a_change_of_noise_direction() {
        // Noise averaged along x in the left half and along y in the right half.
        let raw = white_noise(130, 0.2);
        let volume = Array3::from_shape_fn((16, 128, 128), |(z, y, x)| {
            if x < 64 {
                0.5 * (raw[[z, y, x]] + raw[[z, y, x + 1]])
            } else {
                0.5 * (raw[[z, y, x]] + raw[[z, y + 1, x]])
            }
        });
        let profile = estimate_profile(&volume);
        assert!(profile.spatial.has_spectrum());
        let base = vec![1.0; 64];
        let mut psd = Vec::new();
        let ratio = |psd: &[f64]| psd[3 * 4] / psd[3];
        profile.spatial.local_psd(&base, 4, [0, 60, 30], &mut psd);
        assert!(ratio(&psd) > 1.5, "{}", ratio(&psd));
        profile.spatial.local_psd(&base, 4, [0, 60, 94], &mut psd);
        assert!(ratio(&psd) < 1.0 / 1.5, "{}", ratio(&psd));
        profile
            .spatial
            .local_psd(&vec![1.0; 125], 5, [0, 60, 30], &mut psd);
        assert!(psd[4 * 5] / psd[4] > 1.5);

        let flat = estimate_profile(
            &white_noise(128, 0.2)
                .slice(ndarray::s![0..16, .., ..])
                .to_owned(),
        );
        assert!(!flat.spatial.has_spectrum());
        flat.spatial.local_psd(&base, 4, [0, 60, 30], &mut psd);
        assert_eq!(psd, base);
    }

    #[test]
    fn column_map_finds_a_noisy_column_along_z() {
        // Every plane adds its own offset to the 4 x 4 column at y 30, x 40.
        let offsets = white_noise(128, 0.2);
        let mut volume = white_noise(128, 0.2)
            .slice(ndarray::s![.., 32..96, 32..96])
            .to_owned();
        for z in 0..128 {
            for y in 30..34 {
                for x in 40..44 {
                    volume[[z, y, x]] += offsets[[z, 0, 0]];
                }
            }
        }
        let profile = estimate_profile(&volume);
        // Voxel variance doubles in the column; its 4 x 4 block mean has 17 times the variance.
        let on_column = profile.spatial.at_cube([8, 30, 40], 4);
        assert!((1.15..1.6).contains(&on_column), "{on_column}");
        assert_eq!(profile.spatial.at_cube([8, 10, 10], 4), 1.0);
        assert_eq!(profile.spatial.at_cube([8, 30, 50], 4), 1.0);
        let excess = profile.spatial.column_excess([8, 30, 40], 4);
        assert!(excess > 2.0, "{excess}");
        assert_eq!(profile.spatial.column_excess([8, 10, 10], 4), 1.0);
        // A 2-voxel cube holds no 4 x 4 mean.
        assert_eq!(profile.spatial.column_excess([8, 30, 40], 2), 1.0);
        // 64 planes give 48 plane pairs, too few for a map.
        let shallow = volume.slice(ndarray::s![..64, .., ..]).to_owned();
        let shallow = estimate_profile(&shallow);
        assert_eq!(shallow.spatial.column_excess([8, 30, 40], 4), 1.0);
        assert_eq!(shallow.spatial.at_cube([8, 30, 40], 4), 1.0);

        let plain = white_noise(128, 0.2)
            .slice(ndarray::s![.., 32..96, 32..96])
            .to_owned();
        assert!(!estimate_profile(&plain).spatial.is_enabled());
    }

    #[test]
    fn wide_stripe_can_raise_the_local_median() {
        let noise = white_noise(128, 0.2);
        let ratio = |width| {
            let mut volume = noise.slice(ndarray::s![.., 32..96, 32..96]).to_owned();
            for z in 0..128 {
                volume
                    .slice_mut(ndarray::s![z, .., 32 - width / 2..32 + width / 2])
                    .mapv_inplace(|v| v + noise[[z, 0, 0]]);
            }
            let profile = estimate_profile(&volume);
            profile.spatial.column_excess([0, 32, 30], 4)
        };
        let narrow = ratio(8_usize);
        let broad = ratio(32);
        assert!(narrow > 1.2, "{narrow}");
        assert_eq!(broad, 1.);
    }

    #[test]
    fn pair_correlation_counts_shared_voxels_and_noise_correlation() {
        let params = Bm4dStageParams::<f64>::default();
        let mut white = [[[0.0; 5]; 5]; 5];
        white[0][0][0] = 1.0;
        let pairs = PairCorrelation::for_stage(true, &white, &params).unwrap();
        let at = |a: Origin, b: Origin, mode: usize| pairs.between(a, b).map(|row| row[mode]);
        let origin = [8, 8, 8];
        for mode in 0..64 {
            assert!((at(origin, origin, mode).unwrap() - 1.0).abs() < 1e-12);
        }
        // The mean mode of cubes one voxel apart shares three of four planes.
        assert!((at(origin, [8, 8, 9], 0).unwrap() - 0.75).abs() < 1e-12);
        assert!((at(origin, [9, 9, 9], 0).unwrap() - 0.75_f64.powi(3)).abs() < 1e-12);
        // The highest mode along x alternates, so a shift of one voxel anticorrelates it.
        assert!(at(origin, [8, 8, 9], 3).unwrap() < -0.5);
        assert_eq!(at(origin, [8, 8, 12], 0), Some(0.0));
        assert_eq!(at(origin, [8, 8, 16], 0), None);

        // Noise correlated along x: brute-force covariance of two shifted mean modes.
        let mut red = white;
        (red[0][0][1], red[0][0][2]) = (0.5, 0.2);
        let pairs = PairCorrelation::for_stage(true, &red, &params).unwrap();
        let lag = |d: usize| [1.0, 0.5, 0.2].get(d).copied().unwrap_or(0.0);
        let covariance = |shift: usize| -> f64 {
            (0..4)
                .flat_map(|u| (0..4).map(move |v| (u, v)))
                .map(|(u, v): (usize, usize)| lag((v + shift).abs_diff(u)) / 4.0)
                .sum()
        };
        let expected = covariance(2) / covariance(0);
        let actual = pairs.between(origin, [8, 8, 10]).unwrap()[0];
        assert!((actual - expected).abs() < 1e-12, "{actual} {expected}");

        let mut gains = Vec::new();
        let white_pairs = PairCorrelation::for_stage(true, &white, &params).unwrap();
        // No table without correlation to describe, and none beyond the size limit.
        assert!(PairCorrelation::for_stage(false, &white, &params).is_none());
        let mut single = params;
        single.max_matches = 1;
        assert!(PairCorrelation::for_stage(true, &white, &single).is_none());
        let mut alone = params;
        alone.search_window = 1;
        assert!(PairCorrelation::for_stage(true, &white, &alone).is_none());
        let mut large = params;
        large.cube_size = 32;
        assert!(PairCorrelation::for_stage(true, &white, &large).is_none());
        // Cubes of a 3-voxel window are at most two voxels apart.
        let mut near = params;
        near.search_window = 3;
        let near_pairs = PairCorrelation::for_stage(true, &white, &near).unwrap();
        assert_eq!(near_pairs.between(origin, [8, 8, 10]).unwrap()[0], 0.5);
        assert!(near_pairs.between(origin, [8, 8, 11]).is_none());
        group_gains(&[origin, [8, 8, 9]], Some(&white_pairs), &mut gains);
        assert!((gains[0] - 1.75_f64.sqrt()).abs() < 1e-12);
        assert!((gains[64] - 0.5).abs() < 1e-12);
        group_gains(&[origin, [8, 8, 16]], Some(&white_pairs), &mut gains);
        assert!(gains.iter().all(|gain| (gain - 1.0).abs() < 1e-12));
        group_gains::<f64>(&[origin, [8, 8, 9]], None, &mut gains);
        assert_eq!(gains, [1.0, 1.0]);

        // Every Haar row of eight cubes against the quadratic form of its basis vector.
        let origins: [Origin; 8] = [
            [8, 8, 8],
            [8, 9, 8],
            [9, 8, 10],
            [8, 8, 11],
            [10, 7, 8],
            [6, 8, 8],
            [8, 12, 9],
            [7, 7, 7],
        ];
        group_gains(&origins, Some(&pairs), &mut gains);
        let basis = haar::<f64>(8);
        for row in 0..8 {
            for mode in [0, 1, 5, 21, 63] {
                let mut variance = 0.0;
                for a in 0..8 {
                    for b in 0..8 {
                        let correlation = pairs.between(origins[a], origins[b]).unwrap()[mode];
                        variance += basis[[row, a]] * basis[[row, b]] * correlation;
                    }
                }
                let expected = variance.max(0.25).sqrt();
                let actual = gains[row * 64 + mode];
                assert!(
                    (actual - expected).abs() < 1e-12,
                    "{row} {mode} {actual} {expected}"
                );
            }
        }
    }

    #[test]
    fn column_variance_adds_up_over_cubes_of_one_plane() {
        let spatial = dct::<f64>(4);
        let mut column = Vec::new();
        let variances = |origins: &[Origin], excess: &[f64], column: &mut Vec<f64>| {
            group_column_variances(origins, excess, &spatial, column);
            column.clone()
        };
        // Amplitude squared is 2^2 - 1 = 3 per cube.
        let same_plane = variances(&[[8, 30, 40], [8, 31, 42]], &[2.0, 2.0], &mut column);
        for kz in 0..4 {
            assert!((same_plane[kz] - 6.0).abs() < 1e-12);
            assert!(same_plane[4 + kz].abs() < 1e-12);
        }
        let apart = variances(&[[8, 30, 40], [12, 30, 40]], &[2.0, 2.0], &mut column);
        assert!(apart.iter().all(|value| (value - 3.0).abs() < 1e-12));
        // One plane apart the z mean shares three of four planes.
        let shifted = variances(&[[8, 30, 40], [9, 30, 40]], &[2.0, 2.0], &mut column);
        assert!((shifted[0] - 3.0 * 1.75).abs() < 1e-12);
        assert!((shifted[4] - 3.0 * 0.25).abs() < 1e-12);
        let one_sided = variances(&[[8, 30, 40], [8, 10, 10]], &[2.0, 1.0], &mut column);
        assert!((one_sided[0] - 1.5).abs() < 1e-12 && (one_sided[4] - 1.5).abs() < 1e-12);
        assert!(variances(&[[8, 30, 40], [8, 31, 42]], &[1.0, 1.0], &mut column).is_empty());

        // The shared in-plane mean of two cubes passes a plain threshold and not the column one.
        let filtered = |column: &[f64]| {
            let mut group = Array4::<f64>::zeros((2, 4, 4, 4));
            group[[0, 1, 0, 0]] = 3.5;
            group[[0, 1, 0, 1]] = 3.5;
            group[[0, 1, 2, 2]] = 3.5;
            let noise = GroupNoise {
                gamma: &[1.0; 2],
                psd: &[1.0; 64],
                column,
                first_order: 1.0 / 3.0,
            };
            hard_threshold_colored(&mut group, 1.0, 1.0, 2.7, &noise);
            [
                group[[0, 1, 0, 0]],
                group[[0, 1, 0, 1]],
                group[[0, 1, 2, 2]],
            ]
        };
        assert_eq!(filtered(&[]), [3.5; 3]);
        assert_eq!(filtered(&same_plane), [0.0, 0.0, 3.5]);
    }

    #[test]
    fn padding_far_from_a_noisy_object_stays_zero() {
        let mut volume = Array3::zeros((16, 64, 64));
        let noise = white_noise(32, 0.25);
        volume
            .slice_mut(ndarray::s![.., 0..32, 0..32])
            .assign(&noise.slice(ndarray::s![0..16, .., ..]).mapv(|v| 0.3 + v));
        let mut config = lean_config();
        config.signal_range = Some(1.0);
        let fast = crate::bm4d::bm4d_denoise(volume.view(), &config, None).unwrap();
        let oracle = bm4d_denoise(volume.view(), &config, None).unwrap();
        assert_ne!(fast[[8, 8, 8]], volume[[8, 8, 8]]);
        assert_eq!(fast[[8, 56, 56]], 0.0);
        assert_eq!(oracle[[8, 56, 56]], 0.0);
    }

    #[test]
    fn wiener_shrinks_the_group_mean_toward_the_background_level() {
        // Two cubes of two voxels: a group at level 0.5 has mean coefficient 0.5 * sqrt(4) = 1.
        let filter = |mean: f64, ripple: f64, background: Option<f64>| {
            let mut group =
                Array4::from_shape_vec((2, 1, 1, 2), vec![mean, ripple, 0.0, 0.0]).unwrap();
            let pilot = group.clone();
            let noise = GroupNoise {
                gamma: &[1.0; 2],
                psd: &[1.0; 2],
                column: &[],
                first_order: 0.0,
            };
            wiener_filter_colored(&mut group, &pilot, 0.5, 1.0, background, &noise);
            group[[0, 0, 0, 0]]
        };
        // Within one sigma of the background the debiased signal power is zero.
        assert_eq!(filter(1.4, 0.1, Some(0.5)), 1.0);
        // Far from it the gain is (d^2 - sigma^2) / d^2 with d = 3.
        assert!((filter(4.0, 0.1, Some(0.5)) - (1.0 + 3.0 * 8.75 / 9.0)).abs() < 1e-12);
        let plain = 4.0 * 16.0 / 16.25;
        assert!((filter(4.0, 0.1, None) - plain).abs() < 1e-12);
        // A constant group is padding and keeps the plain gain.
        assert!((filter(4.0, 0.0, Some(0.5)) - plain).abs() < 1e-12);
    }

    #[test]
    fn search_narrows_only_where_a_binned_level_supplies_coarse_scales() {
        let auto = Bm4dAdaptation::normal_defaults();
        let config = Bm4dConfig::<f64>::default();
        let windows = |config: &Bm4dConfig<f64>, shape, policy| {
            let adapted = config.adapted_for_noise(0.1, shape, false, policy);
            (adapted.hard.search_window, adapted.wiener.search_window)
        };
        assert_eq!(windows(&config, (32, 128, 128), auto), (7, 7));
        assert_eq!(windows(&config, (32, 120, 120), auto), (11, 11));
        let kept = Bm4dAdaptation {
            narrow_search: false,
            ..auto
        };
        assert_eq!(windows(&config, (32, 128, 128), kept), (11, 11));
        let mut narrow = config;
        narrow.hard.search_window = 5;
        assert_eq!(windows(&narrow, (32, 128, 128), auto), (5, 7));
        let known = Bm4dConfig {
            sigma: 0.1,
            ..config
        };
        assert_eq!(windows(&known, (32, 128, 128), auto), (7, 7));
    }

    #[test]
    fn high_noise_raises_only_an_omitted_stage_two_cube_size() {
        let config = Bm4dConfig::<f64>::default();
        let auto = Bm4dAdaptation::normal_defaults();
        let cube = |sigma, shape, colored, policy| {
            config
                .adapted_for_noise(sigma, shape, colored, policy)
                .wiener
                .cube_size
        };
        assert_eq!(cube(0.14, (8, 8, 8), true, auto), 5);
        assert_eq!(cube(0.13, (8, 8, 8), true, auto), 4);
        assert_eq!(cube(0.5, (8, 8, 8), false, auto), 4);
        assert_eq!(cube(0.5, (4, 8, 8), true, auto), 4);
        assert_eq!(cube(0.5, (8, 8, 8), true, Bm4dAdaptation::default()), 4);
        let adapted = config.adapted_for_noise(0.5, (8, 8, 8), true, auto);
        assert_eq!(adapted.wiener.max_matches, 32);
        assert_eq!(adapted.threshold, 2.8);

        let mut noise = NoiseProfile::<f64>::white(8, 0.5, 4, 4);
        let mut unread = |_: std::ops::Range<usize>| Err("a white profile reads nothing".into());
        noise.set_wiener_size((8, 8, 8), 5, &mut unread).unwrap();
        assert_eq!(noise.psd(true), vec![1.0; 125]);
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
