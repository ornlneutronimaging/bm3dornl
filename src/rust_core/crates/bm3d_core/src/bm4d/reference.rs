use ndarray::{Array3, Array4, ArrayView3, Zip, s};

use crate::{
    Bm3dFloat,
    pipeline::{Bm3dMode, reference_positions},
};

use super::{
    Bm4dAdaptation, Bm4dConfig, Bm4dStageParams, check_haar_cube, check_nonnegative,
    matching::{MatchContext, Origin, group_origins},
    noise::{MIN_PLANE_BLOCKS, NoiseProfile, SpatialNoiseField},
    pyramid::{MIN_PYRAMID_EDGE, bin2, upsample2},
    transforms::{dct, haar, kaiser_window_3d, transform},
};

pub type ProgressCallback<'a> = dyn Fn(usize, usize) -> Result<(), String> + 'a;

const KAISER_BETA: f64 = 2.0;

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
    let mut noise = if config.sigma == F::zero() {
        NoiseProfile::estimate_streaming(
            noisy.dim(),
            config.slab_depth.min(depth),
            config.hard.cube_size,
            config.wiener.cube_size,
            &mut read_slice,
        )?
    } else {
        NoiseProfile::white(
            depth,
            config.sigma / range,
            config.hard.cube_size,
            config.wiener.cube_size,
        )
    };
    check_nonnegative(noise.sigma_global, "normalized sigma")?;
    if noise.sigma_global == F::zero() {
        return identity(volume, total, progress);
    }

    let adapted =
        config.adapted_for_noise(noise.sigma_global, noisy.dim(), noise.colored, adaptation);
    noise.set_wiener_size(noisy.dim(), adapted.wiener.cube_size, &mut read_slice)?;
    let wiener_grid = reference_grid(volume, &adapted.wiener)?;
    let total = hard_count + reference_count(&wiener_grid);
    let adapt_hard = adaptation.adapt_hard_match_threshold;
    let adapt_wiener = adaptation.adapt_wiener_match_threshold;

    let coarse = if multiscale_applies(config, adaptation, noisy.dim()) {
        let waiting = |_: usize, _: usize| report_progress(progress, 0, total);
        let binned = bin2(noisy.view()).mapv_into(|value| value * range + origin);
        let coarse = denoise_with(binned.view(), config, adaptation, Some(&waiting), stage)?;
        Some(coarse.mapv_into(|value| (value - origin) / range))
    } else {
        None
    };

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
    let estimate = match coarse {
        Some(mut correction) => {
            correction -= &bin2(estimate.view());
            estimate + upsample2(correction.view(), 0..depth, rows, cols)
        }
        None => estimate,
    };
    let estimate = finite_estimate(estimate.mapv(|value| value * range + origin))?;
    if pending == 1 {
        report_progress(progress, total, total)?;
    }
    Ok(estimate)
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

    let mut numerator = Array3::<F>::zeros(noisy.dim());
    let mut denominator = Array3::<F>::zeros(noisy.dim());
    let mut gamma = Vec::new();
    let mut local_psd = Vec::new();
    let mut completed = 0;
    let [zs, ys, xs] = &grid;
    for &z in zs {
        for &y in ys {
            for &x in xs {
                let origins = group_origins(matching_volume, [z, y, x], params, mode, &ctx);
                let group_basis = haar(origins.len());
                group_correlation_scales(&origins, &noise.autocorr, noise.colored, &mut gamma);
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
                let psd = &local_psd[..];
                let weight = match mode {
                    Bm3dMode::HardThreshold => hard_threshold_colored(
                        &mut group, sigma_g, rel_sigma, threshold, &gamma, psd,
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
                            &gamma,
                            psd,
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

/// Whether a 2x binned level is filtered first.
///
/// Needs an estimated sigma, at least 32 voxels per axis, and a binned volume that holds
/// the stage cubes (5 voxels after adaptation) and the 256 blocks per plane of the noise model.
pub(super) fn multiscale_applies<F: Bm3dFloat>(
    config: &Bm4dConfig<F>,
    adaptation: Bm4dAdaptation,
    (depth, rows, cols): (usize, usize, usize),
) -> bool {
    let edge = depth.min(rows).min(cols);
    let cube = config.hard.cube_size.max(config.wiener.cube_size).max(5);
    adaptation.multiscale
        && config.sigma == F::zero()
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

/// Group-axis Haar correlation gains (Mäkinen et al. 2020, Eq. 15–17).
pub(super) fn group_correlation_scales<F: Bm3dFloat>(
    origins: &[Origin],
    autocorr: &[[[F; 5]; 5]; 5],
    colored: bool,
    out: &mut Vec<F>,
) {
    let k = origins.len();
    out.clear();
    if !colored || k <= 1 {
        out.resize(k, F::one());
        return;
    }
    let mut r = vec![0.0_f64; k * k];
    for a in 0..k {
        r[a * k + a] = 1.0;
        for b in (a + 1)..k {
            let dz = origins[a][0].abs_diff(origins[b][0]);
            let dy = origins[a][1].abs_diff(origins[b][1]);
            let dx = origins[a][2].abs_diff(origins[b][2]);
            if dz <= 4 && dy <= 4 && dx <= 4 {
                let val = autocorr[dz][dy][dx].to_f64().unwrap_or(0.0);
                r[a * k + b] = val;
                r[b * k + a] = val;
            }
        }
    }
    out.reserve(k);
    for g in 0..k {
        let var = if g == 0 {
            r.iter().sum::<f64>() / k as f64
        } else {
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
        };
        out.push(F::from_f64_c(var.max(0.25).sqrt()));
    }
}

#[cfg(test)]
pub(super) fn hard_threshold<F: Bm3dFloat>(group: &mut Array4<F>, cutoff: F) -> F {
    let k = group.dim().0;
    let cube_len = group.len() / k.max(1);
    let gamma = vec![F::one(); k];
    let psd = vec![F::one(); cube_len];
    hard_threshold_colored(group, cutoff, F::one(), F::one(), &gamma, &psd)
}

// Eq. 5, 8 and 14 (Maggioni et al. 2013).
pub(super) fn hard_threshold_colored<F: Bm3dFloat>(
    group: &mut Array4<F>,
    sigma_group: F,
    rel_sigma: F,
    threshold: F,
    gamma: &[F],
    psd: &[F],
) -> F {
    let cube_len = psd.len();
    let values = group.as_slice_mut().expect("contiguous 4D group");
    let mut retained = 1_usize;
    for (g, cube) in values.chunks_exact_mut(cube_len).enumerate() {
        let base = threshold * sigma_group * gamma[g];
        let skip = usize::from(g == 0);
        for (coeff, &p) in cube.iter_mut().zip(psd).skip(skip) {
            if coeff.abs() < base * p {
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
    wiener_filter_colored(group, pilot, sigma, F::one(), None, &gamma, &psd)
}

// Eq. 10–12 and 15–16 (Maggioni et al. 2013).
pub(super) fn wiener_filter_colored<F: Bm3dFloat>(
    group: &mut Array4<F>,
    pilot: &Array4<F>,
    sigma_group: F,
    rel_sigma: F,
    background: Option<F>,
    gamma: &[F],
    psd: &[F],
) -> F {
    let k = group.dim().0;
    let cube_len = psd.len();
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
        let gg = gamma[g];
        let row_sigma = sigma_group * gg;
        let row_rel = rel_sigma * gg;
        for (k_idx, ((observed, &estimate), &p)) in
            obs_cube.iter_mut().zip(pil_cube).zip(psd).enumerate()
        {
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
            let noise = (sigma_gk / scale).powi(2);
            let power = (amplitude / scale).powi(2);
            // Stage one keeps the noisy group mean, so its power is debiased as in the
            // positive-part James-Stein rule (Efron and Morris 1973, JASA 68).
            let signal = if target.is_some() {
                (power - noise).max(F::zero())
            } else {
                power
            };
            let gain = signal / (signal + noise);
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
    fn fast_path_matches_the_oracle_with_a_coarse_level() {
        let volume = center_amplified(32, 128, 0.30, false);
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
        let fast =
            crate::bm4d::bm4d_denoise_with_adaptation(volume.view(), &config, auto, None).unwrap();
        let oracle = bm4d_denoise_with_adaptation(volume.view(), &config, auto, None).unwrap();
        assert!(fast.iter().zip(&oracle).all(|(a, b)| (a - b).abs() < 1e-10));
        let single = Bm4dAdaptation {
            multiscale: false,
            ..auto
        };
        let plain = crate::bm4d::bm4d_denoise_with_adaptation(volume.view(), &config, single, None)
            .unwrap();
        assert_ne!(fast, plain);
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
            wiener_filter_colored(
                &mut group, &pilot, 0.5, 1.0, background, &[1.0; 2], &[1.0; 2],
            );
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
