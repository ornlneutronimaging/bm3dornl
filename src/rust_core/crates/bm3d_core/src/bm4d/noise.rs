use std::ops::Range;

use ndarray::{Array2, Array3, ArrayView2, ArrayView3, s};
use rayon::prelude::*;

use crate::Bm3dFloat;

use super::transforms::{dct, spatial_cube};

const GAUSSIAN_MAD_SCALE: f64 = 0.6745;
// Asymptotic variance 4 / (4 * 0.6745^2 * phi(0.6745)^2) = 5.44, times 1.5 safety factor.
const MAD_VARIANCE_FLOOR: f64 = 8.16;
const MAX_BLOCKS_PER_SLAB: usize = 4096;
const MAX_SPECTRUM_BYTES: usize = 32 * 1024 * 1024;
const MIN_PLANE_BLOCKS: usize = 256;
const MIN_DCT_CUBES: usize = 8;
// Quietest fraction of interior blocks ranked by orthogonal 4-neighbor DC gradient.
const QUIET_GRADIENT_QUANTILE: f64 = 0.30;

enum DctSpectrum {
    Estimated {
        sigma: f64,
        shrunk_var: Vec<f64>,
        alpha: f64,
        median_active: usize,
    },
    TooFewCubes,
}

/// Noise level, 3D transform root-PSDs, and short-lag autocorrelation on the working scale.
pub(super) struct NoiseProfile<F: Bm3dFloat> {
    pub sigma_global: F,
    pub sigma_z: Vec<F>,
    pub psd_hard: Vec<F>,
    pub psd_wiener: Vec<F>,
    pub autocorr: [[[F; 5]; 5]; 5],
    pub colored: bool,
}

/// Mean noise SD across the planes covered by each cube along axis 0.
pub(super) fn compute_cube_sigmas<F: Bm3dFloat>(sigma_z: &[F], size: usize) -> Vec<F> {
    if sigma_z.len() < size || size == 0 {
        return Vec::new();
    }
    let first = sigma_z[0];
    if sigma_z.iter().all(|&s| s == first) {
        return vec![first; sigma_z.len() - size + 1];
    }
    (0..=sigma_z.len() - size)
        .map(|z| {
            let window = &sigma_z[z..z + size];
            let max_abs = window
                .iter()
                .fold(0.0_f64, |acc, &s| acc.max(s.to_f64().unwrap_or(0.0).abs()));
            if max_abs == 0.0 {
                return F::zero();
            }
            if !max_abs.is_finite() {
                return F::infinity();
            }
            let mean_scaled_sq = window
                .iter()
                .map(|&s| (s.to_f64().unwrap_or(0.0) / max_abs).powi(2))
                .sum::<f64>()
                / size as f64;
            F::from_f64_c(max_abs * mean_scaled_sq.sqrt())
        })
        .collect()
}

impl<F: Bm3dFloat> NoiseProfile<F> {
    pub fn white(depth: usize, sigma: F, hard_size: usize, wiener_size: usize) -> Self {
        let mut autocorr = [[[F::zero(); 5]; 5]; 5];
        autocorr[0][0][0] = F::one();
        Self {
            sigma_global: sigma,
            sigma_z: vec![sigma; depth],
            psd_hard: vec![F::one(); hard_size.pow(3)],
            psd_wiener: vec![F::one(); wiener_size.pow(3)],
            autocorr,
            colored: false,
        }
    }

    pub fn cube_sigmas(&self, size: usize) -> Vec<F> {
        compute_cube_sigmas(&self.sigma_z, size)
    }

    pub fn psd(&self, is_wiener: bool) -> &[F] {
        if is_wiener {
            &self.psd_wiener
        } else {
            &self.psd_hard
        }
    }

    /// Estimate per-plane noise SD, 3D PSD, and 3D autocorrelation from normalized slabs.
    pub fn estimate_streaming(
        (depth, rows, cols): (usize, usize, usize),
        slab_depth: usize,
        hard_size: usize,
        wiener_size: usize,
        read_normalized: &mut impl FnMut(Range<usize>) -> Result<Array3<F>, String>,
    ) -> Result<Self, String> {
        if depth < 4 || rows < 4 || cols < 4 {
            let sigma = estimate_haar_streaming((depth, rows, cols), read_normalized)?;
            return Ok(Self::white(depth, sigma, hard_size, wiener_size));
        }

        let (sigma_4, var4, alpha4, median_active_4) =
            match estimate_3d_dct_spectrum((depth, rows, cols), 4, 16, read_normalized)? {
                DctSpectrum::Estimated {
                    sigma,
                    shrunk_var,
                    alpha,
                    median_active,
                } => (sigma, shrunk_var, alpha, median_active),
                DctSpectrum::TooFewCubes => {
                    let sigma = estimate_haar_streaming((depth, rows, cols), read_normalized)?;
                    return Ok(Self::white(depth, sigma, hard_size, wiener_size));
                }
            };
        if !sigma_4.is_finite() {
            return Err("normalized sigma must be finite and nonnegative".into());
        }
        if sigma_4 == 0.0 {
            return Ok(Self::white(depth, F::zero(), hard_size, wiener_size));
        }

        let mut psd_from_size = |size: usize| -> Result<Vec<F>, String> {
            if size == 4 {
                return Ok(var4.iter().map(|&v| F::from_f64_c(v.sqrt())).collect());
            }
            match estimate_3d_dct_spectrum((depth, rows, cols), size, 16, read_normalized)? {
                DctSpectrum::Estimated { shrunk_var, .. } => Ok(shrunk_var
                    .iter()
                    .map(|&v| F::from_f64_c(v.sqrt()))
                    .collect()),
                DctSpectrum::TooFewCubes => Ok(vec![F::one(); size.pow(3)]),
            }
        };
        let psd_hard = psd_from_size(hard_size)?;
        let psd_wiener = if wiener_size == hard_size {
            psd_hard.clone()
        } else {
            psd_from_size(wiener_size)?
        };

        let mut autocorr = [[[F::zero(); 5]; 5]; 5];
        autocorr[0][0][0] = F::one();
        let mut colored = alpha4 > 0.0;
        if colored && depth >= 8 && rows >= 8 && cols >= 8 {
            match estimate_3d_dct_spectrum((depth, rows, cols), 8, 8, read_normalized)? {
                DctSpectrum::Estimated {
                    shrunk_var: var8,
                    alpha: alpha8,
                    ..
                } if alpha8 > 0.0 => {
                    autocorr = autocorr_from_dct8(&var8);
                }
                _ => {
                    colored = false;
                }
            }
        }

        // Parseval ratio between the 15 in-plane 4x4 AC modes and total 3D variance.
        let mut inplane_ac_sum = 0.0;
        for ky in 0..4 {
            for kx in 0..4 {
                if ky == 0 && kx == 0 {
                    continue;
                }
                let mean_kz = (0..4).map(|kz| var4[(kz * 4 + ky) * 4 + kx]).sum::<f64>() * 0.25;
                inplane_ac_sum += mean_kz;
            }
        }
        let c_ac = (inplane_ac_sum / 15.0).sqrt().max(1e-12);

        let mut sigma_global = F::from_f64_c(sigma_4);
        let mut sigma_z = vec![sigma_global; depth];
        if median_active_4 >= MIN_PLANE_BLOCKS {
            let basis4 = dct::<f64>(4);
            let mut plane_sigmas = Vec::with_capacity(depth);
            let step = slab_depth.max(1).min(depth);
            for start in (0..depth).step_by(step) {
                let end = (start + step).min(depth);
                let slab = read_normalized(start..end)?;
                let chunk: Result<Vec<f64>, String> =
                    (0..slab.dim().0)
                        .into_par_iter()
                        .map(|dz| {
                            Ok(estimate_plane_sigma_2d(
                                slab.index_axis(ndarray::Axis(0), dz),
                                &basis4,
                            )? / c_ac)
                        })
                        .collect();
                plane_sigmas.extend(chunk?);
            }
            let max_s = plane_sigmas.iter().copied().fold(0.0_f64, f64::max);
            if max_s > 0.0 && max_s.is_finite() {
                let scaled_mean =
                    plane_sigmas.iter().map(|&s| s / max_s).sum::<f64>() / depth as f64;
                let scaled_var = plane_sigmas
                    .iter()
                    .map(|&s| (s / max_s - scaled_mean).powi(2))
                    .sum::<f64>()
                    / depth as f64;
                let cv = if scaled_mean > 0.0 {
                    scaled_var.sqrt() / scaled_mean
                } else {
                    0.0
                };
                let effective_blocks = (QUIET_GRADIENT_QUANTILE * median_active_4 as f64).max(32.0);
                let cv_floor = 3.0 * 1.36 / (15.0 * effective_blocks).sqrt();
                let rms = max_s
                    * (plane_sigmas
                        .iter()
                        .map(|&s| (s / max_s).powi(2))
                        .sum::<f64>()
                        / depth as f64)
                        .sqrt();
                if !rms.is_finite() {
                    return Err("normalized sigma must be finite and nonnegative".into());
                }
                sigma_global = F::from_f64_c(rms);
                if cv > cv_floor {
                    sigma_z = plane_sigmas
                        .into_iter()
                        .map(|s| F::from_f64_c(s.max(0.25 * rms)))
                        .collect();
                } else {
                    sigma_z.fill(sigma_global);
                }
            } else if !max_s.is_finite() {
                return Err("normalized sigma must be finite and nonnegative".into());
            }
        }

        Ok(Self {
            sigma_global,
            sigma_z,
            psd_hard,
            psd_wiener,
            autocorr,
            colored,
        })
    }
}

/// Estimate noise sigma in input units using 3D DCT subband MAD with constant-padding exclusion.
///
/// Uses up to 16 evenly spaced slabs. Falls back to the finest Haar HHH band
/// when an axis is shorter than four samples or yields fewer than eight cubes.
/// Returns zero below two samples on an axis, and NaN when a coefficient is nonfinite.
pub fn estimate_noise_sigma_3d<F: Bm3dFloat>(volume: ArrayView3<F>) -> F {
    let (depth, rows, cols) = volume.dim();
    if depth < 2 || rows < 2 || cols < 2 {
        return F::zero();
    }
    let mut read = |range: Range<usize>| Ok(volume.slice(s![range, .., ..]).to_owned());
    if depth < 4 || rows < 4 || cols < 4 {
        return estimate_haar_streaming((depth, rows, cols), &mut read)
            .unwrap_or_else(|_| F::nan());
    }
    match estimate_3d_dct_spectrum((depth, rows, cols), 4, 16, &mut read) {
        Ok(DctSpectrum::Estimated { sigma, .. }) => {
            let value = F::from_f64_c(sigma);
            if value.is_finite() { value } else { F::nan() }
        }
        Ok(DctSpectrum::TooFewCubes) => {
            estimate_haar_streaming((depth, rows, cols), &mut read).unwrap_or_else(|_| F::nan())
        }
        Err(_) => F::nan(),
    }
}

fn sample_slab_start(sample: usize, blocks: usize, samples: usize, size: usize) -> usize {
    size * (sample * (blocks - 1) / (samples - 1).max(1))
}

/// Select low-gradient interior indices using 4-neighbor DC differences on a 2D block grid.
fn quiet_grid_indices(dc: &[f64], active: &[bool], gh: usize, gw: usize) -> Vec<usize> {
    if gh < 3 || gw < 3 {
        return Vec::new();
    }
    let mut candidates: Vec<(f64, usize)> = Vec::new();
    for r in 1..gh - 1 {
        for c in 1..gw - 1 {
            let idx = r * gw + c;
            let up = (r - 1) * gw + c;
            let down = (r + 1) * gw + c;
            let left = r * gw + (c - 1);
            let right = r * gw + (c + 1);
            if active[idx] && active[up] && active[down] && active[left] && active[right] {
                let center = dc[idx];
                let grad = (dc[up] - center).abs()
                    + (dc[down] - center).abs()
                    + (dc[left] - center).abs()
                    + (dc[right] - center).abs();
                if grad.is_finite() {
                    candidates.push((grad, idx));
                }
            }
        }
    }
    if candidates.len() < 64 {
        return Vec::new();
    }
    let keep = ((candidates.len() as f64 * QUIET_GRADIENT_QUANTILE).round() as usize)
        .clamp(32, candidates.len());
    let cmp = |a: &(f64, usize), b: &(f64, usize)| {
        a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
    };
    let (_, &mut (cutoff, _), _) = candidates.select_nth_unstable_by(keep - 1, cmp);
    candidates
        .into_iter()
        .filter(|&(g, _)| g <= cutoff)
        .map(|(_, idx)| idx)
        .collect()
}

fn estimate_3d_dct_spectrum<F: Bm3dFloat>(
    (depth, rows, cols): (usize, usize, usize),
    size: usize,
    max_slabs: usize,
    read: &mut impl FnMut(Range<usize>) -> Result<Array3<F>, String>,
) -> Result<DctSpectrum, String> {
    let z_blocks = depth / size;
    let samples = z_blocks.min(max_slabs);
    let ny = rows / size;
    let nx = cols / size;
    let len = size.checked_pow(3).ok_or("cube_size is too large")?;
    if samples == 0 || ny == 0 || nx == 0 {
        return Ok(DctSpectrum::TooFewCubes);
    }

    let total_xy = ny * nx;
    let bytes_per_cube = len.saturating_mul(std::mem::size_of::<f64>()).max(8);
    let max_blocks_per_slab =
        (MAX_SPECTRUM_BYTES / samples.max(1) / bytes_per_cube).min(MAX_BLOCKS_PER_SLAB);
    if max_blocks_per_slab == 0 {
        return Ok(DctSpectrum::TooFewCubes);
    }
    let common_stride =
        ((total_xy as f64 / max_blocks_per_slab as f64).sqrt().ceil() as usize).max(1);
    let mut stride_y = common_stride.min(ny);
    let max_gx = (max_blocks_per_slab / ny.div_ceil(stride_y).max(1)).max(1);
    let mut stride_x = common_stride.max(nx.div_ceil(max_gx)).min(nx);
    while ny.div_ceil(stride_y) * nx.div_ceil(stride_x) > max_blocks_per_slab {
        if ny.div_ceil(stride_y) >= nx.div_ceil(stride_x) && stride_y < ny {
            stride_y += 1;
        } else if stride_x < nx {
            stride_x += 1;
        } else {
            break;
        }
    }
    let gy = ny.div_ceil(stride_y);
    let gx = nx.div_ceil(stride_x);
    let Some(sampled_cubes) = samples.checked_mul(gy).and_then(|n| n.checked_mul(gx)) else {
        return Ok(DctSpectrum::TooFewCubes);
    };
    let Some(total_bytes) = sampled_cubes.checked_mul(bytes_per_cube) else {
        return Ok(DctSpectrum::TooFewCubes);
    };
    if sampled_cubes < MIN_DCT_CUBES || total_bytes > MAX_SPECTRUM_BYTES {
        return Ok(DctSpectrum::TooFewCubes);
    }
    let basis = dct::<f64>(size);

    // Store each sampled cube once in a flat buffer and select subsets by cube index.
    let mut coeffs_flat = Vec::with_capacity(sampled_cubes * len);
    let mut active_indices = Vec::new();
    let mut quiet_indices = Vec::new();
    let mut plane_active_counts = Vec::with_capacity(samples);
    let mut cube = vec![0.0_f64; len];
    let mut scratch = vec![0.0_f64; size];

    for sample in 0..samples {
        let z0 = sample_slab_start(sample, z_blocks, samples, size);
        let slab = read(z0..z0 + size)?;
        if slab.iter().any(|v| !v.is_finite()) {
            return Err("normalized sigma must be finite and nonnegative".into());
        }
        let slab_cube_base = coeffs_flat.len() / len;
        let mut slab_dc = Vec::with_capacity(gy * gx);
        let mut slab_act = Vec::with_capacity(gy * gx);
        let mut slab_active = 0_usize;

        for by in (0..ny).step_by(stride_y) {
            for bx in (0..nx).step_by(stride_x) {
                let y0 = by * size;
                let x0 = bx * size;
                let half = (size / 2).max(1);
                let mut octant_lo = [f64::INFINITY; 8];
                let mut octant_hi = [f64::NEG_INFINITY; 8];
                for dz in 0..size {
                    let oz = usize::from(dz >= half) * 4;
                    for dy in 0..size {
                        let oy = usize::from(dy >= half) * 2;
                        for dx in 0..size {
                            let oct = oz + oy + usize::from(dx >= half);
                            let v = slab[[dz, y0 + dy, x0 + dx]].to_f64().unwrap_or(f64::NAN);
                            octant_lo[oct] = octant_lo[oct].min(v);
                            octant_hi[oct] = octant_hi[oct].max(v);
                            cube[(dz * size + dy) * size + dx] = v;
                        }
                    }
                }
                spatial_cube(&mut cube, basis.view(), &mut scratch);
                if cube.iter().any(|v| !v.is_finite()) {
                    return Err("normalized sigma must be finite and nonnegative".into());
                }
                let cube_index = coeffs_flat.len() / len;
                coeffs_flat.extend_from_slice(&cube);
                let is_active = octant_lo.iter().zip(&octant_hi).all(|(lo, hi)| hi > lo);
                slab_dc.push(cube[0]);
                slab_act.push(is_active);
                if is_active {
                    slab_active += 1;
                    active_indices.push(cube_index);
                }
            }
        }
        let slab_sampled = slab_dc.len();
        let scaled_active = (slab_active * total_xy)
            .checked_div(slab_sampled)
            .unwrap_or(0);
        plane_active_counts.push(scaled_active);

        if scaled_active >= MIN_PLANE_BLOCKS {
            for local_idx in quiet_grid_indices(&slab_dc, &slab_act, gy, gx) {
                quiet_indices.push(slab_cube_base + local_idx);
            }
        }
    }

    let total_cubes = coeffs_flat.len() / len;
    if total_cubes < MIN_DCT_CUBES {
        return Ok(DctSpectrum::TooFewCubes);
    }

    let median_active = median_usize(&mut plane_active_counts);
    let all_indices: Vec<usize>;
    let selected: &[usize] = if median_active >= MIN_PLANE_BLOCKS && quiet_indices.len() >= 64 {
        &quiet_indices
    } else if active_indices.len() >= MIN_DCT_CUBES {
        &active_indices
    } else {
        all_indices = (0..total_cubes).collect();
        &all_indices
    };
    let count = selected.len();

    let mut sigmas = vec![0.0_f64; len];
    let mut band = Vec::with_capacity(count);
    for (k, slot) in sigmas.iter_mut().enumerate().skip(1) {
        band.clear();
        band.extend(selected.iter().map(|&idx| coeffs_flat[idx * len + k]));
        *slot = mad_f64(&mut band)? / GAUSSIAN_MAD_SCALE;
    }
    let max_ac = sigmas[1..].iter().copied().fold(0.0_f64, f64::max);
    if max_ac <= 0.0 {
        return Ok(DctSpectrum::TooFewCubes);
    }

    // Separable low-frequency extrapolation for the 3D DC variance, scaled by max_ac.
    let idx = |kz: usize, ky: usize, kx: usize| (kz * size + ky) * size + kx;
    let v100 = (sigmas[idx(1, 0, 0)] / max_ac).powi(2);
    let v010 = (sigmas[idx(0, 1, 0)] / max_ac).powi(2);
    let v001 = (sigmas[idx(0, 0, 1)] / max_ac).powi(2);
    let v110 = (sigmas[idx(1, 1, 0)] / max_ac).powi(2);
    let v101 = (sigmas[idx(1, 0, 1)] / max_ac).powi(2);
    let v011 = (sigmas[idx(0, 1, 1)] / max_ac).powi(2);
    let s1 = (v100 + v010 + v001) / 3.0;
    let s2 = (v110 + v101 + v011) / 3.0;
    let dc_var = (if s2 > 0.0 { s1 * s1 / s2 } else { s1 })
        .max(v100)
        .max(v010)
        .max(v001);
    sigmas[0] = max_ac * dc_var.sqrt();
    if sigmas.iter().any(|s| !s.is_finite()) {
        return Err("normalized sigma must be finite and nonnegative".into());
    }

    let max_s = sigmas.iter().copied().fold(0.0_f64, f64::max);
    if max_s <= 0.0 {
        return Ok(DctSpectrum::Estimated {
            sigma: 0.0,
            shrunk_var: vec![1.0; len],
            alpha: 0.0,
            median_active,
        });
    }
    let scaled_mean_var = sigmas.iter().map(|&s| (s / max_s).powi(2)).sum::<f64>() / len as f64;
    let sigma = max_s * scaled_mean_var.sqrt();
    if !sigma.is_finite() {
        return Err("normalized sigma must be finite and nonnegative".into());
    }
    let raw_psd_var: Vec<f64> = sigmas
        .iter()
        .map(|&s| (s / max_s).powi(2) / scaled_mean_var)
        .collect();

    // Empirical Bayes shrinkage toward white noise (1.0) under finite-sample MAD variance.
    let ac_len = (len - 1) as f64;
    let ac_mean = raw_psd_var[1..].iter().sum::<f64>() / ac_len;
    let psd_dispersion = raw_psd_var[1..]
        .iter()
        .map(|&v| (v - ac_mean).powi(2))
        .sum::<f64>()
        / ac_len;
    let noise_floor = MAD_VARIANCE_FLOOR / count as f64;
    let alpha = if psd_dispersion > noise_floor {
        (1.0 - noise_floor / psd_dispersion).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut shrunk_var: Vec<f64> = raw_psd_var
        .into_iter()
        .map(|v| (1.0 - alpha) + alpha * v)
        .collect();
    let norm = shrunk_var.iter().sum::<f64>() / len as f64;
    if norm > 0.0 {
        for v in &mut shrunk_var {
            *v /= norm;
        }
    }

    Ok(DctSpectrum::Estimated {
        sigma,
        shrunk_var,
        alpha,
        median_active,
    })
}

fn estimate_plane_sigma_2d<F: Bm3dFloat>(
    plane: ArrayView2<F>,
    basis4: &Array2<f64>,
) -> Result<f64, String> {
    let (rows, cols) = plane.dim();
    let ny = rows / 4;
    let nx = cols / 4;
    let total = ny * nx;
    if total == 0 {
        return Ok(0.0);
    }
    let stride = ((total as f64 / MAX_BLOCKS_PER_SLAB as f64).sqrt().ceil() as usize).max(1);
    let gy = ny.div_ceil(stride);
    let gx = nx.div_ceil(stride);
    let mut all_patches: Vec<[f64; 15]> = Vec::with_capacity(gy * gx);
    let mut active_indices = Vec::new();
    let mut dc_grid = Vec::with_capacity(gy * gx);
    let mut act_grid = Vec::with_capacity(gy * gx);
    let b = [0, 1, 2, 3].map(|r| [0, 1, 2, 3].map(|c| basis4[[r, c]]));

    for by in (0..ny).step_by(stride) {
        for bx in (0..nx).step_by(stride) {
            let y0 = by * 4;
            let x0 = bx * 4;
            let mut patch = [[0.0_f64; 4]; 4];
            let mut quad_lo = [f64::INFINITY; 4];
            let mut quad_hi = [f64::NEG_INFINITY; 4];
            for dy in 0..4 {
                let qy = usize::from(dy >= 2) * 2;
                for dx in 0..4 {
                    let q = qy + usize::from(dx >= 2);
                    let v = plane[[y0 + dy, x0 + dx]].to_f64().unwrap_or(f64::NAN);
                    quad_lo[q] = quad_lo[q].min(v);
                    quad_hi[q] = quad_hi[q].max(v);
                    patch[dy][dx] = v;
                }
            }
            let mut temp = [[0.0_f64; 4]; 4];
            for (dy, row) in patch.iter().enumerate() {
                for (kx, bk) in b.iter().enumerate() {
                    temp[dy][kx] =
                        bk[0] * row[0] + bk[1] * row[1] + bk[2] * row[2] + bk[3] * row[3];
                }
            }
            let dc = b[0][0] * temp[0][0]
                + b[0][1] * temp[1][0]
                + b[0][2] * temp[2][0]
                + b[0][3] * temp[3][0];
            let mut ac = [0.0_f64; 15];
            let mut idx = 0;
            for (ky, bky) in b.iter().enumerate() {
                for kx in 0..4 {
                    if ky == 0 && kx == 0 {
                        continue;
                    }
                    ac[idx] = bky[0] * temp[0][kx]
                        + bky[1] * temp[1][kx]
                        + bky[2] * temp[2][kx]
                        + bky[3] * temp[3][kx];
                    idx += 1;
                }
            }
            if !dc.is_finite() || ac.iter().any(|v| !v.is_finite()) {
                return Err("normalized sigma must be finite and nonnegative".into());
            }
            let is_active = quad_lo.iter().zip(&quad_hi).all(|(lo, hi)| hi > lo);
            let patch_idx = all_patches.len();
            dc_grid.push(dc);
            act_grid.push(is_active);
            if is_active {
                active_indices.push(patch_idx);
            }
            all_patches.push(ac);
        }
    }

    let scaled_active = (active_indices.len() * total)
        .checked_div(all_patches.len())
        .unwrap_or(0);
    let quiet_indices = if scaled_active >= MIN_PLANE_BLOCKS {
        quiet_grid_indices(&dc_grid, &act_grid, gy, gx)
    } else {
        Vec::new()
    };

    let all_indices: Vec<usize>;
    let selected: &[usize] = if quiet_indices.len() >= 32 {
        &quiet_indices
    } else if active_indices.len() >= MIN_DCT_CUBES {
        &active_indices
    } else {
        all_indices = (0..all_patches.len()).collect();
        &all_indices
    };
    if selected.is_empty() {
        return Ok(0.0);
    }
    let mut band = Vec::with_capacity(selected.len());
    let mut sub_sigmas = [0.0_f64; 15];
    for (k, slot) in sub_sigmas.iter_mut().enumerate() {
        band.clear();
        band.extend(selected.iter().map(|&idx| all_patches[idx][k]));
        *slot = mad_f64(&mut band)? / GAUSSIAN_MAD_SCALE;
    }
    let max_s = sub_sigmas.iter().copied().fold(0.0_f64, f64::max);
    if max_s <= 0.0 {
        return Ok(0.0);
    }
    let rms = max_s * (sub_sigmas.iter().map(|&s| (s / max_s).powi(2)).sum::<f64>() / 15.0).sqrt();
    if !rms.is_finite() {
        return Err("normalized sigma must be finite and nonnegative".into());
    }
    Ok(rms)
}

fn autocorr_from_dct8<F: Bm3dFloat>(var8: &[f64]) -> [[[F; 5]; 5]; 5] {
    let b8 = dct::<f64>(8);
    let mut g = [[0.0_f64; 8]; 5];
    for d in 0..5 {
        let span = (8 - d) as f64;
        for k in 0..8 {
            let mut sum = 0.0;
            for u in 0..(8 - d) {
                sum += b8[[k, u]] * b8[[k, u + d]];
            }
            g[d][k] = sum / span;
        }
    }
    let mut t1 = [[[0.0_f64; 8]; 8]; 5];
    for dz in 0..5 {
        for kz in 0..8 {
            let gz = g[dz][kz];
            for ky in 0..8 {
                for kx in 0..8 {
                    t1[dz][ky][kx] += gz * var8[(kz * 8 + ky) * 8 + kx];
                }
            }
        }
    }
    let mut t2 = [[[0.0_f64; 8]; 5]; 5];
    for dz in 0..5 {
        for dy in 0..5 {
            for ky in 0..8 {
                let gy = g[dy][ky];
                for kx in 0..8 {
                    t2[dz][dy][kx] += gy * t1[dz][ky][kx];
                }
            }
        }
    }
    let mut out = [[[F::zero(); 5]; 5]; 5];
    let mut origin = 1.0_f64;
    for dz in 0..5 {
        for dy in 0..5 {
            for dx in 0..5 {
                let mut val = 0.0;
                for kx in 0..8 {
                    val += g[dx][kx] * t2[dz][dy][kx];
                }
                if dz == 0 && dy == 0 && dx == 0 {
                    origin = val.max(1e-12);
                    out[0][0][0] = F::one();
                } else {
                    out[dz][dy][dx] = F::from_f64_c((val / origin).clamp(-0.95, 0.95));
                }
            }
        }
    }
    out
}

fn estimate_haar_streaming<F: Bm3dFloat>(
    (depth, rows, cols): (usize, usize, usize),
    read: &mut impl FnMut(Range<usize>) -> Result<Array3<F>, String>,
) -> Result<F, String> {
    let pairs = depth / 2;
    let samples = pairs.min(16);
    if samples == 0 || rows < 2 || cols < 2 {
        return Ok(F::zero());
    }
    let scale = 1.0 / 8.0_f64.sqrt();
    let mut band = Vec::with_capacity(samples * (rows / 2) * (cols / 2));
    for sample in 0..samples {
        let z = sample_slab_start(sample, pairs, samples, 2);
        let planes = read(z..z + 2)?;
        for y in (0..rows - 1).step_by(2) {
            for x in (0..cols - 1).step_by(2) {
                let detail = |dz: usize, dy: usize| {
                    let a = planes[[dz, y + dy, x]].to_f64().unwrap_or(f64::NAN);
                    let b = planes[[dz, y + dy, x + 1]].to_f64().unwrap_or(f64::NAN);
                    scale * a - scale * b
                };
                let hhh = (detail(0, 0) - detail(0, 1)) - (detail(1, 0) - detail(1, 1));
                if !hhh.is_finite() {
                    return Err("normalized sigma must be finite and nonnegative".into());
                }
                band.push(hhh);
            }
        }
    }
    if band.is_empty() {
        return Ok(F::zero());
    }
    let sigma = F::from_f64_c(mad_f64(&mut band)? / GAUSSIAN_MAD_SCALE);
    if !sigma.is_finite() {
        return Err("normalized sigma must be finite and nonnegative".into());
    }
    Ok(sigma)
}

fn mad_f64(values: &mut [f64]) -> Result<f64, String> {
    if values.is_empty() {
        return Ok(0.0);
    }
    let center = median_f64(values)?;
    for v in values.iter_mut() {
        *v = (*v - center).abs();
    }
    median_f64(values)
}

fn median_f64(values: &mut [f64]) -> Result<f64, String> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err("normalized sigma must be finite and nonnegative".into());
    }
    let len = values.len();
    let mid = len / 2;
    let cmp = |a: &f64, b: &f64| a.partial_cmp(b).expect("finite noise coefficients");
    let (_, &mut upper, _) = values.select_nth_unstable_by(mid, cmp);
    let result = if len % 2 == 1 {
        upper
    } else {
        let lower = values[..mid]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        0.5 * lower + 0.5 * upper
    };
    if !result.is_finite() {
        return Err("normalized sigma must be finite and nonnegative".into());
    }
    Ok(result)
}

fn median_usize(values: &mut [usize]) -> usize {
    if values.is_empty() {
        return 0;
    }
    values.sort_unstable();
    values[values.len() / 2]
}
