use std::ops::Range;

use ndarray::{Array2, Array3, ArrayView2, ArrayView3, s};
use rayon::prelude::*;

use crate::Bm3dFloat;

use super::transforms::{dct, spatial_cube};

const GAUSSIAN_MAD_SCALE: f64 = 0.6745;
// Asymptotic variance 4 / (4 * 0.6745^2 * phi(0.6745)^2) = 5.44, times 1.5 safety factor.
const MAD_VARIANCE_FLOOR: f64 = 8.16;
const MAX_BLOCKS_PER_SLAB: usize = 4096;
const MIN_PLANE_BLOCKS: usize = 256;
// Quietest fraction of interior blocks ranked by orthogonal 4-neighbor DC gradient.
const QUIET_GRADIENT_QUANTILE: f64 = 0.30;

/// Noise level, 3D transform root-PSDs, and short-lag autocorrelation on the working scale.
pub(super) struct NoiseProfile<F: Bm3dFloat> {
    pub sigma_global: F,
    pub sigma_z: Vec<F>,
    pub psd_hard: Vec<F>,
    pub psd_wiener: Vec<F>,
    pub autocorr: [[[F; 5]; 5]; 5],
    pub colored: bool,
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

    /// Mean noise SD across the planes covered by a cube starting at `z`.
    pub fn cube_sigmas(&self, size: usize) -> Vec<F> {
        let depth = self.sigma_z.len();
        if depth < size {
            return Vec::new();
        }
        (0..=depth - size)
            .map(|z| {
                let mean_sq = self.sigma_z[z..z + size]
                    .iter()
                    .map(|&s| {
                        let v = s.to_f64().unwrap_or(0.0);
                        v * v
                    })
                    .sum::<f64>()
                    / size as f64;
                F::from_f64_c(mean_sq.sqrt())
            })
            .collect()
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
            estimate_3d_dct_spectrum((depth, rows, cols), 4, 16, read_normalized)?;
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
            let (_, vars, _, _) =
                estimate_3d_dct_spectrum((depth, rows, cols), size, 16, read_normalized)?;
            Ok(vars.iter().map(|&v| F::from_f64_c(v.sqrt())).collect())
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
            let (_, var8, alpha8, _) =
                estimate_3d_dct_spectrum((depth, rows, cols), 8, 8, read_normalized)?;
            if alpha8 > 0.0 {
                autocorr = autocorr_from_dct8(&var8);
            } else {
                colored = false;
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
                let chunk: Vec<f64> = (0..slab.dim().0)
                    .into_par_iter()
                    .map(|dz| {
                        estimate_plane_sigma_2d(slab.index_axis(ndarray::Axis(0), dz), &basis4)
                            / c_ac
                    })
                    .collect();
                plane_sigmas.extend(chunk);
            }
            let mean = plane_sigmas.iter().sum::<f64>() / depth as f64;
            if mean > 0.0 && mean.is_finite() {
                let var = plane_sigmas
                    .iter()
                    .map(|&s| (s - mean) * (s - mean))
                    .sum::<f64>()
                    / depth as f64;
                let cv = var.sqrt() / mean;
                let effective_blocks = (QUIET_GRADIENT_QUANTILE * median_active_4 as f64).max(32.0);
                let cv_floor = 3.0 * 1.36 / (15.0 * effective_blocks).sqrt();
                let rms = (plane_sigmas.iter().map(|&s| s * s).sum::<f64>() / depth as f64).sqrt();
                sigma_global = F::from_f64_c(rms);
                if cv > cv_floor {
                    sigma_z = plane_sigmas
                        .into_iter()
                        .map(|s| F::from_f64_c(s.max(0.25 * rms)))
                        .collect();
                } else {
                    sigma_z.fill(sigma_global);
                }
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
/// when an axis is shorter than four samples. Returns zero if an axis has fewer
/// than two samples, and NaN when a sampled voxel is nonfinite.
pub fn estimate_noise_sigma_3d<F: Bm3dFloat>(volume: ArrayView3<F>) -> F {
    let (depth, rows, cols) = volume.dim();
    if depth < 2 || rows < 2 || cols < 2 {
        return F::zero();
    }
    if depth < 4 || rows < 4 || cols < 4 {
        let mut read = |range: Range<usize>| Ok(volume.slice(s![range, .., ..]).to_owned());
        return estimate_haar_streaming((depth, rows, cols), &mut read)
            .unwrap_or_else(|_| F::nan());
    }
    let mut read = |range: Range<usize>| Ok(volume.slice(s![range, .., ..]).to_owned());
    match estimate_3d_dct_spectrum((depth, rows, cols), 4, 16, &mut read) {
        Ok((sigma, _, _, _)) => F::from_f64_c(sigma),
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
                candidates.push((grad, idx));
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
) -> Result<(f64, Vec<f64>, f64, usize), String> {
    let z_blocks = depth / size;
    let samples = z_blocks.min(max_slabs);
    let ny = rows / size;
    let nx = cols / size;
    let len = size.pow(3);
    if samples == 0 || ny == 0 || nx == 0 {
        return Ok((0.0, vec![1.0; len], 0.0, 0));
    }

    let total_xy = ny * nx;
    let stride = ((total_xy as f64 / MAX_BLOCKS_PER_SLAB as f64).sqrt().ceil() as usize).max(1);
    let gy = ny.div_ceil(stride);
    let gx = nx.div_ceil(stride);
    let basis = dct::<f64>(size);
    let mut all_cubes: Vec<Vec<f64>> = Vec::new();
    let mut active_cubes: Vec<Vec<f64>> = Vec::new();
    let mut quiet_cubes: Vec<Vec<f64>> = Vec::new();
    let mut plane_active_counts = Vec::with_capacity(samples);
    let mut scratch = vec![0.0_f64; size];

    for sample in 0..samples {
        let z0 = sample_slab_start(sample, z_blocks, samples, size);
        let slab = read(z0..z0 + size)?;
        if slab.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite".into());
        }
        let mut slab_cubes = Vec::with_capacity(gy * gx);
        let mut slab_dc = Vec::with_capacity(gy * gx);
        let mut slab_act = Vec::with_capacity(gy * gx);
        let mut slab_active = 0_usize;

        for by in (0..ny).step_by(stride) {
            for bx in (0..nx).step_by(stride) {
                let y0 = by * size;
                let x0 = bx * size;
                let mut cube = vec![0.0_f64; len];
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
                let is_active = octant_lo.iter().zip(&octant_hi).all(|(lo, hi)| hi > lo);
                slab_dc.push(cube[0]);
                slab_act.push(is_active);
                if is_active {
                    slab_active += 1;
                    active_cubes.push(cube.clone());
                }
                slab_cubes.push(cube);
            }
        }
        let slab_sampled = slab_cubes.len();
        let scaled_active = (slab_active * total_xy)
            .checked_div(slab_sampled)
            .unwrap_or(0);
        plane_active_counts.push(scaled_active);

        if scaled_active >= MIN_PLANE_BLOCKS {
            for idx in quiet_grid_indices(&slab_dc, &slab_act, gy, gx) {
                quiet_cubes.push(slab_cubes[idx].clone());
            }
        }
        all_cubes.extend(slab_cubes);
    }

    let median_active = median_usize(&mut plane_active_counts);
    let cubes = if median_active >= MIN_PLANE_BLOCKS && quiet_cubes.len() >= 64 {
        quiet_cubes
    } else if active_cubes.len() * 20 >= all_cubes.len() && !active_cubes.is_empty() {
        active_cubes
    } else {
        all_cubes
    };
    let count = cubes.len();
    if count == 0 {
        return Ok((0.0, vec![1.0; len], 0.0, 0));
    }

    let mut sigmas = vec![0.0_f64; len];
    let mut band = Vec::with_capacity(count);
    for k in 1..len {
        band.clear();
        band.extend(cubes.iter().map(|c| c[k]));
        sigmas[k] = mad_f64(&mut band) / GAUSSIAN_MAD_SCALE;
    }
    if sigmas[1..].iter().all(|&s| s == 0.0) {
        return Ok((0.0, vec![1.0; len], 0.0, 0));
    }

    // Separable low-frequency extrapolation for the 3D DC variance.
    let idx = |kz: usize, ky: usize, kx: usize| (kz * size + ky) * size + kx;
    let v100 = sigmas[idx(1, 0, 0)].powi(2);
    let v010 = sigmas[idx(0, 1, 0)].powi(2);
    let v001 = sigmas[idx(0, 0, 1)].powi(2);
    let v110 = sigmas[idx(1, 1, 0)].powi(2);
    let v101 = sigmas[idx(1, 0, 1)].powi(2);
    let v011 = sigmas[idx(0, 1, 1)].powi(2);
    let s1 = (v100 + v010 + v001) / 3.0;
    let s2 = (v110 + v101 + v011) / 3.0;
    let dc_var = (if s2 > 0.0 { s1 * s1 / s2 } else { s1 })
        .max(v100)
        .max(v010)
        .max(v001);
    sigmas[0] = dc_var.sqrt();

    let mean_var = sigmas.iter().map(|s| s * s).sum::<f64>() / len as f64;
    if mean_var <= 0.0 {
        return Ok((0.0, vec![1.0; len], 0.0, 0));
    }
    let raw_psd_var: Vec<f64> = sigmas.iter().map(|s| (s * s) / mean_var).collect();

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

    Ok((mean_var.sqrt(), shrunk_var, alpha, median_active))
}

fn estimate_plane_sigma_2d<F: Bm3dFloat>(plane: ArrayView2<F>, basis4: &Array2<f64>) -> f64 {
    let (rows, cols) = plane.dim();
    let ny = rows / 4;
    let nx = cols / 4;
    let total = ny * nx;
    if total == 0 {
        return 0.0;
    }
    let stride = ((total as f64 / MAX_BLOCKS_PER_SLAB as f64).sqrt().ceil() as usize).max(1);
    let gy = ny.div_ceil(stride);
    let gx = nx.div_ceil(stride);
    let mut all_patches: Vec<[f64; 15]> = Vec::with_capacity(gy * gx);
    let mut active_patches: Vec<[f64; 15]> = Vec::new();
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
                    let v = plane[[y0 + dy, x0 + dx]].to_f64().unwrap_or(0.0);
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
            let is_active = quad_lo.iter().zip(&quad_hi).all(|(lo, hi)| hi > lo);
            dc_grid.push(dc);
            act_grid.push(is_active);
            if is_active {
                active_patches.push(ac);
            }
            all_patches.push(ac);
        }
    }

    let scaled_active = (active_patches.len() * total)
        .checked_div(all_patches.len())
        .unwrap_or(0);
    let quiet_patches: Vec<[f64; 15]> = if scaled_active >= MIN_PLANE_BLOCKS {
        quiet_grid_indices(&dc_grid, &act_grid, gy, gx)
            .into_iter()
            .map(|idx| all_patches[idx])
            .collect()
    } else {
        Vec::new()
    };

    let patches = if quiet_patches.len() >= 32 {
        quiet_patches
    } else if active_patches.len() * 20 >= all_patches.len() && !active_patches.is_empty() {
        active_patches
    } else {
        all_patches
    };
    if patches.is_empty() {
        return 0.0;
    }
    let mut band = Vec::with_capacity(patches.len());
    let mut sum_sq = 0.0;
    for k in 0..15 {
        band.clear();
        band.extend(patches.iter().map(|p| p[k]));
        let s = mad_f64(&mut band) / GAUSSIAN_MAD_SCALE;
        sum_sq += s * s;
    }
    (sum_sq / 15.0).sqrt()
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
    Ok(F::from_f64_c(mad_f64(&mut band) / GAUSSIAN_MAD_SCALE))
}

fn mad_f64(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let center = median_f64(values);
    for v in values.iter_mut() {
        *v = (*v - center).abs();
    }
    median_f64(values)
}

fn median_f64(values: &mut [f64]) -> f64 {
    let len = values.len();
    let mid = len / 2;
    let cmp = |a: &f64, b: &f64| a.partial_cmp(b).expect("finite noise coefficients");
    let (_, &mut upper, _) = values.select_nth_unstable_by(mid, cmp);
    if len % 2 == 1 {
        upper
    } else {
        let lower = values[..mid]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        0.5 * lower + 0.5 * upper
    }
}

fn median_usize(values: &mut [usize]) -> usize {
    if values.is_empty() {
        return 0;
    }
    values.sort_unstable();
    values[values.len() / 2]
}
