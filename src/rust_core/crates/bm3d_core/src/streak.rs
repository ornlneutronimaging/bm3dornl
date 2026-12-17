//! Streak profile estimation for ring artifact removal.
//!
//! This module provides functions to estimate static vertical streak artifacts
//! in sinograms using an iterative robust approach with Gaussian smoothing
//! and median filtering.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rayon::prelude::*;

use crate::float_trait::Bm3dFloat;

// =============================================================================
// Constants for Streak Profile Estimation
// =============================================================================

/// Horizontal sigma for 2D Gaussian blur in streak estimation.
/// Controls smoothing along the column direction (sigma_x).
const STREAK_HORIZONTAL_SIGMA: f64 = 3.0;

/// Sigma for smoothing the streak update profile.
const STREAK_UPDATE_SIGMA: f64 = 1.0;

/// Angular Gaussian width separating slow object variation across views from
/// projection noise when estimating per-column median uncertainty.
const ANGULAR_TREND_SIGMA: f64 = 9.0;

/// Maximum angular lag for the Bartlett positive autocorrelation sum.
const ANGULAR_CORRELATION_MAX_LAG: usize = 8;

/// Significance scale in units of column-median standard error for shrinkage.
const SIGNIFICANCE_KAPPA: f64 = 1.5;

/// Gaussian consistency factor for median absolute deviation.
const MAD_TO_SIGMA: f64 = 1.4826;

/// Outlier cap in standard deviations when estimating angular autocorrelation.
const OUTLIER_CLIP_SIGMAS: f64 = 3.0;

/// Rough vertical smoothing width for the spatially adaptive streak noise map.
const SIGMA_MAP_STREAK_SIGMA: f64 = 5.0;

/// Minimum element count for parallel per-column uncertainty estimation.
const PARALLEL_UNCERTAINTY_ELEMENTS: usize = 16_384;

/// Minimum row count for parallel processing in blur operations.
const PARALLEL_ROW_THRESHOLD: usize = 512;

/// Compute 1D Gaussian kernel with given sigma.
/// Kernel size is ceil(4 * sigma) * 2 + 1
fn gaussian_kernel_1d<F: Bm3dFloat>(sigma: F) -> Vec<F> {
    if sigma <= F::zero() {
        return vec![F::one()];
    }

    let radius = (F::GAUSSIAN_TRUNCATE * sigma)
        .ceil()
        .to_usize()
        .unwrap_or(0);
    let size = 2 * radius + 1;
    let mut kernel = vec![F::zero(); size];

    let sigma2 = sigma * sigma;
    let mut sum = F::zero();
    let two = F::from_f64_c(2.0);
    let neg_one = F::from_f64_c(-1.0);

    for (i, k) in kernel.iter_mut().enumerate() {
        let x = F::usize_as(i) - F::usize_as(radius);
        let val = (neg_one * x * x / (two * sigma2)).exp();
        *k = val;
        sum += val;
    }

    // Normalize
    let inv_sum = F::one() / sum;
    for val in kernel.iter_mut() {
        *val *= inv_sum;
    }

    kernel
}

/// Reflect index for boundary handling.
/// For an array of length n, reflects indices outside [0, n-1].
/// reflect(-1) = 0, reflect(-2) = 1, reflect(n) = n-1, reflect(n+1) = n-2
#[inline(always)]
fn reflect_index(idx: isize, len: usize) -> usize {
    let n = len as isize;
    if idx < 0 {
        (-idx - 1).min(n - 1) as usize
    } else if idx >= n {
        let excess = idx - n;
        (n - 2 - excess).max(0) as usize
    } else {
        idx as usize
    }
}

/// Fill a pre-allocated padded buffer with reflected boundaries.
#[inline]
fn fill_padded_row<F: Bm3dFloat>(input: &[F], radius: usize, padded: &mut Vec<F>) {
    let n = input.len();
    let padded_len = n + 2 * radius;

    // Ensure buffer size
    if padded.len() != padded_len {
        padded.resize(padded_len, F::zero());
    }

    // Copy original data
    // padded[radius] is the start of valid data
    let dest_slice = &mut padded[radius..radius + n];
    dest_slice.copy_from_slice(input);

    // Left reflection
    for i in 0..radius {
        let src_idx = reflect_index(-(i as isize) - 1, n);
        padded[radius - 1 - i] = input[src_idx];
    }

    // Right reflection
    for i in 0..radius {
        let src_idx = reflect_index((n + i) as isize, n);
        padded[radius + n + i] = input[src_idx];
    }
}

/// Create a 1D padded buffer (wrapper around fill_padded_row)
#[inline]
fn create_padded_row<F: Bm3dFloat>(input: &[F], radius: usize) -> Vec<F> {
    let mut padded = Vec::with_capacity(input.len() + 2 * radius);
    fill_padded_row(input, radius, &mut padded);
    padded
}

/// Apply 1D convolution to a padded buffer (no bounds checking needed).
#[inline]
fn convolve_1d_padded<F: Bm3dFloat>(padded: &[F], kernel: &[F], output: &mut [F]) {
    let n = output.len();
    let klen = kernel.len();

    for i in 0..n {
        let mut sum = F::zero();
        for k in 0..klen {
            sum += padded[i + k] * kernel[k];
        }
        output[i] = sum;
    }
}

/// Apply 1D Gaussian blur to a 1D array with reflect boundary.
pub fn gaussian_blur_1d<F: Bm3dFloat>(input: ArrayView1<F>, sigma: F) -> Array1<F> {
    let kernel = gaussian_kernel_1d(sigma);
    let radius = kernel.len() / 2;
    let n = input.len();

    if n == 0 {
        return Array1::zeros(0);
    }

    // Fast path for very small arrays
    if n <= radius * 2 {
        let mut output = Array1::zeros(n);
        for i in 0..n {
            let mut sum = F::zero();
            for (k, &w) in kernel.iter().enumerate() {
                let src_idx = i as isize + k as isize - radius as isize;
                let reflected = reflect_index(src_idx, n);
                sum += w * input[reflected];
            }
            output[i] = sum;
        }
        return output;
    }

    // Create padded buffer for branchless convolution
    // Convert to contiguous Vec for padding
    let input_vec: Vec<F> = input.iter().copied().collect();
    let padded = create_padded_row(&input_vec, radius);
    let mut output = Array1::zeros(n);
    convolve_1d_padded(&padded, &kernel, output.as_slice_mut().unwrap());

    output
}

/// Apply 1D Gaussian blur along rows of a 2D array.
fn blur_rows<F: Bm3dFloat>(input: ArrayView2<F>, sigma: F) -> Array2<F> {
    let (rows, cols) = input.dim();
    let kernel = gaussian_kernel_1d(sigma);
    let radius = kernel.len() / 2;

    if cols == 0 || rows == 0 {
        return Array2::zeros((rows, cols));
    }

    let mut output = Array2::zeros((rows, cols));

    // For large arrays, use parallel processing
    if rows >= PARALLEL_ROW_THRESHOLD && cols > radius * 4 {
        // Get mutable rows as lanes
        let output_rows: Vec<_> = output.axis_iter_mut(Axis(0)).collect();
        let input_rows: Vec<_> = input.axis_iter(Axis(0)).collect();

        output_rows
            .into_par_iter()
            .zip(input_rows.into_par_iter())
            .for_each(|(mut out_row, in_row)| {
                let in_slice: Vec<F> = in_row.iter().copied().collect();
                let padded = create_padded_row(&in_slice, radius);
                let out_slice = out_row.as_slice_mut().unwrap();
                convolve_1d_padded(&padded, &kernel, out_slice);
            });
    } else {
        // Sequential processing for smaller arrays
        let mut row_slice = Vec::with_capacity(cols);
        let mut padded = Vec::with_capacity(cols + 2 * radius);

        for r in 0..rows {
            // Re-fill buffer without allocation (reuse capacity)
            row_slice.clear();
            row_slice.extend(input.row(r).iter().copied());

            fill_padded_row(&row_slice, radius, &mut padded);

            let out_slice = output.row_mut(r).into_slice().unwrap();
            convolve_1d_padded(&padded, &kernel, out_slice);
        }
    }

    output
}

/// Apply 1D Gaussian blur along columns of a 2D array.
fn blur_cols<F: Bm3dFloat>(input: ArrayView2<F>, sigma: F) -> Array2<F> {
    let (rows, cols) = input.dim();
    let kernel = gaussian_kernel_1d(sigma);
    let radius = kernel.len() / 2;

    if cols == 0 || rows == 0 {
        return Array2::zeros((rows, cols));
    }

    let mut output = Array2::zeros((rows, cols));

    // Process column-by-column

    if cols >= PARALLEL_ROW_THRESHOLD && rows > radius * 4 {
        // Parallel column processing
        let col_indices: Vec<usize> = (0..cols).collect();

        // Collect column data, process, and write back
        let results: Vec<Vec<F>> = col_indices
            .par_iter()
            .map(|&c| {
                let col_data: Vec<F> = (0..rows).map(|r| input[[r, c]]).collect();
                let padded = create_padded_row(&col_data, radius);
                let mut col_out = vec![F::zero(); rows];
                convolve_1d_padded(&padded, &kernel, &mut col_out);
                col_out
            })
            .collect();

        // Write results back
        for (c, col_out) in results.into_iter().enumerate() {
            for (r, &val) in col_out.iter().enumerate() {
                output[[r, c]] = val;
            }
        }
    } else {
        // Sequential column processing
        let mut col_data = Vec::with_capacity(rows);
        let mut padded = Vec::with_capacity(rows + 2 * radius);
        let mut col_out = vec![F::zero(); rows];

        for c in 0..cols {
            col_data.clear();
            col_data.extend((0..rows).map(|r| input[[r, c]]));

            fill_padded_row(&col_data, radius, &mut padded);

            convolve_1d_padded(&padded, &kernel, &mut col_out);

            for (r, &val) in col_out.iter().enumerate() {
                output[[r, c]] = val;
            }
        }
    }

    output
}

/// Apply 2D Gaussian blur with separate sigma for each axis.
/// sigma_y is applied along rows (axis 0), sigma_x along columns (axis 1).
pub fn gaussian_blur_2d<F: Bm3dFloat>(input: ArrayView2<F>, sigma_y: F, sigma_x: F) -> Array2<F> {
    // Separable: first blur along rows (x direction), then along columns (y direction)
    let blurred_x = blur_rows(input, sigma_x);
    blur_cols(blurred_x.view(), sigma_y)
}

/// Compute median of a slice using partial sorting.
/// Uses Rust's select_nth_unstable for O(n) average case.
fn median_slice<F: Bm3dFloat>(data: &mut [F]) -> F {
    let n = data.len();
    if n == 0 {
        return F::zero();
    }
    if n == 1 {
        return data[0];
    }
    if n == 2 {
        return (data[0] + data[1]) / F::from_f64_c(2.0);
    }

    let mid = n / 2;

    if n % 2 == 1 {
        // For odd length, find the middle element using partial sort
        let (_, median, _) = data.select_nth_unstable_by(mid, |a, b| {
            a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
        });
        *median
    } else {
        // For even length, find the two middle elements
        // First find the upper middle
        let (left, upper, _) = data.select_nth_unstable_by(mid, |a, b| {
            a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
        });
        // The lower middle is the max of the left partition
        let lower = left
            .iter()
            .copied()
            .fold(F::neg_infinity(), |acc, x| if x > acc { x } else { acc });
        (lower + *upper) / F::from_f64_c(2.0)
    }
}

/// Compute column-wise median (reduce along axis 0).
/// For each column j, computes median of all values in that column.
pub fn median_axis0<F: Bm3dFloat>(input: ArrayView2<F>) -> Array1<F> {
    let (rows, cols) = input.dim();

    if rows == 0 || cols == 0 {
        return Array1::zeros(cols);
    }

    let mut output = Array1::zeros(cols);

    // Reuse buffer for column data; exclude non-finite samples so NaN cannot break ordering.
    let mut col_data: Vec<F> = Vec::with_capacity(rows);

    for c in 0..cols {
        col_data.clear();
        col_data.extend((0..rows).map(|r| input[[r, c]]).filter(|v| v.is_finite()));
        output[c] = median_slice(&mut col_data);
    }

    output
}

struct ColumnStatsScratch<F: Bm3dFloat> {
    col_res: Vec<F>,
    work_f: Vec<F>,
    padded: Vec<F>,
    trend_col: Vec<F>,
    abs_dev: Vec<f64>,
    col_vals: Vec<Option<f64>>,
    clipped: Vec<f64>,
}

impl<F: Bm3dFloat> ColumnStatsScratch<F> {
    fn new(rows: usize, trend_radius: usize) -> Self {
        Self {
            col_res: Vec::with_capacity(rows),
            work_f: Vec::with_capacity(rows),
            padded: Vec::with_capacity(rows + 2 * trend_radius),
            trend_col: vec![F::zero(); rows],
            abs_dev: Vec::with_capacity(rows),
            col_vals: Vec::with_capacity(rows),
            clipped: vec![0.0f64; rows],
        }
    }
}

fn compute_column_median_and_se<F: Bm3dFloat>(
    residual: ArrayView2<F>,
    c: usize,
    trend_kernel: &[F],
    trend_radius: usize,
    trend_var_scale: f64,
    k_max: usize,
    scratch: &mut ColumnStatsScratch<F>,
) -> (F, F) {
    let rows = residual.nrows();
    scratch.col_res.clear();
    scratch.work_f.clear();
    for r in 0..rows {
        let v = residual[[r, c]];
        scratch.col_res.push(v);
        if v.is_finite() {
            scratch.work_f.push(v);
        }
    }
    let med = median_slice(&mut scratch.work_f);
    if rows <= 2 {
        return (med, F::zero());
    }

    fill_padded_row(&scratch.col_res, trend_radius, &mut scratch.padded);
    if scratch.trend_col.len() != rows {
        scratch.trend_col.resize(rows, F::zero());
    }
    convolve_1d_padded(&scratch.padded, trend_kernel, &mut scratch.trend_col);

    scratch.work_f.clear();
    for r in 0..rows {
        let n_val = scratch.col_res[r] - scratch.trend_col[r];
        scratch.trend_col[r] = n_val;
        if n_val.is_finite() {
            scratch.work_f.push(n_val);
        }
    }
    let m_n = median_slice(&mut scratch.work_f).to_f64().unwrap_or(0.0);

    scratch.abs_dev.clear();
    scratch.col_vals.clear();
    let mut sum_finite = 0.0f64;
    for r in 0..rows {
        let v = scratch.trend_col[r];
        if v.is_finite() {
            let vf = v.to_f64().unwrap_or(0.0);
            scratch.col_vals.push(Some(vf));
            scratch.abs_dev.push((vf - m_n).abs());
            sum_finite += vf;
        } else {
            scratch.col_vals.push(None);
        }
    }

    let n_finite = scratch.abs_dev.len();
    if n_finite <= 2 {
        return (med, F::zero());
    }

    let mad = median_slice(&mut scratch.abs_dev);
    let mean_n = sum_finite / (n_finite as f64);
    let mut sigma = MAD_TO_SIGMA * mad / trend_var_scale;

    if sigma <= 0.0 {
        let sum_sq: f64 = scratch
            .col_vals
            .iter()
            .filter_map(|&opt| opt.map(|vf| (vf - mean_n) * (vf - mean_n)))
            .sum();
        sigma = (sum_sq / ((n_finite - 1) as f64)).max(0.0).sqrt() / trend_var_scale;
    }
    if sigma <= 0.0 {
        return (med, F::zero());
    }

    let cap = OUTLIER_CLIP_SIGMAS * sigma;
    if scratch.clipped.len() != rows {
        scratch.clipped.resize(rows, 0.0);
    }
    let mut energy = 0.0f64;
    for (r, &opt) in scratch.col_vals.iter().enumerate() {
        let c_val = match opt {
            Some(vf) => (vf - mean_n).clamp(-cap, cap),
            None => 0.0,
        };
        scratch.clipped[r] = c_val;
        energy += c_val * c_val;
    }
    if energy <= 0.0 {
        return (med, F::zero());
    }

    let mut tau = 1.0f64;
    for lag in 1..=k_max {
        let mut cov = 0.0f64;
        for r in 0..(rows - lag) {
            cov += scratch.clipped[r] * scratch.clipped[r + lag];
        }
        let rho = cov / energy;
        if rho > 0.0 {
            let weight = 1.0 - (lag as f64) / ((k_max + 1) as f64);
            tau += 2.0 * weight * rho;
        }
    }

    let se_val =
        (std::f64::consts::PI / (2.0 * (n_finite as f64))).sqrt() * sigma * tau.max(1.0).sqrt();
    (med, F::from_f64_c(se_val))
}

/// Return per-column median and its standard error across views, accounting for
/// short-range angular autocorrelation after removing slow object motion.
pub fn column_median_and_uncertainty<F: Bm3dFloat>(
    residual: ArrayView2<F>,
) -> (Array1<F>, Array1<F>) {
    let (rows, cols) = residual.dim();
    if rows == 0 || cols == 0 {
        return (Array1::zeros(cols), Array1::zeros(cols));
    }
    if rows <= 2 {
        return (median_axis0(residual), Array1::zeros(cols));
    }

    let trend_kernel = gaussian_kernel_1d(F::from_f64_c(ANGULAR_TREND_SIGMA));
    let trend_radius = trend_kernel.len() / 2;
    let trend_var_scale =
        (1.0 - 1.0 / (2.0 * std::f64::consts::PI.sqrt() * ANGULAR_TREND_SIGMA)).sqrt();
    let k_max = ANGULAR_CORRELATION_MAX_LAG.min(rows / 4);

    let mut med = Array1::zeros(cols);
    let mut se = Array1::zeros(cols);

    if rows * cols >= PARALLEL_UNCERTAINTY_ELEMENTS && cols >= 16 {
        let pairs: Vec<(F, F)> = (0..cols)
            .into_par_iter()
            .map_init(
                || ColumnStatsScratch::new(rows, trend_radius),
                |scratch, c| {
                    compute_column_median_and_se(
                        residual,
                        c,
                        &trend_kernel,
                        trend_radius,
                        trend_var_scale,
                        k_max,
                        scratch,
                    )
                },
            )
            .collect();
        for (c, (m, s)) in pairs.into_iter().enumerate() {
            med[c] = m;
            se[c] = s;
        }
    } else {
        let mut scratch = ColumnStatsScratch::new(rows, trend_radius);
        for c in 0..cols {
            let (m, s) = compute_column_median_and_se(
                residual,
                c,
                &trend_kernel,
                trend_radius,
                trend_var_scale,
                k_max,
                &mut scratch,
            );
            med[c] = m;
            se[c] = s;
        }
    }

    (med, se)
}

#[inline]
fn significance_weight(estimate: f64, uncertainty: f64) -> f64 {
    if !estimate.is_finite() || !uncertainty.is_finite() {
        return 0.0;
    }
    let est_abs = estimate.abs();
    let thresh = SIGNIFICANCE_KAPPA * uncertainty;
    if thresh <= 0.0 {
        return if est_abs > 0.0 { 1.0 } else { 0.0 };
    }
    let scale = est_abs.max(thresh);
    if scale <= 0.0 {
        return 0.0;
    }
    let e = est_abs / scale;
    let t = thresh / scale;
    let e4 = (e * e) * (e * e);
    let t4 = (t * t) * (t * t);
    e4 / (e4 + t4)
}

/// Estimate the static vertical streak profile using an iterative robust approach.
///
/// Separates object structure from static streaks by:
/// 1. 2D Gaussian smoothing to estimate low-frequency object structure
/// 2. Residual computation and per-column median + angular standard error
/// 3. Smooth fourth-power significance shrinkage before and after horizontal smoothing
/// 4. Sign gating so smoothing across columns cannot carry a correction onto an
///    unsupported column or reverse its sign
///
/// # Arguments
/// * `sinogram` - Input 2D sinogram (H x W)
/// * `sigma_smooth` - Sigma for vertical smoothing (default 3.0 in Python)
/// * `iterations` - Number of refinement iterations (default 3 in Python)
///
/// # Returns
/// 1D streak profile of length W
pub fn estimate_streak_profile_impl<F: Bm3dFloat>(
    sinogram: ArrayView2<F>,
    sigma_smooth: F,
    iterations: usize,
) -> Array1<F> {
    streak_profile(sinogram, sigma_smooth, iterations, true)
}

fn shrunk_update_from_stats<F: Bm3dFloat>(
    med: &Array1<F>,
    se: &Array1<F>,
    update_sigma: F,
) -> Array1<F> {
    let cols = med.len();
    let mut weights = Vec::with_capacity(cols);
    let mut shrunk = Array1::zeros(cols);
    for c in 0..cols {
        let m = med[c].to_f64().unwrap_or(0.0);
        let u = se[c].to_f64().unwrap_or(0.0);
        let w = significance_weight(m, u);
        weights.push(w);
        shrunk[c] = F::from_f64_c(w * m);
    }
    let mut smooth = gaussian_blur_1d(shrunk.view(), update_sigma);
    for c in 0..cols {
        let s = smooth[c].to_f64().unwrap_or(0.0);
        let m = med[c].to_f64().unwrap_or(0.0);
        smooth[c] = if s * m > 0.0 {
            F::from_f64_c(weights[c] * s)
        } else {
            F::zero()
        };
    }
    smooth
}

/// Set `shrink_by_significance` to false for the smooth, unrestricted profile
/// used by multiscale pyramid levels and automatic random-noise estimation.
pub fn streak_profile<F: Bm3dFloat>(
    sinogram: ArrayView2<F>,
    sigma_smooth: F,
    iterations: usize,
    shrink_by_significance: bool,
) -> Array1<F> {
    let (rows, cols) = sinogram.dim();
    let mut z_clean = sinogram.to_owned();
    let mut streak_acc = Array1::zeros(cols);

    let horizontal_sigma = F::from_f64_c(STREAK_HORIZONTAL_SIGMA);
    let update_sigma = F::from_f64_c(STREAK_UPDATE_SIGMA);

    for _ in 0..iterations {
        let z_smooth = gaussian_blur_2d(z_clean.view(), sigma_smooth, horizontal_sigma);
        let residual = &z_clean - &z_smooth;

        let update = if shrink_by_significance {
            let (med, se) = column_median_and_uncertainty(residual.view());
            shrunk_update_from_stats(&med, &se, update_sigma)
        } else {
            let streak_update = median_axis0(residual.view());
            gaussian_blur_1d(streak_update.view(), update_sigma)
        };

        streak_acc += &update;
        for r in 0..rows {
            for c in 0..cols {
                z_clean[[r, c]] -= update[c];
            }
        }
    }

    streak_acc
}

/// Return `(shrunk_profile, unrestricted_profile)`, sharing the first
/// iteration's 2D smoothing and column median when `iterations > 0`.
pub(crate) fn streak_profiles_pair<F: Bm3dFloat>(
    sinogram: ArrayView2<F>,
    sigma_smooth: F,
    iterations: usize,
) -> (Array1<F>, Array1<F>) {
    let (rows, cols) = sinogram.dim();
    if iterations == 0 || rows == 0 || cols == 0 {
        return (Array1::zeros(cols), Array1::zeros(cols));
    }

    let horizontal_sigma = F::from_f64_c(STREAK_HORIZONTAL_SIGMA);
    let update_sigma = F::from_f64_c(STREAK_UPDATE_SIGMA);

    let z_smooth0 = gaussian_blur_2d(sinogram, sigma_smooth, horizontal_sigma);
    let residual0 = &sinogram - &z_smooth0;
    let (med0, se0) = column_median_and_uncertainty(residual0.view());
    let mut shrunk_acc = shrunk_update_from_stats(&med0, &se0, update_sigma);
    let mut unres_acc = gaussian_blur_1d(med0.view(), update_sigma);

    if iterations == 1 {
        return (shrunk_acc, unres_acc);
    }

    let mut z_shrunk = sinogram.to_owned();
    let mut z_unres = sinogram.to_owned();
    for r in 0..rows {
        let mut rs = z_shrunk.row_mut(r);
        let mut ru = z_unres.row_mut(r);
        for c in 0..cols {
            rs[c] -= shrunk_acc[c];
            ru[c] -= unres_acc[c];
        }
    }

    for _ in 1..iterations {
        let s_smooth = gaussian_blur_2d(z_shrunk.view(), sigma_smooth, horizontal_sigma);
        let s_res = &z_shrunk - &s_smooth;
        let (med_s, se_s) = column_median_and_uncertainty(s_res.view());
        let up_s = shrunk_update_from_stats(&med_s, &se_s, update_sigma);
        shrunk_acc += &up_s;

        let u_smooth = gaussian_blur_2d(z_unres.view(), sigma_smooth, horizontal_sigma);
        let u_res = &z_unres - &u_smooth;
        let med_u = median_axis0(u_res.view());
        let up_u = gaussian_blur_1d(med_u.view(), update_sigma);
        unres_acc += &up_u;

        for r in 0..rows {
            let mut rs = z_shrunk.row_mut(r);
            let mut ru = z_unres.row_mut(r);
            for c in 0..cols {
                rs[c] -= up_s[c];
                ru[c] -= up_u[c];
            }
        }
    }

    (shrunk_acc, unres_acc)
}

/// Compute the row-invariant `(1, W)` streak noise map from a `[0, 1]`-normalized sinogram.
///
/// When `shrink_by_significance` is true, each column's standard deviation is
/// scaled by the Wiener factor `|m| / hypot(m, se)` so BM3D streak variance
/// scales linearly with `m^2 / (m^2 + se^2)`.
pub fn compute_streak_sigma_map<F: Bm3dFloat>(
    normalized_image: ArrayView2<F>,
    sigma_map_smoothing: F,
    streak_sigma_scale: F,
    shrink_by_significance: bool,
) -> Array2<F> {
    let (_rows, cols) = normalized_image.dim();
    let rough_sigma = F::from_f64_c(SIGMA_MAP_STREAK_SIGMA);
    let horizontal_sigma = F::from_f64_c(STREAK_HORIZONTAL_SIGMA);
    let update_sigma = F::from_f64_c(STREAK_UPDATE_SIGMA);

    let (rough, sd_weights) = if shrink_by_significance {
        let z_smooth = gaussian_blur_2d(normalized_image, rough_sigma, horizontal_sigma);
        let residual = &normalized_image - &z_smooth;
        let (med, se) = column_median_and_uncertainty(residual.view());
        let mut w_sd = Vec::with_capacity(cols);
        for c in 0..cols {
            let m = med[c].to_f64().unwrap_or(0.0);
            let u = se[c].to_f64().unwrap_or(0.0);
            let denom = m.hypot(u);
            let w = if denom.is_finite() && denom > 0.0 {
                m.abs() / denom
            } else {
                0.0
            };
            w_sd.push(F::from_f64_c(w));
        }
        (gaussian_blur_1d(med.view(), update_sigma), Some(w_sd))
    } else {
        (
            streak_profile(normalized_image, rough_sigma, 1, false),
            None,
        )
    };

    let profile_smooth = gaussian_blur_1d(rough.view(), sigma_map_smoothing);
    let mut sigma_map = Array2::zeros((1, cols));
    for c in 0..cols {
        let base = (rough[c] - profile_smooth[c]).abs() * streak_sigma_scale;
        sigma_map[[0, c]] = match &sd_weights {
            Some(w) => w[c] * base,
            None => base,
        };
    }
    sigma_map
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    // Helper: Check if two f32 values are approximately equal
    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() < eps
    }

    // Helper: Check if two arrays are approximately equal
    fn arrays_approx_equal_1d(a: &Array1<f32>, b: &Array1<f32>, eps: f32) -> bool {
        if a.len() != b.len() {
            return false;
        }
        a.iter().zip(b.iter()).all(|(x, y)| approx_eq(*x, *y, eps))
    }

    fn arrays_approx_equal_2d(a: &Array2<f32>, b: &Array2<f32>, eps: f32) -> bool {
        if a.dim() != b.dim() {
            return false;
        }
        a.iter().zip(b.iter()).all(|(x, y)| approx_eq(*x, *y, eps))
    }

    // ==================== Reflect Index Tests ====================

    #[test]
    fn test_reflect_index_in_bounds() {
        assert_eq!(reflect_index(0, 5), 0);
        assert_eq!(reflect_index(2, 5), 2);
        assert_eq!(reflect_index(4, 5), 4);
    }

    #[test]
    fn test_reflect_index_negative() {
        // For array of length 5: [0,1,2,3,4]
        // reflect(-1) should give 0 (reflect at boundary)
        assert_eq!(reflect_index(-1, 5), 0);
        assert_eq!(reflect_index(-2, 5), 1);
        assert_eq!(reflect_index(-3, 5), 2);
    }

    #[test]
    fn test_reflect_index_beyond_end() {
        // For array of length 5: [0,1,2,3,4]
        // reflect(5) should give 3 (reflect back)
        assert_eq!(reflect_index(5, 5), 3);
        assert_eq!(reflect_index(6, 5), 2);
        assert_eq!(reflect_index(7, 5), 1);
    }

    // ==================== Gaussian Kernel Tests ====================

    #[test]
    fn test_gaussian_kernel_sums_to_one() {
        for sigma in [0.5f32, 1.0, 2.0, 3.0, 5.0] {
            let kernel = gaussian_kernel_1d(sigma);
            let sum: f32 = kernel.iter().sum();
            assert!(
                approx_eq(sum, 1.0, 1e-6),
                "Kernel for sigma={} sums to {} instead of 1.0",
                sigma,
                sum
            );
        }
    }

    #[test]
    fn test_gaussian_kernel_symmetric() {
        let kernel = gaussian_kernel_1d(2.0f32);
        let n = kernel.len();
        for i in 0..n / 2 {
            assert!(
                approx_eq(kernel[i], kernel[n - 1 - i], 1e-7),
                "Kernel not symmetric at position {}",
                i
            );
        }
    }

    #[test]
    fn test_gaussian_kernel_zero_sigma() {
        let kernel = gaussian_kernel_1d(0.0f32);
        assert_eq!(kernel.len(), 1);
        assert_eq!(kernel[0], 1.0);
    }

    // ==================== Gaussian Blur 1D Tests ====================

    #[test]
    fn test_gaussian_1d_identity() {
        // Very small sigma should approximately preserve input
        let input = Array1::from_vec(vec![1.0f32, 2.0, 3.0, 4.0, 5.0]);
        let output = gaussian_blur_1d(input.view(), 0.001f32);
        assert!(
            arrays_approx_equal_1d(&input, &output, 1e-5),
            "Very small sigma should preserve input"
        );
    }

    #[test]
    fn test_gaussian_1d_uniform() {
        // Uniform array should remain uniform after blur
        let input = Array1::from_elem(10, 5.0f32);
        let output = gaussian_blur_1d(input.view(), 2.0f32);
        for &val in output.iter() {
            assert!(
                approx_eq(val, 5.0, 1e-5),
                "Uniform input should remain uniform, got {}",
                val
            );
        }
    }

    #[test]
    fn test_gaussian_1d_smoothing() {
        // Step function should be smoothed
        let mut input = Array1::zeros(20);
        for i in 10..20 {
            input[i] = 1.0f32;
        }
        let output = gaussian_blur_1d(input.view(), 2.0f32);

        // The transition region should have intermediate values
        assert!(output[9] > 0.0 && output[9] < 1.0, "Should smooth the step");
        assert!(
            output[10] > 0.0 && output[10] < 1.0,
            "Should smooth the step"
        );
    }

    #[test]
    fn test_gaussian_1d_preserves_mean() {
        // Gaussian blur should approximately preserve the mean (for large arrays with proper boundary)
        let input = Array1::from_vec(vec![1.0f32, 3.0, 2.0, 5.0, 4.0, 2.0, 3.0, 1.0]);
        let output = gaussian_blur_1d(input.view(), 1.0f32);

        let input_mean: f32 = input.iter().sum::<f32>() / input.len() as f32;
        let output_mean: f32 = output.iter().sum::<f32>() / output.len() as f32;

        // Mean should be approximately preserved
        assert!(
            approx_eq(input_mean, output_mean, 0.5),
            "Mean should be approximately preserved: {} vs {}",
            input_mean,
            output_mean
        );
    }

    // ==================== Gaussian Blur 1D Tests (f64) ====================

    #[test]
    fn test_gaussian_1d_identity_f64() {
        let input = Array1::from_vec(vec![1.0f64, 2.0, 3.0, 4.0, 5.0]);
        let output = gaussian_blur_1d(input.view(), 0.001f64);

        for (a, b) in input.iter().zip(output.iter()) {
            assert!(
                (a - b).abs() < 1e-10,
                "Very small sigma should preserve input"
            );
        }
    }

    #[test]
    fn test_gaussian_1d_uniform_f64() {
        let input = Array1::from_elem(10, 5.0f64);
        let output = gaussian_blur_1d(input.view(), 2.0f64);
        for &val in output.iter() {
            assert!(
                (val - 5.0).abs() < 1e-10,
                "Uniform input should remain uniform, got {}",
                val
            );
        }
    }

    // ==================== Gaussian Blur 2D Tests ====================

    #[test]
    fn test_gaussian_2d_uniform() {
        // Uniform image should remain uniform
        let input = Array2::from_elem((10, 10), 3.0f32);
        let output = gaussian_blur_2d(input.view(), 2.0f32, 2.0f32);

        for &val in output.iter() {
            assert!(
                approx_eq(val, 3.0, 1e-5),
                "Uniform image should remain uniform, got {}",
                val
            );
        }
    }

    #[test]
    fn test_gaussian_2d_separable() {
        // 2D blur should equal sequential 1D blurs along each axis
        let input = Array2::from_shape_fn((8, 8), |(r, c)| (r * 8 + c) as f32 / 64.0);

        let output_2d = gaussian_blur_2d(input.view(), 1.5f32, 2.0f32);

        // Manual separable: blur rows first, then columns
        let after_rows = blur_rows(input.view(), 2.0f32);
        let after_cols = blur_cols(after_rows.view(), 1.5f32);

        assert!(
            arrays_approx_equal_2d(&output_2d, &after_cols, 1e-6),
            "2D blur should be separable"
        );
    }

    #[test]
    fn test_gaussian_2d_anisotropic() {
        // Different sigmas should produce different blurs
        let input = Array2::from_shape_fn(
            (16, 16),
            |(r, c)| {
                if r == 8 && c == 8 { 1.0f32 } else { 0.0 }
            },
        );

        let output_iso = gaussian_blur_2d(input.view(), 2.0f32, 2.0f32);
        let output_aniso = gaussian_blur_2d(input.view(), 4.0f32, 1.0f32);

        // Anisotropic blur should be different
        let diff: f32 = output_iso
            .iter()
            .zip(output_aniso.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(
            diff > 0.01,
            "Different sigmas should produce different results"
        );
    }

    // ==================== Median Tests ====================

    #[test]
    fn test_median_axis0_simple() {
        // 3x3 matrix with known medians
        let input = Array2::from_shape_vec(
            (3, 3),
            vec![
                1.0f32, 4.0, 7.0, // row 0
                2.0, 5.0, 8.0, // row 1
                3.0, 6.0, 9.0, // row 2
            ],
        )
        .unwrap();

        let result = median_axis0(input.view());

        // Column 0: median([1,2,3]) = 2
        // Column 1: median([4,5,6]) = 5
        // Column 2: median([7,8,9]) = 8
        assert_eq!(result.len(), 3);
        assert!(approx_eq(result[0], 2.0, 1e-6));
        assert!(approx_eq(result[1], 5.0, 1e-6));
        assert!(approx_eq(result[2], 8.0, 1e-6));
    }

    #[test]
    fn test_median_axis0_even_rows() {
        // 4x2 matrix - even number of rows means average of middle two
        let input =
            Array2::from_shape_vec((4, 2), vec![1.0f32, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0])
                .unwrap();

        let result = median_axis0(input.view());

        // Column 0: median([1,2,3,4]) = (2+3)/2 = 2.5
        // Column 1: median([10,20,30,40]) = (20+30)/2 = 25
        assert_eq!(result.len(), 2);
        assert!(approx_eq(result[0], 2.5, 1e-6));
        assert!(approx_eq(result[1], 25.0, 1e-6));
    }

    #[test]
    fn test_median_axis0_single_row() {
        let input = Array2::from_shape_vec((1, 4), vec![5.0f32, 3.0, 8.0, 1.0]).unwrap();
        let result = median_axis0(input.view());

        // Single row: each column's median is just that value
        assert_eq!(result.len(), 4);
        assert!(approx_eq(result[0], 5.0, 1e-6));
        assert!(approx_eq(result[1], 3.0, 1e-6));
        assert!(approx_eq(result[2], 8.0, 1e-6));
        assert!(approx_eq(result[3], 1.0, 1e-6));
    }

    #[test]
    fn test_median_axis0_unsorted() {
        // Values in non-sorted order
        let input = Array2::from_shape_vec((5, 1), vec![5.0f32, 1.0, 9.0, 3.0, 7.0]).unwrap();
        let result = median_axis0(input.view());

        // median([5,1,9,3,7]) = median(sorted: [1,3,5,7,9]) = 5
        assert_eq!(result.len(), 1);
        assert!(approx_eq(result[0], 5.0, 1e-6));
    }

    // ==================== Streak Profile Tests ====================

    #[test]
    fn test_streak_profile_uniform_image() {
        // Uniform image should have approximately zero streak profile
        let input = Array2::from_elem((32, 32), 0.5f32);
        let profile = estimate_streak_profile_impl(input.view(), 3.0f32, 3);

        for &val in profile.iter() {
            assert!(
                val.abs() < 1e-5,
                "Uniform image should have zero streak profile, got {}",
                val
            );
        }
    }

    #[test]
    fn test_streak_profile_vertical_stripe() {
        // Image with one bright vertical stripe
        let mut input = Array2::from_elem((32, 64), 0.0f32);
        for r in 0..32 {
            input[[r, 20]] = 1.0; // Bright stripe at column 20
        }

        let profile = estimate_streak_profile_impl(input.view(), 3.0f32, 3);

        // Profile should be highest around column 20
        let max_idx = profile
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap();

        assert!(
            (max_idx as i32 - 20).abs() <= 2,
            "Peak should be near column 20, found at {}",
            max_idx
        );
    }

    #[test]
    fn test_streak_profile_multiple_stripes() {
        // Image with multiple vertical stripes
        let mut input = Array2::from_elem((32, 64), 0.0f32);
        for r in 0..32 {
            input[[r, 10]] = 0.5;
            input[[r, 30]] = 1.0;
            input[[r, 50]] = 0.8;
        }

        let profile = estimate_streak_profile_impl(input.view(), 3.0f32, 3);

        // Profile should have local maxima near columns 10, 30, 50
        // Column 30 should have highest value (brightest stripe)
        assert!(
            profile[30] > profile[10],
            "Brightest stripe should have highest profile"
        );
        assert!(
            profile[30] > profile[50],
            "Brightest stripe should have highest profile"
        );
    }

    #[test]
    fn test_streak_profile_iterations_matter() {
        // More iterations should refine the estimate
        let mut input = Array2::from_elem((32, 32), 0.5f32);
        for r in 0..32 {
            input[[r, 16]] = 1.0;
        }

        let profile_1 = estimate_streak_profile_impl(input.view(), 3.0f32, 1);
        let profile_3 = estimate_streak_profile_impl(input.view(), 3.0f32, 3);

        // Both should detect the streak, but magnitudes may differ
        assert!(profile_1[16] > 0.0, "1 iteration should detect streak");
        assert!(profile_3[16] > 0.0, "3 iterations should detect streak");
    }

    #[test]
    fn test_streak_profile_shape() {
        // Output should have same length as input width
        let input = Array2::from_elem((64, 128), 0.5f32);
        let profile = estimate_streak_profile_impl(input.view(), 3.0f32, 2);

        assert_eq!(
            profile.len(),
            128,
            "Profile length should equal image width"
        );
    }

    #[test]
    fn test_streak_profile_horizontal_structure_ignored() {
        // Horizontal structures should not create streak profile
        let mut input = Array2::from_elem((64, 64), 0.0f32);
        for c in 0..64 {
            input[[32, c]] = 1.0; // Bright horizontal line
        }

        let profile = estimate_streak_profile_impl(input.view(), 3.0f32, 3);

        // Profile should be approximately uniform (no column-specific streaks)
        let mean_profile: f32 = profile.iter().sum::<f32>() / profile.len() as f32;
        for &val in profile.iter() {
            assert!(
                (val - mean_profile).abs() < 0.1,
                "Horizontal structure should not create column-specific streaks"
            );
        }
    }

    #[test]
    fn test_streak_profile_small_sigma() {
        // Small sigma should preserve more structure
        let mut input = Array2::from_elem((32, 32), 0.0f32);
        for r in 0..32 {
            input[[r, 16]] = 1.0;
        }

        // Should still work with small sigma
        let profile = estimate_streak_profile_impl(input.view(), 1.0f32, 3);
        assert!(profile[16] > 0.0, "Should detect streak with small sigma");
    }

    #[test]
    fn test_streak_profile_large_sigma() {
        // Large sigma smooths more aggressively
        let mut input = Array2::from_elem((32, 32), 0.0f32);
        for r in 0..32 {
            input[[r, 16]] = 1.0;
        }

        let profile_small = estimate_streak_profile_impl(input.view(), 1.0f32, 3);
        let profile_large = estimate_streak_profile_impl(input.view(), 10.0f32, 3);

        // Large sigma should produce smoother profile
        // Check that profile_large is broader (spread out more)
        let peak_small = profile_small[16];
        let peak_large = profile_large[16];

        // Both should be positive (detected)
        assert!(peak_small > 0.0, "Small sigma should detect");
        assert!(peak_large > 0.0, "Large sigma should detect");
    }

    fn oracle_streak_profile(
        sinogram: &Array2<f64>,
        sigma_smooth: f64,
        iterations: usize,
    ) -> Vec<f64> {
        let (rows, cols) = sinogram.dim();
        let mut work = sinogram.clone();
        let mut acc = vec![0.0f64; cols];
        let scale = (1.0 - 1.0 / (2.0 * std::f64::consts::PI.sqrt() * 9.0)).sqrt();

        let sort_median = |vals: &[f64]| -> f64 {
            let mut s: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
            if s.is_empty() {
                return 0.0;
            }
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mid = s.len() / 2;
            if s.len() % 2 == 1 {
                s[mid]
            } else {
                0.5 * (s[mid - 1] + s[mid])
            }
        };

        for _ in 0..iterations {
            let smooth_2d = gaussian_blur_2d(work.view(), sigma_smooth, 3.0);
            let res = &work - &smooth_2d;
            let trend = blur_cols(res.view(), 9.0);
            let noise = &res - &trend;
            let k_max = 8.min(rows / 4);

            let mut med = vec![0.0f64; cols];
            let mut weights = vec![0.0f64; cols];
            let mut shrunk = Array1::zeros(cols);

            for c in 0..cols {
                let col_res: Vec<f64> = (0..rows).map(|r| res[[r, c]]).collect();
                med[c] = sort_median(&col_res);

                let mut se = 0.0f64;
                if rows > 2 {
                    let col_n: Vec<f64> = (0..rows).map(|r| noise[[r, c]]).collect();
                    let m_n = sort_median(&col_n);
                    let abs_d: Vec<f64> = col_n.iter().map(|v| (v - m_n).abs()).collect();
                    let mad = sort_median(&abs_d);
                    let mean_n = col_n.iter().sum::<f64>() / (rows as f64);
                    let mut sigma = 1.4826 * mad / scale;
                    if sigma <= 0.0 {
                        let ss: f64 = col_n.iter().map(|v| (v - mean_n).powi(2)).sum();
                        sigma = (ss / ((rows - 1) as f64)).sqrt() / scale;
                    }
                    if sigma > 0.0 {
                        let cap = 3.0 * sigma;
                        let cl: Vec<f64> = col_n
                            .iter()
                            .map(|v| (v - mean_n).clamp(-cap, cap))
                            .collect();
                        let energy: f64 = cl.iter().map(|v| v * v).sum();
                        if energy > 0.0 {
                            let mut tau = 1.0;
                            for lag in 1..=k_max {
                                let cov: f64 = (0..(rows - lag)).map(|r| cl[r] * cl[r + lag]).sum();
                                let rho = cov / energy;
                                if rho > 0.0 {
                                    tau += 2.0 * (1.0 - (lag as f64) / ((k_max + 1) as f64)) * rho;
                                }
                            }
                            se = (std::f64::consts::PI / (2.0 * (rows as f64))).sqrt()
                                * sigma
                                * tau.sqrt();
                        }
                    }
                }

                let thresh = 1.5 * se;
                let w = if thresh <= 0.0 {
                    if med[c].abs() > 0.0 { 1.0 } else { 0.0 }
                } else {
                    let e4 = med[c].abs().powi(4);
                    let t4 = thresh.powi(4);
                    e4 / (e4 + t4)
                };
                weights[c] = w;
                shrunk[c] = w * med[c];
            }

            let sm = gaussian_blur_1d(shrunk.view(), 1.0);
            for c in 0..cols {
                let u = if sm[c] * med[c] > 0.0 {
                    weights[c] * sm[c]
                } else {
                    0.0
                };
                acc[c] += u;
                for r in 0..rows {
                    work[[r, c]] -= u;
                }
            }
        }
        acc
    }

    #[test]
    fn test_significance_shrunk_profile_agrees_with_oracle_f32_and_f64() {
        use rand::prelude::*;
        use rand_distr::{Distribution, Normal};

        let mut rng = StdRng::seed_from_u64(2026);
        let shot = Normal::new(0.0f64, 0.04).unwrap();
        let mut img64 = Array2::<f64>::zeros((96, 64));
        for r in 0..96 {
            let theta = (r as f64) * std::f64::consts::PI / 96.0;
            for c in 0..64 {
                let obj = 0.25 * ((c as f64 - 32.0 - 5.0 * theta.cos()) / 14.0).cos();
                let mut stripe = 0.0;
                if c == 18 {
                    stripe = 0.035;
                } else if c == 47 {
                    stripe = -0.028;
                }
                img64[[r, c]] = obj + stripe + shot.sample(&mut rng);
            }
        }
        let img32 = img64.mapv(|v| v as f32);

        let expected = oracle_streak_profile(&img64, 3.0, 2);
        let got64 = estimate_streak_profile_impl(img64.view(), 3.0, 2);
        let got32 = estimate_streak_profile_impl(img32.view(), 3.0f32, 2);

        for c in 0..64 {
            assert!(
                (got64[c] - expected[c]).abs() < 1e-12,
                "f64 mismatch at col {c}: {} vs {}",
                got64[c],
                expected[c]
            );
            assert!(
                (f64::from(got32[c]) - expected[c]).abs() < 1e-5,
                "f32 mismatch at col {c}: {} vs {}",
                got32[c],
                expected[c]
            );
        }
    }

    #[test]
    fn test_dark_neighbors_do_not_brighten_middle_column() {
        let mut input64 = Array2::<f64>::zeros((32, 65));
        input64.column_mut(31).fill(-0.01);
        input64.column_mut(33).fill(-0.01);
        let unrestricted = streak_profile(input64.view(), 3.0, 2, false);
        let shrunk64 = estimate_streak_profile_impl(input64.view(), 3.0, 2);
        let input32 = input64.mapv(|v| v as f32);
        let shrunk32 = estimate_streak_profile_impl(input32.view(), 3.0f32, 2);

        assert!(unrestricted[32] < 0.0);
        assert!(shrunk64[32] >= 0.0);
        assert!(shrunk32[32] >= 0.0);
        assert!(shrunk64[31] < 0.0 && shrunk64[33] < 0.0);
        assert!(shrunk32[31] < 0.0 && shrunk32[33] < 0.0);
    }

    #[test]
    fn test_weak_noisy_columns_do_not_amplify_column_bias() {
        use rand::prelude::*;
        use rand_distr::{Distribution, Normal};

        let mut rng = StdRng::seed_from_u64(103);
        let noise_dist = Normal::new(0.0f64, 0.08).unwrap();
        let gain_dist = Normal::new(0.0f64, 0.004).unwrap();

        let (rows, cols) = (180, 128);
        let mut noisy = Array2::<f64>::zeros((rows, cols));
        for r in 0..rows {
            for c in 0..cols {
                noisy[[r, c]] = noise_dist.sample(&mut rng);
            }
        }
        let mut gain: Vec<f64> = (0..cols).map(|_| gain_dist.sample(&mut rng)).collect();
        gain[40] += 0.04;
        let mut striped = noisy.clone();
        for r in 0..rows {
            for c in 0..cols {
                striped[[r, c]] += gain[c];
            }
        }

        let prof_unrestricted = streak_profile(striped.view(), 3.0, 2, false);
        let prof_shrunk = streak_profile(striped.view(), 3.0, 2, true);

        let bias_rms = |prof: Option<&Array1<f64>>| -> f64 {
            let mut sum_sq = 0.0;
            for c in 0..cols {
                let sub = prof.map_or(0.0, |p| p[c]);
                let err = gain[c] - sub;
                sum_sq += err * err;
            }
            (sum_sq / (cols as f64)).sqrt()
        };

        let in_bias = bias_rms(None);
        let old_bias = bias_rms(Some(&prof_unrestricted));
        let new_bias = bias_rms(Some(&prof_shrunk));

        assert!(
            old_bias > in_bias,
            "Unrestricted profile writes noise into weak columns"
        );
        assert!(
            new_bias < in_bias,
            "Shrunk profile reduces column bias: {new_bias} vs {in_bias}"
        );
        assert!(
            prof_shrunk[40] > 0.02,
            "Strong stripe at col 40 is still removed"
        );
    }

    #[test]
    fn test_angular_correlation_inflates_column_uncertainty() {
        use rand::prelude::*;
        use rand_distr::{Distribution, Normal};

        let mut rng = StdRng::seed_from_u64(77);
        let dist = Normal::new(0.0f64, 0.05).unwrap();
        let rows = 256;
        let mut white = Array2::<f64>::zeros((rows, 1));
        let mut corr = Array2::<f64>::zeros((rows, 1));
        let mut prev = 0.0f64;
        for r in 0..rows {
            let e = dist.sample(&mut rng);
            white[[r, 0]] = e;
            // AR(1) with phi = 0.7 kept at comparable marginal variance
            prev = 0.7 * prev + (1.0 - 0.49f64).sqrt() * e;
            corr[[r, 0]] = prev;
        }
        let (_, se_white) = column_median_and_uncertainty(white.view());
        let (_, se_corr) = column_median_and_uncertainty(corr.view());
        assert!(
            se_corr[0] > 1.3 * se_white[0],
            "Correlated column must report larger SE: {} vs {}",
            se_corr[0],
            se_white[0]
        );
    }

    #[test]
    fn test_compute_streak_sigma_map_bounds_and_precision_parity() {
        use rand::prelude::*;
        use rand_distr::{Distribution, Normal};

        let mut rng = StdRng::seed_from_u64(55);
        let dist = Normal::new(0.5f64, 0.05).unwrap();
        let mut img64 = Array2::<f64>::from_shape_fn((64, 64), |_| dist.sample(&mut rng));
        img64.column_mut(25).mapv_inplace(|v| v + 0.25);
        let img32 = img64.mapv(|v| v as f32);

        let raw64 = compute_streak_sigma_map(img64.view(), 20.0, 1.1, false);
        let shr64 = compute_streak_sigma_map(img64.view(), 20.0, 1.1, true);
        let shr32 = compute_streak_sigma_map(img32.view(), 20.0f32, 1.1f32, true);

        assert_eq!(shr64.dim(), (1, 64));
        for c in 0..64 {
            assert!(shr64[[0, c]] >= 0.0 && shr64[[0, c]] <= raw64[[0, c]] + 1e-12);
            assert!((f64::from(shr32[[0, c]]) - shr64[[0, c]]).abs() < 1e-5);
        }
        assert!(shr64[[0, 25]] > 0.9 * raw64[[0, 25]]);
    }
}
