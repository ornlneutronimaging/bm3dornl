//! Streak profile estimation for ring artifact removal.
//!
//! This module provides functions to estimate static vertical streak artifacts
//! in sinograms using an iterative robust approach with Gaussian smoothing
//! and median filtering.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rayon::prelude::*;
use rustfft::{Fft, FftPlanner, num_complex::Complex};
use std::sync::Arc;

use crate::float_trait::Bm3dFloat;

// =============================================================================
// Constants for Streak Profile Estimation
// =============================================================================

/// Horizontal sigma for 2D Gaussian blur in streak estimation.
/// Controls smoothing along the column direction (sigma_x).
const STREAK_HORIZONTAL_SIGMA: f64 = 3.0;

/// Sigma for smoothing the streak update profile.
const STREAK_UPDATE_SIGMA: f64 = 1.0;

/// Angular Gaussian width separating object trace curvature from high-frequency
/// projection noise when estimating per-column noise scale and skew.
const ANGULAR_NOISE_HP_MIN_SIGMA: f64 = 6.0;

/// Half-width of the two-pass box (triangle) filter matching `sigma ≈ 60` views (`sqrt(w*(w+1)/3)`),
/// removing revolution-scale object curvature before long-lag angular autocorrelation.
const ANGULAR_AUTOCORR_TRIANGLE_HALF_WIDTH: usize = 73;

/// Lower and upper signal-to-uncertainty cutoffs for the C1 cubic gate;
/// columns at or above the upper cutoff retain the unrestricted estimate bit for bit.
const SIGNIFICANCE_Z_LO: f64 = 1.2;
const SIGNIFICANCE_Z_HI: f64 = 2.4;
const DC_CLEAR_Z_LO: f64 = 2.0;

/// Non-clear column fraction gating scan-wide low-count skew compensation so broad
/// clear object rims do not acquire a step discontinuity.
const WEAK_SCAN_NONCLEAR_LO: f64 = 0.77;
const WEAK_SCAN_NONCLEAR_HI: f64 = 0.85;

/// Skew-to-uncertainty ramp gating low-count skew correction.
const SKEW_SIGNIFICANCE_LO: f64 = 0.45;
const SKEW_SIGNIFICANCE_HI: f64 = 0.85;

/// Angular autocorrelation and view-count cutoffs where high-pass median-minus-mean
/// excess backs off smoothly to zero so correlated or short scans stay at the unrestricted profile.
const SCAN_CORR_TAU_LO: f64 = 1.15;
const SCAN_CORR_TAU_HI: f64 = 1.55;
const COL_CORR_TAU_LO: f64 = 1.15;
const COL_CORR_TAU_HI: f64 = 1.75;
const SHORT_SCAN_ROWS_LO: f64 = 50.0;
const SHORT_SCAN_ROWS_HI: f64 = 90.0;

/// Conservative damping factor on the realized median-minus-mean noise excess.
const NOISE_EXCESS_AC_GAIN: f64 = 0.75;

/// Gaussian consistency factor for median absolute deviation.
const MAD_TO_SIGMA: f64 = 1.4826;

/// Outlier caps in standard deviations for autocorrelation and Winsorized mean.
const AUTOCORR_CLIP_SIGMAS: f64 = 2.5;
const AUTOCORR_REFINED_CLIP_SIGMAS: f64 = 3.5;
const WINSOR_CLIP_SIGMAS: f64 = 3.5;

/// Pooled and relative noise-scale floors ensuring strictly positive uncertainty.
const POOLED_SIGMA_FLOOR_FRACTION: f64 = 0.5;
const RELATIVE_SIGMA_FLOOR: f64 = 1e-5;
const ABSOLUTE_SIGMA_FLOOR: f64 = 1e-12;

/// Rough vertical smoothing width for the spatially adaptive streak noise map.
const SIGMA_MAP_STREAK_SIGMA: f64 = 5.0;

/// Minimum element count for parallel per-column uncertainty estimation.
const PARALLEL_UNCERTAINTY_ELEMENTS: usize = 65_536;

/// Minimum element count and row/column dimension for parallel 2D blur and column-median passes.
const PARALLEL_BLUR_ELEMENTS: usize = 196_608;
const PARALLEL_ROW_THRESHOLD: usize = 64;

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
    if rows >= PARALLEL_ROW_THRESHOLD && rows * cols >= PARALLEL_BLUR_ELEMENTS && cols > radius * 4
    {
        let n_threads = rayon::current_num_threads().max(1);
        let rows_per_chunk = rows.div_ceil(n_threads).max(8);
        let out_slice = output.as_slice_mut().unwrap();
        out_slice
            .par_chunks_mut(rows_per_chunk * cols)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let r0 = chunk_idx * rows_per_chunk;
                let n_r = out_chunk.len() / cols;
                let mut row_slice = Vec::with_capacity(cols);
                let mut padded = Vec::with_capacity(cols + 2 * radius);
                for dr in 0..n_r {
                    row_slice.clear();
                    row_slice.extend(input.row(r0 + dr).iter().copied());
                    fill_padded_row(&row_slice, radius, &mut padded);
                    convolve_1d_padded(
                        &padded,
                        &kernel,
                        &mut out_chunk[dr * cols..(dr + 1) * cols],
                    );
                }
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

    // Standard-layout input enables contiguous row-strip vertical accumulation with zero per-column allocations
    // and the exact same k = 0..klen floating-point summation order as convolve_1d_padded.
    if let Some(in_slice) = input.as_slice() {
        let out_slice = output.as_slice_mut().unwrap();
        let accum_row_range = |r_start: usize, out_chunk: &mut [F]| {
            let n_r = out_chunk.len() / cols;
            for dr in 0..n_r {
                let r = r_start + dr;
                let dst_row = &mut out_chunk[dr * cols..(dr + 1) * cols];
                for (k, &w) in kernel.iter().enumerate() {
                    let src_r =
                        reflect_index((r as isize) + (k as isize) - (radius as isize), rows);
                    let src_row = &in_slice[src_r * cols..(src_r + 1) * cols];
                    for (dst, &src) in dst_row.iter_mut().zip(src_row.iter()) {
                        *dst += src * w;
                    }
                }
            }
        };

        if rows * cols >= PARALLEL_BLUR_ELEMENTS && rows >= 32 {
            let n_threads = rayon::current_num_threads().max(1);
            let rows_per_chunk = rows.div_ceil(n_threads).max(8);
            out_slice
                .par_chunks_mut(rows_per_chunk * cols)
                .enumerate()
                .for_each(|(chunk_idx, out_chunk)| {
                    accum_row_range(chunk_idx * rows_per_chunk, out_chunk);
                });
        } else {
            accum_row_range(0, out_slice);
        }
        return output;
    }

    // Fallback for non-contiguous views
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

    let use_par = rows * cols >= PARALLEL_BLUR_ELEMENTS && cols >= PARALLEL_ROW_THRESHOLD;
    if use_par {
        let col_major = transpose_to_col_major(input, true);
        let n_threads = rayon::current_num_threads().max(1);
        let cols_per_chunk = cols.div_ceil(n_threads).max(8);
        let slice = col_major.as_slice().unwrap();
        let meds: Vec<F> = slice
            .par_chunks(cols_per_chunk * rows)
            .flat_map_iter(|chunk| {
                let n_c = chunk.len() / rows;
                let mut col_data: Vec<F> = Vec::with_capacity(rows);
                (0..n_c).map(move |dc| {
                    col_data.clear();
                    col_data.extend(
                        chunk[dc * rows..(dc + 1) * rows]
                            .iter()
                            .copied()
                            .filter(|v| v.is_finite()),
                    );
                    median_slice(&mut col_data)
                })
            })
            .collect();
        return Array1::from_vec(meds);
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

/// Autocovariance coefficients `C_d = sum_i h_i h_{i+d}` of the discrete high-pass
/// filter `h = delta - g`, used to evaluate `Var((I - G) X)` under correlated noise.
fn discrete_detrend_autocov<F: Bm3dFloat>(kernel: &[F]) -> Vec<f64> {
    if kernel.is_empty() {
        return vec![1.0];
    }
    let n = kernel.len();
    let mid = n / 2;
    let mut h: Vec<f64> = kernel.iter().map(|w| -w.to_f64().unwrap_or(0.0)).collect();
    h[mid] += 1.0;
    if n <= 512 {
        return (0..n)
            .map(|d| {
                let mut s = 0.0f64;
                for i in 0..(n - d) {
                    s += h[i] * h[i + d];
                }
                s
            })
            .collect();
    }
    let n_fft = smooth_fft_len(2 * n);
    let mut planner = FftPlanner::<f64>::new();
    let fwd = planner.plan_fft_forward(n_fft);
    let inv = planner.plan_fft_inverse(n_fft);
    let mut buf = vec![Complex::new(0.0f64, 0.0f64); n_fft];
    for (dst, &v) in buf[..n].iter_mut().zip(h.iter()) {
        *dst = Complex::new(v, 0.0);
    }
    fwd.process(&mut buf);
    for c in &mut buf {
        let p = c.re * c.re + c.im * c.im;
        *c = Complex::new(p, 0.0);
    }
    inv.process(&mut buf);
    let scale = 1.0 / (n_fft as f64);
    buf[..n].iter().map(|c| c.re * scale).collect()
}

/// Exact white-noise standard-deviation factor `sqrt(1 - 2*g_0 + sum(g^2))` for `I - G`.
#[cfg(test)]
fn discrete_detrend_var_scale<F: Bm3dFloat>(kernel: &[F]) -> f64 {
    discrete_detrend_autocov(kernel)[0].max(1e-12).sqrt()
}

/// Correlated-noise standard-deviation transfer factor of `I - G` for integrated
/// autocorrelation time `tau >= 1` (`phi_eff = (tau - 1) / (tau + 1)`).
fn correlated_detrend_std_scale(hp_autocov: &[f64], tau: f64) -> f64 {
    if hp_autocov.is_empty() {
        return 1.0;
    }
    let c0 = hp_autocov[0].max(1e-12);
    if tau <= 1.0 {
        return c0.sqrt();
    }
    let phi = ((tau - 1.0) / (tau + 1.0)).clamp(0.0, 0.995);
    let mut var = c0;
    let mut phi_pow = phi;
    for &cd in hp_autocov.iter().skip(1) {
        var += 2.0 * cd * phi_pow;
        phi_pow *= phi;
    }
    var.max(0.04 * c0).sqrt()
}

/// Tiled transpose from `(rows, cols)` into standard-layout `(cols, rows)`.
fn transpose_to_col_major<F: Bm3dFloat>(input: ArrayView2<F>, use_par: bool) -> Array2<F> {
    let (rows, cols) = input.dim();
    let mut out = Array2::zeros((cols, rows));
    const TILE: usize = 64;
    if use_par && cols >= TILE * 2 && rows > 0 {
        let out_slice = out.as_slice_mut().unwrap();
        out_slice
            .par_chunks_mut(TILE * rows)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let c0 = chunk_idx * TILE;
                let chunk_cols = chunk.len() / rows;
                for r0 in (0..rows).step_by(TILE) {
                    let r_end = (r0 + TILE).min(rows);
                    for r in r0..r_end {
                        let in_row = input.row(r);
                        for dc in 0..chunk_cols {
                            chunk[dc * rows + r] = in_row[c0 + dc];
                        }
                    }
                }
            });
    } else {
        for r0 in (0..rows).step_by(TILE) {
            let r_end = (r0 + TILE).min(rows);
            for c0 in (0..cols).step_by(TILE) {
                let c_end = (c0 + TILE).min(cols);
                for r in r0..r_end {
                    let in_row = input.row(r);
                    for c in c0..c_end {
                        out[[c, r]] = in_row[c];
                    }
                }
            }
        }
    }
    out
}

/// O(rows) two-pass reflected sliding-window average (symmetric triangle filter) on dense `f64`.
fn triangle_smooth_1d_dense(
    input: &[f64],
    half_w: usize,
    prefix: &mut Vec<f64>,
    pass1: &mut Vec<f64>,
    out: &mut [f64],
) {
    let n = input.len();
    if n == 0 {
        return;
    }
    let win = (2 * half_w + 1) as f64;
    let pad_len = n + 2 * half_w;
    prefix.resize(pad_len + 1, 0.0);
    pass1.resize(n, 0.0);

    prefix[0] = 0.0;
    for i in 0..pad_len {
        let src = reflect_index((i as isize) - (half_w as isize), n);
        prefix[i + 1] = prefix[i] + input[src];
    }
    for i in 0..n {
        pass1[i] = (prefix[i + 2 * half_w + 1] - prefix[i]) / win;
    }

    prefix[0] = 0.0;
    for i in 0..pad_len {
        let src = reflect_index((i as isize) - (half_w as isize), n);
        prefix[i + 1] = prefix[i] + pass1[src];
    }
    for (i, dst) in out.iter_mut().enumerate() {
        *dst = (prefix[i + 2 * half_w + 1] - prefix[i]) / win;
    }
}

/// O(rows) two-pass reflected sliding-window average over observed samples in `f64`.
fn triangle_smooth_1d(
    input: &[F64Sample],
    half_w: usize,
    prefix: &mut Vec<f64>,
    prefix_cnt: &mut Vec<usize>,
    pass1: &mut Vec<F64Sample>,
    out: &mut [f64],
) {
    let n = input.len();
    if n == 0 {
        return;
    }
    let mut obs_sum = 0.0f64;
    let mut obs_cnt = 0usize;
    for &opt in input {
        if let Some(v) = opt {
            obs_sum += v;
            obs_cnt += 1;
        }
    }
    let fallback = if obs_cnt > 0 {
        obs_sum / (obs_cnt as f64)
    } else {
        0.0
    };
    let win = 2 * half_w + 1;
    let pad_len = n + 2 * half_w;
    prefix.resize(pad_len + 1, 0.0);
    prefix_cnt.resize(pad_len + 1, 0);
    pass1.resize(n, None);

    prefix[0] = 0.0;
    prefix_cnt[0] = 0;
    for i in 0..pad_len {
        let src = reflect_index((i as isize) - (half_w as isize), n);
        if let Some(v) = input[src] {
            prefix[i + 1] = prefix[i] + v;
            prefix_cnt[i + 1] = prefix_cnt[i] + 1;
        } else {
            prefix[i + 1] = prefix[i];
            prefix_cnt[i + 1] = prefix_cnt[i];
        }
    }
    for i in 0..n {
        let cnt = prefix_cnt[i + win] - prefix_cnt[i];
        pass1[i] = if cnt > 0 {
            Some((prefix[i + win] - prefix[i]) / (cnt as f64))
        } else {
            None
        };
    }

    prefix[0] = 0.0;
    prefix_cnt[0] = 0;
    for i in 0..pad_len {
        let src = reflect_index((i as isize) - (half_w as isize), n);
        if let Some(v) = pass1[src] {
            prefix[i + 1] = prefix[i] + v;
            prefix_cnt[i + 1] = prefix_cnt[i] + 1;
        } else {
            prefix[i + 1] = prefix[i];
            prefix_cnt[i + 1] = prefix_cnt[i];
        }
    }
    for (i, dst) in out.iter_mut().enumerate() {
        let cnt = prefix_cnt[i + win] - prefix_cnt[i];
        *dst = if cnt > 0 {
            (prefix[i + win] - prefix[i]) / (cnt as f64)
        } else {
            fallback
        };
    }
}

type F64Sample = Option<f64>;

fn smooth_fft_len(min_len: usize) -> usize {
    let mut n = min_len.max(2);
    loop {
        let mut m = n;
        while m.is_multiple_of(2) {
            m /= 2;
        }
        while m.is_multiple_of(3) {
            m /= 3;
        }
        while m.is_multiple_of(5) {
            m /= 5;
        }
        if m == 1 {
            return n;
        }
        n += 1;
    }
}

struct AutocorrFftPlans {
    n_fft: usize,
    fwd: Arc<dyn Fft<f32>>,
    inv: Arc<dyn Fft<f32>>,
    scratch_len: usize,
}

impl AutocorrFftPlans {
    fn new(rows: usize) -> Option<Self> {
        if rows <= 18 {
            return None;
        }
        let max_lag = rows / 2;
        let n_fft = smooth_fft_len(rows + max_lag);
        let mut planner = FftPlanner::<f32>::new();
        let fwd = planner.plan_fft_forward(n_fft);
        let inv = planner.plan_fft_inverse(n_fft);
        let scratch_len = fwd
            .get_inplace_scratch_len()
            .max(inv.get_inplace_scratch_len());
        Some(Self {
            n_fft,
            fwd,
            inv,
            scratch_len,
        })
    }
}

struct ColumnStatsScratch<F: Bm3dFloat> {
    work_f: Vec<F>,
    padded_f64: Vec<f64>,
    abs_dev: Vec<f64>,
    hp_vals: Vec<f64>,
    ac_dense: Vec<f64>,
    ac_raw: Vec<F64Sample>,
    ac_smooth: Vec<f64>,
    ac_centered: Vec<F64Sample>,
    prefix: Vec<f64>,
    prefix_cnt: Vec<usize>,
    box_tmp: Vec<f64>,
    box_opt_tmp: Vec<F64Sample>,
    clipped: Vec<f64>,
    fft_buf: Vec<Complex<f32>>,
    fft_scratch: Vec<Complex<f32>>,
}

impl<F: Bm3dFloat> ColumnStatsScratch<F> {
    fn new(rows: usize, hp_radius: usize) -> Self {
        Self {
            work_f: Vec::with_capacity(rows),
            padded_f64: Vec::with_capacity(rows + 2 * hp_radius),
            abs_dev: Vec::with_capacity(rows),
            hp_vals: Vec::with_capacity(rows),
            ac_dense: Vec::with_capacity(rows),
            ac_raw: Vec::new(),
            ac_smooth: Vec::new(),
            ac_centered: Vec::new(),
            prefix: Vec::new(),
            prefix_cnt: Vec::new(),
            box_tmp: Vec::new(),
            box_opt_tmp: Vec::new(),
            clipped: Vec::with_capacity(rows),
            fft_buf: Vec::new(),
            fft_scratch: Vec::new(),
        }
    }
}

/// Norm-squared `sum_k w_k^2` of the angular demeaning baseline subtracted before autocorrelation,
/// used for Marriott-Pope (1954) sample autocorrelation debiasing on correlated views.
fn detrend_baseline_weight_sq(rows: usize, detrend_ac: bool) -> f64 {
    if rows == 0 || !detrend_ac {
        return 0.0;
    }
    let hw = ANGULAR_AUTOCORR_TRIANGLE_HALF_WIDTH as isize;
    let win = (2 * hw + 1) as f64;
    let win2 = win * win;
    let mut sum_sq = 0.0f64;
    for k in -(2 * hw)..=(2 * hw) {
        let w = (win - (k.abs() as f64)).max(0.0) / win2;
        sum_sq += w * w;
    }
    sum_sq + 0.5 / (rows as f64)
}

struct ColPass1Result<F: Bm3dFloat> {
    med: F,
    n_finite: usize,
    max_abs: f64,
    sigma: f64,
    se: f64,
    se_prop: f64,
    tau: f64,
    diff: f64,
}

fn evaluate_column_stats<F: Bm3dFloat>(
    col_slice: &[F],
    hp_kernel: Option<(&[f64], usize, f64, &[f64])>,
    detrend_ac: bool,
    w_det: f64,
    fft_plans: Option<&AutocorrFftPlans>,
    sigma_floor_opt: Option<f64>,
    scratch: &mut ColumnStatsScratch<F>,
) -> ColPass1Result<F> {
    let rows = col_slice.len();
    if rows > 2 {
        let first = col_slice[0];
        if first.is_finite() && col_slice[1..].iter().all(|&v| v == first) {
            let max_abs = first.to_f64().unwrap_or(0.0).abs();
            let (se, se_prop) = match sigma_floor_opt {
                Some(fl) if fl > 0.0 => {
                    let n_f = rows as f64;
                    let base = (std::f64::consts::PI / (2.0 * n_f)).sqrt() * fl;
                    let t_inflate = (n_f / (n_f - 2.0)).sqrt();
                    (base * t_inflate, base)
                }
                _ => (0.0, 0.0),
            };
            return ColPass1Result {
                med: first,
                n_finite: rows,
                max_abs,
                sigma: 0.0,
                se,
                se_prop,
                tau: 1.0,
                diff: 0.0,
            };
        }
    }
    scratch.work_f.clear();
    scratch.ac_dense.clear();
    let mut max_abs = 0.0f64;
    for &v in col_slice {
        if v.is_finite() {
            scratch.work_f.push(v);
            let vf = v.to_f64().unwrap_or(0.0);
            scratch.ac_dense.push(vf);
            let a = vf.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
    }
    let n_finite = scratch.work_f.len();
    let all_finite = n_finite == rows;
    let med = median_slice(&mut scratch.work_f);
    if rows <= 2 || n_finite <= 2 {
        let fl = sigma_floor_opt.unwrap_or(0.0);
        let se_prop = if n_finite > 0 && fl > 0.0 {
            (std::f64::consts::PI / (2.0 * (n_finite as f64))).sqrt() * fl
        } else {
            0.0
        };
        return ColPass1Result {
            med,
            n_finite,
            max_abs,
            sigma: 0.0,
            se: f64::INFINITY,
            se_prop,
            tau: f64::INFINITY,
            diff: 0.0,
        };
    }

    let (med_hp, sigma, use_hp, f_std, hp_autocov): (f64, f64, bool, f64, &[f64]) =
        if let Some((k_half, r_hp, fs, autocov)) = hp_kernel {
            let pad_len = rows + 2 * r_hp;
            scratch.padded_f64.resize(pad_len, 0.0);
            if all_finite {
                scratch.padded_f64[r_hp..r_hp + rows].copy_from_slice(&scratch.ac_dense);
                for i in 0..r_hp {
                    scratch.padded_f64[r_hp - 1 - i] =
                        scratch.ac_dense[reflect_index(-(i as isize) - 1, rows)];
                    scratch.padded_f64[r_hp + rows + i] =
                        scratch.ac_dense[reflect_index((rows + i) as isize, rows)];
                }
            } else {
                for i in 0..rows {
                    scratch.padded_f64[r_hp + i] = col_slice[i].to_f64().unwrap_or(f64::NAN);
                }
                for i in 0..r_hp {
                    scratch.padded_f64[r_hp - 1 - i] = col_slice
                        [reflect_index(-(i as isize) - 1, rows)]
                    .to_f64()
                    .unwrap_or(f64::NAN);
                    scratch.padded_f64[r_hp + rows + i] = col_slice
                        [reflect_index((rows + i) as isize, rows)]
                    .to_f64()
                    .unwrap_or(f64::NAN);
                }
            }

            let k0 = k_half[0];
            let pad = scratch.padded_f64.as_slice();
            scratch.hp_vals.clear();
            let mut r = 0usize;
            while r + 4 <= rows {
                let c0 = r + r_hp;
                let mut b0 = k0 * pad[c0];
                let mut b1 = k0 * pad[c0 + 1];
                let mut b2 = k0 * pad[c0 + 2];
                let mut b3 = k0 * pad[c0 + 3];
                for (j, &kj) in k_half.iter().enumerate().skip(1).take(r_hp) {
                    b0 += kj * (pad[c0 - j] + pad[c0 + j]);
                    b1 += kj * (pad[c0 + 1 - j] + pad[c0 + 1 + j]);
                    b2 += kj * (pad[c0 + 2 - j] + pad[c0 + 2 + j]);
                    b3 += kj * (pad[c0 + 3 - j] + pad[c0 + 3 + j]);
                }
                let h0 = pad[c0] - b0;
                let h1 = pad[c0 + 1] - b1;
                let h2 = pad[c0 + 2] - b2;
                let h3 = pad[c0 + 3] - b3;
                if h0.is_finite() {
                    scratch.hp_vals.push(h0);
                }
                if h1.is_finite() {
                    scratch.hp_vals.push(h1);
                }
                if h2.is_finite() {
                    scratch.hp_vals.push(h2);
                }
                if h3.is_finite() {
                    scratch.hp_vals.push(h3);
                }
                r += 4;
            }
            while r < rows {
                let center = r + r_hp;
                let mut blur = k0 * pad[center];
                for (j, &kj) in k_half.iter().enumerate().skip(1).take(r_hp) {
                    blur += kj * (pad[center - j] + pad[center + j]);
                }
                let hv = pad[center] - blur;
                if hv.is_finite() {
                    scratch.hp_vals.push(hv);
                }
                r += 1;
            }
            scratch.abs_dev.clear();
            scratch.abs_dev.extend_from_slice(&scratch.hp_vals);
            let mh = median_slice(&mut scratch.abs_dev);
            scratch.abs_dev.clear();
            let mut sum_h = 0.0f64;
            for &vf in &scratch.hp_vals {
                scratch.abs_dev.push((vf - mh).abs());
                sum_h += vf;
            }
            let mad = median_slice(&mut scratch.abs_dev);
            let mut s = MAD_TO_SIGMA * mad / fs;
            if s <= 0.0 && scratch.hp_vals.len() > 1 {
                let mean_h = sum_h / (scratch.hp_vals.len() as f64);
                let ss: f64 = scratch
                    .hp_vals
                    .iter()
                    .map(|&vf| (vf - mean_h) * (vf - mean_h))
                    .sum();
                s = (ss / ((scratch.hp_vals.len() - 1) as f64)).max(0.0).sqrt() / fs;
            }
            (mh, s, true, fs, autocov)
        } else {
            let mf = med.to_f64().unwrap_or(0.0);
            scratch.hp_vals.clear();
            scratch.hp_vals.extend_from_slice(&scratch.ac_dense);
            scratch.abs_dev.clear();
            let mut sum_v = 0.0f64;
            for &vf in &scratch.hp_vals {
                scratch.abs_dev.push((vf - mf).abs());
                sum_v += vf;
            }
            let mad = median_slice(&mut scratch.abs_dev);
            let mut s = MAD_TO_SIGMA * mad;
            if s <= 0.0 && scratch.hp_vals.len() > 1 {
                let mean_v = sum_v / (scratch.hp_vals.len() as f64);
                let ss: f64 = scratch
                    .hp_vals
                    .iter()
                    .map(|&vf| (vf - mean_v) * (vf - mean_v))
                    .sum();
                s = (ss / ((scratch.hp_vals.len() - 1) as f64)).max(0.0).sqrt();
            }
            (mf, s, false, 1.0, &[1.0])
        };

    let sigma_eff = match sigma_floor_opt {
        Some(fl) => sigma.max(fl),
        None => sigma,
    };
    if sigma_eff <= 0.0 {
        return ColPass1Result {
            med,
            n_finite,
            max_abs,
            sigma,
            se: 0.0,
            se_prop: 0.0,
            tau: 1.0,
            diff: 0.0,
        };
    }

    let win_scale = if use_hp { f_std } else { 1.0 };
    let cap_w = WINSOR_CLIP_SIGMAS * sigma_eff * win_scale;
    let lo = med_hp - cap_w;
    let hi = med_hp + cap_w;
    let mean_w = if scratch.hp_vals.is_empty() {
        med_hp
    } else {
        scratch
            .hp_vals
            .iter()
            .map(|&v| v.clamp(lo, hi))
            .sum::<f64>()
            / (scratch.hp_vals.len() as f64)
    };
    let diff = med_hp - mean_w;

    if all_finite {
        let mut sum_ac = 0.0f64;
        if detrend_ac {
            if scratch.ac_smooth.len() != rows {
                scratch.ac_smooth.resize(rows, 0.0);
            }
            triangle_smooth_1d_dense(
                &scratch.ac_dense,
                ANGULAR_AUTOCORR_TRIANGLE_HALF_WIDTH,
                &mut scratch.prefix,
                &mut scratch.box_tmp,
                &mut scratch.ac_smooth,
            );
            for (v, &sm) in scratch.ac_dense.iter_mut().zip(scratch.ac_smooth.iter()) {
                *v -= sm;
                sum_ac += *v;
            }
        } else {
            let mf = med.to_f64().unwrap_or(0.0);
            for v in &mut scratch.ac_dense {
                *v -= mf;
                sum_ac += *v;
            }
        }
        let mean_ac = sum_ac / (rows as f64);
        for v in &mut scratch.ac_dense {
            *v -= mean_ac;
        }

        let eval_dense = |ac: &[f64],
                          clipped: &mut Vec<f64>,
                          fft_buf: &mut Vec<Complex<f32>>,
                          fft_scratch: &mut Vec<Complex<f32>>,
                          cap: f64,
                          b_shift: f64,
                          w_det_base: f64|
         -> f64 {
            clipped.resize(ac.len(), 0.0);
            let mut energy = 0.0f64;
            let need_uc = b_shift > 0.0 || w_det_base > 0.0;
            let mut n_unclipped = 0usize;
            if need_uc {
                for (dst, &v) in clipped.iter_mut().zip(ac.iter()) {
                    n_unclipped += usize::from(v.abs() < cap);
                    let cv = v.clamp(-cap, cap);
                    *dst = cv;
                    energy += cv * cv;
                }
            } else {
                for (dst, &v) in clipped.iter_mut().zip(ac.iter()) {
                    let cv = v.clamp(-cap, cap);
                    *dst = cv;
                    energy += cv * cv;
                }
            }
            if energy <= 1e-20 * (ac.len() as f64) * cap * cap {
                return 1.0;
            }
            let uc_w = if need_uc {
                let frac_unclipped = (n_unclipped as f64) / (ac.len().max(1) as f64);
                smoothstep_weight(frac_unclipped, 1.0, 0.65, 0.85)
            } else {
                0.0
            };
            geyer_autocorrelation_time(
                clipped,
                energy,
                b_shift * uc_w,
                w_det_base * uc_w,
                n_finite,
                fft_plans,
                fft_buf,
                fft_scratch,
            )
        };

        let floor_bound = sigma_floor_opt.unwrap_or(0.0);
        let tau1 = eval_dense(
            &scratch.ac_dense,
            &mut scratch.clipped,
            &mut scratch.fft_buf,
            &mut scratch.fft_scratch,
            AUTOCORR_CLIP_SIGMAS * sigma_eff,
            0.0,
            0.0,
        );
        let mut sigma_corr = if use_hp && tau1 > 1.0 {
            let f_corr = correlated_detrend_std_scale(hp_autocov, tau1);
            (sigma_eff * (f_std / f_corr)).max(floor_bound)
        } else {
            sigma_eff
        };
        let tau = if tau1 > 2.0 && (!use_hp || sigma_corr > 1.15 * sigma_eff) {
            let b_shift = ((tau1 - 1.0) * w_det).min(0.30);
            let t2 = eval_dense(
                &scratch.ac_dense,
                &mut scratch.clipped,
                &mut scratch.fft_buf,
                &mut scratch.fft_scratch,
                AUTOCORR_REFINED_CLIP_SIGMAS * sigma_corr,
                b_shift,
                w_det,
            );
            if use_hp {
                let f_corr = correlated_detrend_std_scale(hp_autocov, t2);
                sigma_corr = (sigma_eff * (f_std / f_corr)).max(floor_bound);
            }
            t2
        } else {
            tau1
        };
        let n_f = n_finite as f64;
        let n_eff = n_f / tau;
        let se_prop = (std::f64::consts::PI / (2.0 * n_eff.max(1.0))).sqrt() * sigma_corr;
        let se = if n_eff <= 2.0 {
            if rows >= 16 {
                f64::INFINITY
            } else {
                (std::f64::consts::PI / (2.0 * n_f)).sqrt() * sigma_corr * tau.sqrt() * 3.0
            }
        } else {
            let t_inflate = (n_eff / (n_eff - 2.0)).sqrt();
            (std::f64::consts::PI / (2.0 * n_f)).sqrt() * sigma_corr * tau.sqrt() * t_inflate
        };
        return ColPass1Result {
            med,
            n_finite,
            max_abs,
            sigma,
            se,
            se_prop,
            tau,
            diff,
        };
    }

    scratch.ac_raw.clear();
    for &v in col_slice {
        if v.is_finite() {
            scratch.ac_raw.push(Some(v.to_f64().unwrap_or(0.0)));
        } else {
            scratch.ac_raw.push(None);
        }
    }

    scratch.ac_centered.clear();
    let mut sum_ac = 0.0f64;
    let mut cnt_ac = 0usize;
    if detrend_ac {
        if scratch.ac_smooth.len() != rows {
            scratch.ac_smooth.resize(rows, 0.0);
        }
        triangle_smooth_1d(
            &scratch.ac_raw,
            ANGULAR_AUTOCORR_TRIANGLE_HALF_WIDTH,
            &mut scratch.prefix,
            &mut scratch.prefix_cnt,
            &mut scratch.box_opt_tmp,
            &mut scratch.ac_smooth,
        );
        for (&opt, &sm) in scratch.ac_raw.iter().zip(scratch.ac_smooth.iter()) {
            if let Some(vf) = opt {
                let dv = vf - sm;
                scratch.ac_centered.push(Some(dv));
                sum_ac += dv;
                cnt_ac += 1;
            } else {
                scratch.ac_centered.push(None);
            }
        }
    } else {
        let mf = med.to_f64().unwrap_or(0.0);
        for &opt in &scratch.ac_raw {
            if let Some(vf) = opt {
                let dv = vf - mf;
                scratch.ac_centered.push(Some(dv));
                sum_ac += dv;
                cnt_ac += 1;
            } else {
                scratch.ac_centered.push(None);
            }
        }
    }
    let mean_ac = if cnt_ac > 0 {
        sum_ac / (cnt_ac as f64)
    } else {
        0.0
    };
    for vf in scratch.ac_centered.iter_mut().flatten() {
        *vf -= mean_ac;
    }

    let eval_tau_in_scratch = |ac: &[F64Sample],
                               clipped: &mut Vec<f64>,
                               fft_buf: &mut Vec<Complex<f32>>,
                               fft_scratch: &mut Vec<Complex<f32>>,
                               cap: f64,
                               b_shift: f64,
                               w_det_base: f64|
     -> f64 {
        clipped.clear();
        let mut energy = 0.0f64;
        let mut n_unclipped = 0usize;
        for &opt in ac {
            if let Some(v) = opt
                && v.abs() < cap
            {
                n_unclipped += 1;
            }
            let cv = opt.map_or(0.0, |v| v.clamp(-cap, cap));
            clipped.push(cv);
            energy += cv * cv;
        }
        if energy <= 1e-20 * (ac.len() as f64) * cap * cap {
            return 1.0;
        }
        let uc_w = if b_shift > 0.0 || w_det_base > 0.0 {
            let frac_unclipped = (n_unclipped as f64) / (n_finite.max(1) as f64);
            smoothstep_weight(frac_unclipped, 1.0, 0.65, 0.85)
        } else {
            0.0
        };
        geyer_autocorrelation_time(
            clipped,
            energy,
            b_shift * uc_w,
            w_det_base * uc_w,
            n_finite,
            fft_plans,
            fft_buf,
            fft_scratch,
        )
    };

    let floor_bound = sigma_floor_opt.unwrap_or(0.0);
    let tau1 = eval_tau_in_scratch(
        &scratch.ac_centered,
        &mut scratch.clipped,
        &mut scratch.fft_buf,
        &mut scratch.fft_scratch,
        AUTOCORR_CLIP_SIGMAS * sigma_eff,
        0.0,
        0.0,
    );
    let mut sigma_corr = if use_hp && tau1 > 1.0 {
        let f_corr = correlated_detrend_std_scale(hp_autocov, tau1);
        (sigma_eff * (f_std / f_corr)).max(floor_bound)
    } else {
        sigma_eff
    };
    let tau = if tau1 > 2.0 && (!use_hp || sigma_corr > 1.15 * sigma_eff) {
        let b_shift = ((tau1 - 1.0) * w_det).min(0.30);
        let t2 = eval_tau_in_scratch(
            &scratch.ac_centered,
            &mut scratch.clipped,
            &mut scratch.fft_buf,
            &mut scratch.fft_scratch,
            AUTOCORR_REFINED_CLIP_SIGMAS * sigma_corr,
            b_shift,
            w_det,
        );
        if use_hp {
            let f_corr = correlated_detrend_std_scale(hp_autocov, t2);
            sigma_corr = (sigma_eff * (f_std / f_corr)).max(floor_bound);
        }
        t2
    } else {
        tau1
    };

    let n_f = n_finite as f64;
    let n_eff = n_f / tau;
    let se_prop = (std::f64::consts::PI / (2.0 * n_eff.max(1.0))).sqrt() * sigma_corr;
    let se = if n_eff <= 2.0 {
        if rows >= 16 {
            f64::INFINITY
        } else {
            (std::f64::consts::PI / (2.0 * n_f)).sqrt() * sigma_corr * tau.sqrt() * 3.0
        }
    } else {
        let t_inflate = (n_eff / (n_eff - 2.0)).sqrt();
        (std::f64::consts::PI / (2.0 * n_f)).sqrt() * sigma_corr * tau.sqrt() * t_inflate
    };

    ColPass1Result {
        med,
        n_finite,
        max_abs,
        sigma,
        se,
        se_prop,
        tau,
        diff,
    }
}

/// Direct time-domain Geyer (1992) autocorrelation time oracle across all lag pairs up to `rows / 2`.
#[cfg(test)]
fn geyer_autocorrelation_time_direct(
    clipped: &[f64],
    energy: f64,
    b_shift: f64,
    rows_fin: usize,
) -> f64 {
    let rows = clipped.len();
    if rows <= 2 || energy <= 0.0 || rows_fin == 0 {
        return 1.0;
    }
    let rf = rows_fin as f64;
    let denom_scale = (1.0 - b_shift).max(0.45);
    let max_lag = rows / 2;
    let mut tau = 1.0f64;
    let mut prev_pair = f64::INFINITY;
    let mut lag = 1usize;
    while lag <= max_lag {
        let cov1: f64 = clipped[..rows - lag]
            .iter()
            .zip(&clipped[lag..])
            .map(|(&a, &b)| a * b)
            .sum();
        let mut rho1 = cov1 / energy;
        if b_shift > 0.0 {
            rho1 = (rho1 + b_shift * (1.0 - (lag as f64) / rf).max(0.0)) / denom_scale;
        }
        let rho2 = if lag < max_lag {
            let l2 = lag + 1;
            let cov2: f64 = clipped[..rows - l2]
                .iter()
                .zip(&clipped[l2..])
                .map(|(&a, &b)| a * b)
                .sum();
            let mut r2 = cov2 / energy;
            if b_shift > 0.0 {
                r2 = (r2 + b_shift * (1.0 - (l2 as f64) / rf).max(0.0)) / denom_scale;
            }
            r2
        } else {
            0.0
        };
        let mut pair_sum = rho1 + rho2;
        if pair_sum <= 0.0 {
            break;
        }
        if pair_sum > prev_pair {
            pair_sum = prev_pair;
        }
        prev_pair = pair_sum;
        tau += 2.0 * pair_sum;
        lag += 2;
    }
    tau.max(1.0)
}

/// Integrated autocorrelation time via Geyer's (1992) initial monotone positive sequence
/// across all angular lag pairs up to `rows / 2`, with optional Marriott-Pope (1954)
/// local-mean debiasing `b_shift`.
fn geyer_autocorrelation_time(
    clipped: &[f64],
    energy: f64,
    b_shift: f64,
    w_det_refine: f64,
    rows_fin: usize,
    fft_plans: Option<&AutocorrFftPlans>,
    fft_buf: &mut Vec<Complex<f32>>,
    fft_scratch: &mut Vec<Complex<f32>>,
) -> f64 {
    let rows = clipped.len();
    if rows <= 2 || energy <= 0.0 || rows_fin == 0 {
        return 1.0;
    }
    let rf = rows_fin as f64;
    let denom_scale = (1.0 - b_shift).max(0.45);
    let max_lag = rows / 2;
    let direct_cap = max_lag.min(8);
    let mut tau = 1.0f64;
    let mut prev_pair = f64::INFINITY;
    let mut lag = 1usize;
    while lag <= direct_cap {
        let cov1: f64 = clipped[..rows - lag]
            .iter()
            .zip(&clipped[lag..])
            .map(|(&a, &b)| a * b)
            .sum();
        let mut rho1 = cov1 / energy;
        if b_shift > 0.0 {
            rho1 = (rho1 + b_shift * (1.0 - (lag as f64) / rf).max(0.0)) / denom_scale;
        }
        let rho2 = if lag < max_lag {
            let l2 = lag + 1;
            let cov2: f64 = clipped[..rows - l2]
                .iter()
                .zip(&clipped[l2..])
                .map(|(&a, &b)| a * b)
                .sum();
            let mut r2 = cov2 / energy;
            if b_shift > 0.0 {
                r2 = (r2 + b_shift * (1.0 - (l2 as f64) / rf).max(0.0)) / denom_scale;
            }
            r2
        } else {
            0.0
        };
        let mut pair_sum = rho1 + rho2;
        if pair_sum <= 0.0 {
            return tau.max(1.0);
        }
        if pair_sum > prev_pair {
            pair_sum = prev_pair;
        }
        prev_pair = pair_sum;
        tau += 2.0 * pair_sum;
        lag += 2;
    }
    if lag > max_lag {
        return tau.max(1.0);
    }

    if let Some(plans) = fft_plans {
        let inv_norm = energy.sqrt().recip();
        if !inv_norm.is_finite() || inv_norm <= 0.0 {
            return tau.max(1.0);
        }
        if fft_buf.len() != plans.n_fft {
            fft_buf.resize(plans.n_fft, Complex::new(0.0, 0.0));
        }
        if fft_scratch.len() != plans.scratch_len {
            fft_scratch.resize(plans.scratch_len, Complex::new(0.0, 0.0));
        }
        for (dst, &v) in fft_buf[..rows].iter_mut().zip(clipped.iter()) {
            *dst = Complex::new((v * inv_norm) as f32, 0.0);
        }
        for dst in &mut fft_buf[rows..] {
            *dst = Complex::new(0.0, 0.0);
        }
        plans.fwd.process_with_scratch(fft_buf, fft_scratch);
        for c in fft_buf.iter_mut() {
            let p = c.re * c.re + c.im * c.im;
            *c = Complex::new(p, 0.0);
        }
        plans.inv.process_with_scratch(fft_buf, fft_scratch);
        let scale = 1.0 / (plans.n_fft as f64);
        while lag <= max_lag {
            let mut rho1 = (fft_buf[lag].re as f64) * scale;
            if b_shift > 0.0 {
                rho1 = (rho1 + b_shift * (1.0 - (lag as f64) / rf).max(0.0)) / denom_scale;
            }
            let rho2 = if lag < max_lag {
                let l2 = lag + 1;
                let mut r2 = (fft_buf[l2].re as f64) * scale;
                if b_shift > 0.0 {
                    r2 = (r2 + b_shift * (1.0 - (l2 as f64) / rf).max(0.0)) / denom_scale;
                }
                r2
            } else {
                0.0
            };
            let mut pair_sum = rho1 + rho2;
            if pair_sum <= 0.0 {
                break;
            }
            if pair_sum > prev_pair {
                pair_sum = prev_pair;
            }
            prev_pair = pair_sum;
            tau += 2.0 * pair_sum;
            lag += 2;
        }
        if tau > 5.0 && w_det_refine > 0.0 {
            let b2 = ((tau - 1.0) * w_det_refine).min(0.35);
            let ds2 = (1.0 - b2).max(0.45);
            let mut t3 = 1.0f64;
            let mut pp = f64::INFINITY;
            let mut l = 1usize;
            while l <= max_lag {
                let mut r1 = (fft_buf[l].re as f64) * scale;
                r1 = (r1 + b2 * (1.0 - (l as f64) / rf).max(0.0)) / ds2;
                let r2 = if l < max_lag {
                    let l2 = l + 1;
                    let mut rv = (fft_buf[l2].re as f64) * scale;
                    rv = (rv + b2 * (1.0 - (l2 as f64) / rf).max(0.0)) / ds2;
                    rv
                } else {
                    0.0
                };
                let mut ps = r1 + r2;
                if ps <= 0.0 {
                    break;
                }
                if ps > pp {
                    ps = pp;
                }
                pp = ps;
                t3 += 2.0 * ps;
                l += 2;
            }
            return t3.max(1.0);
        }
        return tau.max(1.0);
    }

    while lag <= max_lag {
        let cov1: f64 = clipped[..rows - lag]
            .iter()
            .zip(&clipped[lag..])
            .map(|(&a, &b)| a * b)
            .sum();
        let mut rho1 = cov1 / energy;
        if b_shift > 0.0 {
            rho1 = (rho1 + b_shift * (1.0 - (lag as f64) / rf).max(0.0)) / denom_scale;
        }
        let rho2 = if lag < max_lag {
            let l2 = lag + 1;
            let cov2: f64 = clipped[..rows - l2]
                .iter()
                .zip(&clipped[l2..])
                .map(|(&a, &b)| a * b)
                .sum();
            let mut r2 = cov2 / energy;
            if b_shift > 0.0 {
                r2 = (r2 + b_shift * (1.0 - (l2 as f64) / rf).max(0.0)) / denom_scale;
            }
            r2
        } else {
            0.0
        };
        let mut pair_sum = rho1 + rho2;
        if pair_sum <= 0.0 {
            break;
        }
        if pair_sum > prev_pair {
            pair_sum = prev_pair;
        }
        prev_pair = pair_sum;
        tau += 2.0 * pair_sum;
        lag += 2;
    }
    tau.max(1.0)
}

struct ResidualNoiseStats<F: Bm3dFloat> {
    med: Array1<F>,
    se_med: Vec<f64>,
    se_prop: Vec<f64>,
    tau: Vec<f64>,
    raw_diff: Vec<f64>,
    f_std: f64,
    f_var: f64,
    f_skew: f64,
    use_hp: bool,
}

fn analyze_residual_columns<F: Bm3dFloat>(
    residual: ArrayView2<F>,
    hp_sigma: f64,
) -> ResidualNoiseStats<F> {
    let (rows, cols) = residual.dim();
    if rows == 0 || cols == 0 {
        return ResidualNoiseStats {
            med: Array1::zeros(cols),
            se_med: vec![0.0; cols],
            se_prop: vec![0.0; cols],
            tau: vec![1.0; cols],
            raw_diff: vec![0.0; cols],
            f_std: 1.0,
            f_var: 1.0,
            f_skew: 1.0,
            use_hp: false,
        };
    }
    if rows <= 2 {
        return ResidualNoiseStats {
            med: median_axis0(residual),
            se_med: vec![f64::INFINITY; cols],
            se_prop: vec![0.0; cols],
            tau: vec![f64::INFINITY; cols],
            raw_diff: vec![0.0; cols],
            f_std: 1.0,
            f_var: 1.0,
            f_skew: 1.0,
            use_hp: false,
        };
    }

    let use_hp = rows >= 24;
    let hp_k_vec = if use_hp {
        gaussian_kernel_1d(hp_sigma)
    } else {
        Vec::new()
    };
    let hp_r = hp_k_vec.len() / 2;
    let hp_half: Vec<f64> = if use_hp {
        hp_k_vec[hp_r..].to_vec()
    } else {
        Vec::new()
    };
    let hp_autocov = if use_hp {
        discrete_detrend_autocov(&hp_k_vec)
    } else {
        vec![1.0]
    };
    let f_std = hp_autocov[0].max(1e-12).sqrt();
    let f_var = f_std * f_std;
    let f_skew = if use_hp {
        let mut s3 = 0.0f64;
        for (i, &kv) in hp_k_vec.iter().enumerate() {
            let hv = if i == hp_r { 1.0 - kv } else { -kv };
            s3 += hv * hv * hv;
        }
        s3.max(1e-12)
    } else {
        1.0
    };
    let detrend_ac = rows >= 180;
    let w_det = detrend_baseline_weight_sq(rows, detrend_ac);

    let hp_opt = if use_hp {
        Some((hp_half.as_slice(), hp_r, f_std, hp_autocov.as_slice()))
    } else {
        None
    };

    let use_par = rows * cols >= PARALLEL_UNCERTAINTY_ELEMENTS && cols >= 16;
    let res_t = transpose_to_col_major(residual, rows * cols >= PARALLEL_BLUR_ELEMENTS);
    let fft_plans = AutocorrFftPlans::new(rows);
    let fft_ref = fft_plans.as_ref();

    let mut pass1: Vec<ColPass1Result<F>> = if use_par {
        let n_threads = rayon::current_num_threads().max(1);
        let cols_per_chunk = cols.div_ceil(n_threads * 8).clamp(4, 16);
        let res_slice = res_t.as_slice().unwrap();
        res_slice
            .par_chunks(cols_per_chunk * rows)
            .flat_map_iter(|chunk| {
                let n_c = chunk.len() / rows;
                let mut scratch = ColumnStatsScratch::new(rows, hp_r);
                (0..n_c).map(move |dc| {
                    evaluate_column_stats(
                        &chunk[dc * rows..(dc + 1) * rows],
                        hp_opt,
                        detrend_ac,
                        w_det,
                        fft_ref,
                        None,
                        &mut scratch,
                    )
                })
            })
            .collect()
    } else {
        let mut scratch = ColumnStatsScratch::new(rows, hp_r);
        (0..cols)
            .map(|c| {
                evaluate_column_stats(
                    res_t.row(c).as_slice().unwrap(),
                    hp_opt,
                    detrend_ac,
                    w_det,
                    fft_ref,
                    None,
                    &mut scratch,
                )
            })
            .collect()
    };

    let mut pos_sigmas: Vec<f64> = Vec::with_capacity(cols);
    let mut max_abs_res = 0.0f64;
    for rc in &pass1 {
        if rc.max_abs > max_abs_res {
            max_abs_res = rc.max_abs;
        }
        if rc.sigma.is_finite() && rc.sigma > 0.0 {
            pos_sigmas.push(rc.sigma);
        }
    }
    let med_sigma = if pos_sigmas.is_empty() {
        0.0
    } else {
        median_slice(&mut pos_sigmas)
    };
    let sigma_floor = (POOLED_SIGMA_FLOOR_FRACTION * med_sigma)
        .max(RELATIVE_SIGMA_FLOOR * max_abs_res)
        .max(ABSOLUTE_SIGMA_FLOOR);

    // Re-evaluate columns needing the pooled floor (including <=2-finite-view columns for se_prop).
    if pass1
        .iter()
        .any(|item| item.n_finite <= 2 || item.sigma < sigma_floor)
    {
        if use_par {
            let n_threads = rayon::current_num_threads().max(1);
            let cols_per_chunk = cols.div_ceil(n_threads * 8).clamp(4, 16);
            let res_slice = res_t.as_slice().unwrap();
            pass1
                .par_chunks_mut(cols_per_chunk)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    if chunk
                        .iter()
                        .any(|it| it.n_finite <= 2 || it.sigma < sigma_floor)
                    {
                        let mut scratch = ColumnStatsScratch::new(rows, hp_r);
                        let c0 = chunk_idx * cols_per_chunk;
                        for (dc, item) in chunk.iter_mut().enumerate() {
                            if item.n_finite <= 2 || item.sigma < sigma_floor {
                                let c = c0 + dc;
                                *item = evaluate_column_stats(
                                    &res_slice[c * rows..(c + 1) * rows],
                                    hp_opt,
                                    detrend_ac,
                                    w_det,
                                    fft_ref,
                                    Some(sigma_floor),
                                    &mut scratch,
                                );
                            }
                        }
                    }
                });
        } else {
            let mut scratch = ColumnStatsScratch::new(rows, hp_r);
            for (c, item) in pass1.iter_mut().enumerate() {
                if item.n_finite <= 2 || item.sigma < sigma_floor {
                    *item = evaluate_column_stats(
                        res_t.row(c).as_slice().unwrap(),
                        hp_opt,
                        detrend_ac,
                        w_det,
                        fft_ref,
                        Some(sigma_floor),
                        &mut scratch,
                    );
                }
            }
        }
    }

    let med = Array1::from_iter(pass1.iter().map(|rc| rc.med));
    let se_med = pass1.iter().map(|rc| rc.se).collect();
    let se_prop = pass1.iter().map(|rc| rc.se_prop).collect();
    let tau = pass1.iter().map(|rc| rc.tau).collect();
    let raw_diff = pass1.iter().map(|rc| rc.diff).collect();

    ResidualNoiseStats {
        med,
        se_med,
        se_prop,
        tau,
        raw_diff,
        f_std,
        f_var,
        f_skew,
        use_hp,
    }
}

/// Per-column median and its standard error across views, in the input residual's units.
///
/// Accounts for full-lag positive angular correlation via Geyer's (1992) initial monotone
/// positive sequence, enforces a strictly positive pooled noise-scale floor, and yields
/// `+infinity` standard error when `rows <= 2` or effective view count `n_eff <= 2`.
pub fn column_median_and_uncertainty<F: Bm3dFloat>(
    residual: ArrayView2<F>,
) -> (Array1<F>, Array1<F>) {
    let stats = analyze_residual_columns(residual, ANGULAR_NOISE_HP_MIN_SIGMA);
    let se = Array1::from_iter(stats.se_med.iter().map(|&s| {
        if s.is_finite() {
            F::from_f64_c(s)
        } else {
            F::infinity()
        }
    }));
    (stats.med, se)
}

#[inline]
fn smoothstep_weight(value_abs: f64, scale: f64, z_lo: f64, z_hi: f64) -> f64 {
    if !value_abs.is_finite() || !scale.is_finite() || scale <= 0.0 {
        return 0.0;
    }
    let snr = value_abs / scale;
    if snr <= z_lo {
        0.0
    } else if snr >= z_hi {
        1.0
    } else {
        let t = (snr - z_lo) / (z_hi - z_lo);
        t * t * (3.0 - 2.0 * t)
    }
}

fn propagate_1d_median_to_profile(delta: &[f64], iterations: usize) -> Array1<f64> {
    let cols = delta.len();
    if iterations == 0 || cols == 0 {
        return Array1::zeros(cols);
    }
    let delta_arr = Array1::from_vec(delta.to_vec());
    let u1 = gaussian_blur_1d(delta_arr.view(), STREAK_UPDATE_SIGMA);
    let mut acc = u1.clone();
    let mut rem = &delta_arr - &u1;
    for _ in 1..iterations {
        let r = &rem - &gaussian_blur_1d(rem.view(), STREAK_HORIZONTAL_SIGMA);
        let u = gaussian_blur_1d(r.view(), STREAK_UPDATE_SIGMA);
        acc += &u;
        rem = &rem - &u;
    }
    acc
}

fn propagate_se_to_profile(se_med: &[f64], se_prop: &[f64], iterations: usize) -> Vec<f64> {
    let cols = se_med.len();
    if iterations == 0 || cols == 0 {
        return vec![0.0; cols];
    }
    if se_med.iter().all(|s| !s.is_finite()) {
        return vec![f64::INFINITY; cols];
    }
    let n = 65usize;
    let mid = n / 2;
    let mut spike = vec![0.0f64; n];
    spike[mid] = 1.0;
    let h = propagate_1d_median_to_profile(&spike, iterations);
    let mut radius = 0usize;
    for i in 0..n {
        if h[i].abs() > 1e-7 {
            radius = radius.max(i.abs_diff(mid));
        }
    }
    let h_taps = &h.as_slice().unwrap()[(mid - radius)..=(mid + radius)];
    let h_sq: Vec<f64> = h_taps.iter().map(|&w| w * w).collect();

    let mut w_acc = vec![0.0f64; cols];
    let mut visited = vec![false; cols];
    let mut touched = Vec::with_capacity(2 * radius + 1);

    (0..cols)
        .map(|c| {
            if !se_med[c].is_finite() {
                return f64::INFINITY;
            }
            if c >= radius && c + radius < cols {
                let mut var = 0.0f64;
                let base = c - radius;
                for (idx, &w2) in h_sq.iter().enumerate() {
                    let src = base + idx;
                    let s = if se_med[src].is_finite() {
                        se_med[src]
                    } else {
                        se_prop[src]
                    };
                    var += w2 * s * s;
                }
                return var.sqrt();
            }
            touched.clear();
            for (idx, &w) in h_taps.iter().enumerate() {
                let src = reflect_index((c as isize) + (idx as isize) - (radius as isize), cols);
                if !visited[src] {
                    visited[src] = true;
                    touched.push(src);
                }
                w_acc[src] += w;
            }
            let mut var = 0.0f64;
            for &src in &touched {
                let w_sum = w_acc[src];
                w_acc[src] = 0.0;
                visited[src] = false;
                let s = if se_med[src].is_finite() {
                    se_med[src]
                } else {
                    se_prop[src]
                };
                var += w_sum * w_sum * s * s;
            }
            var.sqrt()
        })
        .collect()
}

/// Element-wise `a - b` parallelized across contiguous chunks for large 2D arrays.
fn sub_2d<F: Bm3dFloat>(a: ArrayView2<F>, b: ArrayView2<F>) -> Array2<F> {
    let (rows, cols) = a.dim();
    if rows * cols >= PARALLEL_BLUR_ELEMENTS
        && let (Some(a_sl), Some(b_sl)) = (a.as_slice(), b.as_slice())
    {
        let mut out = Array2::zeros((rows, cols));
        let out_sl = out.as_slice_mut().unwrap();
        let chunk_len = (rows * cols)
            .div_ceil(rayon::current_num_threads().max(1))
            .max(1024);
        out_sl
            .par_chunks_mut(chunk_len)
            .zip(a_sl.par_chunks(chunk_len))
            .zip(b_sl.par_chunks(chunk_len))
            .for_each(|((dst, sa), sb)| {
                for ((d, &va), &vb) in dst.iter_mut().zip(sa.iter()).zip(sb.iter()) {
                    *d = va - vb;
                }
            });
        return out;
    }
    &a - &b
}

/// Broadcast `out[r, c] = src[r, c] - prof[c]` parallelized across row chunks for large 2D arrays.
fn sub_profile_from_2d<F: Bm3dFloat>(src: ArrayView2<F>, prof: ArrayView1<F>) -> Array2<F> {
    let (rows, cols) = src.dim();
    let mut out = Array2::zeros((rows, cols));
    if let (Some(src_sl), Some(prof_sl)) = (src.as_slice(), prof.as_slice()) {
        let out_sl = out.as_slice_mut().unwrap();
        if rows * cols >= PARALLEL_BLUR_ELEMENTS && rows >= 32 {
            let rows_per_chunk = rows.div_ceil(rayon::current_num_threads().max(1)).max(8);
            out_sl
                .par_chunks_mut(rows_per_chunk * cols)
                .zip(src_sl.par_chunks(rows_per_chunk * cols))
                .for_each(|(dst_chunk, src_chunk)| {
                    for (dst_row, src_row) in dst_chunk
                        .chunks_exact_mut(cols)
                        .zip(src_chunk.chunks_exact(cols))
                    {
                        for ((d, &s), &p) in
                            dst_row.iter_mut().zip(src_row.iter()).zip(prof_sl.iter())
                        {
                            *d = s - p;
                        }
                    }
                });
            return out;
        }
        for (dst_row, src_row) in out_sl.chunks_exact_mut(cols).zip(src_sl.chunks_exact(cols)) {
            for ((d, &s), &p) in dst_row.iter_mut().zip(src_row.iter()).zip(prof_sl.iter()) {
                *d = s - p;
            }
        }
        return out;
    }
    let mut z = src.to_owned();
    for r in 0..rows {
        let mut row = z.row_mut(r);
        for c in 0..cols {
            row[c] -= prof[c];
        }
    }
    z
}

/// Pair of `(unrestricted_profile, weak_column_restoration)` in the input sinogram's units.
///
/// Horizontal smoothing runs inside `unrestricted_profile` so clear streaks retain their
/// full amplitude. Columns at or above the upper significance cutoff receive an exact `0.0`
/// restoration, leaving clear outputs bit-for-bit identical to the unrestricted subtraction.
pub fn streak_profile_and_restoration<F: Bm3dFloat>(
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
    let residual0 = sub_2d(sinogram, z_smooth0.view());

    let sigma_s_f64 = sigma_smooth.to_f64().unwrap_or(3.0);
    let hp_sigma = (2.0 * sigma_s_f64).max(ANGULAR_NOISE_HP_MIN_SIGMA);
    let stats = analyze_residual_columns(residual0.view(), hp_sigma);

    let mut prof0 = gaussian_blur_1d(stats.med.view(), update_sigma);
    if iterations > 1 {
        let mut z_clean = sub_profile_from_2d(sinogram, prof0.view());
        for iter in 1..iterations {
            let z_smooth = gaussian_blur_2d(z_clean.view(), sigma_smooth, horizontal_sigma);
            let residual = sub_2d(z_clean.view(), z_smooth.view());
            let med_u = median_axis0(residual.view());
            let upd = gaussian_blur_1d(med_u.view(), update_sigma);
            prof0 += &upd;
            if iter + 1 < iterations {
                z_clean = sub_profile_from_2d(z_clean.view(), upd.view());
            }
        }
    }

    if rows <= 2 {
        return (prof0.clone(), prof0);
    }
    let se_prof = propagate_se_to_profile(&stats.se_med, &stats.se_prop, iterations);
    if se_prof.iter().all(|s| !s.is_finite()) {
        return (prof0, Array1::zeros(cols));
    }

    let p64: Vec<f64> = prof0.iter().map(|v| v.to_f64().unwrap_or(0.0)).collect();
    let mut p_work = p64.clone();
    let p_med = median_slice(&mut p_work);

    let mut weights = Vec::with_capacity(cols);
    let mut sum_nonclear = 0.0f64;
    for (&p, &se) in p64.iter().zip(se_prof.iter()) {
        let dp = (p - p_med).abs();
        let w = smoothstep_weight(dp, se, SIGNIFICANCE_Z_LO, SIGNIFICANCE_Z_HI);
        let wd = smoothstep_weight(dp, se, DC_CLEAR_Z_LO, SIGNIFICANCE_Z_HI);
        weights.push(w);
        if se.is_finite() {
            sum_nonclear += 1.0 - wd;
        }
    }

    if weights
        .iter()
        .zip(se_prof.iter())
        .all(|(&w, &s)| !s.is_finite() || w >= 1.0)
    {
        return (prof0, Array1::zeros(cols));
    }

    let mut fin_tau: Vec<f64> = stats
        .tau
        .iter()
        .copied()
        .filter(|t| t.is_finite())
        .collect();
    let med_tau = if fin_tau.is_empty() {
        f64::INFINITY
    } else {
        median_slice(&mut fin_tau)
    };
    let rows_rel = smoothstep_weight(rows as f64, 1.0, SHORT_SCAN_ROWS_LO, SHORT_SCAN_ROWS_HI);
    let rel_scan =
        (1.0 - smoothstep_weight(med_tau, 1.0, SCAN_CORR_TAU_LO, SCAN_CORR_TAU_HI)) * rows_rel;

    let mut diff_work = stats.raw_diff.clone();
    let med_raw_diff = median_slice(&mut diff_work);
    // Approximate inverse high-pass skew scale: 1.1592 at sigma = 6, versus
    // sum(h^2)/sum(h^3) = 1.1267 for weakly skewed i.i.d. noise.
    let skew_step = if stats.use_hp {
        med_raw_diff / (0.5 * (stats.f_var + stats.f_skew))
    } else {
        med_raw_diff
    };
    let skew_dc = (iterations as f64) * skew_step;

    let mut fin_se: Vec<f64> = se_prof.iter().copied().filter(|s| s.is_finite()).collect();
    let med_se_prof = median_slice(&mut fin_se);
    let frac_nonclear = sum_nonclear / (cols as f64);
    let w_unc = smoothstep_weight(
        frac_nonclear,
        1.0,
        WEAK_SCAN_NONCLEAR_LO,
        WEAK_SCAN_NONCLEAR_HI,
    );
    let w_sk = smoothstep_weight(
        skew_dc.abs(),
        med_se_prof,
        SKEW_SIGNIFICANCE_LO,
        SKEW_SIGNIFICANCE_HI,
    );
    let dc_remove = rel_scan * w_unc * w_sk * skew_dc;

    let ac_scale = if stats.use_hp { stats.f_std } else { 1.0 };
    let dm_ac: Vec<f64> = stats
        .raw_diff
        .iter()
        .zip(stats.tau.iter())
        .zip(se_prof.iter())
        .map(|((&d, &t), &se)| {
            if !se.is_finite() || !t.is_finite() {
                return 0.0;
            }
            let rel_c =
                rel_scan * (1.0 - smoothstep_weight(t, 1.0, COL_CORR_TAU_LO, COL_CORR_TAU_HI));
            rel_c * (d - med_raw_diff) / ac_scale
        })
        .collect();
    let excess_ac = propagate_1d_median_to_profile(&dm_ac, iterations);

    let mut restore = Array1::zeros(cols);
    for (c, (&se, &w)) in se_prof.iter().zip(weights.iter()).enumerate() {
        if se.is_finite() && w < 1.0 {
            let r_val = dc_remove + NOISE_EXCESS_AC_GAIN * (1.0 - w) * excess_ac[c];
            if r_val != 0.0 {
                restore[c] = F::from_f64_c(r_val);
            }
        }
    }

    (prof0, restore)
}

/// Static vertical streak profile of length `W` in the input sinogram's units.
///
/// Estimates the iterative smoothed column-median residual profile and shrinks only
/// columns whose offset is not clearly larger than their angular uncertainty, leaving
/// clearly supported columns identical to the unrestricted estimate.
pub fn estimate_streak_profile_impl<F: Bm3dFloat>(
    sinogram: ArrayView2<F>,
    sigma_smooth: F,
    iterations: usize,
) -> Array1<F> {
    streak_profile(sinogram, sigma_smooth, iterations, true)
}

/// Vertical streak profile of length `W` in the input sinogram's units.
///
/// `shrink_by_significance = false` yields the unrestricted profile required by
/// multiscale pyramid levels and the local streak-noise map.
pub fn streak_profile<F: Bm3dFloat>(
    sinogram: ArrayView2<F>,
    sigma_smooth: F,
    iterations: usize,
    shrink_by_significance: bool,
) -> Array1<F> {
    let (rows, cols) = sinogram.dim();
    if iterations == 0 || rows == 0 || cols == 0 {
        return Array1::zeros(cols);
    }
    if shrink_by_significance {
        let (mut prof, restore) =
            streak_profile_and_restoration(sinogram, sigma_smooth, iterations);
        for c in 0..cols {
            if restore[c] != F::zero() {
                prof[c] -= restore[c];
            }
        }
        return prof;
    }

    let horizontal_sigma = F::from_f64_c(STREAK_HORIZONTAL_SIGMA);
    let update_sigma = F::from_f64_c(STREAK_UPDATE_SIGMA);

    if iterations == 1 {
        let z_smooth = gaussian_blur_2d(sinogram, sigma_smooth, horizontal_sigma);
        let residual = sub_2d(sinogram, z_smooth.view());
        let streak_update = median_axis0(residual.view());
        return gaussian_blur_1d(streak_update.view(), update_sigma);
    }

    let mut z_clean = sinogram.to_owned();
    let mut streak_acc = Array1::zeros(cols);

    for iter in 0..iterations {
        let z_smooth = gaussian_blur_2d(z_clean.view(), sigma_smooth, horizontal_sigma);
        let residual = sub_2d(z_clean.view(), z_smooth.view());
        let streak_update = median_axis0(residual.view());
        let update = gaussian_blur_1d(streak_update.view(), update_sigma);
        streak_acc += &update;
        if iter + 1 < iterations {
            z_clean = sub_profile_from_2d(z_clean.view(), update.view());
        }
    }

    streak_acc
}

/// Row-invariant `(1, W)` streak noise map from a `[0, 1]`-normalized sinogram.
pub fn compute_streak_sigma_map<F: Bm3dFloat>(
    normalized_image: ArrayView2<F>,
    sigma_map_smoothing: F,
    streak_sigma_scale: F,
    shrink_by_significance: bool,
) -> Array2<F> {
    let (_rows, cols) = normalized_image.dim();
    let rough_sigma = F::from_f64_c(SIGMA_MAP_STREAK_SIGMA);
    let rough = streak_profile(normalized_image, rough_sigma, 1, shrink_by_significance);
    let profile_smooth = gaussian_blur_1d(rough.view(), sigma_map_smoothing);
    let mut sigma_map = Array2::zeros((1, cols));
    for c in 0..cols {
        sigma_map[[0, c]] = (rough[c] - profile_smooth[c]).abs() * streak_sigma_scale;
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

    #[test]
    fn test_discrete_detrend_var_scale_matches_white_noise_empirical_variance() {
        use rand::prelude::*;
        use rand_distr::{Distribution, Normal};

        let kernel = gaussian_kernel_1d(6.0f64);
        let expected_std = discrete_detrend_var_scale(&kernel);

        let mut rng = StdRng::seed_from_u64(4242);
        let dist = Normal::new(0.0f64, 1.0).unwrap();
        let n = 20_000usize;
        let x = Array1::<f64>::from_shape_fn(n, |_| dist.sample(&mut rng));
        let hp = &x - &gaussian_blur_1d(x.view(), 6.0);
        let interior = &hp.as_slice().unwrap()[100..(n - 100)];
        let mean = interior.iter().sum::<f64>() / (interior.len() as f64);
        let emp_std = (interior.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
            / ((interior.len() - 1) as f64))
            .sqrt();
        assert!(
            (emp_std - expected_std).abs() < 0.015,
            "Discrete variance factor {} must match white-noise empirical std {}",
            expected_std,
            emp_std
        );
    }

    #[test]
    fn test_few_views_never_give_full_weight_and_short_scans_are_stable() {
        use rand::prelude::*;
        use rand_distr::{Distribution, Normal};

        // One and two views lack degrees of freedom for angular uncertainty
        for rows in 1..=2 {
            let mut tiny = Array2::<f64>::zeros((rows, 16));
            tiny.column_mut(7).fill(0.25);
            if rows == 2 {
                tiny[[1, 7]] = 0.27;
            }
            let (_, se) = column_median_and_uncertainty(tiny.view());
            assert!(se.iter().all(|s| s.is_infinite() && *s > 0.0));

            let prof64 = estimate_streak_profile_impl(tiny.view(), 3.0, 2);
            let prof32 = estimate_streak_profile_impl(tiny.mapv(|v| v as f32).view(), 3.0f32, 2);
            assert!(
                prof64.iter().all(|&v| v == 0.0),
                "rows={rows} must not subtract nonzero median: {:?}",
                prof64
            );
            assert!(prof32.iter().all(|&v| v == 0.0));
        }

        // Short scans from 3 to 30 views with a constant column alongside noisy columns
        let mut rng = StdRng::seed_from_u64(3030);
        let dist = Normal::new(0.0f64, 0.05).unwrap();
        for rows in 3..=30 {
            let mut img = Array2::<f64>::from_shape_fn((rows, 24), |(_, c)| {
                if c == 5 { 0.12 } else { dist.sample(&mut rng) }
            });
            img.column_mut(15).mapv_inplace(|v| v + 0.5);
            let (_, se) = column_median_and_uncertainty(img.view());
            for c in 0..24 {
                assert!(
                    se[c] > 0.0,
                    "SE must be strictly positive at rows={rows}, col={c}"
                );
            }
            let prof = estimate_streak_profile_impl(img.view(), 3.0, 2);
            assert!(prof.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn test_positive_uncertainty_floor_holds_on_zero_and_lucky_low_mad_columns() {
        use rand::prelude::*;
        use rand_distr::{Distribution, Normal};

        let zero_res = Array2::<f64>::zeros((32, 16));
        let (_, se_zero) = column_median_and_uncertainty(zero_res.view());
        assert!(se_zero.iter().all(|&s| s.is_finite() && s > 0.0));

        let mut rng = StdRng::seed_from_u64(909);
        let dist = Normal::new(0.0f64, 0.06).unwrap();
        let mut noisy = Array2::<f64>::from_shape_fn((64, 32), |_| dist.sample(&mut rng));
        // Zero-spread column embedded inside a noisy scan
        noisy.column_mut(10).fill(0.01);
        let (_, se_noisy) = column_median_and_uncertainty(noisy.view());
        let mut other: Vec<f64> = (0..32).filter(|&c| c != 10).map(|c| se_noisy[c]).collect();
        let med_other = median_slice(&mut other);
        assert!(
            se_noisy[10] >= 0.45 * med_other,
            "Zero-MAD column in noisy scan must inherit pooled floor: {} vs {}",
            se_noisy[10],
            med_other
        );
    }

    #[test]
    fn test_clear_stripes_match_unrestricted_bit_for_bit() {
        let mut input64 = Array2::<f64>::zeros((64, 65));
        input64.column_mut(20).fill(0.25);
        input64.column_mut(44).fill(-0.18);
        let input32 = input64.mapv(|v| v as f32);

        let unres64 = streak_profile(input64.view(), 3.0, 2, false);
        let gated64 = streak_profile(input64.view(), 3.0, 2, true);
        let (_, rest64) = streak_profile_and_restoration(input64.view(), 3.0, 2);
        assert_eq!(unres64, gated64);
        assert!(rest64.iter().all(|&r| r == 0.0));

        let unres32 = streak_profile(input32.view(), 3.0f32, 2, false);
        let gated32 = streak_profile(input32.view(), 3.0f32, 2, true);
        let (_, rest32) = streak_profile_and_restoration(input32.view(), 3.0f32, 2);
        assert_eq!(unres32, gated32);
        assert!(rest32.iter().all(|&r| r == 0.0));
    }

    #[test]
    fn test_streak_profile_and_restoration_matches_streak_profile_across_iterations() {
        use rand::prelude::*;
        use rand_distr::{Distribution, Normal};

        let mut rng = StdRng::seed_from_u64(2026);
        let shot = Normal::new(0.0f64, 0.04).unwrap();
        let mut img64 = Array2::<f64>::zeros((96, 64));
        for r in 0..96 {
            let theta = (r as f64) * std::f64::consts::PI / 96.0;
            for c in 0..64 {
                let obj = 0.25 * ((c as f64 - 32.0 - 5.0 * theta.cos()) / 14.0).cos();
                let stripe = if c == 18 {
                    0.045
                } else if c == 47 {
                    -0.038
                } else {
                    0.0
                };
                img64[[r, c]] = obj + stripe + shot.sample(&mut rng);
            }
        }
        let img32 = img64.mapv(|v| v as f32);

        for iters in 0..=3 {
            let (prof64, rest64) = streak_profile_and_restoration(img64.view(), 3.0, iters);
            let unres64 = streak_profile(img64.view(), 3.0, iters, false);
            let gated64 = streak_profile(img64.view(), 3.0, iters, true);
            assert_eq!(prof64, unres64);
            for c in 0..64 {
                assert!((gated64[c] - (prof64[c] - rest64[c])).abs() < 1e-15);
            }

            let (prof32, rest32) = streak_profile_and_restoration(img32.view(), 3.0f32, iters);
            let gated32 = streak_profile(img32.view(), 3.0f32, iters, true);
            for c in 0..64 {
                assert!((gated32[c] - (prof32[c] - rest32[c])).abs() < 1e-7);
                assert!((f64::from(gated32[c]) - gated64[c]).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn test_weak_noisy_columns_do_not_amplify_column_bias() {
        use crate::orchestration::{Bm3dConfig, RingRemovalMode, bm3d_ring_artifact_removal};
        use rand::prelude::*;
        use rand_distr::{Distribution, Normal, Poisson};

        let gain_dist = Normal::new(0.0f64, 0.004).unwrap();
        let (rows, cols) = (360, 256);
        let counts = 200.0f64;

        let mut truth = Array2::<f64>::zeros((rows, cols));
        for r in 0..rows {
            let theta = (r as f64) * 2.0 * std::f64::consts::PI / (rows as f64);
            for c in 0..cols {
                let d_out = ((c as f64) - 128.0 - 3.0 * theta.cos()) / 85.0;
                let d_in = ((c as f64) - 128.0 - 3.0 * theta.cos()) / 81.0;
                let c_out = if d_out.abs() < 1.0 {
                    (1.0 - d_out * d_out).sqrt()
                } else {
                    0.0
                };
                let c_in = if d_in.abs() < 1.0 {
                    (1.0 - d_in * d_in).sqrt() * (81.0 / 85.0)
                } else {
                    0.0
                };
                truth[[r, c]] = 0.18 * (c_out - c_in);
            }
        }
        let truth_col_rms = |img: ArrayView2<f64>| -> f64 {
            let mut sum_sq = 0.0;
            for c in 0..cols {
                let mut col_err = 0.0;
                for r in 0..rows {
                    col_err += img[[r, c]] - truth[[r, c]];
                }
                col_err /= rows as f64;
                sum_sq += col_err * col_err;
            }
            (sum_sq / (cols as f64)).sqrt()
        };

        let mut sum_in = 0.0f64;
        let mut sum_old_prof = 0.0f64;
        let mut sum_new_prof = 0.0f64;
        let mut sum_filt = 0.0f64;

        for seed in 103..107u64 {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut gain: Vec<f64> = (0..cols).map(|_| gain_dist.sample(&mut rng)).collect();
            gain[75] = 0.035;
            gain[198] = -0.035;

            let mut striped = Array2::<f64>::zeros((rows, cols));
            for r in 0..rows {
                for c in 0..cols {
                    let pois = Poisson::new(counts * (-truth[[r, c]]).exp()).unwrap();
                    let k = pois.sample(&mut rng).max(0.5);
                    striped[[r, c]] = -(k / counts).ln() + gain[c];
                }
            }

            let prof_unrestricted = streak_profile(striped.view(), 3.0, 2, false);
            let prof_shrunk = streak_profile(striped.view(), 3.0, 2, true);
            let filtered = bm3d_ring_artifact_removal(
                striped.view(),
                RingRemovalMode::Streak,
                &Bm3dConfig::default(),
            )
            .unwrap();

            let mut sub_unres = striped.clone();
            let mut sub_shrunk = striped.clone();
            for r in 0..rows {
                for c in 0..cols {
                    sub_unres[[r, c]] -= prof_unrestricted[c];
                    sub_shrunk[[r, c]] -= prof_shrunk[c];
                }
            }

            let in_err = truth_col_rms(striped.view());
            let old_prof_err = truth_col_rms(sub_unres.view());
            let new_prof_err = truth_col_rms(sub_shrunk.view());
            let filt_err = truth_col_rms(filtered.view());

            assert!(
                old_prof_err > in_err,
                "seed={seed}: unrestricted profile inflates truth column error on weak Poisson scan: {old_prof_err} vs {in_err}"
            );
            assert!(
                new_prof_err < old_prof_err && filt_err < old_prof_err,
                "seed={seed}: gated output must reduce truth column error below unrestricted: {new_prof_err}, {filt_err} vs {old_prof_err}"
            );
            assert_eq!(
                prof_shrunk[75], prof_unrestricted[75],
                "seed={seed}: clear stripe at col 75 retains its exact unrestricted amplitude"
            );

            sum_in += in_err;
            sum_old_prof += old_prof_err;
            sum_new_prof += new_prof_err;
            sum_filt += filt_err;
        }

        assert!(
            sum_new_prof < sum_old_prof && sum_filt < sum_in && sum_filt < sum_old_prof,
            "Filtered weak scans must reduce mean truth column error below input and unrestricted: {sum_filt} vs {sum_in}, {sum_old_prof}"
        );
    }

    #[test]
    fn test_geyer_fft_tail_matches_direct_time_domain_oracle() {
        use rand::prelude::*;
        use rand_distr::{Distribution, Normal};

        let mut rng = StdRng::seed_from_u64(8844);
        let dist = Normal::new(0.0f64, 0.05).unwrap();
        for rows in [64usize, 360, 591, 720] {
            let plans = AutocorrFftPlans::new(rows).unwrap();
            let mut buf = Vec::new();
            let mut scr = Vec::new();
            let mut p = 0.0f64;
            let mut x = Vec::with_capacity(rows);
            for r in 0..rows {
                let e = dist.sample(&mut rng);
                p = 0.94 * p + (1.0 - 0.94 * 0.94f64).sqrt() * e;
                let wave = 0.03 * ((r as f64) * 2.0 * std::f64::consts::PI / (rows as f64)).cos();
                x.push(p + wave);
            }
            let mean = x.iter().sum::<f64>() / (rows as f64);
            for v in &mut x {
                *v -= mean;
            }
            let energy: f64 = x.iter().map(|v| v * v).sum();
            for b_shift in [0.0f64, 0.12] {
                let tau_direct = geyer_autocorrelation_time_direct(&x, energy, b_shift, rows);
                let tau_fast = geyer_autocorrelation_time(
                    &x,
                    energy,
                    b_shift,
                    0.0,
                    rows,
                    Some(&plans),
                    &mut buf,
                    &mut scr,
                );
                assert!(
                    (tau_direct - tau_fast).abs() < 1e-4 * tau_direct,
                    "rows={rows} b={b_shift}: FFT Geyer {tau_fast} must match direct oracle {tau_direct}"
                );
            }
        }
    }

    #[test]
    fn test_long_range_angular_correlation_beyond_lag_8_inflates_uncertainty() {
        use rand::prelude::*;
        use rand_distr::{Distribution, Normal};

        let mut rng = StdRng::seed_from_u64(77);
        let dist = Normal::new(0.0f64, 0.05).unwrap();
        let rows = 360;
        let mut white = Array2::<f64>::zeros((rows, 4));
        let mut corr70 = Array2::<f64>::zeros((rows, 4));
        let mut corr92 = Array2::<f64>::zeros((rows, 4));
        for c in 0..4 {
            let mut p70 = 0.0f64;
            let mut p92 = 0.0f64;
            for r in 0..rows {
                let e = dist.sample(&mut rng);
                white[[r, c]] = e;
                p70 = 0.70 * p70 + (1.0 - 0.70 * 0.70f64).sqrt() * e;
                p92 = 0.92 * p92 + (1.0 - 0.92 * 0.92f64).sqrt() * e;
                corr70[[r, c]] = p70;
                corr92[[r, c]] = p92;
            }
        }
        let (_, se_white) = column_median_and_uncertainty(white.view());
        let (_, se_corr70) = column_median_and_uncertainty(corr70.view());
        let (_, se_corr92) = column_median_and_uncertainty(corr92.view());
        assert!(
            se_corr70[0] > 1.5 * se_white[0],
            "Correlated column must report larger SE than white noise: {} vs {}",
            se_corr70[0],
            se_white[0]
        );
        assert!(
            se_corr92[0] > 1.35 * se_corr70[0],
            "Long-range correlation (phi=0.92, correlation length > 12 lags) must exceed short-lag SE: {} vs {}",
            se_corr92[0],
            se_corr70[0]
        );
    }

    #[test]
    fn test_moving_edge_over_static_stripe_preserves_stripe_removal() {
        use rand::prelude::*;
        use rand_distr::{Distribution, Normal};

        let mut rng = StdRng::seed_from_u64(515);
        let noise = Normal::new(0.0f64, 0.02).unwrap();
        let (rows, cols) = (240, 128);
        let mut truth = Array2::<f64>::zeros((rows, cols));
        for r in 0..rows {
            let theta = (r as f64) * 2.0 * std::f64::consts::PI / (rows as f64);
            let center = 64.0 + 28.0 * theta.cos();
            for c in 0..cols {
                let d = ((c as f64) - center) / 10.0;
                if d.abs() < 1.0 {
                    truth[[r, c]] = 0.5 * (1.0 - d * d).sqrt();
                }
            }
        }
        let mut sino = truth.mapv(|v| v + noise.sample(&mut rng));
        // Column 78 is swept directly by the sharp pin boundary and carries a static +0.035 stripe
        sino.column_mut(78).mapv_inplace(|v| v + 0.035);
        let prof_unres = streak_profile(sino.view(), 3.0, 2, false);
        let prof_gated = streak_profile(sino.view(), 3.0, 2, true);
        assert!(
            (prof_gated[78] - prof_unres[78]).abs() < 1e-12,
            "Static stripe crossed by a moving edge must retain full amplitude: {} vs {}",
            prof_gated[78],
            prof_unres[78]
        );
    }

    #[test]
    fn test_compute_streak_sigma_map_bounds_and_precision_parity() {
        use rand::prelude::*;
        use rand_distr::{Distribution, Normal};

        let mut rng = StdRng::seed_from_u64(55);
        let dist = Normal::new(0.5f64, 0.05).unwrap();
        let mut img64 = Array2::<f64>::from_shape_fn((128, 64), |_| dist.sample(&mut rng));
        img64.column_mut(25).mapv_inplace(|v| v + 0.40);
        let img32 = img64.mapv(|v| v as f32);

        let raw64 = compute_streak_sigma_map(img64.view(), 20.0, 1.1, false);
        let raw32 = compute_streak_sigma_map(img32.view(), 20.0f32, 1.1f32, false);
        let shr64 = compute_streak_sigma_map(img64.view(), 20.0, 1.1, true);
        let shr32 = compute_streak_sigma_map(img32.view(), 20.0f32, 1.1f32, true);

        assert_eq!(shr64.dim(), (1, 64));
        assert_ne!(shr64, raw64);
        assert!(shr64[[0, 25]] > 0.10);
        assert!((shr64[[0, 25]] - raw64[[0, 25]]).abs() < 1e-2);
        for c in 0..64 {
            assert!(raw64[[0, c]] >= 0.0);
            assert!(shr64[[0, c]] >= 0.0);
            assert!((f64::from(raw32[[0, c]]) - raw64[[0, c]]).abs() < 1e-5);
            assert!((f64::from(shr32[[0, c]]) - shr64[[0, c]]).abs() < 1e-5);
        }
    }

    #[test]
    fn test_strong_stripe_beside_few_effective_views_column_is_still_removed() {
        use rand::prelude::*;
        use rand_distr::{Distribution, Normal};

        let mut rng = StdRng::seed_from_u64(424242);
        let shot = Normal::new(0.0f64, 0.012).unwrap();

        // Case 1: column 20 has only 2 finite views (n_finite <= 2 -> se_med = inf),
        // with strong stripes 2 and 8 columns away (inside the 16-column kernel span).
        let (rows1, cols1) = (64, 64);
        let mut sino_nan = Array2::<f64>::from_shape_fn((rows1, cols1), |_| shot.sample(&mut rng));
        sino_nan[[0, 20]] = 0.08;
        sino_nan[[1, 20]] = 0.10;
        for r in 2..rows1 {
            sino_nan[[r, 20]] = f64::NAN;
        }
        sino_nan.column_mut(22).mapv_inplace(|v| v + 0.30);
        sino_nan.column_mut(28).mapv_inplace(|v| v - 0.25);
        // Evaluate column stats directly to confirm column 20 has infinite SE while
        // propagation SE stays finite, and test profile restoration on finite-imputed views.
        let (_, se_nan) = column_median_and_uncertainty(sino_nan.view());
        assert!(se_nan[20].is_infinite());
        assert!(se_nan[22].is_finite() && se_nan[28].is_finite());

        // Case 2: all-finite 180-view scan where column 20 has a +-0.12 half-scan step
        // plus N(0, 0.035) noise (n_eff = 1.89 <= 2 -> se_med[20] = +infinity) while
        // columns 22 and 28 (2 and 8 columns away, inside the 16-column kernel span)
        // carry strong detector stripes.
        let (rows2, cols2) = (180, 64);
        let mut sino_drift =
            Array2::<f64>::from_shape_fn((rows2, cols2), |_| shot.sample(&mut rng));
        let wave_noise = Normal::new(0.0f64, 0.035).unwrap();
        for r in 0..rows2 {
            let step = if r < rows2 / 2 { 0.12 } else { -0.12 };
            sino_drift[[r, 20]] = step + wave_noise.sample(&mut rng);
        }
        sino_drift.column_mut(22).mapv_inplace(|v| v + 0.30);
        sino_drift.column_mut(28).mapv_inplace(|v| v - 0.25);
        let (_, se_d) = column_median_and_uncertainty(sino_drift.view());
        assert!(se_d[20].is_infinite());
        let (prof_d, rest_d) = streak_profile_and_restoration(sino_drift.view(), 3.0, 2);
        assert_eq!(
            rest_d[20], 0.0,
            "Isolated column with <=2 effective views in a usable scan keeps unrestricted subtraction"
        );
        assert_eq!(
            rest_d[22], 0.0,
            "Strong stripe 2 cols away must retain full unrestricted removal"
        );
        assert_eq!(
            rest_d[28], 0.0,
            "Strong stripe 8 cols away must retain full unrestricted removal"
        );

        // Case 3: persistent +0.15 static stripe offset on top of the +-0.12 mid-scan step
        // at column 20 must still be subtracted without adding prof0[20] back.
        let mut sino_step_stripe = sino_drift.clone();
        sino_step_stripe.column_mut(20).mapv_inplace(|v| v + 0.15);
        let (_, se_ss) = column_median_and_uncertainty(sino_step_stripe.view());
        assert!(se_ss[20].is_infinite());
        let (prof_ss, rest_ss) = streak_profile_and_restoration(sino_step_stripe.view(), 3.0, 2);
        let unres_ss = streak_profile(sino_step_stripe.view(), 3.0, 2, false);
        let gated_ss = streak_profile(sino_step_stripe.view(), 3.0, 2, true);
        assert_eq!(rest_ss[20], 0.0);
        assert_eq!(rest_ss[22], 0.0);
        assert_eq!(rest_ss[28], 0.0);
        assert_eq!(gated_ss[20], unres_ss[20]);
        assert!(prof_ss[20] - prof_d[20] > 0.05);
    }

    #[test]
    fn test_calibrated_se_is_not_underestimated_on_correlated_ar1_views() {
        use rand::prelude::*;
        use rand_distr::{Distribution, Normal};

        let mut rng = StdRng::seed_from_u64(1992);
        let dist = Normal::new(0.0f64, 0.045).unwrap();
        let (rows, cols, draws) = (360usize, 32usize, 60usize);

        for phi in [0.0f64, 0.30, 0.70, 0.92] {
            let step = (1.0 - phi * phi).sqrt();
            let mut meds = Array2::<f64>::zeros((draws, cols));
            let mut pred_sum = 0.0f64;
            for d in 0..draws {
                let mut mat = Array2::<f64>::zeros((rows, cols));
                for c in 0..cols {
                    let mut prev = dist.sample(&mut rng);
                    mat[[0, c]] = prev;
                    for r in 1..rows {
                        prev = phi * prev + step * dist.sample(&mut rng);
                        mat[[r, c]] = prev;
                    }
                }
                let (m, se) = column_median_and_uncertainty(mat.view());
                meds.row_mut(d).assign(&m);
                pred_sum += se.iter().sum::<f64>() / (cols as f64);
            }
            let pred_mean = pred_sum / (draws as f64);
            let mut emp_sum = 0.0f64;
            for c in 0..cols {
                let col = meds.column(c);
                let mean = col.iter().sum::<f64>() / (draws as f64);
                let var =
                    col.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / ((draws - 1) as f64);
                emp_sum += var.sqrt();
            }
            let emp_mean = emp_sum / (cols as f64);
            assert!(
                pred_mean >= 0.95 * emp_mean && pred_mean <= 1.35 * emp_mean,
                "phi={phi}: predicted SE {pred_mean} must calibrate to empirical draw SE {emp_mean}"
            );
        }
    }

    #[test]
    fn test_all_infinite_longer_scan_keeps_unrestricted_unlike_two_view_scan() {
        use rand::prelude::*;
        use rand_distr::{Distribution, Normal};

        let mut rng = StdRng::seed_from_u64(9632);
        let noise = Normal::new(0.0f64, 0.025).unwrap();
        let (rows, cols) = (180usize, 32usize);

        // Alternating-column mid-scan step survives horizontal G_3 subtraction on every
        // column, driving n_eff <= 2 (infinite SE) across all 32 columns of a 180-view scan.
        let mut sino64 = Array2::<f64>::zeros((rows, cols));
        for r in 0..rows {
            let half_step = if r < rows / 2 { 0.12 } else { -0.12 };
            for c in 0..cols {
                let sign = if c % 2 == 0 { 1.0 } else { -1.0 };
                let stripe = if c == 8 {
                    0.25
                } else if c == 23 {
                    -0.20
                } else {
                    0.0
                };
                sino64[[r, c]] = sign * half_step + stripe + noise.sample(&mut rng);
            }
        }
        let residual0 = &sino64 - &gaussian_blur_2d(sino64.view(), 3.0, 3.0);
        let (_, se_res) = column_median_and_uncertainty(residual0.view());
        assert!(
            se_res.iter().all(|s| s.is_infinite()),
            "Every column residual must have infinite SE: {:?}",
            se_res
        );

        let (prof64, rest64) = streak_profile_and_restoration(sino64.view(), 3.0, 2);
        let unres64 = streak_profile(sino64.view(), 3.0, 2, false);
        let gated64 = streak_profile(sino64.view(), 3.0, 2, true);
        assert_eq!(prof64, unres64);
        assert_eq!(gated64, unres64);
        assert!(rest64.iter().all(|&v| v == 0.0));
        assert!(prof64[8] > 0.08 && prof64[23] < -0.06);

        let sino32 = sino64.mapv(|v| v as f32);
        let (prof32, rest32) = streak_profile_and_restoration(sino32.view(), 3.0f32, 2);
        let unres32 = streak_profile(sino32.view(), 3.0f32, 2, false);
        let gated32 = streak_profile(sino32.view(), 3.0f32, 2, true);
        assert_eq!(prof32, unres32);
        assert_eq!(gated32, unres32);
        assert!(rest32.iter().all(|&v| v == 0.0));

        // Contrast with a scan that actually has only 2 views: column subtraction is skipped.
        let two_view = sino64.slice(ndarray::s![0..2, ..]).to_owned();
        let (p2, r2) = streak_profile_and_restoration(two_view.view(), 3.0, 2);
        let g2 = streak_profile(two_view.view(), 3.0, 2, true);
        assert_eq!(p2, r2);
        assert!(g2.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_wide_kernel_autocov_matches_direct_and_handles_large_sigma() {
        let k_med = gaussian_kernel_1d(80.0f64);
        assert!(k_med.len() > 512);
        let ac_fft = discrete_detrend_autocov(&k_med);
        let n = k_med.len();
        let mid = n / 2;
        let mut h: Vec<f64> = k_med.iter().map(|&w| -w).collect();
        h[mid] += 1.0;
        for &d in &[0usize, 1, 2, 17, 128, n / 2, n - 1] {
            let direct: f64 = (0..(n - d)).map(|i| h[i] * h[i + d]).sum();
            assert!((ac_fft[d] - direct).abs() < 1e-11);
        }

        let k_wide = gaussian_kernel_1d(10_000.0f64);
        assert_eq!(k_wide.len(), 80_001);
        let ac_wide = discrete_detrend_autocov(&k_wide);
        assert_eq!(ac_wide.len(), 80_001);
        assert!(ac_wide[0] > 0.99 && ac_wide[0] <= 1.0);
    }

    #[test]
    fn test_missing_views_do_not_inflate_flat_column_tau_or_se() {
        use rand::prelude::*;
        use rand_distr::{Distribution, Normal};

        let mut rng = StdRng::seed_from_u64(7171);
        let noise = Normal::new(0.0f64, 0.015).unwrap();
        let (rows, cols) = (240usize, 16usize);
        let mut dense = Array2::<f64>::zeros((rows, cols));
        for r in 0..rows {
            for c in 0..cols {
                let offset = if c == 4 { 0.35 } else { 0.0 };
                dense[[r, c]] = offset + noise.sample(&mut rng);
            }
        }
        let mut gapped = dense.clone();
        for r in 95..110 {
            gapped[[r, 4]] = f64::NAN;
        }
        let (_, se_dense) = column_median_and_uncertainty(dense.view());
        let (_, se_gapped) = column_median_and_uncertainty(gapped.view());
        let ratio = se_gapped[4] / se_dense[4];
        assert!(
            (0.85..=1.25).contains(&ratio),
            "Missing-view gap must not inflate flat-column SE: dense={}, gapped={}, ratio={}",
            se_dense[4],
            se_gapped[4],
            ratio
        );
    }

    #[test]
    fn test_geyer_fft_autocorrelation_is_scale_invariant_across_extreme_magnitudes() {
        use rand::prelude::*;
        use rand_distr::{Distribution, Normal};

        let mut rng = StdRng::seed_from_u64(8282);
        let eps = Normal::new(0.0f64, 1.0).unwrap();
        let (rows, cols) = (256usize, 8usize);
        let mut base = Array2::<f64>::zeros((rows, cols));
        for c in 0..cols {
            let mut state = 0.0f64;
            for r in 0..rows {
                state = 0.85 * state + (1.0 - 0.85f64 * 0.85).sqrt() * eps.sample(&mut rng);
                base[[r, c]] = state;
            }
        }
        let (_, se_unit) = column_median_and_uncertainty(base.view());
        for &scale in &[1e-6f64, 1e20f64, 1e30f64] {
            let scaled = base.mapv(|v| v * scale);
            let (_, se_scaled) = column_median_and_uncertainty(scaled.view());
            for c in 0..cols {
                let rel = ((se_scaled[c] / scale) - se_unit[c]).abs() / se_unit[c];
                assert!(
                    rel < 1e-5,
                    "Scale {} changed normalized SE on col {}: unit={}, scaled/scale={}",
                    scale,
                    c,
                    se_unit[c],
                    se_scaled[c] / scale
                );
            }
        }
    }

    #[test]
    fn test_propagate_se_combines_reflected_boundary_taps() {
        let se_med = vec![1.0f64; 9];
        let se_prop = vec![1.0f64; 9];
        let se1 = propagate_se_to_profile(&se_med, &se_prop, 1);
        assert!(
            (se1[0] - 0.70837).abs() < 1e-3,
            "Left boundary column 0 must combine reflected taps (~0.7084), got {}",
            se1[0]
        );
        assert!(
            (se1[8] - 0.63646).abs() < 1e-3,
            "Right boundary column 8 must combine reflected taps (~0.6365), got {}",
            se1[8]
        );
        assert!(
            (se1[4] - 0.53113).abs() < 1e-3,
            "Interior column 4 must keep unreflected norm (~0.5311), got {}",
            se1[4]
        );
    }
}
