//! Multi-Scale BM3D Streak Removal
//!
//! This module implements the multi-scale BM3D algorithm from:
//! Mäkinen, Y., Marchesini, S., Foi, A., 2021,
//! "Ring artifact reduction via multiscale nonlocal collaborative filtering
//! of spatially correlated noise"
//! J. Synchrotron Rad. 28(3). DOI: <http://doi.org/10.1107/S1600577521001910>
//!
//! The algorithm works by:
//! 1. Building a horizontal pyramid via sum-convolution binning
//! 2. Processing coarse-to-fine, propagating denoised residuals
//! 3. Using cubic spline interpolation for debinning
//!
//! Wide bands can remain, for example where a column varies strongly over the views.

use crate::utils::compute_1d_median_filter;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, s};

use crate::float_trait::Bm3dFloat;
use crate::gaps::Gaps;
use crate::orchestration::{Bm3dConfig, RingRemovalMode, bm3d_ring_artifact_removal};
use crate::pipeline::check_image_size;

// =============================================================================
// Constants
// =============================================================================

/// Minimum width before stopping binning (40 pixels)
const MIN_SCALE_WIDTH: usize = 40;

/// Default binning factor (always halves)
const BINNING_FACTOR: usize = 2;

/// Default number of debinning iterations
const DEFAULT_DEBIN_ITERATIONS: usize = 30;

/// Default filter strength for multi-scale
const DEFAULT_MULTISCALE_FILTER_STRENGTH: f64 = 1.0;

/// Default threshold for multi-scale
const DEFAULT_MULTISCALE_THRESHOLD: f64 = 3.5;
const PROFILE_WINDOW: usize = 201;

/// Target height of the vertically binned sinogram (Mäkinen et al. 2021,
/// Section 3.2 and Figure 5). Streaks are vertically constant, so they
/// survive vertical averaging unchanged while per-pixel noise attenuates by
/// sqrt(factor): the pyramid then filters at a much higher streak-to-noise
/// ratio. The binning factor is `max(1, rows / VERTICAL_BIN_TARGET_ROWS)`;
/// inputs at or below the target height are processed unbinned.
const VERTICAL_BIN_TARGET_ROWS: usize = 240;

// =============================================================================
// Types
// =============================================================================

/// Configuration for multi-scale BM3D processing.
#[derive(Debug, Clone)]
pub struct MultiscaleConfig<F: Bm3dFloat> {
    /// Override automatic scale calculation; if None, use floor(log2(width/40))
    pub num_scales: Option<usize>,
    /// Multiplier for BM3D filtering intensity. Default: 1.0
    pub filter_strength: F,
    /// Hard threshold coefficient. Default: 3.5
    pub threshold: F,
    /// Iterations for cubic spline debinning. Default: 30
    pub debin_iterations: usize,
    /// The input is already log-transformed. Default: false.
    ///
    /// The algorithm is defined on log-transformed data (Mäkinen et al. 2021,
    /// Section 3.1): sinogram streaks are multiplicative detector-gain error,
    /// and only the logarithm turns them into the additive stationary noise
    /// the collaborative filter models. With this flag false the pipeline
    /// takes the logarithm itself — flooring at the input's own smallest
    /// positive value — and exponentiates the result back. Set it true when
    /// the data has already been log-transformed upstream.
    pub log_domain_input: bool,
    /// Inner BM3D config (patch_size, search_window, etc.)
    pub bm3d_config: Bm3dConfig<F>,
}

impl<F: Bm3dFloat> Default for MultiscaleConfig<F> {
    fn default() -> Self {
        let bm3d_config = Bm3dConfig {
            threshold: F::from_f64_c(DEFAULT_MULTISCALE_THRESHOLD),
            filter_strength: F::from_f64_c(DEFAULT_MULTISCALE_FILTER_STRENGTH),
            ..Default::default()
        };

        Self {
            num_scales: None,
            filter_strength: F::from_f64_c(DEFAULT_MULTISCALE_FILTER_STRENGTH),
            threshold: F::from_f64_c(DEFAULT_MULTISCALE_THRESHOLD),
            debin_iterations: DEFAULT_DEBIN_ITERATIONS,
            log_domain_input: false,
            bm3d_config,
        }
    }
}

impl<F: Bm3dFloat> MultiscaleConfig<F> {
    /// Create a new configuration with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Validate the configuration parameters.
    pub fn validate(&self) -> Result<(), String> {
        if self.filter_strength <= F::zero() {
            return Err("filter_strength must be > 0".to_string());
        }
        if self.threshold < F::zero() {
            return Err("threshold must be >= 0".to_string());
        }
        if self.debin_iterations == 0 {
            return Err("debin_iterations must be > 0".to_string());
        }
        self.bm3d_config.validate()
    }
}

// =============================================================================
// Helper Functions: Binning
// =============================================================================

/// Compute the number of horizontal scales based on image width.
/// K = max(0, floor(log2(width / MIN_SCALE_WIDTH)))
pub fn compute_num_scales(width: usize) -> usize {
    if width <= MIN_SCALE_WIDTH {
        return 0;
    }
    let ratio = width as f64 / MIN_SCALE_WIDTH as f64;
    let k = ratio.log2().floor().max(0.0) as usize;
    // Cap at 3 scales max (as per paper recommendation L=3 usually)
    k.min(3)
}

/// Symmetric padding on the right side of a 2D array (horizontal dimension).
fn symmetric_pad_right<F: Bm3dFloat>(arr: ArrayView2<F>, pad_amount: usize) -> Array2<F> {
    if pad_amount == 0 {
        return arr.to_owned();
    }

    let (rows, cols) = arr.dim();
    let new_cols = cols + pad_amount;
    let mut result = Array2::zeros((rows, new_cols));

    // Copy original data
    result.slice_mut(s![.., ..cols]).assign(&arr);

    // Mirror padding: reflect from the right edge
    for p in 0..pad_amount {
        let src_col = cols - 1 - (p % cols);
        for r in 0..rows {
            result[[r, cols + p]] = arr[[r, src_col]];
        }
    }

    result
}

/// Bin a 2D array horizontally by factor h using sum-convolution.
pub fn bin_horizontal<F: Bm3dFloat>(arr: ArrayView2<F>, factor: usize) -> Array2<F> {
    if factor <= 1 {
        return arr.to_owned();
    }

    let (rows, cols) = arr.dim();

    // Step 1: Symmetric padding to make width align for binning
    let mod_pad = factor - ((cols - 1) % factor) - 1;
    let padded = symmetric_pad_right(arr, mod_pad);
    let padded_cols = padded.ncols();

    // Step 2: Convolve horizontally with kernel of ones (sum over factor columns)
    let mut convolved = Array2::zeros((rows, padded_cols));
    for r in 0..rows {
        for c in 0..padded_cols {
            let mut sum = F::zero();
            for k in 0..factor {
                let src_c = c as isize + k as isize - (factor as isize / 2);
                if src_c >= 0 && (src_c as usize) < padded_cols {
                    sum += padded[[r, src_c as usize]];
                }
            }
            convolved[[r, c]] = sum;
        }
    }

    // Step 3: Sample at bin centers
    let h_half = factor / 2;
    let start = h_half + if factor % 2 == 1 { 1 } else { 0 };
    let end = padded_cols - h_half + 1;

    let num_bins = (end - start).div_ceil(factor);
    let mut result = Array2::zeros((rows, num_bins));

    for r in 0..rows {
        for (i, c) in (start..end).step_by(factor).enumerate() {
            if i < num_bins && c < padded_cols {
                result[[r, i]] = convolved[[r, c]];
            }
        }
    }

    result
}

/// Bin a 2D array vertically by an integer factor, averaging over each group
/// of `factor` consecutive rows (the paper's `B_v`, normalized to a mean so
/// signal amplitude is preserved). Rows that do not divide evenly form a
/// ragged last bin averaged over the rows it actually has.
fn bin_vertical_mean<F: Bm3dFloat>(arr: ArrayView2<F>, factor: usize) -> Array2<F> {
    if factor <= 1 {
        return arr.to_owned();
    }
    let (rows, cols) = arr.dim();
    let binned_rows = rows.div_ceil(factor);
    let mut result = Array2::zeros((binned_rows, cols));
    for br in 0..binned_rows {
        let r_start = br * factor;
        let r_end = (r_start + factor).min(rows);
        let inv_count = F::one() / F::from_f64_c((r_end - r_start) as f64);
        for c in 0..cols {
            let mut sum = F::zero();
            for r in r_start..r_end {
                sum += arr[[r, c]];
            }
            result[[br, c]] = sum * inv_count;
        }
    }
    result
}

/// Compute binning weights for debinning normalization.
fn compute_bin_weights<F: Bm3dFloat>(target_width: usize, factor: usize) -> Array1<F> {
    if factor <= 1 {
        return Array1::ones(target_width);
    }

    // Create a row of ones and apply the same binning convolution
    let ones = Array2::from_elem((1, target_width), F::one());
    let mod_pad = factor - ((target_width - 1) % factor) - 1;
    let padded = symmetric_pad_right(ones.view(), mod_pad);
    let padded_cols = padded.ncols();

    // Convolve with ones kernel
    let mut convolved = Array1::zeros(padded_cols);
    for c in 0..padded_cols {
        let mut sum = F::zero();
        for k in 0..factor {
            let src_c = c as isize + k as isize - (factor as isize / 2);
            if src_c >= 0 && (src_c as usize) < padded_cols {
                sum += padded[[0, src_c as usize]];
            }
        }
        convolved[c] = sum;
    }

    // Return the relevant portion for the target width
    convolved.slice(s![..target_width]).to_owned()
}

// =============================================================================
// Helper Functions: Debinning (Cubic Spline Interpolation)
// =============================================================================

/// Cubic spline interpolation for a single row.
/// Uses Catmull-Rom spline which approximates natural cubic spline behavior.
/// Assumes x_coords are sorted.
fn cubic_spline_interpolate_row<F: Bm3dFloat>(
    x_coords: &[f64],
    y_values: ArrayView1<F>,
    target_x: &[f64],
    output: &mut [F],
) {
    let len = x_coords.len();
    if len < 2 {
        output.fill(F::zero());
        return;
    }

    // In debinning, x_coords are bin centers.
    // They ARE sorted.
    // Typical Catmull-Rom requires 4 points (p0, p1, p2, p3).

    // Helper for Catmull-Rom calculation
    // t is between 0 and 1 (distance between p1 and p2)
    let catmull_rom = |p0: f64, p1: f64, p2: f64, p3: f64, t: f64| -> f64 {
        let t2 = t * t;
        let t3 = t2 * t;
        0.5 * ((2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
    };

    // For each target x, find the interval [x_i, x_{i+1}]
    let mut last_idx = 0;

    for (out_val, &tx) in output.iter_mut().zip(target_x.iter()) {
        // Clamp tx to range
        let tx = tx.clamp(x_coords[0], x_coords[len - 1]);

        // Find index i such that x_coords[i] <= tx < x_coords[i+1]
        // Search forward from last_idx
        while last_idx < len - 2 && x_coords[last_idx + 1] <= tx {
            last_idx += 1;
        }
        let i = last_idx;

        // Points indices: i-1, i, i+1, i+2
        // Clamp indices to [0, len-1]
        let p1_idx = i;
        let p2_idx = (i + 1).min(len - 1);
        let p0_idx = i.saturating_sub(1);
        let p3_idx = (i + 2).min(len - 1);

        let x1 = x_coords[p1_idx];
        let x2 = x_coords[p2_idx];
        let dist = x2 - x1;

        let val = if dist.abs() < 1e-6 {
            y_values[p1_idx].to_f64().unwrap_or(0.0)
        } else {
            let t = (tx - x1) / dist;

            let y0 = y_values[p0_idx].to_f64().unwrap_or(0.0);
            let y1 = y_values[p1_idx].to_f64().unwrap_or(0.0);
            let y2 = y_values[p2_idx].to_f64().unwrap_or(0.0);
            let y3 = y_values[p3_idx].to_f64().unwrap_or(0.0);

            catmull_rom(y0, y1, y2, y3, t)
        };

        *out_val = F::from_f64_c(val);
    }
}

/// Debin a 2D array horizontally using iterative cubic spline interpolation.
pub fn debin_horizontal<F: Bm3dFloat>(
    arr: ArrayView2<F>,
    target_width: usize,
    factor: usize,
    iterations: usize,
) -> Array2<F> {
    if factor <= 1 {
        return arr.to_owned();
    }

    let (rows, binned_cols) = arr.dim();
    let h_half = factor / 2;

    // Compute bin weights for normalization
    let n_counter = compute_bin_weights::<F>(target_width, factor);

    // Coordinates of bin centers in target space
    // x1c: indices where bins are located
    // x1: actual x coordinates for interpolation
    let x1c: Vec<usize> = (0..binned_cols)
        .map(|i| h_half + (if factor % 2 == 1 { 1 } else { 0 }) + i * factor)
        .filter(|&c| c < target_width)
        .collect();

    let x1: Vec<f64> = (0..binned_cols)
        .map(|i| {
            (h_half as f64) + 1.0 - (if factor.is_multiple_of(2) { 0.5 } else { 0.0 })
                + (i * factor) as f64
        })
        .collect();

    // Target coordinates (1..target_width)
    let ix1: Vec<f64> = (1..=target_width).map(|i| i as f64).collect();

    // Iterative refinement
    let mut y_j = Array2::zeros((rows, target_width));

    // Scratch buffer for row interpolation
    let mut row_buffer = vec![F::zero(); target_width];

    for iter in 0..iterations.max(1) {
        // Compute residual
        let r_j = if iter > 0 {
            let binned_y_j = bin_horizontal(y_j.view(), factor);
            // Ensure dimensions match for subtraction
            let min_cols = arr.ncols().min(binned_y_j.ncols());
            let mut residual = Array2::zeros((rows, min_cols));
            for r in 0..rows {
                for c in 0..min_cols {
                    residual[[r, c]] = arr[[r, c]] - binned_y_j[[r, c]];
                }
            }
            residual
        } else {
            arr.to_owned()
        };

        // Normalize by bin weights at x1c positions
        let mut normalized = Array2::zeros((rows, r_j.ncols()));
        for r in 0..rows {
            for (c, &idx) in x1c.iter().enumerate() {
                if c < r_j.ncols() && idx < target_width {
                    let weight = n_counter[idx];
                    if weight > F::zero() {
                        normalized[[r, c]] = r_j[[r, c]] / weight;
                    }
                }
            }
        }

        // Cubic spline interpolation for each row
        let x1_trimmed: Vec<f64> = x1.iter().take(normalized.ncols()).copied().collect();
        if x1_trimmed.len() >= 2 {
            for r in 0..rows {
                let row_values = normalized.row(r);
                let row_slice = row_values.slice(s![..x1_trimmed.len()]);

                // Interpolate into reused buffer
                cubic_spline_interpolate_row(&x1_trimmed, row_slice, &ix1, &mut row_buffer);

                for (c, &val) in row_buffer.iter().enumerate() {
                    if c < target_width {
                        y_j[[r, c]] += val;
                    }
                }
            }
        }
    }

    y_j
}

// =============================================================================
// Helper Functions: PSD Shape Generation
// =============================================================================

/// Generate PSD shapes for each scale based on the residual kernel.
pub fn generate_psd_shapes<F: Bm3dFloat>(denoise_sizes: &[usize]) -> Vec<Array1<F>> {
    let mut psd_shapes = Vec::with_capacity(denoise_sizes.len());

    // Compute residual kernel once (it's constant for a given architecture)
    let kernel_half_vec = compute_residual_kernel::<f64>();

    for i in 0..denoise_sizes.len() {
        let sz = denoise_sizes[i];

        if i < denoise_sizes.len() - 1 {
            // Non-coarsest scales: use residual kernel PSD
            let kernel_half_len = kernel_half_vec.len();
            let full_kernel_len = kernel_half_len * 2 - 1;

            // Trim kernel if needed
            let trim_amount = if full_kernel_len > sz {
                (full_kernel_len - sz) / 2
            } else {
                0
            };
            let trimmed_start = trim_amount.min(kernel_half_len - 1);
            let trimmed_half: Vec<f64> = kernel_half_vec[trimmed_start..].to_vec();

            // Build symmetric kernel
            let mut residual_kernel: Vec<f64> = trimmed_half.clone();
            for j in (0..trimmed_half.len() - 1).rev() {
                residual_kernel.push(trimmed_half[j]);
            }

            // Compute FFT magnitude squared (PSD)
            let psd = compute_fft_psd::<F>(&residual_kernel, sz);
            psd_shapes.push(psd);
        } else {
            // Coarsest scale: flat PSD (white noise assumption)
            let scale = F::from_f64_c(1.0 / (sz as f64).sqrt());
            psd_shapes.push(Array1::from_elem(sz, scale));
        }
    }

    psd_shapes
}

/// Compute |FFT(kernel)|² padded/truncated to target size.
fn compute_fft_psd<F: Bm3dFloat>(kernel: &[f64], target_size: usize) -> Array1<F> {
    use rustfft::{FftPlanner, num_complex::Complex};

    // Pad or truncate kernel to target size
    let mut padded = vec![Complex::new(0.0, 0.0); target_size];
    for (i, &val) in kernel.iter().enumerate() {
        if i < target_size {
            padded[i] = Complex::new(val, 0.0);
        }
    }

    // Compute FFT
    let mut planner = FftPlanner::new();
    let fft = planner.plan_fft_forward(target_size);
    fft.process(&mut padded);

    // Compute |FFT|²
    Array1::from_iter(padded.iter().map(|c| F::from_f64_c(c.norm_sqr())))
}

// =============================================================================
// Helper Functions: Robust Noise Estimation (Mäkinen et al. 2021)
// =============================================================================

/// Overlapping full-height segments used to model the horizontal
/// nonstationarity of the streak noise (Mäkinen et al. 2021, Section 3.3.3).
const SIGMA_SEGMENTS: usize = 16;

/// Narrowest segment worth estimating on.
const MIN_SEGMENT_COLS: usize = 24;

/// Segments quieter than this fraction of the loudest segment are air, and
/// are excluded when reducing the profile to a single sigma.
const ACTIVE_SEGMENT_RATIO: f64 = 0.1;

/// Per-column streak sigma, following Mäkinen et al. (2021) Sections 3.3.2
/// and 3.3.3.
///
/// Section 3.3.2 estimates the streak amplitude as the scaled MAD of
/// `Z (x) g_d`, where the analysis kernel `g_d = phi (x) psi` combines a
/// column Gaussian of standard deviation `m_v / 12` (equation 26) with a
/// `db3` horizontal high-pass. The Gaussian passes the vertically-constant
/// streak while suppressing pixel noise; the high-pass removes the smooth
/// object profile, leaving column-to-column variation.
///
/// Section 3.3.3 then relaxes that single estimate to one per full-height
/// segment, because streak variance changes across the detector.
///
/// Returns one sigma per column. Segments overlap by half their width and a
/// column takes the larger of the estimates covering it.
fn estimate_sigma_profile<F: Bm3dFloat>(sinogram: ArrayView2<F>) -> Vec<F> {
    let (rows, cols) = sinogram.dim();
    if rows < 16 || cols == 0 {
        return vec![F::zero(); cols];
    }

    // An input with no variation carries no noise measurement.
    let mut lo_v = f64::INFINITY;
    let mut hi_v = f64::NEG_INFINITY;
    for v in sinogram.iter() {
        let x = v.to_f64().unwrap_or(0.0);
        if x < lo_v {
            lo_v = x;
        }
        if x > hi_v {
            hi_v = x;
        }
    }
    if hi_v <= lo_v {
        return vec![F::zero(); cols];
    }

    // g_d = phi (x) psi. The column Gaussian is applied recursively.
    let filtered = {
        let smoothed = crate::noise_estimation::gaussian_filter_1d_vertical_recursive(
            sinogram,
            rows as f64 / 12.0,
        );
        let db3: Vec<F> = DB3_ANALYSIS_HI
            .iter()
            .map(|&x| F::from_f64_c(x))
            .collect::<Vec<_>>();
        convolve_1d_horizontal_internal(smoothed.view(), &db3)
    };

    let margin = (DB3_ANALYSIS_HI.len() - 1).min(cols / 2);
    let (lo, hi) = (margin, cols - margin);
    if hi <= lo {
        return vec![F::zero(); cols];
    }

    let usable = hi - lo;
    let seg_width = (usable / SIGMA_SEGMENTS).max(MIN_SEGMENT_COLS).min(usable);
    let step = (seg_width / 2).max(1);

    let mut profile = vec![F::zero(); cols];
    let mut start = lo;
    loop {
        let end = (start + seg_width).min(hi);
        let sigma =
            compute_mad_internal(filtered.slice(s![.., start..end])) * F::from_f64_c(MAD_TO_SIGMA);
        let assign_from = if start == lo { 0 } else { start };
        let assign_to = if end == hi { cols } else { end };
        for p in profile.iter_mut().take(assign_to).skip(assign_from) {
            if sigma > *p {
                *p = sigma;
            }
        }
        if end == hi {
            break;
        }
        start += step;
    }
    profile
}

/// Reduce a per-column sigma profile to the single value the global gates
/// need: the median over segments that carry signal.
fn estimate_noise_sigma_robust<F: Bm3dFloat>(sinogram: ArrayView2<F>) -> F {
    let profile = estimate_sigma_profile(sinogram);
    if profile.is_empty() {
        return F::zero();
    }
    let loudest = profile
        .iter()
        .copied()
        .fold(F::zero(), |a, b| if b > a { b } else { a });
    if loudest <= F::zero() {
        return F::zero();
    }
    let floor = loudest * F::from_f64_c(ACTIVE_SEGMENT_RATIO);
    let mut active: Vec<F> = profile.into_iter().filter(|&s| s >= floor).collect();
    if active.is_empty() {
        return loudest;
    }
    let mid = active.len() / 2;
    active.select_nth_unstable_by(mid, |a, b| {
        a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
    });
    active[mid]
}

/// Requested number of overlapping full-height segments each pyramid level is
/// split into for the BM3D call itself (Mäkinen et al. 2021, Section 3.3.3,
/// second half): each segment is denoised with its own noise amplitude and
/// the results are recombined with a normalized Hann window.
const DENOISE_SEGMENTS: usize = 8;

/// Fraction of a segment's width shared with its neighbor. Higher overlap
/// averages more independent seam placements per column.
const DENOISE_SEGMENT_OVERLAP: f64 = 0.75;

/// Segment width floor, as a multiple of the finest scale's search window.
/// Coarse pyramid levels whose width cannot fit segments this wide fall back
/// to fewer segments or a single unsegmented call.
const MIN_DENOISE_SEGMENT_WIDTH_FACTOR: usize = 4;

fn median_of<F: Bm3dFloat>(vals: &mut [F]) -> Option<F> {
    if vals.is_empty() {
        return None;
    }
    let mid = vals.len() / 2;
    vals.select_nth_unstable_by(mid, |a, b| {
        a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
    });
    Some(vals[mid])
}

/// Denoise one pyramid level as overlapping full-height segments, each with
/// its own noise amplitude (Mäkinen et al. 2021, Section 3.3.3, second half).
///
/// The streak amplitude is strongly nonstationary across a sinogram — air
/// columns carry almost none, dense-object columns orders of magnitude more —
/// and BM3D filters everything at whatever single `sigma_random` it is given.
/// Splitting the level into overlapping segments narrows both that sigma and
/// BM3D's internal per-call adaptation (its min-max normalization and
/// column-adaptive sigma map) to each segment's own columns.
///
/// Each segment's sigma is the median of the level's per-column
/// [`estimate_sigma_profile`] over the segment's *active* columns — those at
/// or above [`ACTIVE_SEGMENT_RATIO`] of the level's loudest column, the same
/// air exclusion [`estimate_noise_sigma_robust`] applies to the whole level.
/// A segment with no active columns keeps the caller's whole-level estimate.
///
/// Segments of width `cols / (1 + (n-1)*(1-overlap))` are laid out evenly,
/// each is denoised independently, and the results are blended with a Hann
/// window per segment, normalized per column so the weights sum to one. The
/// Hann taper is sampled at bin centers so it is strictly positive at the
/// segment ends: columns covered by a single segment normalize to weight one,
/// and each overlap degenerates to a raised-cosine crossfade.
///
/// When `requested_segments` (or the level's width) does not allow at least
/// two segments of `min_segment_width`, this is exactly one unsegmented BM3D
/// call. Only the BM3D call is segmented; residual bookkeeping, shields, and
/// the final projection stay full-width in the caller.
fn bm3d_denoise_segmented<F: Bm3dFloat>(
    image: ArrayView2<F>,
    config: &Bm3dConfig<F>,
    plans: &crate::pipeline::Bm3dPlans<F>,
    psd_x: Option<ArrayView1<F>>,
    requested_segments: usize,
    min_segment_width: usize,
) -> Result<Array2<F>, String> {
    let (rows, cols) = image.dim();
    let min_w = min_segment_width.max(config.patch_size).max(1);

    // Segment width for n segments overlapping by fraction v is
    // w = cols / (1 + (n-1)*(1-v)); n_fit is the largest n keeping w >= min_w.
    let v = DENOISE_SEGMENT_OVERLAP;
    let n_fit = if cols >= min_w {
        (1.0 + (cols as f64 / min_w as f64 - 1.0) / (1.0 - v)).floor() as usize
    } else {
        1
    };
    let n = requested_segments.clamp(1, n_fit.max(1));
    if n <= 1 {
        return crate::orchestration::bm3d_ring_artifact_removal_with_psd(
            image,
            RingRemovalMode::Streak,
            config,
            plans,
            psd_x,
        );
    }

    let seg_w = ((cols as f64 / (1.0 + (n as f64 - 1.0) * (1.0 - v))).ceil() as usize).min(cols);
    let last_start = cols - seg_w;

    // Per-column noise amplitude, measured once on this level; the air
    // exclusion floor is relative to the level's loudest column.
    let profile = estimate_sigma_profile(image);
    let loudest = profile
        .iter()
        .copied()
        .fold(F::zero(), |a, b| if b > a { b } else { a });
    let active_floor = loudest * F::from_f64_c(ACTIVE_SEGMENT_RATIO);
    let dust = F::from_f64_c(1.0e-9);

    let mut acc = Array2::<F>::zeros((rows, cols));
    let mut weight_sum = vec![F::zero(); cols];

    for i in 0..n {
        let start = (i * last_start + (n - 1) / 2) / (n - 1);
        let end = (start + seg_w).min(cols);
        let seg = image.slice(s![.., start..end]);

        let mut seg_config = config.clone();
        let mut vals: Vec<F> = profile[start..end]
            .iter()
            .copied()
            .filter(|&s| s >= active_floor)
            .collect();
        let seg_sigma = median_of(&mut vals).unwrap_or(F::zero());
        // A segment with no active columns (all air) keeps the caller's
        // whole-level estimate.
        if seg_sigma > dust {
            seg_config.sigma_random = seg_sigma;
        }

        let den = crate::orchestration::bm3d_ring_artifact_removal_with_psd(
            seg,
            RingRemovalMode::Streak,
            &seg_config,
            plans,
            psd_x,
        )?;

        let width = end - start;
        for j in 0..width {
            // Hann taper, sampled at bin centers so it is strictly positive
            // at both ends.
            let phase = std::f64::consts::PI * (j as f64 + 0.5) / width as f64;
            let w = F::from_f64_c(phase.sin() * phase.sin());
            let c = start + j;
            weight_sum[c] += w;
            for r in 0..rows {
                acc[[r, c]] += den[[r, j]] * w;
            }
        }
    }

    for c in 0..cols {
        let total = weight_sum[c];
        if total > F::zero() {
            for r in 0..rows {
                acc[[r, c]] /= total;
            }
        } else {
            // Unreachable with the layout above (segments cover every
            // column).
            for r in 0..rows {
                acc[[r, c]] = image[[r, c]];
            }
        }
    }
    Ok(acc)
}

/// Scaling that turns a median absolute deviation into a standard deviation
/// for normally distributed data (Mäkinen et al. equation 26).
const MAD_TO_SIGMA: f64 = 1.4826;

/// Horizontal high-pass, the `psi` of the analysis kernel. The first
/// coefficient's sign differs from the canonical Daubechies-3 decomposition
/// high-pass (+0.0352 here, -0.0352 in db3), leaving a DC gain of 0.07, so a
/// few percent of the smooth object profile leaks into the estimate. The l2
/// norm is 1.
const DB3_ANALYSIS_HI: [f64; 6] = [
    0.03522629,
    -0.08544127,
    0.13501102,
    0.45987750,
    -0.80689151,
    0.33267055,
];

fn convolve_1d_horizontal_internal<F: Bm3dFloat>(data: ArrayView2<F>, kernel: &[F]) -> Array2<F> {
    let (rows, cols) = data.dim();
    let k_len = kernel.len();
    let radius = k_len / 2;
    let mut output = Array2::zeros((rows, cols));

    for r in 0..rows {
        for c in 0..cols {
            let mut sum = F::zero();
            for (k, &k_val) in kernel.iter().enumerate() {
                let k_idx = k as isize - radius as isize;
                let src_c = (c as isize + k_idx).clamp(0, (cols - 1) as isize);
                sum += data[[r, src_c as usize]] * k_val;
            }
            output[[r, c]] = sum;
        }
    }
    output
}

fn compute_mad_internal<F: Bm3dFloat>(data: ArrayView2<F>) -> F {
    // Non-finite samples are excluded; a NaN has no place in an ordering.
    let mut flat_data: Vec<F> = data.iter().cloned().filter(|v| v.is_finite()).collect();
    if flat_data.is_empty() {
        return F::zero();
    }

    // Median
    let len = flat_data.len();
    let mid = len / 2;
    let (_, &mut median, _) = flat_data.select_nth_unstable_by(mid, |a, b| {
        a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
    });
    let median_val = if len % 2 == 1 {
        median
    } else {
        let left = &flat_data[..mid];
        let prev = left
            .iter()
            .fold(F::neg_infinity(), |a, &b| if b > a { b } else { a });
        (prev + median) / F::from_f64_c(2.0)
    };

    // Deviations
    let mut deviations: Vec<F> = flat_data.iter().map(|&x| (x - median_val).abs()).collect();
    let (_, &mut dev_median, _) = deviations.select_nth_unstable_by(mid, |a, b| {
        a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
    });
    if len % 2 == 1 {
        dev_median
    } else {
        let left = &deviations[..mid];
        let prev = left
            .iter()
            .fold(F::neg_infinity(), |a, &b| if b > a { b } else { a });
        (prev + dev_median) / F::from_f64_c(2.0)
    }
}

// =============================================================================
// Main Entry Point
// =============================================================================

/// Multi-scale BM3D streak removal for 2D sinograms.
///
/// This function wraps single-scale BM3D in a coarse-to-fine pyramid. It
/// reduces narrow stripes, and wider ones in some scenes. Wide bands can
/// remain, for example where a column varies strongly over the views.
///
/// # Algorithm
///
/// 1. Build horizontal pyramid via 2× binning
/// 2. Start at coarsest scale, denoise with BM3D
/// 3. Compute residual (denoised - original at this scale)
/// 4. Debin residual to finer scale using cubic spline
/// 5. Add debinned residual to finer scale's original
/// 6. Repeat until finest scale
///
/// # Arguments
///
/// * `sinogram` - Input 2D sinogram (H × W), linear transmission data. The
///   pipeline log-transforms internally (see
///   [`MultiscaleConfig::log_domain_input`] to pass pre-logged data instead).
/// * `config` - Multi-scale configuration parameters
///
/// # Returns
///
/// Denoised sinogram with same shape as input.
///
/// # Example
///
/// ```
/// use bm3d_core::{multiscale_bm3d_streak_removal, MultiscaleConfig};
/// use ndarray::Array2;
///
/// let sinogram = Array2::<f32>::zeros((64, 128));
/// let config = MultiscaleConfig::default();
/// let result = multiscale_bm3d_streak_removal(sinogram.view(), &config);
/// assert!(result.is_ok());
/// ```
pub fn multiscale_bm3d_streak_removal<F: Bm3dFloat>(
    sinogram: ArrayView2<F>,
    config: &MultiscaleConfig<F>,
) -> Result<Array2<F>, String> {
    let plans = crate::pipeline::Bm3dPlans::new(
        config.bm3d_config.patch_size,
        config.bm3d_config.max_matches,
    );
    multiscale_bm3d_streak_removal_with_plans(sinogram, config, &plans)
}

/// Multi-scale BM3D streak removal for 2D sinograms using precomputed BM3D plans.
pub fn multiscale_bm3d_streak_removal_with_plans<F: Bm3dFloat>(
    sinogram: ArrayView2<F>,
    config: &MultiscaleConfig<F>,
    plans: &crate::pipeline::Bm3dPlans<F>,
) -> Result<Array2<F>, String> {
    config.validate()?;
    let (rows, cols) = sinogram.dim();
    check_image_size(rows, cols, config.bm3d_config.patch_size)?;

    let gaps = Gaps::find(sinogram);
    if gaps.any() {
        let mut filled = sinogram.to_owned();
        gaps.fill(&mut filled);
        let mut output = multiscale_bm3d_streak_removal_with_plans(filled.view(), config, plans)?;
        gaps.restore(&mut output);
        return Ok(output);
    }

    if config.log_domain_input {
        return multiscale_denoise_log_domain(sinogram, config, plans);
    }

    // The algorithm is defined on log-transformed data (Mäkinen et al. 2021,
    // Section 3.1): the streak is multiplicative detector gain, additive only
    // in the logarithm. Floor at the input's own smallest positive value so
    // the transform is exact wherever the data is positive; zeros and
    // negatives clamp to that floor.
    //
    // A constant non-positive input passes through unchanged.
    let mut floor = F::infinity();
    let mut lo = F::infinity();
    let mut hi = F::neg_infinity();
    for &v in sinogram.iter() {
        if v > F::zero() && v < floor {
            floor = v;
        }
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    if !floor.is_finite() {
        if hi <= lo {
            return Ok(sinogram.to_owned());
        }
        return Err(
            "multiscale streak removal expects linear transmission data with at least one \
             positive value; if the input is already log-transformed, set \
             MultiscaleConfig::log_domain_input = true"
                .to_string(),
        );
    }

    let log_floor = floor.ln();
    let logged = sinogram.mapv(|v| if v > F::zero() { v.ln() } else { log_floor });
    let denoised = multiscale_denoise_log_domain(logged.view(), config, plans)?;
    Ok(denoised.mapv(|v| v.exp()))
}

/// The log-domain core: vertical binning around the horizontal pyramid
/// (Mäkinen et al. 2021, Section 3.2, closing equation
/// `Y_hat = Z - B_v^{-1}[B_v(Z_0) - Y_hat_0]`).
///
/// The sinogram is vertically binned by `max(1, rows / VERTICAL_BIN_TARGET_ROWS)`
/// before the horizontal pyramid runs. The pyramid's correction — its output
/// minus its binned input — is computed in binned space and replicated back to
/// full height, then added to the original. Only the coarse vertical
/// components are replaced by the denoised estimate; the fine vertical detail
/// of `Z` is untouched, which is exactly the paper's `B_v^{-1}` restoration
/// step.
///
/// `estimate_sigma_profile` builds its column Gaussian with sigma = rows/12
/// of the image it is handed, so on the binned image it uses
/// binned_rows/12 — the paper's `m_v / 12`, equation 26.
fn multiscale_denoise_log_domain<F: Bm3dFloat>(
    sinogram: ArrayView2<F>,
    config: &MultiscaleConfig<F>,
    plans: &crate::pipeline::Bm3dPlans<F>,
) -> Result<Array2<F>, String> {
    let (rows, cols) = sinogram.dim();
    let factor = (rows / VERTICAL_BIN_TARGET_ROWS).max(1);
    if factor <= 1 {
        return multiscale_denoise_pyramid(sinogram, config, plans);
    }

    // B_v: vertical mean-binning. Streaks are vertically constant and pass
    // through unchanged; per-pixel noise attenuates by sqrt(factor).
    let binned = bin_vertical_mean(sinogram, factor);
    let denoised_binned = multiscale_denoise_pyramid(binned.view(), config, plans)?;

    // The pyramid's correction in binned space, projected onto a per-column
    // profile (median over binned rows) before replication.
    let correction = &denoised_binned - &binned;
    let mut profile = Vec::with_capacity(cols);
    for c in 0..cols {
        let mut col: Vec<F> = correction.column(c).to_vec();
        let mid = col.len() / 2;
        col.select_nth_unstable_by(mid, |a, b| {
            a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
        });
        profile.push(col[mid]);
    }
    let mut output = sinogram.to_owned();
    for r in 0..rows {
        for c in 0..cols {
            output[[r, c]] += profile[c];
        }
    }
    Ok(output)
}

/// Locate the reach of a persistent step without assigning columns to sides.
fn wall_weights<F: Bm3dFloat>(
    medians: &[F],
    scatter: &[F],
    slopes: &[F],
    span: usize,
    tolerance: F,
) -> Vec<F> {
    // A median can displace the step by the width of a nearby stripe. Only
    // the neighborhood, never the boundary of the object, comes from it.
    let levels = compute_1d_median_filter(medians, span | 1);
    let mut weight = vec![F::zero(); levels.len()];
    for i in 1..levels.len() {
        let jump = (levels[i] - levels[i - 1] - slopes[i - 1]).abs();
        let noise = scatter[i.saturating_sub(5)]
            .max(scatter[(i + 4).min(levels.len() - 1)])
            .sqrt();
        if jump <= tolerance.max(F::from_f64_c(2.0) * noise) {
            continue;
        }
        let start = i.saturating_sub(span);
        let end = (i + span).min(levels.len());
        for (j, w) in weight[start..end].iter_mut().enumerate() {
            let distance = (start + j).abs_diff(i).min((start + j).abs_diff(i - 1));
            let taper = F::usize_as(2 * (span - distance)) / F::usize_as(span);
            *w = w.max(taper.min(F::one()));
        }
    }
    weight
}

/// A stripe has opposite jumps and rejoins the same level or local slope.
fn returns_to_background<F: Bm3dFloat>(
    medians: &[F],
    slopes: &[F],
    start: usize,
    end: usize,
    tolerance: F,
) -> bool {
    let first = medians[start] - medians[start - 1] - slopes[start - 1];
    let last = medians[end] - medians[end - 1] - slopes[end - 1];
    if first.is_sign_positive() == last.is_sign_positive() {
        return false;
    }
    let change = medians[end] - medians[start - 1];
    if change.abs() <= tolerance {
        return true;
    }
    // Require the detrended entry and exit jumps to cancel so opposite noise
    // perturbations inside a flat interval do not pass as a slope.
    if (first + last).abs() > tolerance {
        return false;
    }
    let slope = (slopes[start - 1] + slopes[end - 1]) * F::from_f64_c(0.5);
    (change - F::usize_as(end - start + 1) * slope).abs() <= tolerance
}

/// Average only a level flank. On a slope the two immediate neighbors
/// interpolate the missing interval without displacing the surrounding data.
fn flank<F: Bm3dFloat>(mut samples: impl Iterator<Item = F>, tolerance: F) -> F {
    let anchor = samples.next().unwrap();
    let mut sum = anchor;
    let mut count = 1;
    for sample in samples.take(3) {
        if (sample - anchor).abs() > tolerance {
            break;
        }
        sum += sample;
        count += 1;
    }
    sum / F::usize_as(count)
}

/// Compute wall neighborhood weights and supported local stripe replacements.
fn wall_correction<F: Bm3dFloat>(
    correction: &[F],
    medians: &[F],
    variances: &[F],
    patch_span: usize,
) -> Option<(Vec<F>, Vec<F>)> {
    let gradients: Vec<F> = medians.windows(2).map(|p| p[1] - p[0]).collect();
    let slopes = compute_1d_median_filter(&gradients, 9);
    let deviations: Vec<F> = gradients
        .iter()
        .zip(&slopes)
        .map(|(&g, &s)| (g - s).abs())
        .collect();
    // Six median absolute deviations are about four standard deviations
    // for Gaussian noise. The column medians already average over angles.
    let mut magnitudes = deviations.clone();
    let typical = median_of(&mut magnitudes).unwrap_or(F::zero());
    let scale = medians.iter().fold(F::zero(), |m, x| m.max(x.abs()));
    let tolerance = F::from_f64_c(6.0) * typical.max(F::epsilon() * scale);
    // Estimate angular scatter on each side separately. An edge moving
    // a few columns can dominate a single window centered on the step.
    let scatter = compute_1d_median_filter(variances, 9);
    let weights = wall_weights(medians, &scatter, &slopes, patch_span, tolerance);
    if weights.iter().all(|&w| w == F::zero()) {
        return None;
    }

    let breaks: Vec<_> = deviations
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| (d > tolerance).then_some(i + 1))
        .collect();
    let mut local = vec![F::zero(); correction.len()];
    let mut widths = vec![usize::MAX; breaks.len()];
    for (i, pair) in breaks.windows(2).enumerate() {
        let (start, end) = (pair[0], pair[1]);
        if end - start <= patch_span / 2
            && returns_to_background(medians, &slopes, start, end, tolerance)
        {
            widths[i] = end - start;
        }
    }
    // Odd chains sharing an outer background alternate stripes and clean gaps;
    // any other multi-interval chain is ambiguous.
    let mut c_start = 0;
    while c_start < widths.len() {
        if widths[c_start] == usize::MAX {
            c_start += 1;
            continue;
        }
        let mut c_end = c_start + 1;
        while c_end < widths.len() && widths[c_end] < usize::MAX {
            c_end += 1;
        }
        let chain_len = c_end - c_start;
        if chain_len >= 3 {
            let outer_unambiguous = chain_len % 2 == 1
                && returns_to_background(
                    medians,
                    &slopes,
                    breaks[c_start],
                    breaks[c_end],
                    tolerance,
                );
            if outer_unambiguous {
                for k in (c_start + 1..c_end).step_by(2) {
                    widths[k] = usize::MAX;
                }
            } else {
                widths[c_start..c_end].fill(usize::MAX);
            }
        }
        c_start = c_end;
    }
    for (i, pair) in breaks.windows(2).enumerate() {
        // When a stripe matches the far side of the wall within tolerance,
        // only the shorter interval is unambiguous; ties are left untouched.
        let width = widths[i];
        if width >= widths[i + 1] || (i > 0 && width >= widths[i - 1]) {
            continue;
        }
        let (start, end) = (pair[0], pair[1]);
        let mut left = medians[start - 1];
        let mut right = medians[end];
        if (right - left).abs() <= tolerance {
            left = flank(medians[..start].iter().rev().copied(), tolerance);
            right = flank(medians[end..].iter().copied(), tolerance);
        }
        let flank_var = scatter[start - 1].max(scatter[end]);
        let two = F::from_f64_c(2.0);
        // Moving edges raise angular variance above the flanking scatter floor,
        // whereas static stripes do not.
        let mut supported = true;
        let mut keep_estimate = width > 1;
        for j in start..end {
            let target = (F::usize_as(end - j) * left + F::usize_as(j - start + 1) * right)
                / F::usize_as(width + 1);
            let delta = target - medians[j];
            let excess_var = (variances[j] - two * flank_var).max(F::zero());
            supported &= delta.abs() > tolerance && delta * delta > excess_var;
            keep_estimate &= (correction[j] - delta).abs() <= tolerance;
            local[j] = delta;
        }
        if !supported {
            local[start..end].fill(F::zero());
        } else if keep_estimate {
            local[start..end].copy_from_slice(&correction[start..end]);
        }
    }
    Some((weights, local))
}

/// Preserve the input near a wall except for supported departures.
#[cfg(test)]
fn protect_walls<F: Bm3dFloat>(
    correction: &mut [F],
    medians: &[F],
    variances: &[F],
    patch_span: usize,
) {
    if let Some((weights, local)) = wall_correction(correction, medians, variances, patch_span) {
        for ((value, weight), replacement) in correction.iter_mut().zip(weights).zip(local) {
            *value = (F::one() - weight) * *value + weight * replacement;
        }
    }
}

/// The horizontal multiscale pyramid, operating on data already in the domain
/// the model assumes (log-transformed, or whatever the caller vouched for
/// via [`MultiscaleConfig::log_domain_input`]) and already vertically binned
/// by [`multiscale_denoise_log_domain`].
fn multiscale_denoise_pyramid<F: Bm3dFloat>(
    sinogram: ArrayView2<F>,
    config: &MultiscaleConfig<F>,
    plans: &crate::pipeline::Bm3dPlans<F>,
) -> Result<Array2<F>, String> {
    let (rows, cols) = sinogram.dim();

    // === GLOBAL VARIANCE MAP & NOISE ESTIMATION (SCALE 0 TRUTH) ===
    let estimated_global = estimate_noise_sigma_robust(sinogram);

    let sigma_global = if config.bm3d_config.sigma_random > F::from_f64_c(1e-6) {
        config.bm3d_config.sigma_random
    } else {
        estimated_global
    };
    // Threshold: 2x Noise Variance.
    // Streaks are additive constants (Var(S+C) = Var(S)).
    let noise_var_threshold = (sigma_global * sigma_global) * F::from_f64_c(2.0);

    // Calculate Column Variance of the Input Sinogram
    let mut fine_col_medians = Vec::with_capacity(cols);
    let mut fine_col_vars = Vec::with_capacity(cols);
    let n_rows_f = F::from_f64_c(rows as f64);

    for c in 0..cols {
        let col = sinogram.column(c);

        // Median center
        let mut col_data: Vec<F> = col.to_vec();
        let mid = col_data.len() / 2;
        col_data.select_nth_unstable_by(mid, |a, b| {
            a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
        });
        let med = col_data[mid];

        // Variance (Robust AC Power)
        let mut sum_sq = F::zero();
        for &val in col {
            let diff = val - med;
            sum_sq += diff * diff;
        }
        let var = sum_sq / n_rows_f;
        fine_col_medians.push(med);
        fine_col_vars.push(var);
    }

    // Compute number of scales
    let num_scales = config
        .num_scales
        .unwrap_or_else(|| compute_num_scales(cols));

    // If K=0, just run single-scale BM3D
    if num_scales == 0 {
        return bm3d_ring_artifact_removal(sinogram, RingRemovalMode::Streak, &config.bm3d_config);
    }

    // Build horizontal pyramid (store originals at each scale)
    let mut pyramid_orig: Vec<Array2<F>> = Vec::with_capacity(num_scales + 1);
    pyramid_orig.push(sinogram.to_owned());

    for _ in 0..num_scales {
        let last = pyramid_orig.last().unwrap();
        let binned = bin_horizontal(last.view(), BINNING_FACTOR);
        pyramid_orig.push(binned);
    }

    // Prepare working pyramid (will be modified during processing)
    let mut pyramid_work: Vec<Array2<F>> = vec![Array2::zeros((0, 0)); num_scales + 1];
    pyramid_work[num_scales] = pyramid_orig[num_scales].clone();

    // Compute denoise sizes for PSD generation
    let denoise_sizes: Vec<usize> = pyramid_orig.iter().map(|arr| arr.ncols()).collect();

    // Horizontal noise power profile per scale (Mäkinen et al. equations 19
    // and 25). The coarsest level's noise is still horizontally white, so its
    // shape is flat; every finer level's noise has been through debinning and
    // carries the residual kernel's spectrum.
    let psd_shapes = generate_psd_shapes::<F>(&denoise_sizes);

    // Coarse-to-fine processing
    //
    // From paper (Mäkinen et al., Section 3.2):
    // Z*_k = Z_k - B_h^{-1}(Z_{k+1} - Ŷ_{k+1})
    //      = Z_k + B_h^{-1}(Ŷ_{k+1} - Z_{k+1})
    //      = Z_k + debinned_residual
    //
    // The residual (denoised - original) should be computed in ORIGINAL space
    // (where values are scaled by 2^k due to sum-convolution binning).
    // Normalization is ONLY applied immediately before/after BM3D call.
    let mut denoised: Option<Array2<F>> = None;

    let mut patch_span = config.bm3d_config.patch_size;
    for scale in (0..=num_scales).rev() {
        // Get working image at this scale (in original scaled space)
        let img = pyramid_work[scale].clone();

        // Compute normalization factor: 2^scale
        // Sum-convolution binning scales values by 2^k at scale k
        let norm_factor = F::from_f64_c(2.0f64.powi(scale as i32));

        // Check if image is large enough for BM3D
        if img.nrows() < config.bm3d_config.patch_size
            || img.ncols() < config.bm3d_config.patch_size
        {
            // Image too small for BM3D at this scale, skip
            // Pass through the image as-is (no denoising, but propagate to finer scale)
            if scale > 0 {
                // For skip path, residual captures accumulated changes from coarser scales
                let residual = &img - &pyramid_orig[scale];

                // Scale correction: residual is in 2^scale space, target is in 2^(scale-1) space
                let scale_correction = F::from_f64_c(BINNING_FACTOR as f64);
                let residual_corrected = residual.mapv(|x| x / scale_correction);

                // Debin residual to finer scale
                let target_width = pyramid_orig[scale - 1].ncols();
                let debinned_residual = debin_horizontal(
                    residual_corrected.view(),
                    target_width,
                    BINNING_FACTOR,
                    config.debin_iterations,
                );

                // Ensure dimensions match
                let target_rows = pyramid_orig[scale - 1].nrows();
                let mut adjusted_residual = Array2::zeros((target_rows, target_width));
                let copy_rows = debinned_residual.nrows().min(target_rows);
                let copy_cols = debinned_residual.ncols().min(target_width);
                adjusted_residual
                    .slice_mut(s![..copy_rows, ..copy_cols])
                    .assign(&debinned_residual.slice(s![..copy_rows, ..copy_cols]));

                // Add residual to finer scale's original (both now in same space)
                pyramid_work[scale - 1] = &pyramid_orig[scale - 1] + &adjusted_residual;
            }

            denoised = Some(img);
            continue;
        }

        patch_span = patch_span.max(config.bm3d_config.patch_size << scale);

        // Create per-scale BM3D config with appropriate threshold
        // Apply filter_strength multiplier for multi-scale processing
        // (num_scales=0 is handled by early return)
        let mut scale_config = config.bm3d_config.clone();
        scale_config.threshold = config.threshold * config.filter_strength;

        // Scale down search window for coarse levels
        // Scale it roughly by 2^scale, but keep a safety floor of 8.
        let scaled_window = (config.bm3d_config.search_window >> scale).max(8);
        scale_config.search_window = scaled_window;

        // === NORMALIZE only for BM3D call ===
        let img_normalized = img.mapv(|x| x / norm_factor);

        // === ADAPTIVE SIGMA ESTIMATION ===
        let estimated_sigma = estimate_noise_sigma_robust(img_normalized.view());

        let dust = F::from_f64_c(1.0e-9);
        if estimated_sigma > dust {
            scale_config.sigma_random = estimated_sigma;
        }

        // Denoise normalized image with this level's own noise spectrum,
        // split into overlapping segments so each is filtered at its own
        // noise amplitude (Section 3.3.3). The segment width floor is set by
        // the finest scale's search window, so coarse (narrow) levels fall
        // back to fewer segments or one.
        let den_normalized = bm3d_denoise_segmented(
            img_normalized.view(),
            &scale_config,
            plans,
            psd_shapes.get(scale).map(|p| p.view()),
            DENOISE_SEGMENTS,
            config.bm3d_config.search_window * MIN_DENOISE_SEGMENT_WIDTH_FACTOR,
        )?;

        // === DENORMALIZE immediately after BM3D ===
        let den = den_normalized.mapv(|x| x * norm_factor);

        if scale > 0 {
            // Compute residual: (denoised - original)

            let residual = &den - &pyramid_orig[scale];

            // === THE FINAL SHIELD: SALIENCY + SIRP ===
            let (res_rows, res_cols) = residual.dim();
            let n_rows_f = F::from_f64_c(res_rows as f64);
            let mut v_profile = Vec::with_capacity(res_cols);

            let bin_size = 1 << scale;

            for c in 0..res_cols {
                let col = residual.column(c);

                // 1. Calculate Vertical Median
                let mut col_data: Vec<F> = col.to_vec();
                let mid = col_data.len() / 2;
                col_data.select_nth_unstable_by(mid, |a, b| {
                    a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
                });
                let med = col_data[mid];
                let med_sq = med * med;

                // 2. Calculate Vertical AC Variance
                let mut sum_ac_sq = F::zero();
                for &val in col {
                    let ac = val - med;
                    sum_ac_sq += ac * ac;
                }
                let var_ac = sum_ac_sq / n_rows_f;

                // 3. Streak Score (Vertical Coherence)
                let mut score = if med_sq + var_ac > F::zero() {
                    med_sq / (med_sq + var_ac)
                } else {
                    F::zero()
                };

                let start_idx = c * bin_size;
                let end_idx = (start_idx + bin_size).min(cols);
                let mut max_fine_var = F::zero();
                for &val in &fine_col_vars[start_idx..end_idx] {
                    if val > max_fine_var {
                        max_fine_var = val;
                    }
                }

                if max_fine_var > noise_var_threshold {
                    score = F::zero();
                }

                // Gate (Score^8)
                let s2 = score * score;
                let s4 = s2 * s2;
                let gate = s4 * s4;
                v_profile.push(med * gate);
            }

            // 4. SIRP: Horizontal Spike Isolation (201 pixel window)
            // This kills the sinogram DC "hump".
            let smooth_hump = compute_1d_median_filter(&v_profile, PROFILE_WINDOW);
            let mut spiky_profile = Array2::<F>::zeros((res_rows, res_cols));
            for c in 0..res_cols {
                let spike = v_profile[c] - smooth_hump[c];
                for r in 0..res_rows {
                    spiky_profile[[r, c]] = spike;
                }
            }

            let residual_filtered = spiky_profile;

            // Scale correction and debinning
            let scale_correction = F::from_f64_c(BINNING_FACTOR as f64);
            let residual_corrected = residual_filtered.mapv(|x| x / scale_correction);

            let target_width = pyramid_orig[scale - 1].ncols();
            let debinned_residual = debin_horizontal(
                residual_corrected.view(),
                target_width,
                BINNING_FACTOR,
                config.debin_iterations,
            );

            let target_rows = pyramid_orig[scale - 1].nrows();
            let mut adjusted_residual = Array2::zeros((target_rows, target_width));
            let copy_rows = debinned_residual.nrows().min(target_rows);
            let copy_cols = debinned_residual.ncols().min(target_width);
            adjusted_residual
                .slice_mut(s![..copy_rows, ..copy_cols])
                .assign(&debinned_residual.slice(s![..copy_rows, ..copy_cols]));

            pyramid_work[scale - 1] = &pyramid_orig[scale - 1] + &adjusted_residual;
        }

        denoised = Some(den);
    }

    let final_denoised = denoised.ok_or("No scales processed")?;

    // === FINAL TOTAL PROTECTION ===
    // The total change MUST be a 1D vertical streak profile.
    let total_diff = &final_denoised - &sinogram;
    let mut total_profile = Vec::with_capacity(cols);

    for c in 0..cols {
        let mut col_data: Vec<F> = total_diff.column(c).to_vec();
        let mid = col_data.len() / 2;
        col_data.select_nth_unstable_by(mid, |a, b| {
            a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
        });
        total_profile.push(col_data[mid]);
    }

    // SIRP on the final profile: kill any residual sinogram "hump"
    let final_hump = compute_1d_median_filter(&total_profile, PROFILE_WINDOW);

    let mut diff_profile: Vec<F> = total_profile
        .iter()
        .zip(final_hump)
        .map(|(&total, hump)| total - hump)
        .collect();
    // Attenuate detected wall leaks before checking for broad runs so an edge
    // spike cannot cancel valid streak corrections in an adjacent interior.
    let wall_terms = wall_correction(&diff_profile, &fine_col_medians, &fine_col_vars, patch_span);
    if let Some((weights, _)) = &wall_terms {
        for (value, &weight) in diff_profile.iter_mut().zip(weights) {
            *value *= F::one() - weight;
        }
    }
    // Broad, high-amplitude runs come from residual object structure rather than streaks.
    let quiet = sigma_global * F::from_f64_c(0.5);
    let peak = sigma_global * F::from_f64_c(8.0);
    for run in diff_profile.split_mut(|v| v.abs() <= quiet) {
        if run.len() > 20 && run.iter().any(|v| v.abs() > peak) {
            run.fill(F::zero());
        }
    }
    if let Some((weights, local)) = wall_terms {
        for ((value, weight), replacement) in diff_profile.iter_mut().zip(weights).zip(local) {
            *value += weight * replacement;
        }
    }

    let mut final_output = sinogram.to_owned();

    for c in 0..cols {
        let streak_val = diff_profile[c];
        for r in 0..rows {
            final_output[[r, c]] += streak_val;
        }
    }

    Ok(final_output)
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    // Helper: Simple LCG for deterministic test data
    struct SimpleLcg {
        state: u64,
    }

    impl SimpleLcg {
        fn new(seed: u64) -> Self {
            Self { state: seed }
        }

        fn next_u64(&mut self) -> u64 {
            self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1);
            self.state
        }

        fn next_f32(&mut self) -> f32 {
            let u = self.next_u64();
            (u >> 40) as f32 / (1u64 << 24) as f32
        }
    }

    fn random_matrix(rows: usize, cols: usize, seed: u64) -> Array2<f32> {
        let mut rng = SimpleLcg::new(seed);
        Array2::from_shape_fn((rows, cols), |_| rng.next_f32())
    }

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() < eps
    }

    // ==================== Scale Computation Tests ====================

    #[test]
    fn test_compute_num_scales_small() {
        // Width <= 40 should give K=0
        assert_eq!(compute_num_scales(40), 0);
        assert_eq!(compute_num_scales(30), 0);
        assert_eq!(compute_num_scales(1), 0);
    }

    #[test]
    fn test_compute_num_scales_medium() {
        // Width 80: floor(log2(80/40)) = floor(log2(2)) = 1
        assert_eq!(compute_num_scales(80), 1);
        // Width 160: floor(log2(160/40)) = floor(log2(4)) = 2
        assert_eq!(compute_num_scales(160), 2);
    }

    #[test]
    fn test_compute_num_scales_large() {
        // Width 640: floor(log2(640/40)) = 4, but capped at 3
        assert_eq!(compute_num_scales(640), 3);
        // Width 1280: floor(log2(1280/40)) = 5, but capped at 3
        assert_eq!(compute_num_scales(1280), 3);
    }

    // ==================== Binning Tests ====================

    #[test]
    fn test_binning_reduces_width() {
        let arr = random_matrix(32, 100, 12345);
        let binned = bin_horizontal(arr.view(), 2);

        // Width should be approximately halved
        assert!(binned.ncols() <= 51); // 100/2 + 1 for padding edge cases
        assert!(binned.ncols() >= 49);
        assert_eq!(binned.nrows(), 32); // Rows unchanged
    }

    #[test]
    fn test_binning_factor_1_identity() {
        let arr = random_matrix(32, 64, 11111);
        let binned = bin_horizontal(arr.view(), 1);

        assert_eq!(binned.dim(), arr.dim());
        for (a, b) in arr.iter().zip(binned.iter()) {
            assert!(approx_eq(*a, *b, 1e-6));
        }
    }

    #[test]
    fn test_binning_preserves_sum_approximately() {
        // Binning uses sum-convolution, so total sum should be roughly preserved
        // (modulo boundary effects)
        let arr = random_matrix(16, 64, 22222);
        let sum_orig: f32 = arr.iter().sum();

        let binned = bin_horizontal(arr.view(), 2);
        let sum_binned: f32 = binned.iter().sum();

        // Sum should be in same order of magnitude
        // (not exactly equal due to boundary handling)
        assert!(
            (sum_binned - sum_orig).abs() < sum_orig * 0.5,
            "Sum changed too much: {} vs {}",
            sum_binned,
            sum_orig
        );
    }

    // ==================== Debinning Tests ====================

    #[test]
    fn test_debin_restores_width() {
        let original = random_matrix(32, 100, 33333);
        let binned = bin_horizontal(original.view(), 2);

        let debinned = debin_horizontal(binned.view(), 100, 2, 30);

        assert_eq!(debinned.dim(), (32, 100));
    }

    #[test]
    fn test_bin_debin_approximate_recovery() {
        // Binning followed by debinning should approximately recover original
        let original = random_matrix(16, 64, 44444);
        let binned = bin_horizontal(original.view(), 2);
        let debinned = debin_horizontal(binned.view(), 64, 2, 30);

        // Compute mean absolute error
        let mae: f32 = original
            .iter()
            .zip(debinned.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / (original.len() as f32);

        // Should be reasonably close (within 50% of mean value)
        let mean_val: f32 = original.iter().sum::<f32>() / (original.len() as f32);
        assert!(
            mae < mean_val * 0.5,
            "MAE {} too large relative to mean {}",
            mae,
            mean_val
        );
    }

    #[test]
    fn test_debin_factor_1_identity() {
        let arr = random_matrix(16, 32, 55555);
        let debinned = debin_horizontal(arr.view(), 32, 1, 30);

        assert_eq!(debinned.dim(), arr.dim());
    }

    // ==================== PSD Shape Tests ====================

    #[test]
    fn test_psd_shapes_count() {
        let sizes = vec![256, 128, 64, 32];
        let shapes = generate_psd_shapes::<f32>(&sizes);

        assert_eq!(shapes.len(), 4);
    }

    #[test]
    fn test_psd_shapes_sizes() {
        let sizes = vec![256, 128, 64, 32];
        let shapes = generate_psd_shapes::<f32>(&sizes);

        for (i, shape) in shapes.iter().enumerate() {
            assert_eq!(shape.len(), sizes[i], "Shape {} has wrong size", i);
        }
    }

    #[test]
    fn test_psd_coarsest_flat() {
        // Coarsest scale should have flat (constant) PSD
        let sizes = vec![128, 64, 32];
        let shapes = generate_psd_shapes::<f32>(&sizes);

        let coarsest = &shapes[shapes.len() - 1];
        let first_val = coarsest[0];

        for &val in coarsest.iter() {
            assert!(
                approx_eq(val, first_val, 1e-6),
                "Coarsest PSD should be flat"
            );
        }
    }

    #[test]
    fn test_psd_all_non_negative() {
        let sizes = vec![256, 128, 64];
        let shapes = generate_psd_shapes::<f32>(&sizes);

        for (i, shape) in shapes.iter().enumerate() {
            for &val in shape.iter() {
                assert!(val >= 0.0, "PSD shape {} has negative value", i);
            }
        }
    }

    // ==================== Config Tests ====================

    #[test]
    fn test_default_config() {
        let config: MultiscaleConfig<f32> = MultiscaleConfig::default();

        assert!(config.num_scales.is_none());
        assert!(approx_eq(config.filter_strength, 1.0, 1e-6));
        assert!(approx_eq(config.threshold, 3.5, 1e-6));
        assert_eq!(config.debin_iterations, 30);
    }

    #[test]
    fn test_config_validation_valid() {
        let config: MultiscaleConfig<f32> = MultiscaleConfig::default();
        assert!(config.validate().is_ok());
    }

    #[test]
    fn test_config_validation_invalid_filter_strength() {
        let config: MultiscaleConfig<f32> = MultiscaleConfig {
            filter_strength: 0.0,
            ..MultiscaleConfig::default()
        };
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_config_validation_invalid_debin_iterations() {
        let config: MultiscaleConfig<f32> = MultiscaleConfig {
            debin_iterations: 0,
            ..MultiscaleConfig::default()
        };
        assert!(config.validate().is_err());
    }

    // ==================== Smoke Tests ====================

    #[test]
    fn test_multiscale_smoke_small() {
        // Small image that will use single-scale (K=0)
        let image = random_matrix(32, 32, 66666);
        let config = MultiscaleConfig::default();

        let result = multiscale_bm3d_streak_removal(image.view(), &config);

        assert!(result.is_ok());
        let output = result.unwrap();
        assert_eq!(output.dim(), image.dim());
        assert!(output.iter().all(|&x| x.is_finite()));
    }

    #[test]
    fn test_multiscale_smoke_medium() {
        // Medium image with K > 0
        let image = random_matrix(64, 128, 77777);
        let config = MultiscaleConfig::default();

        let result = multiscale_bm3d_streak_removal(image.view(), &config);

        assert!(result.is_ok());
        let output = result.unwrap();
        assert_eq!(output.dim(), image.dim());
        assert!(output.iter().all(|&x| x.is_finite()));
    }

    /// Non-positive input contract: a constant non-positive input passes
    /// through unchanged, while a varying input with no positive values must
    /// fail.
    #[test]
    fn non_positive_input_blank_passes_varying_errors() {
        let cfg = MultiscaleConfig::<f32>::default();

        let blank = Array2::<f32>::zeros((64, 128));
        let out = multiscale_bm3d_streak_removal(blank.view(), &cfg).unwrap();
        assert_eq!(out, blank, "a blank slice must pass through unchanged");

        // Varying but nowhere positive: the shape of accidentally pre-logged
        // transmission data (ln of (0,1) data is negative everywhere).
        let logged_by_mistake = random_matrix(64, 128, 777).mapv(|v| (v * 0.5 + 0.25).ln());
        assert!(logged_by_mistake.iter().all(|&v| v <= 0.0));
        let err = multiscale_bm3d_streak_removal(logged_by_mistake.view(), &cfg)
            .expect_err("varying non-positive input must be rejected");
        assert!(
            err.contains("log_domain_input"),
            "the error must name the opt-in flag, got: {err}"
        );

        // And the same data processes fine when the caller declares its domain.
        let flagged = MultiscaleConfig::<f32> {
            log_domain_input: true,
            ..MultiscaleConfig::default()
        };
        multiscale_bm3d_streak_removal(logged_by_mistake.view(), &flagged)
            .expect("declared log-domain input must be accepted");
    }

    /// The log/exp shell is exactly a change of domain: feeding the entry
    /// linear data must equal feeding it pre-logged data with
    /// `log_domain_input = true` and exponentiating the result.
    #[test]
    fn log_domain_flag_is_a_pure_change_of_domain() {
        let image = random_matrix(48, 200, 31415).mapv(|v| v + 0.05); // strictly positive
        let default_cfg = MultiscaleConfig::<f32>::default();
        let flagged_cfg = MultiscaleConfig::<f32> {
            log_domain_input: true,
            ..MultiscaleConfig::default()
        };

        let via_default = multiscale_bm3d_streak_removal(image.view(), &default_cfg).unwrap();

        let logged = image.mapv(f32::ln);
        let via_flag = multiscale_bm3d_streak_removal(logged.view(), &flagged_cfg)
            .unwrap()
            .mapv(f32::exp);

        for (a, b) in via_default.iter().zip(via_flag.iter()) {
            assert!(
                approx_eq(*a, *b, 1e-4),
                "log wrapper is not a pure change of domain: {} vs {}",
                a,
                b
            );
        }
    }

    /// Apply the same log/exp shell the multiscale entry uses, so the K=0
    /// equivalence tests compare like with like: multiscale at K=0 is
    /// single-scale streak removal *in the log domain*.
    fn single_scale_in_log_domain(image: &Array2<f32>, config: &Bm3dConfig<f32>) -> Array2<f32> {
        let floor = image
            .iter()
            .copied()
            .filter(|&v| v > 0.0)
            .fold(f32::INFINITY, f32::min);
        let logged = image.mapv(|v| if v > 0.0 { v.ln() } else { floor.ln() });
        let denoised =
            bm3d_ring_artifact_removal(logged.view(), RingRemovalMode::Streak, config).unwrap();
        denoised.mapv(f32::exp)
    }

    #[test]
    fn test_k0_equals_single_scale() {
        // For small images (K=0), multiscale reduces to single-scale streak
        // removal applied in the log domain (the multiscale entry logs its
        // input; see MultiscaleConfig::log_domain_input).
        let image = random_matrix(32, 32, 88888);
        let config = MultiscaleConfig::default();

        let multiscale_result = multiscale_bm3d_streak_removal(image.view(), &config).unwrap();
        let single_result = single_scale_in_log_domain(&image, &config.bm3d_config);

        for (a, b) in multiscale_result.iter().zip(single_result.iter()) {
            assert!(
                approx_eq(*a, *b, 1e-5),
                "K=0 results differ: {} vs {}",
                a,
                b
            );
        }
    }

    #[test]
    fn test_multiscale_differs_from_single() {
        // For larger images, multiscale should differ from single-scale
        let image = random_matrix(64, 256, 99999);

        let single_config = Bm3dConfig {
            threshold: 3.5, // Match multiscale default
            ..Bm3dConfig::default()
        };

        let single_result =
            bm3d_ring_artifact_removal(image.view(), RingRemovalMode::Streak, &single_config)
                .unwrap();

        let multi_config = MultiscaleConfig::default();
        let multi_result = multiscale_bm3d_streak_removal(image.view(), &multi_config).unwrap();

        // Results should differ
        let diff: f32 = single_result
            .iter()
            .zip(multi_result.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();

        assert!(
            diff > 0.01,
            "Multiscale should produce different results than single-scale"
        );
    }

    #[test]
    fn a_ramp_alone_does_not_suppress_broad_corrections() {
        let medians: Vec<_> = (0..256).map(|x| 0.003 * x as f64).collect();
        let mut correction = [0.0; 256];
        correction[40..100].fill(-0.03);
        let original = correction;
        protect_walls(&mut correction, &medians, &[0.0; 256], 64);
        assert_eq!(correction, original);
    }

    #[test]
    fn a_noisy_gap_is_not_a_sloping_stripe() {
        let mut medians = [0.0_f64; 64];
        medians[..24].fill(-0.05);
        medians[24] = -0.004;
        medians[27] = 0.004;
        medians[28..36].fill(-0.035);
        assert!(!returns_to_background(&medians, &[0.0; 63], 24, 28, 0.009));
    }

    #[test]
    fn stripe_matching_the_step_is_symmetric() {
        let mut medians = [0.0_f64; 512];
        medians[256..].fill(1.0);
        medians[252] = 1.0;
        for stripe in [252, 259] {
            let mut correction = [0.1; 512];
            protect_walls(&mut correction, &medians, &[0.0; 512], 64);
            assert_eq!(correction[stripe], -1.0);
            correction[stripe] = 0.0;
            assert_eq!(correction[245..267], [0.0; 22]);
            medians.reverse();
        }
    }

    #[test]
    fn stripe_correction_follows_the_slope_without_moving_neighbors() {
        let mut medians: Vec<_> = (0..256)
            .map(|x| 0.003 * x as f64 + if x >= 128 { 0.3 } else { 0.0 })
            .collect();
        for value in &mut medians[140..148] {
            *value -= 0.05;
        }
        let mut correction = [0.1; 256];
        protect_walls(&mut correction, &medians, &[0.0; 256], 64);
        for (i, value) in correction.iter().enumerate().take(160).skip(96) {
            let expected = if (140..148).contains(&i) { 0.05 } else { 0.0 };
            assert!((value - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn ambiguous_layer_and_moving_wall_are_preserved() {
        let mut medians = [0.0_f64; 256];
        medians[3..6].fill(-0.6);
        medians[6..86].fill(-0.2);
        medians[86..89].fill(-0.6);
        let mut variances = [0.0001; 256];
        variances[85..88].fill(0.02);
        let mut correction = [0.1; 256];
        protect_walls(&mut correction, &medians, &variances, 64);
        assert_eq!(correction[..16], [0.0; 16]);
        assert_eq!(correction[80..96], [0.0; 16]);
    }

    #[test]
    fn stripe_cannot_pull_the_wall_into_the_background() {
        let mut medians = [0.0_f32; 256];
        medians[128..].fill(1.0);
        medians[129] = 0.75;
        let mut correction = [0.1; 256];
        protect_walls(&mut correction, &medians, &[0.0; 256], 64);
        assert_eq!(correction[127..131], [0.0, 0.0, 0.25, 0.0]);
        medians[129] = 1.0;
        medians[125] = 1.5;
        correction.fill(0.1);
        protect_walls(&mut correction, &medians, &[0.0; 256], 64);
        assert_eq!(correction[125..129], [-1.5, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn wall_protection_requires_a_persistent_step() {
        let mut flat = [0.0_f64; 256];
        flat[110..140].fill(0.04);
        let mut wide = [0.0; 256];
        wide[110..140].fill(-0.04);
        let original = wide;
        protect_walls(&mut wide, &flat, &[0.0001; 256], 64);
        assert_eq!(wide, original);

        let mut medians = [0.0_f64; 128];
        let mut correction = [0.1; 128];
        medians[24..28].fill(0.5);
        protect_walls(&mut correction, &medians, &[0.0; 128], 32);
        assert_eq!(correction, [0.1; 128]);

        medians[64..].fill(1.0);
        medians[72..76].fill(0.8);
        medians[66] = 1.25;
        medians[78] = 0.5;
        let mut variances = [0.0; 128];
        variances[78] = 1.0;
        protect_walls(&mut correction, &medians, &variances, 32);
        assert_eq!(correction[63..66], [0.0; 3]);
        assert_eq!(correction[66], -0.25);
        assert!((correction[73] - 0.2).abs() < 1e-12);
        assert_eq!(correction[78], 0.0);
        assert_eq!(correction[24], 0.1);
    }

    #[test]
    fn clean_gap_between_matching_or_unequal_stripes_is_not_filled() {
        for second_stripe in [-0.035_f64, -0.060_f64] {
            let mut base = [0.0_f64; 256];
            base[..128].fill(0.2);
            base[140..144].fill(-0.035);
            base[146..150].fill(second_stripe);

            for reverse in [false, true] {
                let mut medians = base;
                if reverse {
                    medians.reverse();
                }
                let mut correction = [0.01_f64; 256];
                protect_walls(&mut correction, &medians, &[0.0001; 256], 64);
                if reverse {
                    correction.reverse();
                }
                for &v in &correction[128..140] {
                    assert_eq!(v, 0.0);
                }
                for &v in &correction[140..144] {
                    assert!((v - 0.035).abs() < 1e-12, "first stripe: {v}");
                }
                for &v in &correction[144..146] {
                    assert_eq!(v, 0.0, "clean gap between stripes must stay zero");
                }
                for &v in &correction[146..150] {
                    assert!((v + second_stripe).abs() < 1e-12, "second stripe: {v}");
                }
            }
        }
    }

    #[test]
    fn ambiguous_four_interval_chain_crossing_wall_is_left_alone() {
        let mut medians = [0.0_f64; 256];
        medians[128..132].fill(1.0);
        medians[132..134].fill(0.0);
        medians[134..138].fill(1.0);
        medians[138..140].fill(0.0);
        medians[140..].fill(1.0);

        for reverse in [false, true] {
            let mut m = medians;
            if reverse {
                m.reverse();
            }
            let mut correction = [0.1_f64; 256];
            protect_walls(&mut correction, &m, &[0.0001; 256], 64);
            if reverse {
                correction.reverse();
            }
            assert_eq!(correction[124..144], [0.0; 20]);
        }
    }

    #[test]
    fn weak_static_stripe_below_binned_row_scatter_is_corrected_near_wall() {
        let mut medians = [0.0_f64; 256];
        medians[..128].fill(0.05);
        medians[138..140].fill(-0.01);
        let mut variances = [1.8e-4_f64; 256];
        // Moving feature at 150..152 has elevated angular variance and must stay untouched.
        medians[150..152].fill(-0.04);
        variances[150..152].fill(0.01);

        let mut correction = [0.005_f64; 256];
        protect_walls(&mut correction, &medians, &variances, 64);
        assert_eq!(correction[127..138], [0.0; 11]);
        for &v in &correction[138..140] {
            assert!((v - 0.01).abs() < 1e-12, "weak static stripe: {v}");
        }
        assert_eq!(correction[150..152], [0.0; 2]);
    }

    // ==================== Wide Streak Test ====================

    #[test]
    fn test_multiscale_handles_wide_streak() {
        // Create image with wide streak (width 4, feasible for multiscale removal)
        let mut image = Array2::from_elem((64, 256), 0.5f32);
        for r in 0..64 {
            for c in 60..64 {
                image[[r, c]] = 0.9;
            }
        }

        let config = MultiscaleConfig {
            bm3d_config: Bm3dConfig {
                sigma_random: 0.5,
                ..Bm3dConfig::default()
            },
            ..MultiscaleConfig::default()
        };
        let result = multiscale_bm3d_streak_removal(image.view(), &config);

        assert!(result.is_ok());
        let output = result.unwrap();

        // Compute column variance - should be reduced
        let col_means: Vec<f32> = (0..256)
            .map(|c| {
                let sum: f32 = (0..64).map(|r| output[[r, c]]).sum();
                sum / 64.0
            })
            .collect();

        let overall_mean: f32 = col_means.iter().sum::<f32>() / 256.0;
        let col_variance: f32 = col_means
            .iter()
            .map(|m| (m - overall_mean).powi(2))
            .sum::<f32>()
            / 256.0;

        // Original column variance
        let orig_col_means: Vec<f32> = (0..256)
            .map(|c| {
                let sum: f32 = (0..64).map(|r| image[[r, c]]).sum();
                sum / 64.0
            })
            .collect();
        let orig_overall_mean: f32 = orig_col_means.iter().sum::<f32>() / 256.0;
        let orig_col_variance: f32 = orig_col_means
            .iter()
            .map(|m| (m - orig_overall_mean).powi(2))
            .sum::<f32>()
            / 256.0;

        // Multiscale should reduce column variance from wide streak
        assert!(
            col_variance < orig_col_variance,
            "Multiscale should reduce wide streak variance: {} >= {}",
            col_variance,
            orig_col_variance
        );
    }

    // ==================== f64 Tests ====================

    #[test]
    fn test_multiscale_f64() {
        let image = Array2::from_shape_fn((32, 128), |(r, c)| (r * 128 + c) as f64 / 4096.0);
        let config: MultiscaleConfig<f64> = MultiscaleConfig::default();

        let result = multiscale_bm3d_streak_removal(image.view(), &config);

        assert!(result.is_ok());
        let output = result.unwrap();
        assert_eq!(output.dim(), image.dim());
        assert!(output.iter().all(|&x| x.is_finite()));
    }

    // ==================== Override Scale Count ====================

    #[test]
    fn test_override_num_scales() {
        let image = random_matrix(64, 256, 10101);

        // Force K=1
        let config = MultiscaleConfig {
            num_scales: Some(1),
            ..MultiscaleConfig::default()
        };

        let result = multiscale_bm3d_streak_removal(image.view(), &config);

        assert!(result.is_ok());
    }

    #[test]
    fn test_force_k0() {
        // Force K=0 on large image
        let image = random_matrix(64, 256, 20202);

        let config = MultiscaleConfig {
            num_scales: Some(0),
            ..MultiscaleConfig::default()
        };

        let multi_result = multiscale_bm3d_streak_removal(image.view(), &config).unwrap();
        let single_result = single_scale_in_log_domain(&image, &config.bm3d_config);

        // Should be identical when forcing K=0 (both in the log domain)
        for (a, b) in multi_result.iter().zip(single_result.iter()) {
            assert!(approx_eq(*a, *b, 1e-5), "Forced K=0 differs from single");
        }
    }

    /// Sinogram-like image: near-flat air either side, sample band with
    /// per-column gain jitter (the streaks) and row variation. The air carries
    /// the same per-column gain, so its values are tiny.
    fn flat_air_streaked(rows: usize, cols: usize, air: usize) -> Array2<f32> {
        let mut rng = SimpleLcg::new(9);
        let jitter: Vec<f32> = (0..cols).map(|_| (rng.next_f32() - 0.5) * 0.04).collect();
        Array2::from_shape_fn((rows, cols), |(r, c)| {
            if c < air || c >= cols - air {
                1.0e-8 * (1.0 + jitter[c])
            } else {
                let row_term = 1.0 + 0.1 * (r as f32 / rows as f32);
                0.5 * row_term * (1.0 + jitter[c])
            }
        })
    }

    /// `bin_vertical_mean` must average exactly, including the ragged last
    /// bin when the row count does not divide by the factor.
    #[test]
    fn vertical_binning_averages_exactly() {
        // 7 rows, factor 3: bins of 3, 3, and a ragged 1.
        let img = Array2::from_shape_fn((7, 4), |(r, c)| (r * 10 + c) as f32);
        let binned = bin_vertical_mean(img.view(), 3);
        assert_eq!(binned.dim(), (3, 4));
        for c in 0..4 {
            let c_f = c as f32;
            assert!(approx_eq(binned[[0, c]], 10.0 + c_f, 1e-6)); // rows 0,1,2
            assert!(approx_eq(binned[[1, c]], 40.0 + c_f, 1e-6)); // rows 3,4,5
            assert!(approx_eq(binned[[2, c]], 60.0 + c_f, 1e-6)); // row 6 alone
        }
        // Factor 1 is the identity.
        let same = bin_vertical_mean(img.view(), 1);
        assert_eq!(same, img);
    }

    /// The vertically binned path (inputs taller than VERTICAL_BIN_TARGET_ROWS)
    /// must still act on the streak, and its whole correction must be a
    /// per-column offset: the fine vertical detail of the input is preserved
    /// exactly, which is the paper's B_v^-1 restoration property.
    /// When a level is too narrow to fit two segments of the minimum width,
    /// the segmented call must be exactly the plain call — bit for bit.
    #[test]
    fn segmented_call_falls_back_to_plain_below_minimum_width() {
        let image = random_matrix(48, 90, 4242).mapv(|v| v + 0.05);
        let config = Bm3dConfig::<f32>::default();
        let plans = crate::pipeline::Bm3dPlans::new(config.patch_size, config.max_matches);

        // min width 96 > 90 cols: no segmentation possible.
        let segmented = bm3d_denoise_segmented(image.view(), &config, &plans, None, 8, 96).unwrap();
        let plain = crate::orchestration::bm3d_ring_artifact_removal_with_psd(
            image.view(),
            RingRemovalMode::Streak,
            &config,
            &plans,
            None,
        )
        .unwrap();
        assert_eq!(
            segmented, plain,
            "narrow-level fallback must be identical to the unsegmented call"
        );
    }

    /// Streaked phantom with a smooth air-to-object transition, the shape of
    /// real sinograms.
    fn tapered_streaked(rows: usize, cols: usize, air: usize, taper: usize) -> Array2<f32> {
        let mut rng = SimpleLcg::new(9);
        let jitter: Vec<f32> = (0..cols).map(|_| (rng.next_f32() - 0.5) * 0.04).collect();
        Array2::from_shape_fn((rows, cols), |(r, c)| {
            let envelope = if c + taper < air || c >= cols - air + taper {
                0.0
            } else if c < air {
                let x = (c + taper - air) as f32 / taper as f32;
                0.5 * (1.0 - (std::f32::consts::PI * x).cos())
            } else if c + air + taper >= cols + taper && c + air >= cols {
                0.0
            } else if c + air + taper >= cols {
                let x = (c + air + taper - cols) as f32 / taper as f32;
                0.5 * (1.0 + (std::f32::consts::PI * x).cos())
            } else {
                1.0
            };
            let row_term = 1.0 + 0.1 * (r as f32 / rows as f32);
            (1.0e-8 + envelope * 0.5 * row_term) * (1.0 + jitter[c])
        })
    }

    #[test]
    fn tall_input_binned_path_corrects_streaks_and_preserves_rows() {
        let rows = VERTICAL_BIN_TARGET_ROWS * 2; // guarantees factor >= 2
        let img = tapered_streaked(rows, 200, 60, 30);
        let cfg = MultiscaleConfig::<f32> {
            num_scales: Some(2),
            ..Default::default()
        };
        let out = multiscale_bm3d_streak_removal(img.view(), &cfg).unwrap();

        // Acts on the streak at all.
        let max_change = img
            .iter()
            .zip(out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_change > 1.0e-4,
            "binned path returned its input unchanged: max|change| = {max_change}"
        );

        for c in [70usize, 100, 130] {
            let mut deviation = 0.0f32;
            let mut mean = 0.0f32;
            for r in 0..rows {
                mean += (out[[r, c]] / img[[r, c]]).ln();
            }
            mean /= rows as f32;
            for r in 0..rows {
                deviation = deviation.max(((out[[r, c]] / img[[r, c]]).ln() - mean).abs());
            }
            assert!(
                deviation < 1.0e-3,
                "column {c}: correction is not a per-column offset (max dev {deviation})"
            );
        }
    }

    /// On an image whose quietest patches are numerically flat air, the auto
    /// noise estimate must not report float quantization residue as the
    /// noise floor.
    #[test]
    fn auto_sigma_skips_numerically_silent_patches() {
        let img = flat_air_streaked(128, 256, 80);
        let sigma = estimate_noise_sigma_robust(img.view());
        let lo = img.iter().cloned().fold(f32::INFINITY, f32::min);
        let hi = img.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            f64::from(sigma) > 1.0e-6 * f64::from(hi - lo),
            "estimate is quantization residue, not a noise floor: {sigma}"
        );
    }

    /// The automatic sigma must land near the streak amplitude actually
    /// present.
    #[test]
    fn auto_sigma_tracks_the_streak_amplitude() {
        let (rows, cols) = (128usize, 256usize);
        let amplitude = 0.05f32;
        let mut img = Array2::<f32>::zeros((rows, cols));
        for c in 0..cols {
            // Deterministic alternating per-column offset: vertically constant,
            // horizontally white, which is the paper's basic streak model.
            let offset = if c % 2 == 0 { amplitude } else { -amplitude };
            for r in 0..rows {
                // A smooth object so the estimator has signal to reject.
                let object = 0.5 + 0.2 * ((r as f32) / (rows as f32)).sin();
                img[[r, c]] = object + offset;
            }
        }

        let sigma = f64::from(estimate_noise_sigma_robust(img.view()));
        let truth = f64::from(amplitude);
        assert!(
            sigma > truth / 3.0 && sigma < truth * 3.0,
            "auto sigma {sigma:.3e} is not within 3x of the streak amplitude {truth:.3e}"
        );
    }

    /// Air must not set the noise level: the streak is identically zero
    /// where there is no signal, so an empty margin carries no information
    /// about its amplitude.
    #[test]
    fn auto_sigma_ignores_empty_margins() {
        let (rows, cols, margin) = (128usize, 256usize, 80usize);
        let amplitude = 0.05f32;
        let mut with_air = Array2::<f32>::zeros((rows, cols));
        // Tiny-but-nonzero air, as a real detector and every simulated phantom
        // produce.
        for c in 0..cols {
            for r in 0..rows {
                with_air[[r, c]] = 1.0e-8 + 1.0e-9 * ((r + c) % 3) as f32;
            }
        }
        for c in margin..(cols - margin) {
            let offset = if c % 2 == 0 { amplitude } else { -amplitude };
            for r in 0..rows {
                with_air[[r, c]] = 0.5 + offset;
            }
        }

        let sigma = f64::from(estimate_noise_sigma_robust(with_air.view()));
        let truth = f64::from(amplitude);
        assert!(
            sigma > truth / 3.0,
            "empty margins dragged the estimate to {sigma:.3e}, far under the \
             streak amplitude {truth:.3e} present in the object"
        );
    }

    /// End-to-end: multiscale with automatic sigma must measurably act on a
    /// flat-background streaked sinogram.
    #[test]
    fn multiscale_auto_acts_on_flat_background() {
        let img = flat_air_streaked(96, 200, 60);
        let mut cfg = MultiscaleConfig::<f32> {
            num_scales: Some(2),
            ..Default::default()
        };
        cfg.bm3d_config.sigma_random = 0.0; // auto-estimate

        let out = multiscale_bm3d_streak_removal(img.view(), &cfg).unwrap();

        let max_change = img
            .iter()
            .zip(out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_change > 1.0e-4,
            "multiscale auto returned its input unchanged: max|change| = {max_change}"
        );
    }

    /// An entirely flat input has nothing to denoise: the pipeline stays a
    /// no-op.
    #[test]
    fn fully_flat_input_stays_a_noop() {
        let img = Array2::<f32>::from_elem((96, 200), 0.75);
        let sigma = estimate_noise_sigma_robust(img.view());
        assert!(
            f64::from(sigma) < 1.0e-9,
            "flat input produced a nonzero noise floor: {sigma}"
        );
    }
}

// =============================================================================
// Helper Functions: Kernel Computation
// =============================================================================

/// Compute the residual kernel (noise transfer function) dynamically.
/// Corresponds to the impulse response of (I - B_h^{-1} * B_h).
///
/// `shift`: 0 or 1, to shift the impulse position.
/// Compute the residual kernel (noise transfer function) dynamically.
/// Corresponds to the impulse response of (I - B_h^{-1} * B_h).
/// Returns average of shift=0 and shift=1 to account for shift-variance.
pub fn compute_residual_kernel<F: Bm3dFloat>() -> Vec<f64> {
    let kernel0 = compute_residual_kernel_shift::<F>(0);
    let kernel1 = compute_residual_kernel_shift::<F>(1);

    kernel0
        .iter()
        .zip(kernel1.iter())
        .map(|(a, b)| (a + b) / 2.0)
        .collect()
}

fn compute_residual_kernel_shift<F: Bm3dFloat>(shift: usize) -> Vec<f64> {
    let factor = BINNING_FACTOR; // 2
    let iterations = DEFAULT_DEBIN_ITERATIONS; // 30

    let width = 512;
    let center = width / 2 + shift;

    // Create unit impulse
    let mut impulse = Array2::<F>::zeros((1, width));
    impulse[[0, center]] = F::one();

    // 1. Bin
    let binned = bin_horizontal(impulse.view(), factor);

    // 2. Debin
    // Determine scaling.
    let scale_correction = F::from_f64_c(factor as f64);
    let binned_normalized = binned.mapv(|x| x / scale_correction);

    let rebuilt = debin_horizontal(binned_normalized.view(), width, factor, iterations);

    // 3. Compute Residual: I - Upsampled
    let mut residual_kernel = Vec::new();
    let kernel_radius = 18;

    for i in (center - kernel_radius)..=(center) {
        let val = impulse[[0, i]] - rebuilt[[0, i]];
        residual_kernel.push(val.to_f64().unwrap());
    }

    residual_kernel
}

#[cfg(test)]
mod kernel_tests {
    use super::*;

    #[test]
    fn test_verify_residual_kernel_properties() {
        let computed = compute_residual_kernel::<f64>();

        // Center check
        let center_idx = 18;
        let center_val = computed[center_idx];
        assert!(
            center_val > 0.7,
            "Center value should be significant (residual of peak)"
        );

        // Sum check
        // Reconstruct full kernel for sum check
        // computed is [tail...center].
        let mut full_kernel = computed.clone();
        for i in (0..center_idx).rev() {
            full_kernel.push(computed[i]);
        }
        let sum: f64 = full_kernel.iter().sum();
        // The pipeline has a DC gain of 0.5 (Loop Gain 0.5).
        assert!(
            (sum - 0.5).abs() < 0.1,
            "Residual kernel sum reflects pipeline DC damping (0.5)"
        );
    }
}
