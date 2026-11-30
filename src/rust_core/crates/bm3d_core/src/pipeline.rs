//! BM3D Pipeline - Core denoising kernel and multi-image processing.

use ndarray::{Array2, Array3, ArrayView2, ArrayView3, Axis, s};
use rayon::prelude::*;
use rustfft::Fft;
use rustfft::num_complex::Complex;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Instant;

use crate::block_matching::{self, PatchMatch};
use crate::float_trait::Bm3dFloat;
use crate::transforms;

// =============================================================================
// Constants for BM3D Pipeline
// =============================================================================

/// Small epsilon for numerical stability in Wiener filter division.
/// Prevents division by zero when computing Wiener weights.
const WIENER_EPSILON: f64 = 1e-8;

/// Maximum allowed weight value in Wiener filtering.
/// Clamps weights to prevent numerical instability from very small denominators.
const MAX_WIENER_WEIGHT: f64 = 1e6;

/// Small epsilon for aggregation denominator check.
/// If the accumulated weight is below this threshold, fall back to the noisy input.
const AGGREGATION_EPSILON: f64 = 1e-6;

/// Minimum chunk length for Rayon parallel iteration.
const RAYON_MIN_CHUNK_LEN: usize = 64;

/// Aggregation tile size for memory-bounded partial accumulation.
/// Larger tiles reduce hashmap overhead; smaller tiles reduce per-worker memory.
const AGGREGATION_TILE_SIZE: usize = 128;
const AGGREGATION_TILE_SIZE_ENV: &str = "BM3D_AGGREGATION_TILE_SIZE";
const TRANSFORM_CACHE_CAPACITY: usize = 512;
const TRANSFORM_CACHE_CAPACITY_ENV: &str = "BM3D_TRANSFORM_CACHE_CAPACITY";
const PROFILE_TIMING_ENV: &str = "BM3D_PROFILE_TIMING";
const USE_HADAMARD_ENV: &str = "BM3D_USE_HADAMARD";
const HADAMARD_FAST_PATH_UNSET: u8 = 0;
const HADAMARD_FAST_PATH_DISABLED: u8 = 1;
const HADAMARD_FAST_PATH_ENABLED: u8 = 2;
static HADAMARD_FAST_PATH_OVERRIDE: AtomicU8 = AtomicU8::new(HADAMARD_FAST_PATH_UNSET);

/// Patch size that triggers the fast Hadamard transform path.
/// Walsh-Hadamard Transform is only implemented for 8x8 patches.
const HADAMARD_PATCH_SIZE: usize = 8;

/// BM3D filtering mode.
///
/// Determines whether to use hard thresholding (first pass) or Wiener filtering (second pass).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bm3dMode {
    /// Hard thresholding: zeroes coefficients below threshold.
    /// Used as the first pass to get an initial estimate.
    HardThreshold,
    /// Wiener filtering: applies optimal linear filter using pilot estimate.
    /// Used as the second pass for refinement.
    Wiener,
}

/// Performance and diagnostic settings.
///
/// A `None` field reads its deprecated environment variable, then the default:
/// `BM3D_AGGREGATION_TILE_SIZE` (128), `BM3D_TRANSFORM_CACHE_CAPACITY` (512),
/// `BM3D_PROFILE_TIMING` (off), `BM3D_SIGMA_EST_MAX_COLUMNS` (1024).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Bm3dTuning {
    /// Aggregation tile edge in pixels, at least `patch_size`; 0 selects the default.
    pub aggregation_tile_size: Option<usize>,
    /// Transform cache entries per worker; 0 disables the cache.
    pub transform_cache_capacity: Option<usize>,
    /// Print per-stage timing to stderr.
    pub profile_timing: Option<bool>,
    /// Columns sampled by single-scale automatic sigma estimation; 0 uses every column.
    pub sigma_estimate_max_columns: Option<usize>,
}

impl Bm3dTuning {
    /// Aggregation tile edge for `patch_size`.
    pub fn resolved_aggregation_tile_size(&self, patch_size: usize) -> usize {
        let env = std::env::var(AGGREGATION_TILE_SIZE_ENV).ok();
        resolve_tile_size(self.aggregation_tile_size, env.as_deref(), patch_size)
    }

    /// Transform cache entries per worker.
    pub fn resolved_transform_cache_capacity(&self) -> usize {
        let env = std::env::var(TRANSFORM_CACHE_CAPACITY_ENV).ok();
        resolve_usize(
            self.transform_cache_capacity,
            env.as_deref(),
            TRANSFORM_CACHE_CAPACITY,
        )
    }

    /// Whether to print per-stage timing.
    pub fn resolved_profile_timing(&self) -> bool {
        let env = std::env::var(PROFILE_TIMING_ENV).ok();
        self.profile_timing
            .unwrap_or_else(|| env.as_deref().is_some_and(parse_env_truthy))
    }

    /// Column cap for automatic sigma estimation; 0 means every column.
    pub fn resolved_sigma_estimate_max_columns(&self) -> usize {
        let env = std::env::var(crate::noise_estimation::SIGMA_EST_MAX_COLUMNS_ENV).ok();
        resolve_usize(
            self.sigma_estimate_max_columns,
            env.as_deref(),
            crate::noise_estimation::DEFAULT_SIGMA_EST_MAX_COLUMNS,
        )
    }
}

/// `requested` cache entries, at most the distinct transforms a kernel run can request:
/// one per patch position, and `max_matches` per reference patch.
fn bounded_cache_capacity(
    requested: usize,
    rows: usize,
    cols: usize,
    patch_size: usize,
    total_refs: usize,
    max_matches: usize,
) -> usize {
    let positions =
        (rows.saturating_sub(patch_size) + 1).saturating_mul(cols.saturating_sub(patch_size) + 1);
    let requests = total_refs.saturating_mul(max_matches.max(1));
    requested.min(positions).min(requests)
}

fn resolve_usize(field: Option<usize>, env: Option<&str>, default: usize) -> usize {
    field
        .or_else(|| env.and_then(|v| v.parse().ok()))
        .unwrap_or(default)
}

fn resolve_tile_size(field: Option<usize>, env: Option<&str>, patch_size: usize) -> usize {
    let size = match field {
        Some(v) => v,
        None => env.and_then(|v| v.parse().ok()).unwrap_or(0),
    };
    let size = if size > 0 {
        size
    } else {
        AGGREGATION_TILE_SIZE
    };
    size.max(patch_size)
}

/// Shared BM3D kernel parameters used by both 2D and stack processing.
#[derive(Debug, Clone, Copy)]
pub struct Bm3dKernelConfig<F: Bm3dFloat> {
    pub sigma_random: F,
    pub threshold: F,
    pub patch_size: usize,
    /// Stride between reference patches, at most `patch_size`.
    pub step_size: usize,
    pub search_window: usize,
    pub max_matches: usize,
    /// Stride between candidate positions in the block-matching search
    /// window. 1 tests every position.
    pub search_step: usize,
    /// Optional per-call override for 8x8 Hadamard fast path.
    /// `Some(true/false)` takes precedence over env/global defaults.
    pub use_hadamard_fast_path: Option<bool>,
    /// Performance and diagnostic settings.
    pub tuning: Bm3dTuning,
}

/// Reference patch positions along one axis of length `extent`.
///
/// The positions are 0, step, 2 * step, ... up to `extent - patch_size`.
/// When that grid misses `extent - patch_size`, it is added once, so the
/// last rows and columns are covered. An extent smaller than the patch gets
/// one reference at 0.
fn reference_positions(extent: usize, patch_size: usize, step_size: usize) -> Vec<usize> {
    let last = extent.saturating_sub(patch_size);
    let mut positions: Vec<usize> = (0..=last).step_by(step_size).collect();
    if positions.last() != Some(&last) {
        positions.push(last);
    }
    positions
}

/// Refuse an image smaller than the patch in either dimension.
///
/// Block matching reads `patch_size` rows and columns from every reference
/// position, so such an image cannot be filtered. Every entry point that
/// filters an image uses this check.
pub fn check_image_size(rows: usize, cols: usize, patch_size: usize) -> Result<(), String> {
    if rows < patch_size || cols < patch_size {
        return Err(format!(
            "Image size ({}, {}) is smaller than patch_size {}",
            rows, cols, patch_size
        ));
    }
    Ok(())
}

/// Refuse a reference stride of 0 or one larger than the patch.
pub(crate) fn check_step_size(step_size: usize, patch_size: usize) -> Result<(), String> {
    if step_size == 0 {
        return Err("step_size must be > 0".to_string());
    }
    if step_size > patch_size {
        return Err(format!(
            "step_size ({}) must not exceed patch_size ({})",
            step_size, patch_size
        ));
    }
    Ok(())
}

fn check_kernel_strides<F: Bm3dFloat>(config: &Bm3dKernelConfig<F>) -> Result<(), String> {
    check_step_size(config.step_size, config.patch_size)?;
    if config.search_step == 0 {
        return Err("search_step must be > 0".to_string());
    }
    Ok(())
}

/// Helper struct to manage pre-computed FFT plans.
/// - 2D plans for patches (Row/Col)
/// - 1D plans for group dimension (variable K up to max_matches)
pub struct Bm3dPlans<F: Bm3dFloat> {
    fft_2d_row: Arc<dyn Fft<F>>,
    fft_2d_col: Arc<dyn Fft<F>>,
    ifft_2d_row: Arc<dyn Fft<F>>,
    ifft_2d_col: Arc<dyn Fft<F>>,
    fft_1d_plans: Vec<Arc<dyn Fft<F>>>,
    ifft_1d_plans: Vec<Arc<dyn Fft<F>>>,
}

impl<F: Bm3dFloat> Bm3dPlans<F> {
    /// Create new BM3D plans for the given patch size and maximum matches.
    pub fn new(patch_size: usize, max_matches: usize) -> Self {
        let mut planner = rustfft::FftPlanner::new();
        let fft_2d_row = planner.plan_fft_forward(patch_size);
        let fft_2d_col = planner.plan_fft_forward(patch_size);
        let ifft_2d_row = planner.plan_fft_inverse(patch_size);
        let ifft_2d_col = planner.plan_fft_inverse(patch_size);

        let mut fft_1d_plans = Vec::with_capacity(max_matches + 1);
        let mut ifft_1d_plans = Vec::with_capacity(max_matches + 1);

        fft_1d_plans.push(planner.plan_fft_forward(1));
        ifft_1d_plans.push(planner.plan_fft_inverse(1));

        for k in 1..=max_matches {
            fft_1d_plans.push(planner.plan_fft_forward(k));
            ifft_1d_plans.push(planner.plan_fft_inverse(k));
        }

        Self {
            fft_2d_row,
            fft_2d_col,
            ifft_2d_row,
            ifft_2d_col,
            fft_1d_plans,
            ifft_1d_plans,
        }
    }
}

// =============================================================================
// Helper Functions for BM3D Kernel Decomposition
// =============================================================================

struct Fft2dRefs<'a, F: Bm3dFloat> {
    row: &'a Arc<dyn Fft<F>>,
    col: &'a Arc<dyn Fft<F>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PatchCoord {
    row: usize,
    col: usize,
}

#[inline(always)]
fn patch_coord_key(coord: PatchCoord) -> u64 {
    debug_assert!(coord.row <= u32::MAX as usize);
    debug_assert!(coord.col <= u32::MAX as usize);
    ((coord.row as u64) << 32) | (coord.col as u64)
}

struct PatchTransformCache<F: Bm3dFloat> {
    patch_size: usize,
    patch_area: usize,
    capacity: usize,
    keys: Vec<Option<u64>>,
    values: Vec<Complex<F>>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl<F: Bm3dFloat> PatchTransformCache<F> {
    fn new(patch_size: usize, capacity: usize) -> Self {
        let patch_area = patch_size * patch_size;
        Self {
            patch_size,
            patch_area,
            capacity,
            keys: vec![None; capacity],
            values: vec![Complex::new(F::zero(), F::zero()); patch_area * capacity],
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    fn stats(&self) -> (u64, u64, u64) {
        (self.hits, self.misses, self.evictions)
    }

    fn clear(&mut self) {
        self.keys.fill(None);
        self.hits = 0;
        self.misses = 0;
        self.evictions = 0;
    }

    #[inline(always)]
    fn slot_for_key(&self, key: u64) -> usize {
        // Mix the packed (row,col) key before modulo to reduce clustering.
        let mixed = key.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17);
        (mixed as usize) % self.capacity
    }

    fn write_transform_into(
        &mut self,
        image: ArrayView2<F>,
        coord: PatchCoord,
        use_hadamard: bool,
        fft_2d: &Fft2dRefs<F>,
        work_complex: &mut Array2<Complex<F>>,
        scratch: &mut [Complex<F>],
        row_fft_scratch: &mut [Complex<F>],
        col_fft_scratch: &mut [Complex<F>],
        out: &mut [Complex<F>],
    ) {
        let key = patch_coord_key(coord);
        if self.capacity > 0 {
            let slot = self.slot_for_key(key);
            if self.keys[slot] == Some(key) {
                self.hits += 1;
                let base = slot * self.patch_area;
                out.copy_from_slice(&self.values[base..base + self.patch_area]);
                return;
            }
        }

        self.misses += 1;
        if use_hadamard {
            let patch = image.slice(s![
                coord.row..coord.row + self.patch_size,
                coord.col..coord.col + self.patch_size
            ]);
            let out_view =
                ndarray::ArrayViewMut2::from_shape((self.patch_size, self.patch_size), out)
                    .expect("output transform slice shape should match patch size");
            transforms::wht2d_8x8_forward_into_view(patch, out_view);
        } else if let Some(image_data) = image.as_slice() {
            // `as_slice` is Some only in standard (row-major) layout, which
            // the strided fast path indexes; other layouts take the view path.
            fft2d_strided_patch_into_with_plan_scratch(
                image_data,
                image.dim().1,
                coord.row,
                coord.col,
                self.patch_size,
                fft_2d,
                work_complex,
                scratch,
                row_fft_scratch,
                col_fft_scratch,
                out,
            );
        } else {
            let patch = image.slice(s![
                coord.row..coord.row + self.patch_size,
                coord.col..coord.col + self.patch_size
            ]);
            let out_view =
                ndarray::ArrayViewMut2::from_shape((self.patch_size, self.patch_size), out)
                    .expect("output transform slice shape should match patch size");
            transforms::fft2d_into_with_plan_scratch(
                patch,
                fft_2d.row,
                fft_2d.col,
                work_complex,
                out_view,
                scratch,
                row_fft_scratch,
                col_fft_scratch,
            );
        }

        if self.capacity == 0 {
            return;
        }

        let slot = self.slot_for_key(key);
        if self.keys[slot].is_some() {
            self.evictions += 1;
        }
        self.keys[slot] = Some(key);
        let base = slot * self.patch_area;
        self.values[base..base + self.patch_area].copy_from_slice(out);
    }
}

#[inline(always)]
fn fft2d_strided_patch_into_with_plan_scratch<F: Bm3dFloat>(
    image_data: &[F],
    image_cols: usize,
    top: usize,
    left: usize,
    patch_size: usize,
    fft_2d: &Fft2dRefs<F>,
    work_complex: &mut Array2<Complex<F>>,
    scratch: &mut [Complex<F>],
    row_fft_scratch: &mut [Complex<F>],
    col_fft_scratch: &mut [Complex<F>],
    out: &mut [Complex<F>],
) {
    if patch_size == 8 {
        fft2d_8x8_strided_patch_into(image_data, image_cols, top, left, out);
        return;
    }

    let patch_area = patch_size * patch_size;
    debug_assert_eq!(out.len(), patch_area);
    debug_assert!(scratch.len() >= patch_size);
    let work_data = work_complex
        .as_slice_memory_order_mut()
        .expect("fft workspace should be contiguous");
    let row_scratch_len = fft_2d.row.get_inplace_scratch_len();
    let col_scratch_len = fft_2d.col.get_inplace_scratch_len();

    for r in 0..patch_size {
        let src_base = (top + r) * image_cols + left;
        let dst_base = r * patch_size;
        let row = &mut work_data[dst_base..dst_base + patch_size];
        for c in 0..patch_size {
            row[c] = Complex::new(image_data[src_base + c], F::zero());
        }
    }
    if row_scratch_len == 0 {
        fft_2d.row.process_with_scratch(work_data, &mut []);
    } else {
        fft_2d.row.process_with_scratch(work_data, row_fft_scratch);
    }

    for r in 0..patch_size {
        let src_base = r * patch_size;
        for c in 0..patch_size {
            out[c * patch_size + r] = work_data[src_base + c];
        }
    }
    if col_scratch_len == 0 {
        fft_2d.col.process_with_scratch(out, &mut []);
    } else {
        fft_2d.col.process_with_scratch(out, col_fft_scratch);
    }
    for r in 0..patch_size {
        let row_base = r * patch_size;
        for c in (r + 1)..patch_size {
            let idx_a = row_base + c;
            let idx_b = c * patch_size + r;
            out.swap(idx_a, idx_b);
        }
    }
}

#[inline(always)]
fn mul_complex<F: Bm3dFloat>(a: Complex<F>, b: Complex<F>) -> Complex<F> {
    Complex::new(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

#[inline(always)]
fn mul_neg_i<F: Bm3dFloat>(z: Complex<F>) -> Complex<F> {
    Complex::new(z.im, -z.re)
}

#[inline(always)]
fn mul_pos_i<F: Bm3dFloat>(z: Complex<F>) -> Complex<F> {
    Complex::new(-z.im, z.re)
}

#[inline(always)]
fn fft4_forward_inplace<F: Bm3dFloat>(x: &mut [Complex<F>; 4]) {
    let a0 = x[0] + x[2];
    let a1 = x[0] - x[2];
    let b0 = x[1] + x[3];
    let b1 = x[1] - x[3];
    x[0] = a0 + b0;
    x[2] = a0 - b0;
    let t = mul_neg_i(b1);
    x[1] = a1 + t;
    x[3] = a1 - t;
}

#[inline(always)]
fn fft4_inverse_inplace<F: Bm3dFloat>(x: &mut [Complex<F>; 4]) {
    let a0 = x[0] + x[2];
    let a1 = x[0] - x[2];
    let b0 = x[1] + x[3];
    let b1 = x[1] - x[3];
    x[0] = a0 + b0;
    x[2] = a0 - b0;
    let t = mul_pos_i(b1);
    x[1] = a1 + t;
    x[3] = a1 - t;
}

#[inline(always)]
fn fft8_forward_inplace<F: Bm3dFloat>(x: &mut [Complex<F>; 8]) {
    let mut e = [Complex::new(F::zero(), F::zero()); 4];
    let mut o = [Complex::new(F::zero(), F::zero()); 4];
    e[0] = x[0];
    e[1] = x[2];
    e[2] = x[4];
    e[3] = x[6];
    o[0] = x[1];
    o[1] = x[3];
    o[2] = x[5];
    o[3] = x[7];
    fft4_forward_inplace(&mut e);
    fft4_forward_inplace(&mut o);

    let c = F::from_f64_c(std::f64::consts::FRAC_1_SQRT_2);
    let w1 = Complex::new(c, -c);
    let w3 = Complex::new(-c, -c);
    let t0 = o[0];
    let t1 = mul_complex(o[1], w1);
    let t2 = mul_neg_i(o[2]);
    let t3 = mul_complex(o[3], w3);

    x[0] = e[0] + t0;
    x[4] = e[0] - t0;
    x[1] = e[1] + t1;
    x[5] = e[1] - t1;
    x[2] = e[2] + t2;
    x[6] = e[2] - t2;
    x[3] = e[3] + t3;
    x[7] = e[3] - t3;
}

#[inline(always)]
fn fft8_inverse_inplace<F: Bm3dFloat>(x: &mut [Complex<F>; 8]) {
    let mut e = [Complex::new(F::zero(), F::zero()); 4];
    let mut o = [Complex::new(F::zero(), F::zero()); 4];
    e[0] = x[0];
    e[1] = x[2];
    e[2] = x[4];
    e[3] = x[6];
    o[0] = x[1];
    o[1] = x[3];
    o[2] = x[5];
    o[3] = x[7];
    fft4_inverse_inplace(&mut e);
    fft4_inverse_inplace(&mut o);

    let c = F::from_f64_c(std::f64::consts::FRAC_1_SQRT_2);
    let w1 = Complex::new(c, c);
    let w3 = Complex::new(-c, c);
    let t0 = o[0];
    let t1 = mul_complex(o[1], w1);
    let t2 = mul_pos_i(o[2]);
    let t3 = mul_complex(o[3], w3);

    x[0] = e[0] + t0;
    x[4] = e[0] - t0;
    x[1] = e[1] + t1;
    x[5] = e[1] - t1;
    x[2] = e[2] + t2;
    x[6] = e[2] - t2;
    x[3] = e[3] + t3;
    x[7] = e[3] - t3;
}

#[inline(always)]
fn fft2d_8x8_inplace<F: Bm3dFloat>(data: &mut [Complex<F>]) {
    debug_assert_eq!(data.len(), 64);
    for r in 0..8 {
        let base = r * 8;
        let mut row = [Complex::new(F::zero(), F::zero()); 8];
        row.copy_from_slice(&data[base..base + 8]);
        fft8_forward_inplace(&mut row);
        data[base..base + 8].copy_from_slice(&row);
    }
    for c in 0..8 {
        let mut col = [Complex::new(F::zero(), F::zero()); 8];
        for r in 0..8 {
            col[r] = data[r * 8 + c];
        }
        fft8_forward_inplace(&mut col);
        for r in 0..8 {
            data[r * 8 + c] = col[r];
        }
    }
}

#[inline(always)]
fn ifft2d_8x8_inplace_to_real<F: Bm3dFloat>(data: &mut [Complex<F>], out: &mut Array2<F>) {
    debug_assert_eq!(data.len(), 64);
    debug_assert_eq!(out.dim(), (8, 8));
    for c in 0..8 {
        let mut col = [Complex::new(F::zero(), F::zero()); 8];
        for r in 0..8 {
            col[r] = data[r * 8 + c];
        }
        fft8_inverse_inplace(&mut col);
        for r in 0..8 {
            data[r * 8 + c] = col[r];
        }
    }
    for r in 0..8 {
        let base = r * 8;
        let mut row = [Complex::new(F::zero(), F::zero()); 8];
        row.copy_from_slice(&data[base..base + 8]);
        fft8_inverse_inplace(&mut row);
        data[base..base + 8].copy_from_slice(&row);
    }

    let scale = F::one() / F::usize_as(64);
    if let Some(out_data) = out.as_slice_memory_order_mut() {
        for i in 0..64 {
            out_data[i] = data[i].re * scale;
        }
    } else {
        for r in 0..8 {
            for c in 0..8 {
                out[[r, c]] = data[r * 8 + c].re * scale;
            }
        }
    }
}

#[inline(always)]
fn fft2d_8x8_strided_patch_into<F: Bm3dFloat>(
    image_data: &[F],
    image_cols: usize,
    top: usize,
    left: usize,
    out: &mut [Complex<F>],
) {
    debug_assert_eq!(out.len(), 64);
    for r in 0..8 {
        let src_base = (top + r) * image_cols + left;
        let dst_base = r * 8;
        for c in 0..8 {
            out[dst_base + c] = Complex::new(image_data[src_base + c], F::zero());
        }
    }
    fft2d_8x8_inplace(out);
}

fn fill_transformed_group_from_cache<F: Bm3dFloat>(
    image: ArrayView2<F>,
    matches: &[PatchMatch<F>],
    k: usize,
    patch_size: usize,
    use_hadamard: bool,
    fft_2d: &Fft2dRefs<F>,
    cache: &mut PatchTransformCache<F>,
    work_complex: &mut Array2<Complex<F>>,
    scratch_2d: &mut [Complex<F>],
    row_fft_scratch: &mut [Complex<F>],
    col_fft_scratch: &mut [Complex<F>],
    out: &mut ndarray::Array3<Complex<F>>,
) {
    let patch_area = patch_size * patch_size;
    let out_data = out
        .as_slice_memory_order_mut()
        .expect("group output should be contiguous");
    for (i, m) in matches.iter().enumerate().take(k) {
        let base = i * patch_area;
        cache.write_transform_into(
            image,
            PatchCoord {
                row: m.row,
                col: m.col,
            },
            use_hadamard,
            fft_2d,
            work_complex,
            scratch_2d,
            row_fft_scratch,
            col_fft_scratch,
            &mut out_data[base..base + patch_area],
        );
    }
}

/// Apply 1D forward FFT along the group dimension at each (r, c) position.
fn apply_forward_1d_transform<F: Bm3dFloat>(
    group: &mut ndarray::Array3<Complex<F>>,
    k: usize,
    patch_size: usize,
    fft_plan: &Arc<dyn Fft<F>>,
    scratch: &mut [Complex<F>],
    fft_plan_scratch: &mut [Complex<F>],
) {
    let fft_scratch_len = fft_plan.get_inplace_scratch_len();
    debug_assert!(fft_plan_scratch.len() >= fft_scratch_len);
    if let Some(group_data) = group.as_slice_memory_order_mut() {
        let patch_area = patch_size * patch_size;
        if fft_scratch_len == 0 {
            for rc in 0..patch_area {
                for i in 0..k {
                    scratch[i] = group_data[i * patch_area + rc];
                }
                fft_plan.process_with_scratch(&mut scratch[..k], &mut []);
                for i in 0..k {
                    group_data[i * patch_area + rc] = scratch[i];
                }
            }
        } else {
            for rc in 0..patch_area {
                for i in 0..k {
                    scratch[i] = group_data[i * patch_area + rc];
                }
                fft_plan.process_with_scratch(&mut scratch[..k], fft_plan_scratch);
                for i in 0..k {
                    group_data[i * patch_area + rc] = scratch[i];
                }
            }
        }
    } else if fft_scratch_len == 0 {
        for r in 0..patch_size {
            for c in 0..patch_size {
                for i in 0..k {
                    scratch[i] = group[[i, r, c]];
                }
                fft_plan.process_with_scratch(&mut scratch[..k], &mut []);
                for i in 0..k {
                    group[[i, r, c]] = scratch[i];
                }
            }
        }
    } else {
        for r in 0..patch_size {
            for c in 0..patch_size {
                for i in 0..k {
                    scratch[i] = group[[i, r, c]];
                }
                fft_plan.process_with_scratch(&mut scratch[..k], fft_plan_scratch);
                for i in 0..k {
                    group[[i, r, c]] = scratch[i];
                }
            }
        }
    }
}

/// Apply 1D inverse FFT along the group dimension at each (r, c) position.
fn apply_inverse_1d_transform<F: Bm3dFloat>(
    group: &mut ndarray::Array3<Complex<F>>,
    k: usize,
    patch_size: usize,
    ifft_plan: &Arc<dyn Fft<F>>,
    scratch: &mut [Complex<F>],
    ifft_plan_scratch: &mut [Complex<F>],
) {
    let norm_k = F::one() / F::usize_as(k);
    let ifft_scratch_len = ifft_plan.get_inplace_scratch_len();
    debug_assert!(ifft_plan_scratch.len() >= ifft_scratch_len);
    if let Some(group_data) = group.as_slice_memory_order_mut() {
        let patch_area = patch_size * patch_size;
        if ifft_scratch_len == 0 {
            for rc in 0..patch_area {
                for i in 0..k {
                    scratch[i] = group_data[i * patch_area + rc];
                }
                ifft_plan.process_with_scratch(&mut scratch[..k], &mut []);
                for i in 0..k {
                    group_data[i * patch_area + rc] = scratch[i] * norm_k;
                }
            }
        } else {
            for rc in 0..patch_area {
                for i in 0..k {
                    scratch[i] = group_data[i * patch_area + rc];
                }
                ifft_plan.process_with_scratch(&mut scratch[..k], ifft_plan_scratch);
                for i in 0..k {
                    group_data[i * patch_area + rc] = scratch[i] * norm_k;
                }
            }
        }
    } else if ifft_scratch_len == 0 {
        for r in 0..patch_size {
            for c in 0..patch_size {
                for i in 0..k {
                    scratch[i] = group[[i, r, c]];
                }
                ifft_plan.process_with_scratch(&mut scratch[..k], &mut []);
                for i in 0..k {
                    group[[i, r, c]] = scratch[i] * norm_k;
                }
            }
        }
    } else {
        for r in 0..patch_size {
            for c in 0..patch_size {
                for i in 0..k {
                    scratch[i] = group[[i, r, c]];
                }
                ifft_plan.process_with_scratch(&mut scratch[..k], ifft_plan_scratch);
                for i in 0..k {
                    group[[i, r, c]] = scratch[i] * norm_k;
                }
            }
        }
    }
}

struct WorkerBuffers<F: Bm3dFloat> {
    matches: Vec<PatchMatch<F>>,
    g_noisy_c: ndarray::Array3<Complex<F>>,
    g_pilot_c: ndarray::Array3<Complex<F>>,
    spatial_patch: Array2<F>,
    complex_work: Array2<Complex<F>>,
    coeff_buffer: Vec<F>,
    scratch_1d: Vec<Complex<F>>,
    scratch_2d: Vec<Complex<F>>,
    fft2d_row_plan_scratch: Vec<Complex<F>>,
    fft2d_col_plan_scratch: Vec<Complex<F>>,
    ifft2d_row_plan_scratch: Vec<Complex<F>>,
    ifft2d_col_plan_scratch: Vec<Complex<F>>,
    fft1d_plan_scratch: Vec<Complex<F>>,
    ifft1d_plan_scratch: Vec<Complex<F>>,
}

impl<F: Bm3dFloat> WorkerBuffers<F> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        max_matches: usize,
        patch_size: usize,
        fft2d_row_plan_scratch_len: usize,
        fft2d_col_plan_scratch_len: usize,
        ifft2d_row_plan_scratch_len: usize,
        ifft2d_col_plan_scratch_len: usize,
        fft1d_plan_scratch_len: usize,
        ifft1d_plan_scratch_len: usize,
    ) -> Self {
        let patch_dim = (patch_size, patch_size);
        Self {
            matches: Vec::with_capacity(max_matches.max(1)),
            g_noisy_c: ndarray::Array3::<Complex<F>>::zeros((max_matches, patch_size, patch_size)),
            g_pilot_c: ndarray::Array3::<Complex<F>>::zeros((max_matches, patch_size, patch_size)),
            spatial_patch: Array2::<F>::zeros(patch_dim),
            complex_work: Array2::<Complex<F>>::zeros(patch_dim),
            coeff_buffer: vec![F::zero(); patch_size * patch_size],
            scratch_1d: vec![Complex::new(F::zero(), F::zero()); max_matches.max(1)],
            scratch_2d: vec![Complex::new(F::zero(), F::zero()); patch_size.max(1)],
            fft2d_row_plan_scratch: vec![
                Complex::new(F::zero(), F::zero());
                fft2d_row_plan_scratch_len
            ],
            fft2d_col_plan_scratch: vec![
                Complex::new(F::zero(), F::zero());
                fft2d_col_plan_scratch_len
            ],
            ifft2d_row_plan_scratch: vec![
                Complex::new(F::zero(), F::zero());
                ifft2d_row_plan_scratch_len
            ],
            ifft2d_col_plan_scratch: vec![
                Complex::new(F::zero(), F::zero());
                ifft2d_col_plan_scratch_len
            ],
            fft1d_plan_scratch: vec![Complex::new(F::zero(), F::zero()); fft1d_plan_scratch_len],
            ifft1d_plan_scratch: vec![Complex::new(F::zero(), F::zero()); ifft1d_plan_scratch_len],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WorkerBuffersLayout {
    max_matches: usize,
    patch_size: usize,
    fft2d_row_plan_scratch_len: usize,
    fft2d_col_plan_scratch_len: usize,
    ifft2d_row_plan_scratch_len: usize,
    ifft2d_col_plan_scratch_len: usize,
    fft1d_plan_scratch_len: usize,
    ifft1d_plan_scratch_len: usize,
}

struct KernelChunkScratch<F: Bm3dFloat> {
    worker_layout: Option<WorkerBuffersLayout>,
    worker: Option<WorkerBuffers<F>>,
    cache_shape: Option<(usize, usize)>,
    noisy_transform_cache: Option<PatchTransformCache<F>>,
    pilot_transform_cache: Option<PatchTransformCache<F>>,
}

impl<F: Bm3dFloat> KernelChunkScratch<F> {
    fn new() -> Self {
        Self {
            worker_layout: None,
            worker: None,
            cache_shape: None,
            noisy_transform_cache: None,
            pilot_transform_cache: None,
        }
    }

    fn prepare(
        &mut self,
        worker_layout: WorkerBuffersLayout,
        patch_size: usize,
        transform_cache_capacity: usize,
    ) {
        if self.worker_layout != Some(worker_layout) {
            self.worker = Some(WorkerBuffers::<F>::new(
                worker_layout.max_matches,
                worker_layout.patch_size,
                worker_layout.fft2d_row_plan_scratch_len,
                worker_layout.fft2d_col_plan_scratch_len,
                worker_layout.ifft2d_row_plan_scratch_len,
                worker_layout.ifft2d_col_plan_scratch_len,
                worker_layout.fft1d_plan_scratch_len,
                worker_layout.ifft1d_plan_scratch_len,
            ));
            self.worker_layout = Some(worker_layout);
        } else if let Some(worker) = self.worker.as_mut() {
            worker.matches.clear();
        }

        let cache_shape = (patch_size, transform_cache_capacity);
        if self.cache_shape != Some(cache_shape) {
            self.noisy_transform_cache = Some(PatchTransformCache::<F>::new(
                patch_size,
                transform_cache_capacity,
            ));
            self.pilot_transform_cache = Some(PatchTransformCache::<F>::new(
                patch_size,
                transform_cache_capacity,
            ));
            self.cache_shape = Some(cache_shape);
        } else {
            if let Some(cache) = self.noisy_transform_cache.as_mut() {
                cache.clear();
            }
            if let Some(cache) = self.pilot_transform_cache.as_mut() {
                cache.clear();
            }
        }
    }
}

struct KernelScratchPool<F: Bm3dFloat> {
    chunks: Vec<KernelChunkScratch<F>>,
}

impl<F: Bm3dFloat> KernelScratchPool<F> {
    fn new() -> Self {
        Self { chunks: Vec::new() }
    }

    fn ensure_chunk_count(&mut self, chunk_count: usize) {
        if self.chunks.len() < chunk_count {
            self.chunks
                .resize_with(chunk_count, KernelChunkScratch::<F>::new);
        }
    }
}

type TileAccumulator<F> = (Array2<F>, Array2<F>);
type TileAccumulatorVec<F> = Vec<Option<TileAccumulator<F>>>;

struct TileAggregationGeometry {
    patch_size: usize,
    rows: usize,
    cols: usize,
    tile_size: usize,
    tile_cols: usize,
}

#[derive(Default, Clone, Copy)]
struct KernelStageStats {
    groups: u64,
    matched_patches: u64,
    block_matching_ns: u128,
    forward_2d_ns: u128,
    forward_1d_ns: u128,
    filtering_ns: u128,
    inverse_1d_ns: u128,
    inverse_2d_ns: u128,
    aggregation_ns: u128,
    noisy_cache_hits: u64,
    noisy_cache_misses: u64,
    noisy_cache_evictions: u64,
    pilot_cache_hits: u64,
    pilot_cache_misses: u64,
    pilot_cache_evictions: u64,
}

impl KernelStageStats {
    fn merge(self, other: Self) -> Self {
        Self {
            groups: self.groups + other.groups,
            matched_patches: self.matched_patches + other.matched_patches,
            block_matching_ns: self.block_matching_ns + other.block_matching_ns,
            forward_2d_ns: self.forward_2d_ns + other.forward_2d_ns,
            forward_1d_ns: self.forward_1d_ns + other.forward_1d_ns,
            filtering_ns: self.filtering_ns + other.filtering_ns,
            inverse_1d_ns: self.inverse_1d_ns + other.inverse_1d_ns,
            inverse_2d_ns: self.inverse_2d_ns + other.inverse_2d_ns,
            aggregation_ns: self.aggregation_ns + other.aggregation_ns,
            noisy_cache_hits: self.noisy_cache_hits + other.noisy_cache_hits,
            noisy_cache_misses: self.noisy_cache_misses + other.noisy_cache_misses,
            noisy_cache_evictions: self.noisy_cache_evictions + other.noisy_cache_evictions,
            pilot_cache_hits: self.pilot_cache_hits + other.pilot_cache_hits,
            pilot_cache_misses: self.pilot_cache_misses + other.pilot_cache_misses,
            pilot_cache_evictions: self.pilot_cache_evictions + other.pilot_cache_evictions,
        }
    }
}

/// Enable or disable the 8x8 Hadamard fast path globally.
///
/// Default is `false` (quality-first FFT path).
#[deprecated(
    since = "0.13.0",
    note = "set `Bm3dConfig::use_hadamard_fast_path` per call"
)]
pub fn set_use_hadamard_fast_path(enabled: bool) {
    let state = if enabled {
        HADAMARD_FAST_PATH_ENABLED
    } else {
        HADAMARD_FAST_PATH_DISABLED
    };
    HADAMARD_FAST_PATH_OVERRIDE.store(state, Ordering::Relaxed);
}

/// Get current 8x8 Hadamard fast-path setting.
#[deprecated(
    since = "0.13.0",
    note = "read `Bm3dConfig::use_hadamard_fast_path` per call"
)]
pub fn use_hadamard_fast_path() -> bool {
    hadamard_fast_path_override().unwrap_or(false)
}

#[inline]
fn hadamard_fast_path_override() -> Option<bool> {
    match HADAMARD_FAST_PATH_OVERRIDE.load(Ordering::Relaxed) {
        HADAMARD_FAST_PATH_DISABLED => Some(false),
        HADAMARD_FAST_PATH_ENABLED => Some(true),
        _ => None,
    }
}

#[inline]
fn parse_env_truthy(value: &str) -> bool {
    let v = value.trim();
    v == "1"
        || v.eq_ignore_ascii_case("true")
        || v.eq_ignore_ascii_case("yes")
        || v.eq_ignore_ascii_case("on")
}

#[inline]
fn resolve_use_hadamard_decision(
    patch_size: usize,
    per_call_override: Option<bool>,
    explicit_override: Option<bool>,
    env_value: Option<&str>,
) -> bool {
    if patch_size != HADAMARD_PATCH_SIZE {
        return false;
    }
    if let Some(enabled) = per_call_override {
        return enabled;
    }
    if let Some(enabled) = explicit_override {
        return enabled;
    }
    env_value.map(parse_env_truthy).unwrap_or(false)
}

/// Resolve whether the 8x8 Hadamard fast path should be used.
///
/// Default is quality-first (`false`). Set `BM3D_USE_HADAMARD=1`
/// to enable speed-first behavior for 8x8 patches.
fn resolve_use_hadamard(patch_size: usize, per_call_override: Option<bool>) -> bool {
    let explicit_override = hadamard_fast_path_override();
    let env_value = std::env::var(USE_HADAMARD_ENV).ok();
    resolve_use_hadamard_decision(
        patch_size,
        per_call_override,
        explicit_override,
        env_value.as_deref(),
    )
}

/// Build separable patch-blend weights for overlap-add aggregation.
///
/// Uses a sine window with positive edges (no hard zeros), then normalizes
/// mean weight to 1.0 so effective global scaling remains stable.
fn compute_patch_blend_weights<F: Bm3dFloat>(patch_size: usize) -> Array2<F> {
    if patch_size <= 1 {
        return Array2::ones((patch_size.max(1), patch_size.max(1)));
    }

    let n = F::usize_as(patch_size);
    let half = F::from_f64_c(0.5);
    let mut one_d = vec![F::zero(); patch_size];
    for (i, slot) in one_d.iter_mut().enumerate() {
        let idx = F::usize_as(i) + half;
        *slot = (F::PI * idx / n).sin();
    }

    let mut weights = Array2::<F>::zeros((patch_size, patch_size));
    let mut sum = F::zero();
    for r in 0..patch_size {
        for c in 0..patch_size {
            let v = one_d[r] * one_d[c];
            weights[[r, c]] = v;
            sum += v;
        }
    }

    let mean = sum / F::usize_as(patch_size * patch_size);
    if mean > F::zero() {
        for v in &mut weights {
            *v /= mean;
        }
    }
    weights
}

fn get_or_insert_tile<F: Bm3dFloat>(
    tile_accumulators: &mut TileAccumulatorVec<F>,
    tile_id: usize,
    tile_row: usize,
    tile_col: usize,
    rows: usize,
    cols: usize,
    tile_size: usize,
) -> &mut TileAccumulator<F> {
    if tile_accumulators[tile_id].is_none() {
        let row_start = tile_row * tile_size;
        let col_start = tile_col * tile_size;
        let tile_h = (rows - row_start).min(tile_size);
        let tile_w = (cols - col_start).min(tile_size);
        tile_accumulators[tile_id] = Some((
            Array2::<F>::zeros((tile_h, tile_w)),
            Array2::<F>::zeros((tile_h, tile_w)),
        ));
    }
    tile_accumulators[tile_id]
        .as_mut()
        .expect("tile should be initialized")
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn aggregate_patch_row8_avx2(
    num_data: &mut [f32],
    den_data: &mut [f32],
    tile_w: usize,
    spatial_vals: &[f32],
    blend_vals: &[f32],
    local_r0: usize,
    local_c0: usize,
    weight: f32,
) {
    // SAFETY: AVX2 is runtime-checked by `try_aggregate_patch_row8_simd_f32` before this
    // function is called, which also verifies the column bound `local_c0 + 8 <= tile_w`.
    // Its caller only aggregates patches whose full 8x8 window (rows `local_r0..+8`, cols
    // `local_c0..+8`) lies within the contiguous, tile-sized `num_data`/`den_data`
    // buffers, so every pointer `add`/load/store stays in bounds.
    unsafe {
        use std::arch::x86_64::*;
        let wv = _mm256_set1_ps(weight);
        for pr in 0..8 {
            let src_base = pr * 8;
            let dst_base = (local_r0 + pr) * tile_w + local_c0;
            let s = _mm256_loadu_ps(spatial_vals.as_ptr().add(src_base));
            let b = _mm256_loadu_ps(blend_vals.as_ptr().add(src_base));
            let wr = _mm256_mul_ps(b, wv);
            let num = _mm256_loadu_ps(num_data.as_ptr().add(dst_base));
            let den = _mm256_loadu_ps(den_data.as_ptr().add(dst_base));
            let num_new = _mm256_add_ps(num, _mm256_mul_ps(s, wr));
            let den_new = _mm256_add_ps(den, wr);
            _mm256_storeu_ps(num_data.as_mut_ptr().add(dst_base), num_new);
            _mm256_storeu_ps(den_data.as_mut_ptr().add(dst_base), den_new);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn aggregate_patch_row8_sse2(
    num_data: &mut [f32],
    den_data: &mut [f32],
    tile_w: usize,
    spatial_vals: &[f32],
    blend_vals: &[f32],
    local_r0: usize,
    local_c0: usize,
    weight: f32,
) {
    // SAFETY: SSE2 is runtime-checked by `try_aggregate_patch_row8_simd_f32` before this
    // function is called, which also verifies the column bound `local_c0 + 8 <= tile_w`.
    // Its caller only aggregates patches whose full 8x8 window (rows `local_r0..+8`, cols
    // `local_c0..+8`) lies within the contiguous, tile-sized `num_data`/`den_data`
    // buffers, so every pointer `add`/load/store stays in bounds.
    unsafe {
        use std::arch::x86_64::*;
        let wv = _mm_set1_ps(weight);
        for pr in 0..8 {
            let src_base = pr * 8;
            let dst_base = (local_r0 + pr) * tile_w + local_c0;
            for offset in [0usize, 4usize] {
                let src = src_base + offset;
                let dst = dst_base + offset;
                let s = _mm_loadu_ps(spatial_vals.as_ptr().add(src));
                let b = _mm_loadu_ps(blend_vals.as_ptr().add(src));
                let wr = _mm_mul_ps(b, wv);
                let num = _mm_loadu_ps(num_data.as_ptr().add(dst));
                let den = _mm_loadu_ps(den_data.as_ptr().add(dst));
                let num_new = _mm_add_ps(num, _mm_mul_ps(s, wr));
                let den_new = _mm_add_ps(den, wr);
                _mm_storeu_ps(num_data.as_mut_ptr().add(dst), num_new);
                _mm_storeu_ps(den_data.as_mut_ptr().add(dst), den_new);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn aggregate_patch_row8_neon(
    num_data: &mut [f32],
    den_data: &mut [f32],
    tile_w: usize,
    spatial_vals: &[f32],
    blend_vals: &[f32],
    local_r0: usize,
    local_c0: usize,
    weight: f32,
) {
    // SAFETY: NEON is baseline on aarch64; `try_aggregate_patch_row8_simd_f32` verifies the
    // column bound `local_c0 + 8 <= tile_w` before calling. Its caller only aggregates
    // patches whose full 8x8 window (rows `local_r0..+8`, cols `local_c0..+8`) lies within
    // the contiguous, tile-sized `num_data`/`den_data` buffers, so every `add`/load/store
    // stays in bounds.
    unsafe {
        use std::arch::aarch64::*;
        let wv = vdupq_n_f32(weight);
        for pr in 0..8 {
            let src_base = pr * 8;
            let dst_base = (local_r0 + pr) * tile_w + local_c0;
            for offset in [0usize, 4usize] {
                let src = src_base + offset;
                let dst = dst_base + offset;
                let s = vld1q_f32(spatial_vals.as_ptr().add(src));
                let b = vld1q_f32(blend_vals.as_ptr().add(src));
                let wr = vmulq_f32(b, wv);
                let num = vld1q_f32(num_data.as_ptr().add(dst));
                let den = vld1q_f32(den_data.as_ptr().add(dst));
                let num_new = vaddq_f32(num, vmulq_f32(s, wr));
                let den_new = vaddq_f32(den, wr);
                vst1q_f32(num_data.as_mut_ptr().add(dst), num_new);
                vst1q_f32(den_data.as_mut_ptr().add(dst), den_new);
            }
        }
    }
}

#[inline(always)]
fn try_aggregate_patch_row8_simd_f32(
    num_data: &mut [f32],
    den_data: &mut [f32],
    tile_w: usize,
    spatial_vals: &[f32],
    blend_vals: &[f32],
    local_r0: usize,
    local_c0: usize,
    weight: f32,
    patch_size: usize,
) -> bool {
    if patch_size != 8 || local_c0 + 8 > tile_w {
        return false;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Feature is checked at runtime; buffers are contiguous and sized.
            unsafe {
                aggregate_patch_row8_avx2(
                    num_data,
                    den_data,
                    tile_w,
                    spatial_vals,
                    blend_vals,
                    local_r0,
                    local_c0,
                    weight,
                );
            }
            return true;
        }
        if std::arch::is_x86_feature_detected!("sse2") {
            // SAFETY: Feature is checked at runtime; buffers are contiguous and sized.
            unsafe {
                aggregate_patch_row8_sse2(
                    num_data,
                    den_data,
                    tile_w,
                    spatial_vals,
                    blend_vals,
                    local_r0,
                    local_c0,
                    weight,
                );
            }
            return true;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; buffers are contiguous and sized.
        unsafe {
            aggregate_patch_row8_neon(
                num_data,
                den_data,
                tile_w,
                spatial_vals,
                blend_vals,
                local_r0,
                local_c0,
                weight,
            );
        }
        true
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Aggregate a single denoised patch into tile-local numerator/denominator accumulators.
fn aggregate_patch_into_tiles<F: Bm3dFloat>(
    spatial: &Array2<F>,
    m: &PatchMatch<F>,
    weight: F,
    patch_blend_weights: &Array2<F>,
    geom: &TileAggregationGeometry,
    tile_accumulators: &mut TileAccumulatorVec<F>,
) {
    let spatial_data = spatial.as_slice_memory_order();
    let blend_data = patch_blend_weights.as_slice_memory_order();
    let patch_end_r = m.row + geom.patch_size - 1;
    let patch_end_c = m.col + geom.patch_size - 1;
    let start_tile_row = m.row / geom.tile_size;
    let start_tile_col = m.col / geom.tile_size;
    let end_tile_row = patch_end_r / geom.tile_size;
    let end_tile_col = patch_end_c / geom.tile_size;

    // Fast path: most patches are entirely inside one tile.
    if start_tile_row == end_tile_row && start_tile_col == end_tile_col {
        let tile_row = start_tile_row;
        let tile_col = start_tile_col;
        let tile_id = tile_row * geom.tile_cols + tile_col;
        let row_start = tile_row * geom.tile_size;
        let col_start = tile_col * geom.tile_size;
        let local_r0 = m.row - row_start;
        let local_c0 = m.col - col_start;

        let (num_tile, den_tile) = get_or_insert_tile(
            tile_accumulators,
            tile_id,
            tile_row,
            tile_col,
            geom.rows,
            geom.cols,
            geom.tile_size,
        );

        let tile_w = num_tile.dim().1;
        if let (Some(num_data), Some(den_data), Some(spatial_vals), Some(blend_vals)) = (
            num_tile.as_slice_memory_order_mut(),
            den_tile.as_slice_memory_order_mut(),
            spatial_data,
            blend_data,
        ) {
            if std::mem::size_of::<F>() == std::mem::size_of::<f32>() && geom.patch_size == 8 {
                let weight_f32 = weight.to_f32().unwrap_or(0.0);
                // SAFETY: F is f32-sized.
                let simd_done = unsafe {
                    let num_f32 = std::slice::from_raw_parts_mut(
                        num_data.as_mut_ptr() as *mut f32,
                        num_data.len(),
                    );
                    let den_f32 = std::slice::from_raw_parts_mut(
                        den_data.as_mut_ptr() as *mut f32,
                        den_data.len(),
                    );
                    let spatial_f32 = std::slice::from_raw_parts(
                        spatial_vals.as_ptr() as *const f32,
                        spatial_vals.len(),
                    );
                    let blend_f32 = std::slice::from_raw_parts(
                        blend_vals.as_ptr() as *const f32,
                        blend_vals.len(),
                    );
                    try_aggregate_patch_row8_simd_f32(
                        num_f32,
                        den_f32,
                        tile_w,
                        spatial_f32,
                        blend_f32,
                        local_r0,
                        local_c0,
                        weight_f32,
                        geom.patch_size,
                    )
                };
                if simd_done {
                    return;
                }
            }
            for pr in 0..geom.patch_size {
                let src_base = pr * geom.patch_size;
                let dst_base = (local_r0 + pr) * tile_w + local_c0;
                for pc in 0..geom.patch_size {
                    let s = spatial_vals[src_base + pc];
                    let w = weight * blend_vals[src_base + pc];
                    num_data[dst_base + pc] += s * w;
                    den_data[dst_base + pc] += w;
                }
            }
        } else {
            for pr in 0..geom.patch_size {
                let local_r = local_r0 + pr;
                for pc in 0..geom.patch_size {
                    let local_c = local_c0 + pc;
                    let w = weight * patch_blend_weights[[pr, pc]];
                    num_tile[[local_r, local_c]] += spatial[[pr, pc]] * w;
                    den_tile[[local_r, local_c]] += w;
                }
            }
        }
        return;
    }

    for pr in 0..geom.patch_size {
        for pc in 0..geom.patch_size {
            let tr = m.row + pr;
            let tc = m.col + pc;
            let tile_row = tr / geom.tile_size;
            let tile_col = tc / geom.tile_size;
            let tile_id = tile_row * geom.tile_cols + tile_col;
            let row_start = tile_row * geom.tile_size;
            let col_start = tile_col * geom.tile_size;
            let local_r = tr - row_start;
            let local_c = tc - col_start;

            let (num_tile, den_tile) = get_or_insert_tile(
                tile_accumulators,
                tile_id,
                tile_row,
                tile_col,
                geom.rows,
                geom.cols,
                geom.tile_size,
            );

            let w = weight * patch_blend_weights[[pr, pc]];
            num_tile[[local_r, local_c]] += spatial[[pr, pc]] * w;
            den_tile[[local_r, local_c]] += w;
        }
    }
}

/// Core BM3D Single Image Kernel
pub fn run_bm3d_kernel<F: Bm3dFloat>(
    input_noisy: ArrayView2<F>,
    input_pilot: ArrayView2<F>,
    mode: Bm3dMode,
    sigma_psd: ArrayView2<F>,
    sigma_map: ArrayView2<F>,
    config: &Bm3dKernelConfig<F>,
    plans: &Bm3dPlans<F>,
) -> Array2<F> {
    let mut scratch_pool = KernelScratchPool::<F>::new();
    run_bm3d_kernel_with_scratch(
        input_noisy,
        input_pilot,
        mode,
        sigma_psd,
        sigma_map,
        config,
        plans,
        &mut scratch_pool,
    )
}

fn run_bm3d_kernel_with_scratch<F: Bm3dFloat>(
    input_noisy: ArrayView2<F>,
    input_pilot: ArrayView2<F>,
    mode: Bm3dMode,
    sigma_psd: ArrayView2<F>,
    sigma_map: ArrayView2<F>,
    config: &Bm3dKernelConfig<F>,
    plans: &Bm3dPlans<F>,
    scratch_pool: &mut KernelScratchPool<F>,
) -> Array2<F> {
    let (rows, cols) = input_noisy.dim();
    let patch_size = config.patch_size;
    let step_size = config.step_size;
    let search_window = config.search_window;
    let search_step = config.search_step;
    let max_matches = config.max_matches;
    let threshold = config.threshold;
    let use_sigma_map_full = sigma_map.dim() == (rows, cols);
    let use_sigma_map_row = sigma_map.dim() == (1, cols);
    let use_colored_noise = sigma_psd.dim() == (patch_size, patch_size);
    let scalar_sigma_sq = config.sigma_random * config.sigma_random;

    // Fast path for 8x8 patches using Hadamard (opt-in via env).
    let use_hadamard = resolve_use_hadamard(patch_size, config.use_hadamard_fast_path);

    // Pre-compute Integral Images for Block Matching acceleration
    let integral_sum = block_matching::compute_integral_sum_image(input_pilot);

    let ref_row_positions = reference_positions(rows, patch_size, step_size);
    let ref_col_positions = reference_positions(cols, patch_size, step_size);
    let ref_cols = ref_col_positions.len();
    let total_refs = ref_row_positions.len() * ref_cols;

    let fft_2d_row_ref = &plans.fft_2d_row;
    let fft_2d_col_ref = &plans.fft_2d_col;
    let ifft_2d_row_ref = &plans.ifft_2d_row;
    let ifft_2d_col_ref = &plans.ifft_2d_col;
    let fft_2d_refs = Fft2dRefs {
        row: fft_2d_row_ref,
        col: fft_2d_col_ref,
    };
    let fft_1d_plans_ref = &plans.fft_1d_plans;
    let ifft_1d_plans_ref = &plans.ifft_1d_plans;
    let fft2d_row_plan_scratch_len = fft_2d_row_ref.get_inplace_scratch_len();
    let fft2d_col_plan_scratch_len = fft_2d_col_ref.get_inplace_scratch_len();
    let ifft2d_row_plan_scratch_len = ifft_2d_row_ref.get_inplace_scratch_len();
    let ifft2d_col_plan_scratch_len = ifft_2d_col_ref.get_inplace_scratch_len();
    let fft1d_plan_scratch_len = fft_1d_plans_ref
        .iter()
        .map(|p| p.get_inplace_scratch_len())
        .max()
        .unwrap_or(0);
    let ifft1d_plan_scratch_len = ifft_1d_plans_ref
        .iter()
        .map(|p| p.get_inplace_scratch_len())
        .max()
        .unwrap_or(0);

    let wiener_eps = F::from_f64_c(WIENER_EPSILON);
    let max_wiener_weight = F::from_f64_c(MAX_WIENER_WEIGHT);
    let tile_size = config.tuning.resolved_aggregation_tile_size(patch_size);
    let tile_rows = rows.div_ceil(tile_size).max(1);
    let tile_cols = cols.div_ceil(tile_size).max(1);
    let tile_count = tile_rows * tile_cols;
    let patch_blend_weights = compute_patch_blend_weights::<F>(patch_size);
    let tile_geom = TileAggregationGeometry {
        patch_size,
        rows,
        cols,
        tile_size,
        tile_cols,
    };
    let agg_eps = F::from_f64_c(AGGREGATION_EPSILON);
    let profile_timing = config.tuning.resolved_profile_timing();
    let transform_cache_capacity = bounded_cache_capacity(
        config.tuning.resolved_transform_cache_capacity(),
        rows,
        cols,
        patch_size,
        total_refs,
        max_matches,
    );
    let kernel_started = profile_timing.then(Instant::now);

    macro_rules! timed {
        ($enabled:expr, $acc:expr, $body:block) => {{
            if $enabled {
                let _t = Instant::now();
                let _ret = { $body };
                $acc += _t.elapsed().as_nanos();
                _ret
            } else {
                $body
            }
        }};
    }

    let worker_layout = WorkerBuffersLayout {
        max_matches,
        patch_size,
        fft2d_row_plan_scratch_len,
        fft2d_col_plan_scratch_len,
        ifft2d_row_plan_scratch_len,
        ifft2d_col_plan_scratch_len,
        fft1d_plan_scratch_len,
        ifft1d_plan_scratch_len,
    };

    let final_result = if total_refs == 0 {
        None
    } else {
        // Use one coordinate chunk per Rayon worker.
        let partial_count = total_refs.min(rayon::current_num_threads().max(1));
        let chunk_len = total_refs.div_ceil(partial_count).max(RAYON_MIN_CHUNK_LEN);
        let chunk_count = total_refs.div_ceil(chunk_len);

        scratch_pool.ensure_chunk_count(chunk_count);
        for chunk in scratch_pool.chunks.iter_mut().take(chunk_count) {
            chunk.prepare(worker_layout, patch_size, transform_cache_capacity);
        }

        (0..chunk_count)
            .into_par_iter()
            .zip(scratch_pool.chunks[..chunk_count].par_iter_mut())
            .map(|(chunk_idx, chunk_scratch)| {
                let chunk_start = chunk_idx * chunk_len;
                let chunk_end = (chunk_start + chunk_len).min(total_refs);
                let mut tile_accumulators: TileAccumulatorVec<F> =
                    (0..tile_count).map(|_| None).collect();
                let mut stats = KernelStageStats::default();

                let KernelChunkScratch {
                    worker,
                    noisy_transform_cache,
                    pilot_transform_cache,
                    ..
                } = chunk_scratch;
                let worker = worker
                    .as_mut()
                    .expect("worker scratch should be prepared before processing");
                let noisy_transform_cache = noisy_transform_cache
                    .as_mut()
                    .expect("noisy transform cache should be prepared before processing");
                let mut pilot_transform_cache = if mode == Bm3dMode::Wiener {
                    Some(
                        pilot_transform_cache
                            .as_mut()
                            .expect("pilot transform cache should be prepared before processing"),
                    )
                } else {
                    None
                };

                for ref_index in chunk_start..chunk_end {
                    let ref_r = ref_row_positions[ref_index / ref_cols];
                    let ref_c = ref_col_positions[ref_index % ref_cols];
                    // 1. Block Matching
                    timed!(profile_timing, stats.block_matching_ns, {
                        block_matching::find_similar_patches_in_place_sum(
                            input_pilot,
                            &integral_sum,
                            (ref_r, ref_c),
                            (patch_size, patch_size),
                            (search_window, search_window),
                            max_matches,
                            search_step,
                            &mut worker.matches,
                        );
                    });
                    let k = worker.matches.len();
                    if k == 0 {
                        continue;
                    }
                    stats.groups += 1;
                    stats.matched_patches += k as u64;

                    // 1.5 Local Noise Level
                    let local_sigma_streak = if use_sigma_map_full {
                        sigma_map[[ref_r, ref_c]]
                    } else if use_sigma_map_row {
                        sigma_map[[0, ref_c]]
                    } else {
                        F::zero()
                    };

                    // Cached Forward 2D transforms
                    timed!(profile_timing, stats.forward_2d_ns, {
                        fill_transformed_group_from_cache(
                            input_noisy,
                            &worker.matches,
                            k,
                            patch_size,
                            use_hadamard,
                            &fft_2d_refs,
                            noisy_transform_cache,
                            &mut worker.complex_work,
                            &mut worker.scratch_2d,
                            &mut worker.fft2d_row_plan_scratch,
                            &mut worker.fft2d_col_plan_scratch,
                            &mut worker.g_noisy_c,
                        );
                        if let Some(pilot_cache) = pilot_transform_cache.as_mut() {
                            fill_transformed_group_from_cache(
                                input_pilot,
                                &worker.matches,
                                k,
                                patch_size,
                                use_hadamard,
                                &fft_2d_refs,
                                pilot_cache,
                                &mut worker.complex_work,
                                &mut worker.scratch_2d,
                                &mut worker.fft2d_row_plan_scratch,
                                &mut worker.fft2d_col_plan_scratch,
                                &mut worker.g_pilot_c,
                            );
                        }
                    });

                    // Forward 1D transforms along group dimension
                    timed!(profile_timing, stats.forward_1d_ns, {
                        let fft_k_plan = &fft_1d_plans_ref[k];
                        apply_forward_1d_transform(
                            &mut worker.g_noisy_c,
                            k,
                            patch_size,
                            fft_k_plan,
                            &mut worker.scratch_1d[..k],
                            &mut worker.fft1d_plan_scratch,
                        );
                        if mode == Bm3dMode::Wiener {
                            apply_forward_1d_transform(
                                &mut worker.g_pilot_c,
                                k,
                                patch_size,
                                fft_k_plan,
                                &mut worker.scratch_1d[..k],
                                &mut worker.fft1d_plan_scratch,
                            );
                        }
                    });

                    // Filtering
                    let mut weight_g = F::one();
                    let spatial_scale = F::usize_as(patch_size);
                    let spatial_scale_sq = spatial_scale * spatial_scale;
                    let threshold_sq = threshold * threshold;
                    timed!(profile_timing, stats.filtering_ns, {
                        match mode {
                            Bm3dMode::HardThreshold => {
                                let mut nz_count = 0usize;
                                let patch_area = patch_size * patch_size;
                                if use_colored_noise {
                                    // Hard threshold map varies per coefficient when colored
                                    // noise PSD is enabled.
                                    let hard_thresholds_sq = &mut worker.coeff_buffer;
                                    for r in 0..patch_size {
                                        for c in 0..patch_size {
                                            hard_thresholds_sq[r * patch_size + c] = {
                                                let sigma_s_dist = sigma_psd[[r, c]];
                                                let effective_sigma_s =
                                                    sigma_s_dist * local_sigma_streak;
                                                let k_f = F::usize_as(k);
                                                let var_r = k_f * scalar_sigma_sq;
                                                let var_s = (k_f * k_f)
                                                    * effective_sigma_s
                                                    * effective_sigma_s;
                                                threshold_sq * (var_r + var_s) * spatial_scale_sq
                                            };
                                        }
                                    }

                                    if let Some(noisy) =
                                        worker.g_noisy_c.as_slice_memory_order_mut()
                                    {
                                        for i in 0..k {
                                            let base = i * patch_area;
                                            for rc in 0..patch_area {
                                                let coeff = noisy[base + rc];
                                                if coeff.norm_sqr() < hard_thresholds_sq[rc] {
                                                    noisy[base + rc] =
                                                        Complex::new(F::zero(), F::zero());
                                                } else {
                                                    nz_count += 1;
                                                }
                                            }
                                        }
                                    } else {
                                        for i in 0..k {
                                            for r in 0..patch_size {
                                                for c in 0..patch_size {
                                                    let coeff = worker.g_noisy_c[[i, r, c]];
                                                    if coeff.norm_sqr()
                                                        < hard_thresholds_sq[r * patch_size + c]
                                                    {
                                                        worker.g_noisy_c[[i, r, c]] =
                                                            Complex::new(F::zero(), F::zero());
                                                    } else {
                                                        nz_count += 1;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    let k_f = F::usize_as(k);
                                    let hard_threshold_sq_scalar =
                                        threshold_sq * (k_f * scalar_sigma_sq) * spatial_scale_sq;
                                    if let Some(noisy) =
                                        worker.g_noisy_c.as_slice_memory_order_mut()
                                    {
                                        for i in 0..k {
                                            let base = i * patch_area;
                                            for rc in 0..patch_area {
                                                let coeff = noisy[base + rc];
                                                if coeff.norm_sqr() < hard_threshold_sq_scalar {
                                                    noisy[base + rc] =
                                                        Complex::new(F::zero(), F::zero());
                                                } else {
                                                    nz_count += 1;
                                                }
                                            }
                                        }
                                    } else {
                                        for i in 0..k {
                                            for r in 0..patch_size {
                                                for c in 0..patch_size {
                                                    let coeff = worker.g_noisy_c[[i, r, c]];
                                                    if coeff.norm_sqr() < hard_threshold_sq_scalar {
                                                        worker.g_noisy_c[[i, r, c]] =
                                                            Complex::new(F::zero(), F::zero());
                                                    } else {
                                                        nz_count += 1;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                if nz_count > 0 {
                                    weight_g = F::one() / (F::usize_as(nz_count) + F::one());
                                }
                            }
                            Bm3dMode::Wiener => {
                                let mut wiener_sum = F::zero();
                                let patch_area = patch_size * patch_size;
                                if use_colored_noise {
                                    // Wiener noise variance map varies per coefficient when
                                    // colored noise PSD is enabled.
                                    let noise_vars = &mut worker.coeff_buffer;
                                    for r in 0..patch_size {
                                        for c in 0..patch_size {
                                            let sigma_s_dist = sigma_psd[[r, c]];
                                            let effective_sigma_s =
                                                sigma_s_dist * local_sigma_streak;
                                            let k_f = F::usize_as(k);
                                            let var_r = k_f * scalar_sigma_sq;
                                            let var_s =
                                                (k_f * k_f) * effective_sigma_s * effective_sigma_s;
                                            noise_vars[r * patch_size + c] =
                                                (var_r + var_s) * spatial_scale_sq;
                                        }
                                    }

                                    if let (Some(noisy), Some(pilot)) = (
                                        worker.g_noisy_c.as_slice_memory_order_mut(),
                                        worker.g_pilot_c.as_slice_memory_order(),
                                    ) {
                                        for i in 0..k {
                                            let base = i * patch_area;
                                            for rc in 0..patch_area {
                                                let p_val = pilot[base + rc];
                                                let p_pow = p_val.norm_sqr();
                                                let n_val = noisy[base + rc];
                                                let w =
                                                    p_pow / (p_pow + noise_vars[rc] + wiener_eps);
                                                noisy[base + rc] = n_val * w;
                                                wiener_sum += w * w;
                                            }
                                        }
                                    } else {
                                        for i in 0..k {
                                            for r in 0..patch_size {
                                                for c in 0..patch_size {
                                                    let p_val = worker.g_pilot_c[[i, r, c]];
                                                    let n_val = worker.g_noisy_c[[i, r, c]];
                                                    let w = p_val.norm_sqr()
                                                        / (p_val.norm_sqr()
                                                            + noise_vars[r * patch_size + c]
                                                            + wiener_eps);
                                                    worker.g_noisy_c[[i, r, c]] = n_val * w;
                                                    wiener_sum += w * w;
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    let noise_var_scalar =
                                        (F::usize_as(k) * scalar_sigma_sq) * spatial_scale_sq;
                                    if let (Some(noisy), Some(pilot)) = (
                                        worker.g_noisy_c.as_slice_memory_order_mut(),
                                        worker.g_pilot_c.as_slice_memory_order(),
                                    ) {
                                        for i in 0..k {
                                            let base = i * patch_area;
                                            for rc in 0..patch_area {
                                                let p_val = pilot[base + rc];
                                                let p_pow = p_val.norm_sqr();
                                                let n_val = noisy[base + rc];
                                                let w =
                                                    p_pow / (p_pow + noise_var_scalar + wiener_eps);
                                                noisy[base + rc] = n_val * w;
                                                wiener_sum += w * w;
                                            }
                                        }
                                    } else {
                                        for i in 0..k {
                                            for r in 0..patch_size {
                                                for c in 0..patch_size {
                                                    let p_val = worker.g_pilot_c[[i, r, c]];
                                                    let n_val = worker.g_noisy_c[[i, r, c]];
                                                    let p_pow = p_val.norm_sqr();
                                                    let w = p_pow
                                                        / (p_pow + noise_var_scalar + wiener_eps);
                                                    worker.g_noisy_c[[i, r, c]] = n_val * w;
                                                    wiener_sum += w * w;
                                                }
                                            }
                                        }
                                    }
                                }
                                weight_g = F::one() / (wiener_sum * scalar_sigma_sq + wiener_eps);
                                if weight_g > max_wiener_weight {
                                    weight_g = max_wiener_weight;
                                }
                            }
                        }
                    });

                    // Inverse 1D transform along group dimension
                    timed!(profile_timing, stats.inverse_1d_ns, {
                        let ifft_k_plan = &ifft_1d_plans_ref[k];
                        apply_inverse_1d_transform(
                            &mut worker.g_noisy_c,
                            k,
                            patch_size,
                            ifft_k_plan,
                            &mut worker.scratch_1d[..k],
                            &mut worker.ifft1d_plan_scratch,
                        );
                    });

                    // Inverse 2D transforms and aggregation
                    for i in 0..k {
                        let matched = &worker.matches[i];
                        let mut complex_slice = worker.g_noisy_c.slice_mut(s![i, .., ..]);
                        timed!(profile_timing, stats.inverse_2d_ns, {
                            if use_hadamard {
                                transforms::wht2d_8x8_inverse_into_view(
                                    complex_slice.view(),
                                    &mut worker.spatial_patch,
                                );
                            } else if patch_size == 8 {
                                if let Some(data) = complex_slice.as_slice_memory_order_mut() {
                                    ifft2d_8x8_inplace_to_real(data, &mut worker.spatial_patch);
                                } else {
                                    transforms::ifft2d_inplace_to_real_with_plan_scratch(
                                        complex_slice,
                                        ifft_2d_row_ref,
                                        ifft_2d_col_ref,
                                        &mut worker.spatial_patch,
                                        &mut worker.scratch_2d,
                                        &mut worker.ifft2d_row_plan_scratch,
                                        &mut worker.ifft2d_col_plan_scratch,
                                    );
                                }
                            } else {
                                transforms::ifft2d_inplace_to_real_with_plan_scratch(
                                    complex_slice,
                                    ifft_2d_row_ref,
                                    ifft_2d_col_ref,
                                    &mut worker.spatial_patch,
                                    &mut worker.scratch_2d,
                                    &mut worker.ifft2d_row_plan_scratch,
                                    &mut worker.ifft2d_col_plan_scratch,
                                );
                            }
                        });
                        timed!(profile_timing, stats.aggregation_ns, {
                            aggregate_patch_into_tiles(
                                &worker.spatial_patch,
                                matched,
                                weight_g,
                                &patch_blend_weights,
                                &tile_geom,
                                &mut tile_accumulators,
                            );
                        });
                    }
                }

                let (hits, misses, evictions) = noisy_transform_cache.stats();
                stats.noisy_cache_hits += hits;
                stats.noisy_cache_misses += misses;
                stats.noisy_cache_evictions += evictions;
                if let Some(cache) = pilot_transform_cache.as_ref() {
                    let (hits, misses, evictions) = cache.stats();
                    stats.pilot_cache_hits += hits;
                    stats.pilot_cache_misses += misses;
                    stats.pilot_cache_evictions += evictions;
                }

                (tile_accumulators, stats)
            })
            .reduce_with(|(mut a_tiles, a_stats), (b_tiles, b_stats)| {
                for (a_slot, b_slot) in a_tiles.iter_mut().zip(b_tiles) {
                    if let Some((b_num, b_den)) = b_slot {
                        if let Some((a_num, a_den)) = a_slot.as_mut() {
                            *a_num += &b_num;
                            *a_den += &b_den;
                        } else {
                            *a_slot = Some((b_num, b_den));
                        }
                    }
                }
                (a_tiles, a_stats.merge(b_stats))
            })
    };
    let (final_tiles, stage_stats) = match final_result {
        Some((tiles, stats)) => (Some(tiles), stats),
        None => (None, KernelStageStats::default()),
    };
    let mut output = input_noisy.to_owned();
    if let Some(tile_accumulators) = final_tiles {
        for (tile_id, tile_entry) in tile_accumulators.into_iter().enumerate() {
            let Some((num_tile, den_tile)) = tile_entry else {
                continue;
            };
            let tile_row = tile_id / tile_cols;
            let tile_col = tile_id % tile_cols;
            let row_start = tile_row * tile_size;
            let col_start = tile_col * tile_size;
            let (tile_h, tile_w) = num_tile.dim();

            for tr in 0..tile_h {
                for tc in 0..tile_w {
                    let den = den_tile[[tr, tc]];
                    if den > agg_eps {
                        output[[row_start + tr, col_start + tc]] = num_tile[[tr, tc]] / den;
                    }
                }
            }
        }
    };

    if profile_timing {
        let total_ns = kernel_started
            .map(|t| t.elapsed().as_nanos())
            .unwrap_or_default();
        let noisy_queries = stage_stats.noisy_cache_hits + stage_stats.noisy_cache_misses;
        let noisy_hit_rate = if noisy_queries > 0 {
            stage_stats.noisy_cache_hits as f64 / noisy_queries as f64
        } else {
            0.0
        };
        let pilot_queries = stage_stats.pilot_cache_hits + stage_stats.pilot_cache_misses;
        let pilot_hit_rate = if pilot_queries > 0 {
            stage_stats.pilot_cache_hits as f64 / pilot_queries as f64
        } else {
            0.0
        };
        eprintln!(
            "bm3d_profile mode={:?} size={}x{} refs={} groups={} matched_patches={} cache_capacity={} noisy_hit_rate={:.3} pilot_hit_rate={:.3} cache_evictions=noisy:{} pilot:{} wall_ms={:.3} block_thread_ms={:.3} fwd2d_thread_ms={:.3} fwd1d_thread_ms={:.3} filter_thread_ms={:.3} inv1d_thread_ms={:.3} inv2d_thread_ms={:.3} agg_thread_ms={:.3}",
            mode,
            rows,
            cols,
            total_refs,
            stage_stats.groups,
            stage_stats.matched_patches,
            transform_cache_capacity,
            noisy_hit_rate,
            pilot_hit_rate,
            stage_stats.noisy_cache_evictions,
            stage_stats.pilot_cache_evictions,
            total_ns as f64 / 1_000_000.0,
            stage_stats.block_matching_ns as f64 / 1_000_000.0,
            stage_stats.forward_2d_ns as f64 / 1_000_000.0,
            stage_stats.forward_1d_ns as f64 / 1_000_000.0,
            stage_stats.filtering_ns as f64 / 1_000_000.0,
            stage_stats.inverse_1d_ns as f64 / 1_000_000.0,
            stage_stats.inverse_2d_ns as f64 / 1_000_000.0,
            stage_stats.aggregation_ns as f64 / 1_000_000.0,
        );
    }

    output
}

/// Run BM3D step on a single 2D image.
pub fn run_bm3d_step<F: Bm3dFloat>(
    input_noisy: ArrayView2<F>,
    input_pilot: ArrayView2<F>,
    mode: Bm3dMode,
    sigma_psd: ArrayView2<F>,
    sigma_map: ArrayView2<F>,
    config: &Bm3dKernelConfig<F>,
    plans: &Bm3dPlans<F>,
) -> Result<Array2<F>, String> {
    if input_pilot.dim() != input_noisy.dim() {
        return Err(format!(
            "Dimension mismatch: input_noisy has shape {:?}, but input_pilot has shape {:?}",
            input_noisy.dim(),
            input_pilot.dim()
        ));
    }
    if sigma_map.dim() != input_noisy.dim()
        && sigma_map.dim() != (1, input_noisy.dim().1)
        && sigma_map.dim() != (1, 1)
    {
        return Err(format!(
            "Sigma map dimension mismatch: expected {:?}, (1, {}), or (1, 1), got {:?}",
            input_noisy.dim(),
            input_noisy.dim().1,
            sigma_map.dim()
        ));
    }
    check_kernel_strides(config)?;
    let (rows, cols) = input_noisy.dim();
    check_image_size(rows, cols, config.patch_size)?;

    Ok(run_bm3d_kernel(
        input_noisy,
        input_pilot,
        mode,
        sigma_psd,
        sigma_map,
        config,
        plans,
    ))
}

/// Run BM3D step on a 3D stack of images.
///
/// An optional `progress_fn` callback is invoked after each slice with
/// `(completed, total)` counts, enabling progress reporting from higher layers.
/// If the callback returns `Err`, the loop aborts and the error is propagated.
pub fn run_bm3d_step_stack<F: Bm3dFloat>(
    input_noisy: ArrayView3<F>,
    input_pilot: ArrayView3<F>,
    mode: Bm3dMode,
    sigma_psd: ArrayView2<F>,
    sigma_map: ArrayView3<F>,
    config: &Bm3dKernelConfig<F>,
    plans: &Bm3dPlans<F>,
    progress_fn: Option<&dyn Fn(usize, usize) -> Result<(), String>>,
) -> Result<Array3<F>, String> {
    let (n, rows, cols) = input_noisy.dim();
    if input_pilot.dim() != (n, rows, cols) {
        return Err(format!(
            "Stack dimension mismatch: input_noisy has shape {:?}, but input_pilot has shape {:?}",
            input_noisy.dim(),
            input_pilot.dim()
        ));
    }
    if sigma_map.dim() != (n, rows, cols)
        && sigma_map.dim() != (n, 1, cols)
        && sigma_map.dim() != (1, 1, 1)
    {
        return Err(format!(
            "Sigma map dimension mismatch: expected {:?}, ({}, 1, {}), or (1, 1, 1), got {:?}",
            (n, rows, cols),
            n,
            cols,
            sigma_map.dim()
        ));
    }
    check_kernel_strides(config)?;
    check_image_size(rows, cols, config.patch_size)?;

    let mut output = Array3::<F>::zeros((n, rows, cols));
    let mut scratch_pool = KernelScratchPool::<F>::new();
    // Process one slice at a time.
    for i in 0..n {
        let noisy_slice = input_noisy.index_axis(Axis(0), i);
        let pilot_slice = input_pilot.index_axis(Axis(0), i);
        let map_slice = if sigma_map.dim() == (1, 1, 1) {
            sigma_map.index_axis(Axis(0), 0) // Dummy view
        } else {
            sigma_map.index_axis(Axis(0), i)
        };

        let res = run_bm3d_kernel_with_scratch(
            noisy_slice,
            pilot_slice,
            mode,
            sigma_psd,
            map_slice,
            config,
            plans,
            &mut scratch_pool,
        );
        output.slice_mut(s![i, .., ..]).assign(&res);

        if let Some(cb) = &progress_fn {
            cb(i + 1, n)?;
        }
    }
    Ok(output)
}

/// Test function for block matching (used for debugging/validation).
pub fn test_block_matching<F: Bm3dFloat>(
    input: ArrayView2<F>,
    ref_r: usize,
    ref_c: usize,
    patch_size: usize,
    search_win: usize,
    max_matches: usize,
) -> Vec<(usize, usize, F)> {
    let (sum_img, sq_sum_img) = block_matching::compute_integral_images(input);
    let matches = block_matching::find_similar_patches(
        input,
        &sum_img,
        &sq_sum_img,
        (ref_r, ref_c),
        (patch_size, patch_size),
        (search_win, search_win),
        max_matches,
        1,
    );
    matches
        .into_iter()
        .map(|m| (m.row, m.col, m.distance))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, Array3};
    use rustfft::FftPlanner;

    // Helper: Simple Linear Congruential Generator for deterministic "random" test data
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
            // Generate f32 in range [0.0, 1.0)
            let u = self.next_u64();
            (u >> 40) as f32 / (1u64 << 24) as f32
        }

        // Box-Muller approximation for Gaussian noise
        fn next_gaussian(&mut self) -> f32 {
            let u1 = self.next_f32().max(1e-10);
            let u2 = self.next_f32();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
        }
    }

    // Helper: Generate deterministic "random" matrix in [0, 1]
    fn random_matrix(rows: usize, cols: usize, seed: u64) -> Array2<f32> {
        let mut rng = SimpleLcg::new(seed);
        Array2::from_shape_fn((rows, cols), |_| rng.next_f32())
    }

    // Helper: Generate deterministic 3D stack
    fn random_stack(depth: usize, rows: usize, cols: usize, seed: u64) -> Array3<f32> {
        let mut rng = SimpleLcg::new(seed);
        Array3::from_shape_fn((depth, rows, cols), |_| rng.next_f32())
    }

    // Helper: Add Gaussian noise to image
    fn add_gaussian_noise(image: &Array2<f32>, noise_std: f32, seed: u64) -> Array2<f32> {
        let mut rng = SimpleLcg::new(seed);
        let (rows, cols) = image.dim();
        Array2::from_shape_fn((rows, cols), |(r, c)| {
            (image[[r, c]] + rng.next_gaussian() * noise_std).clamp(0.0, 1.0)
        })
    }

    // Helper: Add Gaussian noise to 3D stack
    fn add_gaussian_noise_stack(stack: &Array3<f32>, noise_std: f32, seed: u64) -> Array3<f32> {
        let mut rng = SimpleLcg::new(seed);
        let (depth, rows, cols) = stack.dim();
        Array3::from_shape_fn((depth, rows, cols), |(d, r, c)| {
            (stack[[d, r, c]] + rng.next_gaussian() * noise_std).clamp(0.0, 1.0)
        })
    }

    // Helper: Mean squared error
    fn mse(a: &Array2<f32>, b: &Array2<f32>) -> f32 {
        assert_eq!(a.dim(), b.dim());
        let sum_sq: f32 = a.iter().zip(b.iter()).map(|(x, y)| (x - y).powi(2)).sum();
        sum_sq / (a.len() as f32)
    }

    // Helper: MSE for 3D stack
    fn mse_stack(a: &Array3<f32>, b: &Array3<f32>) -> f32 {
        assert_eq!(a.dim(), b.dim());
        let sum_sq: f32 = a.iter().zip(b.iter()).map(|(x, y)| (x - y).powi(2)).sum();
        sum_sq / (a.len() as f32)
    }

    #[test]
    fn test_hadamard_override_precedence_over_env() {
        // Env alone can enable fast path for 8x8 patches.
        assert!(resolve_use_hadamard_decision(8, None, None, Some("1")));
        // Explicit disable must take precedence over env enable.
        assert!(!resolve_use_hadamard_decision(
            8,
            None,
            Some(false),
            Some("1")
        ));
        // Explicit enable must take precedence over env disable.
        assert!(resolve_use_hadamard_decision(
            8,
            None,
            Some(true),
            Some("0")
        ));
        // Per-call override must beat explicit/env defaults.
        assert!(!resolve_use_hadamard_decision(
            8,
            Some(false),
            Some(true),
            Some("1")
        ));
        // Non-8x8 patches never use Hadamard fast path.
        assert!(!resolve_use_hadamard_decision(
            7,
            Some(true),
            Some(true),
            Some("1")
        ));
    }

    #[test]
    fn tuning_field_wins_over_env_and_default() {
        assert_eq!(resolve_usize(Some(7), Some("9"), 512), 7);
        assert_eq!(resolve_usize(Some(0), Some("9"), 512), 0);
        assert_eq!(resolve_usize(None, Some("9"), 512), 9);
        assert_eq!(resolve_usize(None, Some(" 9 "), 512), 512);
        assert_eq!(resolve_usize(None, Some(""), 512), 512);
        assert_eq!(resolve_usize(None, Some("many"), 512), 512);
        assert_eq!(resolve_usize(None, None, 512), 512);
    }

    #[test]
    fn cache_capacity_is_bounded_by_requested_transforms() {
        assert_eq!(bounded_cache_capacity(usize::MAX, 256, 256, 256, 1, 16), 1);
        assert_eq!(bounded_cache_capacity(usize::MAX, 512, 512, 256, 4, 1), 4);
        assert_eq!(
            bounded_cache_capacity(usize::MAX, 64, 32, 8, 200, 16),
            57 * 25
        );
        assert_eq!(bounded_cache_capacity(512, 256, 256, 8, 4000, 16), 512);
        assert_eq!(bounded_cache_capacity(0, 256, 256, 8, 4000, 16), 0);
    }

    #[test]
    fn tile_size_skips_zero_and_covers_the_patch() {
        assert_eq!(resolve_tile_size(Some(64), Some("32"), 8), 64);
        assert_eq!(
            resolve_tile_size(Some(0), Some("32"), 8),
            AGGREGATION_TILE_SIZE
        );
        assert_eq!(resolve_tile_size(None, Some("32"), 8), 32);
        assert_eq!(
            resolve_tile_size(None, Some(" 32 "), 8),
            AGGREGATION_TILE_SIZE
        );
        assert_eq!(resolve_tile_size(None, Some("0"), 8), AGGREGATION_TILE_SIZE);
        assert_eq!(resolve_tile_size(Some(4), None, 8), 8);
    }

    #[test]
    fn test_fft2d_8x8_specialized_matches_rustfft() {
        let image = random_matrix(16, 16, 0x1234_5678);
        let mut specialized = vec![Complex::new(0.0f32, 0.0f32); 64];
        fft2d_8x8_strided_patch_into(
            image.as_slice().expect("image should be contiguous"),
            16,
            3,
            5,
            &mut specialized,
        );

        let patch = Array2::from_shape_fn((8, 8), |(r, c)| image[[3 + r, 5 + c]]);
        let mut planner = FftPlanner::new();
        let fft_row = planner.plan_fft_forward(8);
        let fft_col = planner.plan_fft_forward(8);
        let reference = transforms::fft2d(patch.view(), &fft_row, &fft_col);
        let reference_data = reference
            .as_slice_memory_order()
            .expect("reference should be contiguous");

        for i in 0..64 {
            let dr = (specialized[i].re - reference_data[i].re).abs();
            let di = (specialized[i].im - reference_data[i].im).abs();
            assert!(
                dr < 1e-4 && di < 1e-4,
                "mismatch at {}: specialized={:?} reference={:?}",
                i,
                specialized[i],
                reference_data[i]
            );
        }
    }

    #[test]
    fn test_ifft2d_8x8_specialized_matches_rustfft() {
        let image = random_matrix(16, 16, 0x8765_4321);
        let patch = Array2::from_shape_fn((8, 8), |(r, c)| image[[2 + r, 4 + c]]);
        let mut planner = FftPlanner::new();
        let fft_row = planner.plan_fft_forward(8);
        let fft_col = planner.plan_fft_forward(8);
        let ifft_row = planner.plan_fft_inverse(8);
        let ifft_col = planner.plan_fft_inverse(8);
        let freq = transforms::fft2d(patch.view(), &fft_row, &fft_col);

        let mut specialized_freq = freq
            .as_slice_memory_order()
            .expect("freq should be contiguous")
            .to_vec();
        let mut specialized_spatial = Array2::<f32>::zeros((8, 8));
        ifft2d_8x8_inplace_to_real(&mut specialized_freq, &mut specialized_spatial);

        let reference_spatial = transforms::ifft2d(&freq, &ifft_row, &ifft_col);
        for r in 0..8 {
            for c in 0..8 {
                let d = (specialized_spatial[[r, c]] - reference_spatial[[r, c]]).abs();
                assert!(
                    d < 1e-4,
                    "ifft mismatch at ({}, {}): specialized={} reference={}",
                    r,
                    c,
                    specialized_spatial[[r, c]],
                    reference_spatial[[r, c]]
                );
            }
        }
    }

    fn stitch_tiles_to_full(
        tile_accumulators: TileAccumulatorVec<f32>,
        rows: usize,
        cols: usize,
        tile_size: usize,
        tile_cols: usize,
    ) -> (Array2<f32>, Array2<f32>) {
        let mut numerator = Array2::<f32>::zeros((rows, cols));
        let mut denominator = Array2::<f32>::zeros((rows, cols));
        for (tile_id, tile_entry) in tile_accumulators.into_iter().enumerate() {
            let Some((num_tile, den_tile)) = tile_entry else {
                continue;
            };
            let tile_row = tile_id / tile_cols;
            let tile_col = tile_id % tile_cols;
            let row_start = tile_row * tile_size;
            let col_start = tile_col * tile_size;
            let (tile_h, tile_w) = num_tile.dim();
            numerator
                .slice_mut(s![
                    row_start..row_start + tile_h,
                    col_start..col_start + tile_w
                ])
                .assign(&num_tile);
            denominator
                .slice_mut(s![
                    row_start..row_start + tile_h,
                    col_start..col_start + tile_w
                ])
                .assign(&den_tile);
        }
        (numerator, denominator)
    }

    fn aggregate_patch_reference(
        spatial: &Array2<f32>,
        m: &PatchMatch<f32>,
        weight: f32,
        patch_blend_weights: &Array2<f32>,
        patch_size: usize,
        rows: usize,
        cols: usize,
    ) -> (Array2<f32>, Array2<f32>) {
        let mut numerator = Array2::<f32>::zeros((rows, cols));
        let mut denominator = Array2::<f32>::zeros((rows, cols));
        for pr in 0..patch_size {
            for pc in 0..patch_size {
                let tr = m.row + pr;
                let tc = m.col + pc;
                if tr < rows && tc < cols {
                    let w = weight * patch_blend_weights[[pr, pc]];
                    numerator[[tr, tc]] += spatial[[pr, pc]] * w;
                    denominator[[tr, tc]] += w;
                }
            }
        }
        (numerator, denominator)
    }

    // Default test parameters (small for speed)
    const TEST_PATCH_SIZE: usize = 8;
    const TEST_STEP_SIZE: usize = 4;
    const TEST_SEARCH_WINDOW: usize = 16;
    const TEST_MAX_MATCHES: usize = 8;
    const TEST_THRESHOLD: f32 = 2.7;
    const TEST_SIGMA_RANDOM: f32 = 0.05;

    // Create dummy sigma arrays (no colored noise, no streak map)
    fn dummy_sigma_psd() -> Array2<f32> {
        Array2::zeros((1, 1))
    }

    fn dummy_sigma_map_2d() -> Array2<f32> {
        Array2::zeros((1, 1))
    }

    fn dummy_sigma_map_3d() -> Array3<f32> {
        Array3::zeros((1, 1, 1))
    }

    fn run_bm3d_step(
        input_noisy: ndarray::ArrayView2<f32>,
        input_pilot: ndarray::ArrayView2<f32>,
        mode: Bm3dMode,
        sigma_psd: ndarray::ArrayView2<f32>,
        sigma_map: ndarray::ArrayView2<f32>,
        sigma_random: f32,
        threshold: f32,
        patch_size: usize,
        step_size: usize,
        search_window: usize,
        max_matches: usize,
        plans: &Bm3dPlans<f32>,
    ) -> Result<Array2<f32>, String> {
        let config = Bm3dKernelConfig {
            sigma_random,
            threshold,
            patch_size,
            step_size,
            search_window,
            max_matches,
            search_step: step_size,
            use_hadamard_fast_path: None,
            tuning: Default::default(),
        };
        super::run_bm3d_step(
            input_noisy,
            input_pilot,
            mode,
            sigma_psd,
            sigma_map,
            &config,
            plans,
        )
    }

    fn run_bm3d_step_stack(
        input_noisy: ndarray::ArrayView3<f32>,
        input_pilot: ndarray::ArrayView3<f32>,
        mode: Bm3dMode,
        sigma_psd: ndarray::ArrayView2<f32>,
        sigma_map: ndarray::ArrayView3<f32>,
        sigma_random: f32,
        threshold: f32,
        patch_size: usize,
        step_size: usize,
        search_window: usize,
        max_matches: usize,
        plans: &Bm3dPlans<f32>,
    ) -> Result<Array3<f32>, String> {
        let config = Bm3dKernelConfig {
            sigma_random,
            threshold,
            patch_size,
            step_size,
            search_window,
            max_matches,
            search_step: step_size,
            use_hadamard_fast_path: None,
            tuning: Default::default(),
        };
        super::run_bm3d_step_stack(
            input_noisy,
            input_pilot,
            mode,
            sigma_psd,
            sigma_map,
            &config,
            plans,
            None,
        )
    }

    #[test]
    fn test_aggregate_patch_into_tiles_matches_reference() {
        let rows = 16usize;
        let cols = 16usize;
        let weight = 0.75f32;

        for (patch_size, tile_size, row, col) in [(4usize, 8usize, 2usize, 3usize), (8, 6, 4, 5)] {
            let spatial = Array2::from_shape_fn((patch_size, patch_size), |(r, c)| {
                1.0 + (r * patch_size + c) as f32 * 0.01
            });
            let m = PatchMatch {
                row,
                col,
                distance: 0.0,
            };

            let tile_rows = rows.div_ceil(tile_size).max(1);
            let tile_cols = cols.div_ceil(tile_size).max(1);
            let tile_count = tile_rows * tile_cols;
            let mut tile_accumulators: TileAccumulatorVec<f32> =
                (0..tile_count).map(|_| None).collect();
            let patch_blend_weights = compute_patch_blend_weights::<f32>(patch_size);

            aggregate_patch_into_tiles(
                &spatial,
                &m,
                weight,
                &patch_blend_weights,
                &TileAggregationGeometry {
                    patch_size,
                    rows,
                    cols,
                    tile_size,
                    tile_cols,
                },
                &mut tile_accumulators,
            );

            let (num_ref, den_ref) = aggregate_patch_reference(
                &spatial,
                &m,
                weight,
                &patch_blend_weights,
                patch_size,
                rows,
                cols,
            );
            let (num_tiled, den_tiled) =
                stitch_tiles_to_full(tile_accumulators, rows, cols, tile_size, tile_cols);

            for r in 0..rows {
                for c in 0..cols {
                    assert!(
                        (num_ref[[r, c]] - num_tiled[[r, c]]).abs() < 1e-6,
                        "Numerator mismatch at ({}, {})",
                        r,
                        c
                    );
                    assert!(
                        (den_ref[[r, c]] - den_tiled[[r, c]]).abs() < 1e-6,
                        "Denominator mismatch at ({}, {})",
                        r,
                        c
                    );
                }
            }
        }
    }

    // ==================== Smoke Tests ====================

    #[test]
    fn test_hard_thresholding_smoke() {
        let image = random_matrix(32, 32, 12345);
        let sigma_psd = dummy_sigma_psd();
        let sigma_map = dummy_sigma_map_2d();
        let plans = Bm3dPlans::new(TEST_PATCH_SIZE, TEST_MAX_MATCHES);

        let output = run_bm3d_step(
            image.view(),
            image.view(), // pilot = noisy for first pass
            Bm3dMode::HardThreshold,
            sigma_psd.view(),
            sigma_map.view(),
            TEST_SIGMA_RANDOM,
            TEST_THRESHOLD,
            TEST_PATCH_SIZE,
            TEST_STEP_SIZE,
            TEST_SEARCH_WINDOW,
            TEST_MAX_MATCHES,
            &plans,
        )
        .unwrap();

        // Should complete without panic and produce valid output
        assert_eq!(output.dim(), image.dim());
        assert!(
            output.iter().all(|&x| x.is_finite()),
            "Output contains non-finite values"
        );
    }

    #[test]
    fn test_wiener_filtering_smoke() {
        let image = random_matrix(32, 32, 54321);
        let sigma_psd = dummy_sigma_psd();
        let sigma_map = dummy_sigma_map_2d();
        let plans = Bm3dPlans::new(TEST_PATCH_SIZE, TEST_MAX_MATCHES);

        let output = run_bm3d_step(
            image.view(),
            image.view(),
            Bm3dMode::Wiener,
            sigma_psd.view(),
            sigma_map.view(),
            TEST_SIGMA_RANDOM,
            0.0, // threshold not used for Wiener
            TEST_PATCH_SIZE,
            TEST_STEP_SIZE,
            TEST_SEARCH_WINDOW,
            TEST_MAX_MATCHES,
            &plans,
        )
        .unwrap();

        assert_eq!(output.dim(), image.dim());
        assert!(
            output.iter().all(|&x| x.is_finite()),
            "Output contains non-finite values"
        );
    }

    #[test]
    fn test_hard_thresholding_stack_smoke() {
        let stack = random_stack(4, 32, 32, 11111);
        let sigma_psd = dummy_sigma_psd();
        let sigma_map = dummy_sigma_map_3d();
        let plans = Bm3dPlans::new(TEST_PATCH_SIZE, TEST_MAX_MATCHES);

        let output = run_bm3d_step_stack(
            stack.view(),
            stack.view(),
            Bm3dMode::HardThreshold,
            sigma_psd.view(),
            sigma_map.view(),
            TEST_SIGMA_RANDOM,
            TEST_THRESHOLD,
            TEST_PATCH_SIZE,
            TEST_STEP_SIZE,
            TEST_SEARCH_WINDOW,
            TEST_MAX_MATCHES,
            &plans,
        )
        .unwrap();

        assert_eq!(output.dim(), stack.dim());
        assert!(
            output.iter().all(|&x| x.is_finite()),
            "Output contains non-finite values"
        );
    }

    #[test]
    fn test_wiener_filtering_stack_smoke() {
        let stack = random_stack(4, 32, 32, 22222);
        let sigma_psd = dummy_sigma_psd();
        let sigma_map = dummy_sigma_map_3d();
        let plans = Bm3dPlans::new(TEST_PATCH_SIZE, TEST_MAX_MATCHES);

        let output = run_bm3d_step_stack(
            stack.view(),
            stack.view(),
            Bm3dMode::Wiener,
            sigma_psd.view(),
            sigma_map.view(),
            TEST_SIGMA_RANDOM,
            0.0,
            TEST_PATCH_SIZE,
            TEST_STEP_SIZE,
            TEST_SEARCH_WINDOW,
            TEST_MAX_MATCHES,
            &plans,
        )
        .unwrap();

        assert_eq!(output.dim(), stack.dim());
        assert!(
            output.iter().all(|&x| x.is_finite()),
            "Output contains non-finite values"
        );
    }

    // ==================== Output Shape Tests ====================

    #[test]
    fn test_hard_thresholding_preserves_shape() {
        for (rows, cols) in [(32, 32), (48, 64), (64, 48)] {
            let image = random_matrix(rows, cols, (rows * 100 + cols) as u64);
            let sigma_psd = dummy_sigma_psd();
            let sigma_map = dummy_sigma_map_2d();
            let plans = Bm3dPlans::new(TEST_PATCH_SIZE, TEST_MAX_MATCHES);

            let output = run_bm3d_step(
                image.view(),
                image.view(),
                Bm3dMode::HardThreshold,
                sigma_psd.view(),
                sigma_map.view(),
                TEST_SIGMA_RANDOM,
                TEST_THRESHOLD,
                TEST_PATCH_SIZE,
                TEST_STEP_SIZE,
                TEST_SEARCH_WINDOW,
                TEST_MAX_MATCHES,
                &plans,
            )
            .unwrap();

            assert_eq!(
                output.dim(),
                (rows, cols),
                "Output shape mismatch for {}x{}",
                rows,
                cols
            );
        }
    }

    #[test]
    fn test_wiener_filtering_preserves_shape() {
        let image = random_matrix(40, 56, 33333);
        let sigma_psd = dummy_sigma_psd();
        let sigma_map = dummy_sigma_map_2d();
        let plans = Bm3dPlans::new(TEST_PATCH_SIZE, TEST_MAX_MATCHES);

        let output = run_bm3d_step(
            image.view(),
            image.view(),
            Bm3dMode::Wiener,
            sigma_psd.view(),
            sigma_map.view(),
            TEST_SIGMA_RANDOM,
            0.0,
            TEST_PATCH_SIZE,
            TEST_STEP_SIZE,
            TEST_SEARCH_WINDOW,
            TEST_MAX_MATCHES,
            &plans,
        )
        .unwrap();

        assert_eq!(output.dim(), image.dim());
    }

    #[test]
    fn test_stack_preserves_shape() {
        let stack = random_stack(5, 40, 48, 44444);
        let sigma_psd = dummy_sigma_psd();
        let sigma_map = dummy_sigma_map_3d();
        let plans = Bm3dPlans::new(TEST_PATCH_SIZE, TEST_MAX_MATCHES);

        let output = run_bm3d_step_stack(
            stack.view(),
            stack.view(),
            Bm3dMode::HardThreshold,
            sigma_psd.view(),
            sigma_map.view(),
            TEST_SIGMA_RANDOM,
            TEST_THRESHOLD,
            TEST_PATCH_SIZE,
            TEST_STEP_SIZE,
            TEST_SEARCH_WINDOW,
            TEST_MAX_MATCHES,
            &plans,
        )
        .unwrap();

        assert_eq!(output.dim(), stack.dim());
    }

    // ==================== Behavioral Sanity Tests ====================

    #[test]
    fn test_denoising_modifies_noisy_input() {
        let clean = random_matrix(32, 32, 55555);
        let noisy = add_gaussian_noise(&clean, 0.1, 66666);
        let sigma_psd = dummy_sigma_psd();
        let sigma_map = dummy_sigma_map_2d();
        let plans = Bm3dPlans::new(TEST_PATCH_SIZE, TEST_MAX_MATCHES);

        let output = run_bm3d_step(
            noisy.view(),
            noisy.view(),
            Bm3dMode::HardThreshold,
            sigma_psd.view(),
            sigma_map.view(),
            0.1, // Match noise level
            TEST_THRESHOLD,
            TEST_PATCH_SIZE,
            TEST_STEP_SIZE,
            TEST_SEARCH_WINDOW,
            TEST_MAX_MATCHES,
            &plans,
        )
        .unwrap();

        // Output should differ from input (denoising did something)
        let diff = mse(&output, &noisy);
        assert!(
            diff > 1e-6,
            "Denoising should modify the input, but MSE was {}",
            diff
        );
    }

    #[test]
    fn test_denoising_reduces_noise() {
        // Use a smooth gradient image which BM3D can exploit
        let clean = Array2::from_shape_fn((64, 64), |(r, c)| {
            // Smooth gradient with some structure
            0.5 + 0.3 * ((r as f32 / 64.0).sin() + (c as f32 / 64.0).cos())
        });
        let noisy = add_gaussian_noise(&clean, 0.1, 88888);
        let sigma_psd = dummy_sigma_psd();
        let sigma_map = dummy_sigma_map_2d();
        let plans = Bm3dPlans::new(8, 16);

        let output = run_bm3d_step(
            noisy.view(),
            noisy.view(),
            Bm3dMode::HardThreshold,
            sigma_psd.view(),
            sigma_map.view(),
            0.1,
            2.7, // Standard HT threshold
            8,   // patch_size
            2,   // smaller step for better coverage
            24,  // larger search window
            16,  // more matches
            &plans,
        )
        .unwrap();

        let mse_before = mse(&noisy, &clean);
        let mse_after = mse(&output, &clean);

        // Denoising should reduce MSE, or at minimum not increase it significantly
        assert!(
            mse_after < mse_before * 1.5,
            "Denoising should not significantly increase MSE: before={}, after={}",
            mse_before,
            mse_after
        );
    }

    #[test]
    fn test_constant_image_approximately_unchanged() {
        // Uniform image with no noise - output should be similar to input
        let constant_val = 0.5f32;
        let image = Array2::<f32>::from_elem((32, 32), constant_val);
        let sigma_psd = dummy_sigma_psd();
        let sigma_map = dummy_sigma_map_2d();
        let plans = Bm3dPlans::new(TEST_PATCH_SIZE, TEST_MAX_MATCHES);

        let output = run_bm3d_step(
            image.view(),
            image.view(),
            Bm3dMode::HardThreshold,
            sigma_psd.view(),
            sigma_map.view(),
            0.01, // Very low noise
            TEST_THRESHOLD,
            TEST_PATCH_SIZE,
            TEST_STEP_SIZE,
            TEST_SEARCH_WINDOW,
            TEST_MAX_MATCHES,
            &plans,
        )
        .unwrap();

        // Output should be very close to input for constant image
        let max_diff = output
            .iter()
            .map(|&x| (x - constant_val).abs())
            .fold(0.0f32, f32::max);

        assert!(
            max_diff < 0.01,
            "Constant image should remain approximately unchanged, max_diff={}",
            max_diff
        );
    }

    #[test]
    fn test_output_in_valid_range() {
        // Input in [0, 1] should produce reasonable output (no NaN, no extreme values)
        let image = random_matrix(32, 32, 99999);
        let sigma_psd = dummy_sigma_psd();
        let sigma_map = dummy_sigma_map_2d();
        let plans = Bm3dPlans::new(TEST_PATCH_SIZE, TEST_MAX_MATCHES);

        let output = run_bm3d_step(
            image.view(),
            image.view(),
            Bm3dMode::HardThreshold,
            sigma_psd.view(),
            sigma_map.view(),
            TEST_SIGMA_RANDOM,
            TEST_THRESHOLD,
            TEST_PATCH_SIZE,
            TEST_STEP_SIZE,
            TEST_SEARCH_WINDOW,
            TEST_MAX_MATCHES,
            &plans,
        )
        .unwrap();

        for &val in output.iter() {
            assert!(val.is_finite(), "Output contains non-finite value");
            assert!(
                (-1.0..=2.0).contains(&val),
                "Output value {} outside reasonable range",
                val
            );
        }
    }

    #[test]
    fn test_stack_denoising_reduces_noise() {
        // Use structured images (smooth gradients) that BM3D can exploit
        let clean = Array3::from_shape_fn((3, 64, 64), |(d, r, c)| {
            // Different smooth patterns per slice
            0.5 + 0.3 * ((r as f32 / 64.0 + d as f32 * 0.1).sin() + (c as f32 / 64.0).cos())
        });
        let noisy = add_gaussian_noise_stack(&clean, 0.1, 33344);
        let sigma_psd = dummy_sigma_psd();
        let sigma_map = dummy_sigma_map_3d();
        let plans = Bm3dPlans::new(8, 16);

        let output = run_bm3d_step_stack(
            noisy.view(),
            noisy.view(),
            Bm3dMode::HardThreshold,
            sigma_psd.view(),
            sigma_map.view(),
            0.1,
            2.7,
            8,
            2,
            24,
            16,
            &plans,
        )
        .unwrap();

        let mse_before = mse_stack(&noisy, &clean);
        let mse_after = mse_stack(&output, &clean);

        // Denoising should not significantly increase MSE
        assert!(
            mse_after < mse_before * 1.5,
            "Stack denoising should not significantly increase MSE: before={}, after={}",
            mse_before,
            mse_after
        );
    }

    // ==================== Parameter Variation Tests ====================

    #[test]
    fn test_different_patch_sizes() {
        for patch_size in [4, 8] {
            let image = random_matrix(32, 32, (patch_size * 1000) as u64);
            let sigma_psd = dummy_sigma_psd();
            let sigma_map = dummy_sigma_map_2d();
            let plans = Bm3dPlans::new(patch_size, TEST_MAX_MATCHES);

            let output = run_bm3d_step(
                image.view(),
                image.view(),
                Bm3dMode::HardThreshold,
                sigma_psd.view(),
                sigma_map.view(),
                TEST_SIGMA_RANDOM,
                TEST_THRESHOLD,
                patch_size,
                patch_size / 2, // step = patch/2
                TEST_SEARCH_WINDOW,
                TEST_MAX_MATCHES,
                &plans,
            )
            .unwrap();

            assert_eq!(
                output.dim(),
                image.dim(),
                "Shape mismatch for patch_size={}",
                patch_size
            );
            assert!(
                output.iter().all(|&x| x.is_finite()),
                "Non-finite values for patch_size={}",
                patch_size
            );
        }
    }

    #[test]
    fn test_different_search_windows() {
        let image = random_matrix(48, 48, 55566);
        let sigma_psd = dummy_sigma_psd();
        let sigma_map = dummy_sigma_map_2d();

        for search_window in [8, 16, 24] {
            let plans = Bm3dPlans::new(TEST_PATCH_SIZE, TEST_MAX_MATCHES);

            let output = run_bm3d_step(
                image.view(),
                image.view(),
                Bm3dMode::HardThreshold,
                sigma_psd.view(),
                sigma_map.view(),
                TEST_SIGMA_RANDOM,
                TEST_THRESHOLD,
                TEST_PATCH_SIZE,
                TEST_STEP_SIZE,
                search_window,
                TEST_MAX_MATCHES,
                &plans,
            )
            .unwrap();

            assert_eq!(
                output.dim(),
                image.dim(),
                "Shape mismatch for search_window={}",
                search_window
            );
        }
    }

    #[test]
    fn test_different_max_matches() {
        let image = random_matrix(32, 32, 77788);
        let sigma_psd = dummy_sigma_psd();
        let sigma_map = dummy_sigma_map_2d();

        for max_matches in [4, 8, 16] {
            let plans = Bm3dPlans::new(TEST_PATCH_SIZE, max_matches);

            let output = run_bm3d_step(
                image.view(),
                image.view(),
                Bm3dMode::HardThreshold,
                sigma_psd.view(),
                sigma_map.view(),
                TEST_SIGMA_RANDOM,
                TEST_THRESHOLD,
                TEST_PATCH_SIZE,
                TEST_STEP_SIZE,
                TEST_SEARCH_WINDOW,
                max_matches,
                &plans,
            )
            .unwrap();

            assert_eq!(
                output.dim(),
                image.dim(),
                "Shape mismatch for max_matches={}",
                max_matches
            );
        }
    }

    // ==================== Edge Case Tests ====================

    #[test]
    fn test_minimum_viable_image() {
        // Smallest image that fits patch_size + some margin
        let min_size = TEST_PATCH_SIZE + 2;
        let image = random_matrix(min_size, min_size, 99911);
        let sigma_psd = dummy_sigma_psd();
        let sigma_map = dummy_sigma_map_2d();
        let plans = Bm3dPlans::new(TEST_PATCH_SIZE, 4);

        let output = run_bm3d_step(
            image.view(),
            image.view(),
            Bm3dMode::HardThreshold,
            sigma_psd.view(),
            sigma_map.view(),
            TEST_SIGMA_RANDOM,
            TEST_THRESHOLD,
            TEST_PATCH_SIZE,
            1,               // step=1 for small image
            TEST_PATCH_SIZE, // small search window
            4,               // fewer matches
            &plans,
        )
        .unwrap();

        assert_eq!(output.dim(), image.dim());
    }

    #[test]
    fn test_single_slice_stack() {
        // Stack with depth=1 should degenerate to 2D-like behavior
        let stack = random_stack(1, 32, 32, 88899);
        let sigma_psd = dummy_sigma_psd();
        let sigma_map = dummy_sigma_map_3d();
        let plans = Bm3dPlans::new(TEST_PATCH_SIZE, TEST_MAX_MATCHES);

        let output = run_bm3d_step_stack(
            stack.view(),
            stack.view(),
            Bm3dMode::HardThreshold,
            sigma_psd.view(),
            sigma_map.view(),
            TEST_SIGMA_RANDOM,
            TEST_THRESHOLD,
            TEST_PATCH_SIZE,
            TEST_STEP_SIZE,
            TEST_SEARCH_WINDOW,
            TEST_MAX_MATCHES,
            &plans,
        )
        .unwrap();

        assert_eq!(output.dim(), (1, 32, 32));
        assert!(output.iter().all(|&x| x.is_finite()));
    }

    #[test]
    fn test_non_square_image() {
        // 32x64 non-square image
        let image = random_matrix(32, 64, 12399);
        let sigma_psd = dummy_sigma_psd();
        let sigma_map = dummy_sigma_map_2d();
        let plans = Bm3dPlans::new(TEST_PATCH_SIZE, TEST_MAX_MATCHES);

        let output = run_bm3d_step(
            image.view(),
            image.view(),
            Bm3dMode::HardThreshold,
            sigma_psd.view(),
            sigma_map.view(),
            TEST_SIGMA_RANDOM,
            TEST_THRESHOLD,
            TEST_PATCH_SIZE,
            TEST_STEP_SIZE,
            TEST_SEARCH_WINDOW,
            TEST_MAX_MATCHES,
            &plans,
        )
        .unwrap();

        assert_eq!(output.dim(), (32, 64));
    }

    #[test]
    fn test_wiener_with_pilot() {
        // Wiener filtering with separate pilot estimate (typical BM3D 2-pass)
        // Use structured image for better BM3D performance
        let clean = Array2::from_shape_fn((64, 64), |(r, c)| {
            0.5 + 0.3 * ((r as f32 / 64.0).sin() + (c as f32 / 64.0).cos())
        });
        let noisy = add_gaussian_noise(&clean, 0.1, 55566);
        let sigma_psd = dummy_sigma_psd();
        let sigma_map = dummy_sigma_map_2d();

        let plans = Bm3dPlans::new(8, 16);

        // First pass: HT to get pilot estimate
        let pilot = run_bm3d_step(
            noisy.view(),
            noisy.view(),
            Bm3dMode::HardThreshold,
            sigma_psd.view(),
            sigma_map.view(),
            0.1,
            2.7,
            8,
            2,
            24,
            16,
            &plans,
        )
        .unwrap();

        // Second pass: Wiener with pilot
        let output = run_bm3d_step(
            noisy.view(),
            pilot.view(), // Use HT result as pilot
            Bm3dMode::Wiener,
            sigma_psd.view(),
            sigma_map.view(),
            0.1,
            0.0,
            8,
            2,
            24,
            16,
            &plans,
        )
        .unwrap();

        // Verify both passes produce finite outputs with correct shape
        assert_eq!(output.dim(), clean.dim());
        assert!(
            output.iter().all(|&x| x.is_finite()),
            "Wiener output should be finite"
        );

        // Wiener should not drastically increase MSE compared to noisy input
        let mse_noisy = mse(&noisy, &clean);
        let mse_wiener = mse(&output, &clean);

        assert!(
            mse_wiener < mse_noisy * 2.0,
            "Wiener should not drastically increase MSE: noisy={}, wiener={}",
            mse_noisy,
            mse_wiener
        );
    }

    #[test]
    fn test_step_size_variations() {
        let image = random_matrix(32, 32, 66677);
        let sigma_psd = dummy_sigma_psd();
        let sigma_map = dummy_sigma_map_2d();

        for step_size in [1, 2, 4, 8] {
            let plans = Bm3dPlans::new(TEST_PATCH_SIZE, TEST_MAX_MATCHES);

            let output = run_bm3d_step(
                image.view(),
                image.view(),
                Bm3dMode::HardThreshold,
                sigma_psd.view(),
                sigma_map.view(),
                TEST_SIGMA_RANDOM,
                TEST_THRESHOLD,
                TEST_PATCH_SIZE,
                step_size,
                TEST_SEARCH_WINDOW,
                TEST_MAX_MATCHES,
                &plans,
            )
            .unwrap();

            assert_eq!(
                output.dim(),
                image.dim(),
                "Shape mismatch for step_size={}",
                step_size
            );
        }
    }

    /// (patch_size, step_size) of the default configuration.
    const GEOMETRY_8_4: (usize, usize) = (8, 4);
    /// (patch_size, step_size) the GUI uses for patch 7.
    const GEOMETRY_7_3: (usize, usize) = (7, 3);
    const COVERAGE_SEARCH_WINDOW: usize = 24;
    const COVERAGE_MAX_MATCHES: usize = 16;
    const COVERAGE_NOISE_SIGMA: f32 = 0.1;

    /// The one place the coverage tests build a kernel config.
    ///
    /// The candidate search steps by step_size, and search_window / 2 is a
    /// multiple of step_size in both geometries. So every candidate of a
    /// reference on the grid is on the grid too.
    fn coverage_kernel_config<F: Bm3dFloat>(
        mode: Bm3dMode,
        (patch_size, step_size): (usize, usize),
    ) -> Bm3dKernelConfig<F> {
        let threshold = match mode {
            Bm3dMode::HardThreshold => 2.7,
            Bm3dMode::Wiener => 0.0,
        };
        Bm3dKernelConfig {
            sigma_random: F::from_f64_c(f64::from(COVERAGE_NOISE_SIGMA)),
            threshold: F::from_f64_c(threshold),
            patch_size,
            step_size,
            search_window: COVERAGE_SEARCH_WINDOW,
            max_matches: COVERAGE_MAX_MATCHES,
            search_step: step_size,
            use_hadamard_fast_path: None,
            tuning: Default::default(),
        }
    }

    /// Run one kernel pass with white noise. Hard thresholding is its own
    /// pilot; Wiener gets the clean image as an ideal pilot.
    fn run_coverage_kernel<F: Bm3dFloat>(
        clean: &Array2<F>,
        noisy: &Array2<F>,
        mode: Bm3dMode,
        geometry: (usize, usize),
        plans: &Bm3dPlans<F>,
    ) -> Array2<F> {
        let pilot = match mode {
            Bm3dMode::HardThreshold => noisy,
            Bm3dMode::Wiener => clean,
        };
        let sigma_psd = Array2::<F>::zeros((1, 1));
        let sigma_map = Array2::<F>::zeros((1, 1));
        run_bm3d_kernel(
            noisy.view(),
            pilot.view(),
            mode,
            sigma_psd.view(),
            sigma_map.view(),
            &coverage_kernel_config::<F>(mode, geometry),
            plans,
        )
    }

    /// A smooth clean image and the same image with Gaussian noise.
    fn coverage_images<F: Bm3dFloat>(rows: usize, cols: usize) -> (Array2<F>, Array2<F>) {
        let clean = Array2::from_shape_fn((rows, cols), |(r, c)| {
            0.5 + 0.2 * (r as f32 / 7.0).sin() * (c as f32 / 11.0).cos()
        });
        let mut rng = SimpleLcg::new((rows * 1000 + cols) as u64);
        let noisy = clean.mapv(|v| v + COVERAGE_NOISE_SIGMA * rng.next_gaussian());
        let to_float = |v: f32| F::from_f64_c(f64::from(v));
        (clean.mapv(to_float), noisy.mapv(to_float))
    }

    /// Run both kernel passes on each shape and describe every pass that
    /// returns a pixel equal to its input.
    fn kernel_coverage_failures<F: Bm3dFloat>(
        shapes: &[(usize, usize)],
        geometry: (usize, usize),
        precision: &str,
    ) -> Vec<String> {
        let (patch_size, step_size) = geometry;
        let plans = Bm3dPlans::<F>::new(patch_size, COVERAGE_MAX_MATCHES);
        let mut failures = Vec::new();
        for &(rows, cols) in shapes {
            let (clean, noisy) = coverage_images::<F>(rows, cols);
            let strip_rows = (rows - patch_size) % step_size;
            let strip_cols = (cols - patch_size) % step_size;
            for mode in [Bm3dMode::HardThreshold, Bm3dMode::Wiener] {
                let output = run_coverage_kernel(&clean, &noisy, mode, geometry, &plans);
                let (mut bottom, mut right, mut elsewhere) = (0usize, 0usize, 0usize);
                for ((r, c), &value) in noisy.indexed_iter() {
                    if output[[r, c]] != value {
                        continue;
                    }
                    if r >= rows - strip_rows {
                        bottom += 1;
                    } else if c >= cols - strip_cols {
                        right += 1;
                    } else {
                        elsewhere += 1;
                    }
                }
                let unfiltered = bottom + right + elsewhere;
                if unfiltered > 0 {
                    failures.push(format!(
                        "{rows}x{cols} patch {patch_size} step {step_size} {mode:?} \
                         {precision}: {unfiltered} of {} pixels equal the input ({bottom} \
                         in the last {strip_rows} rows, {right} more in the last \
                         {strip_cols} columns, {elsewhere} elsewhere)",
                        rows * cols
                    ));
                }
            }
        }
        failures
    }

    /// Coverage failures of one geometry on each shape, in f32 and f64.
    fn coverage_failures_f32_f64(
        shapes: &[(usize, usize)],
        geometry: (usize, usize),
    ) -> Vec<String> {
        let mut failures = kernel_coverage_failures::<f32>(shapes, geometry, "f32");
        failures.extend(kernel_coverage_failures::<f64>(shapes, geometry, "f64"));
        failures
    }

    #[test]
    fn test_kernel_filters_bottom_and_right_strip() {
        // Patch 8, step 4: (extent - 8) % 4 is 1, 2 and 3 on rows only, on
        // columns only, and on both axes.
        let shapes_8_4 = [
            (65, 80),
            (66, 80),
            (67, 80),
            (64, 81),
            (64, 82),
            (64, 83),
            (65, 81),
            (66, 82),
            (67, 83),
        ];
        // Patch 7, step 3: (66 - 7) % 3 and (81 - 7) % 3 are 2. (65 - 7) % 3 is 1.
        let shapes_7_3 = [(66, 66), (66, 81), (65, 81)];
        let mut failures = coverage_failures_f32_f64(&shapes_8_4, GEOMETRY_8_4);
        failures.extend(coverage_failures_f32_f64(&shapes_7_3, GEOMETRY_7_3));
        assert!(
            failures.is_empty(),
            "kernel left pixels unfiltered:\n{}",
            failures.join("\n")
        );
    }

    #[test]
    fn test_kernel_filters_every_pixel_on_aligned_shape() {
        let mut failures = coverage_failures_f32_f64(&[(64, 80)], GEOMETRY_8_4);
        failures.extend(coverage_failures_f32_f64(&[(64, 79)], GEOMETRY_7_3));
        assert!(
            failures.is_empty(),
            "kernel left pixels unfiltered:\n{}",
            failures.join("\n")
        );
    }

    #[test]
    fn test_reference_positions_exact_lists() {
        let grid = |last: usize, step: usize| (0..=last).step_by(step).collect::<Vec<usize>>();
        let grid_plus = |last: usize, step: usize, extra: usize| {
            let mut positions = grid(last, step);
            positions.push(extra);
            positions
        };
        let aligned = reference_positions(64, 8, 4);
        assert_eq!(aligned, grid(56, 4));
        assert_eq!(aligned.len(), 15, "aligned shape gets no extra reference");
        let cases = [
            ((65, 8, 4), grid_plus(56, 4, 57)),
            ((66, 8, 4), grid_plus(56, 4, 58)),
            ((67, 8, 4), grid_plus(56, 4, 59)),
            ((8, 8, 4), vec![0]),
            ((9, 8, 4), vec![0, 1]),
            ((65, 8, 2), grid_plus(56, 2, 57)),
            ((20, 8, 1), grid(12, 1)),
            ((64, 8, 12), vec![0, 12, 24, 36, 48, 56]),
            // Smaller than the patch: one reference at 0.
            ((5, 8, 4), vec![0]),
            ((7, 8, 4), vec![0]),
        ];
        for ((extent, patch_size, step_size), expected) in cases {
            assert_eq!(
                reference_positions(extent, patch_size, step_size),
                expected,
                "extent {extent}, patch {patch_size}, step {step_size}"
            );
        }
    }

    #[test]
    fn test_reference_positions_reach_both_ends_without_duplicates() {
        for patch_size in [7, 8] {
            for extent in patch_size..=100 {
                let last = extent - patch_size;
                for step_size in 1..=8 {
                    let positions = reference_positions(extent, patch_size, step_size);
                    let case = format!(
                        "extent {extent}, patch {patch_size}, step {step_size}: {positions:?}"
                    );
                    assert_eq!(positions.first(), Some(&0), "{case}");
                    assert_eq!(positions.last(), Some(&last), "{case}");
                    assert!(
                        positions.windows(2).all(|pair| pair[0] < pair[1]),
                        "not strictly increasing (duplicate reference): {case}"
                    );
                    assert!(
                        (0..=last)
                            .step_by(step_size)
                            .all(|p| positions.contains(&p)),
                        "a multiple of the step is missing: {case}"
                    );
                    let off_grid: Vec<usize> = positions
                        .iter()
                        .copied()
                        .filter(|p| p % step_size != 0)
                        .collect();
                    assert!(
                        off_grid.is_empty() || off_grid == [last],
                        "only extent - patch_size may be off the grid: {case}"
                    );
                }
            }
        }
    }

    /// Largest |a - b| over the top-left `rows x cols` block.
    fn max_abs_diff<F: Bm3dFloat>(a: &Array2<F>, b: &Array2<F>, rows: usize, cols: usize) -> f64 {
        let mut max_diff = 0.0f64;
        for r in 0..rows {
            for c in 0..cols {
                max_diff = max_diff.max((a[[r, c]] - b[[r, c]]).abs().to_f64().unwrap());
            }
        }
        max_diff
    }

    /// Allowance for outputs that may differ only in rounding.
    fn rounding_tolerance<F: Bm3dFloat>() -> f64 {
        64.0 * F::epsilon().to_f64().unwrap()
    }

    /// Mirror an image top to bottom or left to right.
    fn mirror<F: Bm3dFloat>(image: &Array2<F>, flip_rows: bool, flip_cols: bool) -> Array2<F> {
        let (rows, cols) = image.dim();
        Array2::from_shape_fn((rows, cols), |(r, c)| {
            let src_r = if flip_rows { rows - 1 - r } else { r };
            let src_c = if flip_cols { cols - 1 - c } else { c };
            image[[src_r, src_c]]
        })
    }

    /// Describe every kernel pass whose output on a mirrored image is not
    /// the mirrored output.
    fn kernel_mirror_failures<F: Bm3dFloat>(
        shapes: &[(usize, usize)],
        geometry: (usize, usize),
        precision: &str,
    ) -> Vec<String> {
        let (patch_size, step_size) = geometry;
        let plans = Bm3dPlans::<F>::new(patch_size, COVERAGE_MAX_MATCHES);
        let tolerance = rounding_tolerance::<F>();
        let mut failures = Vec::new();
        for &(rows, cols) in shapes {
            let (clean, noisy) = coverage_images::<F>(rows, cols);
            for mode in [Bm3dMode::HardThreshold, Bm3dMode::Wiener] {
                let output = run_coverage_kernel(&clean, &noisy, mode, geometry, &plans);
                for (axis, flip_rows, flip_cols) in
                    [("rows", true, false), ("columns", false, true)]
                {
                    let mirrored = run_coverage_kernel(
                        &mirror(&clean, flip_rows, flip_cols),
                        &mirror(&noisy, flip_rows, flip_cols),
                        mode,
                        geometry,
                        &plans,
                    );
                    let restored = mirror(&mirrored, flip_rows, flip_cols);
                    let diff = max_abs_diff(&restored, &output, rows, cols);
                    if diff > tolerance {
                        failures.push(format!(
                            "{rows}x{cols} patch {patch_size} step {step_size} {mode:?} \
                             {precision}, {axis} mirrored: outputs differ by {diff:.3e} \
                             (rounding allows {tolerance:.1e})"
                        ));
                    }
                }
            }
        }
        failures
    }

    #[test]
    fn test_kernel_commutes_with_mirror_on_aligned_shapes() {
        let mut failures = Vec::new();
        for (geometry, shapes) in [
            (GEOMETRY_8_4, [(64, 80), (68, 92)]),
            (GEOMETRY_7_3, [(64, 79), (67, 82)]),
        ] {
            failures.extend(kernel_mirror_failures::<f32>(&shapes, geometry, "f32"));
            failures.extend(kernel_mirror_failures::<f64>(&shapes, geometry, "f64"));
        }
        assert!(
            failures.is_empty(),
            "reference set is not symmetric on an aligned shape (duplicate edge \
             reference?):\n{}",
            failures.join("\n")
        );
    }

    /// Describe every kernel pass whose output on a 64 x 80 crop differs
    /// from its output on the parent image far from the crop's bottom and
    /// right edges.
    fn kernel_crop_failures<F: Bm3dFloat>(
        shapes: &[(usize, usize)],
        geometry: (usize, usize),
        precision: &str,
    ) -> Vec<String> {
        let (crop_rows, crop_cols) = (64, 80);
        let margin = COVERAGE_SEARCH_WINDOW + geometry.0;
        let (far_rows, far_cols) = (crop_rows - margin, crop_cols - margin);
        let crop = |image: &Array2<F>| {
            Array2::from_shape_fn((crop_rows, crop_cols), |(r, c)| image[[r, c]])
        };
        let plans = Bm3dPlans::<F>::new(geometry.0, COVERAGE_MAX_MATCHES);
        let tolerance = rounding_tolerance::<F>();
        let mut failures = Vec::new();
        for &(rows, cols) in shapes {
            let (clean, noisy) = coverage_images::<F>(rows, cols);
            for mode in [Bm3dMode::HardThreshold, Bm3dMode::Wiener] {
                let parent = run_coverage_kernel(&clean, &noisy, mode, geometry, &plans);
                let cropped =
                    run_coverage_kernel(&crop(&clean), &crop(&noisy), mode, geometry, &plans);
                let diff = max_abs_diff(&parent, &cropped, far_rows, far_cols);
                if diff > tolerance {
                    failures.push(format!(
                        "{rows}x{cols} {mode:?} {precision}: the first {far_rows} rows and \
                         {far_cols} columns differ from the 64x80 crop by {diff:.3e} \
                         (rounding allows {tolerance:.1e})"
                    ));
                }
            }
        }
        failures
    }

    #[test]
    fn test_kernel_far_pixels_ignore_extra_edge_rows_and_columns() {
        let shapes = [(65, 81), (66, 82), (67, 83), (64, 83), (67, 80)];
        let mut failures = kernel_crop_failures::<f32>(&shapes, GEOMETRY_8_4, "f32");
        failures.extend(kernel_crop_failures::<f64>(&shapes, GEOMETRY_8_4, "f64"));
        assert!(
            failures.is_empty(),
            "reference grid is not anchored at 0:\n{}",
            failures.join("\n")
        );
    }
}
