//! BM4D for additive white Gaussian noise.
//!
//! Maggioni, Katkovnik, Egiazarian and Foi, IEEE TIP 22(1), 119–133 (2013).
//! Table I thresholds use a factor of 1000/255², a convention inferred from BM3D thresholds.

mod cache;
mod matching;
mod reference;
mod stage;
mod streaming;
mod tiling;
mod transforms;

use ndarray::ArrayView3;

use crate::{Bm3dFloat, pipeline::check_step_size};

pub use reference::{ProgressCallback, bm4d_denoise as bm4d_denoise_reference, run_bm4d_stage};
pub use streaming::{bm4d_denoise, bm4d_denoise_streaming};

/// Cube matching parameters for one BM4D stage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bm4dStageParams<F: Bm3dFloat> {
    pub cube_size: usize,
    pub max_matches: usize,
    pub step_size: usize,
    pub search_window: usize,
    /// Maximum mean squared distance between cubes on the working intensity scale.
    pub match_threshold: F,
}

impl<F: Bm3dFloat> Default for Bm4dStageParams<F> {
    fn default() -> Self {
        Self::table_i(4, 16, 2.9)
    }
}

impl<F: Bm3dFloat> Bm4dStageParams<F> {
    fn table_i(cube_size: usize, max_matches: usize, match_threshold: f64) -> Self {
        Self {
            cube_size,
            max_matches,
            step_size: 3,
            search_window: 11,
            match_threshold: F::from_f64_c(match_threshold * 1000.0 / (255.0 * 255.0)),
        }
    }

    /// Validate parameters shared by both stages.
    pub fn validate(&self) -> Result<(), String> {
        if self.cube_size == 0 {
            return Err("cube_size must be positive".into());
        }
        check_step_size(self.step_size, self.cube_size)?;
        if self.max_matches == 0 {
            return Err("max_matches must be positive".into());
        }
        if self.search_window == 0 || self.search_window.is_multiple_of(2) {
            return Err("search_window must be positive and odd".into());
        }
        check_nonnegative(self.match_threshold, "match_threshold")
    }
}

/// Settings for both BM4D stages.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bm4dConfig<F: Bm3dFloat> {
    /// Noise standard deviation in input units. Zero selects automatic estimation.
    pub sigma: F,
    /// Signal range in input units, anchored at zero when supplied.
    /// Otherwise the 1st and 99th percentiles set the endpoints, with full-span fallback if equal.
    pub signal_range: Option<F>,
    /// Hard threshold multiplier (lambda in Eq. 5).
    pub threshold: F,
    /// Hard thresholding uses an orthonormal Haar basis for power-of-two cube sizes.
    pub hard: Bm4dStageParams<F>,
    pub wiener: Bm4dStageParams<F>,
    /// Axis-0 slab depth. Set to the volume depth to process one slab.
    pub slab_depth: usize,
}

impl<F: Bm3dFloat> Default for Bm4dConfig<F> {
    fn default() -> Self {
        Self {
            sigma: F::zero(),
            signal_range: None,
            threshold: F::from_f64_c(2.7),
            hard: Bm4dStageParams::default(),
            wiener: Bm4dStageParams::table_i(4, 32, 0.4),
            slab_depth: 32,
        }
    }
}

impl<F: Bm3dFloat> Bm4dConfig<F> {
    /// Modified profile from Table I.
    pub fn modified_profile() -> Self {
        Self {
            threshold: F::from_f64_c(2.8),
            hard: Bm4dStageParams::table_i(4, 32, 24.6),
            wiener: Bm4dStageParams::table_i(5, 32, 6.7),
            ..Self::default()
        }
    }

    /// Validate both stages and the noise parameters.
    pub fn validate(&self) -> Result<(), String> {
        if self.slab_depth == 0 {
            return Err("slab_depth must be positive".into());
        }
        self.hard.validate()?;
        self.wiener.validate()?;
        check_haar_cube(self.hard.cube_size)?;
        check_nonnegative(self.sigma, "sigma")?;
        if self
            .signal_range
            .is_some_and(|range| !range.is_finite() || range <= F::zero())
        {
            return Err("signal_range must be finite and positive".into());
        }
        check_nonnegative(self.threshold, "threshold")
    }
}

fn check_haar_cube(size: usize) -> Result<(), String> {
    if !size.is_power_of_two() {
        return Err("hard-threshold cube_size must be a power of two".into());
    }
    Ok(())
}

fn check_nonnegative<F: Bm3dFloat>(value: F, name: &str) -> Result<(), String> {
    if !value.is_finite() || value < F::zero() {
        return Err(format!("{name} must be finite and nonnegative"));
    }
    Ok(())
}

fn median<F: Bm3dFloat>(values: &mut [F]) -> F {
    values.sort_unstable_by(|a, b| a.partial_cmp(b).expect("finite HHH coefficients"));
    let middle = values.len() / 2;
    if values.len().is_multiple_of(2) {
        let half = F::from_f64_c(0.5);
        return half * values[middle - 1] + half * values[middle];
    }
    values[middle]
}

/// Estimate white-noise sigma in input units using the MAD of the finest Haar HHH band.
///
/// Uses up to 16 evenly spaced pairs of planes. Returns zero if an axis has
/// fewer than two samples, and NaN when a sampled coefficient is nonfinite.
/// The Gaussian MAD calibration is from Donoho and Johnstone (1994).
pub fn estimate_noise_sigma_3d<F: Bm3dFloat>(volume: ArrayView3<F>) -> F {
    let (depth, rows, cols) = volume.dim();
    let pairs = depth / 2;
    let samples = pairs.min(16);
    if samples == 0 || rows < 2 || cols < 2 {
        return F::zero();
    }

    let mut band = Vec::with_capacity(samples * (rows / 2) * (cols / 2));
    for sample in 0..samples {
        let z = noise_sample_start(sample, pairs, samples);
        if !collect_noise_band(volume.slice(ndarray::s![z..z + 2, .., ..]), &mut band) {
            return F::nan();
        }
    }
    noise_band_sigma(band)
}

fn noise_sample_start(sample: usize, pairs: usize, samples: usize) -> usize {
    2 * (sample * (pairs - 1) / (samples - 1).max(1))
}

fn collect_noise_band<F: Bm3dFloat>(planes: ArrayView3<F>, band: &mut Vec<F>) -> bool {
    let (_, rows, cols) = planes.dim();
    let scale = F::from_f64_c(1.0 / 8.0_f64.sqrt());
    for y in (0..rows - 1).step_by(2) {
        for x in (0..cols - 1).step_by(2) {
            let detail =
                |z, dy| scale * planes[[z, y + dy, x]] - scale * planes[[z, y + dy, x + 1]];
            let hhh = (detail(0, 0) - detail(0, 1)) - (detail(1, 0) - detail(1, 1));
            if !hhh.is_finite() {
                return false;
            }
            band.push(hhh);
        }
    }
    true
}

fn noise_band_sigma<F: Bm3dFloat>(mut band: Vec<F>) -> F {
    if band.is_empty() {
        return F::zero();
    }
    let center = median(&mut band);
    for value in &mut band {
        *value = (*value - center).abs();
    }
    median(&mut band) / F::from_f64_c(0.6745)
}
