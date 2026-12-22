//! BM4D volumetric denoising for white and spatially correlated Gaussian noise.
//!
//! Maggioni, Katkovnik, Egiazarian and Foi, IEEE TIP 22(1), 119–133 (2013).
//! Group covariance follows Mäkinen, Azzari and Foi, IEEE TIP 29, Eq. 15–17 (2020).
//! Table I thresholds use a factor of 1000/255², a convention inferred from BM3D thresholds.

mod cache;
mod columns;
mod matching;
mod noise;
mod options;
mod pyramid;
mod reference;
mod rounding;
mod stage;
mod streaming;
mod tiling;
mod transforms;

use crate::{Bm3dFloat, pipeline::check_step_size};

pub use noise::estimate_noise_sigma_3d;
pub use options::{Bm4dOptions, Bm4dProfile};
pub use reference::{
    ProgressCallback, bm4d_denoise as bm4d_denoise_reference,
    bm4d_denoise_with_adaptation as bm4d_denoise_reference_with_adaptation, run_bm4d_stage,
};
pub use rounding::{NoiseEstimate, estimate_noise_sigma_3d_with};
pub use streaming::{
    Bm4dIntensity, Bm4dRun, bm4d_denoise, bm4d_denoise_streaming, bm4d_denoise_streaming_in_range,
    bm4d_denoise_streaming_with_adaptation, bm4d_denoise_streaming_with_info,
    bm4d_denoise_with_adaptation,
};

/// Search window edge on a level whose coarse scales come from a binned level.
const FINE_SEARCH_WINDOW: usize = 7;
const MEDIUM_NOISE: f64 = 0.08;

/// Flags controlling automatic high-noise parameter adaptation for omitted options.
///
/// When setting a parameter explicitly, clear its corresponding adaptation flag.
/// For example, set `escalate_threshold` to false to keep a supplied threshold.
/// `Bm4dOptions::resolve` clears the flags for explicit overrides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Bm4dAdaptation {
    /// Escalate Stage 1 group cap from 16 to 32 in the high-noise regime.
    pub escalate_max_matches: bool,
    /// Escalate Stage 2 cube size to 5 for correlated noise with normalized sigma of at least 0.14.
    pub escalate_wiener_cube_size: bool,
    /// Escalate hard-threshold multiplier from 2.7 to 2.8 in the high-noise regime.
    pub escalate_threshold: bool,
    /// Number of successive 2x binned levels. A one-level policy has no edge protection.
    pub binned_levels: u8,
    /// Search at most 7 voxels wide on a level that takes coarse scales from a binned level.
    pub narrow_search: bool,
    /// Scale Stage 1 match threshold with local noise variance.
    pub adapt_hard_match_threshold: bool,
    /// Scale Stage 2 match threshold with local noise variance.
    pub adapt_wiener_match_threshold: bool,
}

impl Bm4dAdaptation {
    /// Enable all Normal-profile high-noise adaptations for omitted options.
    pub const fn normal_defaults() -> Self {
        Self {
            escalate_max_matches: true,
            escalate_wiener_cube_size: true,
            escalate_threshold: true,
            binned_levels: 2,
            narrow_search: true,
            adapt_hard_match_threshold: true,
            adapt_wiener_match_threshold: true,
        }
    }

    /// Policy for the 2x binned volume: one binned level fewer.
    pub(super) fn for_binned_level(self) -> Self {
        Self {
            binned_levels: self.binned_levels.saturating_sub(1),
            ..self
        }
    }
}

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
    pub(super) fn table_i(cube_size: usize, max_matches: usize, match_threshold: f64) -> Self {
        Self {
            cube_size,
            max_matches,
            step_size: 3,
            search_window: 11,
            match_threshold: F::from_f64_c(match_threshold * 1000.0 / (255.0 * 255.0)),
        }
    }

    /// Maximum input distance for a voxel receiving contributions from matched cubes.
    pub fn halo(&self) -> usize {
        (self.search_window / 2)
            .saturating_mul(2)
            .saturating_add(self.cube_size.saturating_sub(1))
    }

    /// Check that the stage cube fits along every volume axis.
    pub fn validate_shape(&self, shape: [usize; 3]) -> Result<(), String> {
        let size = self.cube_size;
        if shape.into_iter().any(|extent| extent < size) {
            return Err(format!(
                "volume dimensions must be at least cube_size ({size})"
            ));
        }
        Ok(())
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
    /// White-noise standard deviation in input units. Zero selects automatic estimation.
    pub sigma: F,
    /// Positive multiplier for estimated noise standard deviations.
    pub strength: F,
    /// Detail from 0 (full smoothing) to 1 (plain fine-scale filtering).
    pub detail: f64,
    /// Signal range in input units, anchored at zero when supplied.
    /// Otherwise the 1st and 99th percentiles set the endpoints, with full-span fallback if equal.
    pub signal_range: Option<F>,
    /// Hard threshold multiplier (lambda in Eq. 5).
    pub threshold: F,
    /// Hard-threshold stage cube parameters; cube_size must be a power of two.
    pub hard: Bm4dStageParams<F>,
    pub wiener: Bm4dStageParams<F>,
    /// Axis-0 slab depth. Set to the volume depth to process one slab.
    pub slab_depth: usize,
    /// With automatic sigma, take the noise as rounding error of rounded integer data.
    pub rounded_integers: bool,
}

impl<F: Bm3dFloat> Default for Bm4dConfig<F> {
    fn default() -> Self {
        Self {
            sigma: F::zero(),
            strength: F::one(),
            detail: 0.0,
            signal_range: None,
            threshold: F::from_f64_c(2.7),
            hard: Bm4dStageParams::default(),
            wiener: Bm4dStageParams::table_i(4, 32, 0.4),
            slab_depth: 32,
            rounded_integers: false,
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

    /// Escalate omitted Normal parameters in the medium/high-noise regime (Table I).
    pub(super) fn adapted_for_noise(
        &self,
        sigma_global: F,
        (depth, rows, cols): (usize, usize, usize),
        colored: bool,
        policy: Bm4dAdaptation,
    ) -> Self {
        let mut adapted = *self;
        if sigma_global >= F::from_f64_c(MEDIUM_NOISE) {
            if policy.escalate_max_matches {
                adapted.hard.max_matches = 32;
            }
            if policy.escalate_threshold {
                adapted.threshold = F::from_f64_c(2.8);
            }
        }
        if policy.escalate_wiener_cube_size
            && colored
            && self.detail == 0.0
            && sigma_global >= F::from_f64_c(0.14)
            && adapted.wiener.cube_size < 5
            && depth.min(rows).min(cols) >= 5
        {
            adapted.wiener.cube_size = 5;
        }
        [adapted.hard.search_window, adapted.wiener.search_window] =
            self.search_windows(policy, [depth, rows, cols]);
        adapted
    }

    /// Search window edges of the hard-threshold and Wiener stages for a volume of this shape.
    pub(super) fn search_windows(
        &self,
        adaptation: Bm4dAdaptation,
        shape: [usize; 3],
    ) -> [usize; 2] {
        let narrow = adaptation.narrow_search
            && reference::multiscale_applies(self, adaptation, shape.into());
        [self.hard.search_window, self.wiener.search_window].map(|window| {
            if narrow {
                window.min(FINE_SEARCH_WINDOW)
            } else {
                window
            }
        })
    }

    /// Settings for filtering the 2x binned volume in input units.
    pub(super) fn binned_guide(&self) -> Self {
        // A mean of eight voxels divides the SD of white noise with equal variance by √8.
        let binned = self.sigma / F::from_f64_c(8.0_f64.sqrt());
        Self {
            detail: 0.0,
            // A supplied SD that underflowed to zero would select automatic estimation.
            sigma: if binned > F::zero() {
                binned
            } else {
                self.sigma
            },
            // Means of rounded integers are not rounded integers.
            rounded_integers: false,
            ..*self
        }
    }

    /// Largest number of binned levels a run filters for a volume of this shape.
    ///
    /// A run skips a level whose binned values are constant or free of estimated noise.
    pub fn binned_levels(&self, mut adaptation: Bm4dAdaptation, mut shape: [usize; 3]) -> usize {
        let mut count = 0;
        while reference::multiscale_applies(self, adaptation, shape.into()) {
            count += 1;
            shape = shape.map(|n| n / 2);
            adaptation = adaptation.for_binned_level();
        }
        count
    }

    /// Validate both stages and the noise parameters.
    pub fn validate(&self) -> Result<(), String> {
        if !(0.0..=1.0).contains(&self.detail) {
            return Err("detail must be between 0 and 1".into());
        }
        if self.slab_depth == 0 {
            return Err("slab_depth must be positive".into());
        }
        self.hard.validate()?;
        self.wiener.validate()?;
        check_haar_cube(self.hard.cube_size)?;
        check_nonnegative(self.sigma, "sigma")?;
        if !self.strength.is_finite() || self.strength <= F::zero() {
            return Err("strength must be finite and positive".into());
        }
        if self.sigma > F::zero() && self.strength != F::one() {
            return Err("strength must be 1 with a positive sigma".into());
        }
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
