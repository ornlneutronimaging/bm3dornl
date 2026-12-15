use super::{Bm3dFloat, Bm4dAdaptation, Bm4dConfig};

/// Table I parameter set for volumetric filtering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Bm4dProfile {
    #[default]
    Normal,
    Modified,
}

/// Overrides apply to both stages and pin the corresponding adaptive defaults.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Bm4dOptions<F: Bm3dFloat> {
    pub profile: Bm4dProfile,
    pub detail: f64,
    pub sigma: Option<F>,
    pub signal_range: Option<F>,
    pub threshold: Option<F>,
    pub cube_size: Option<usize>,
    pub step_size: Option<usize>,
    pub search_window: Option<usize>,
    pub max_matches: Option<usize>,
    pub slab_depth: Option<usize>,
}

impl<F: Bm3dFloat> Bm4dOptions<F> {
    /// Estimate peak bytes for streaming, including an optional in-memory destination.
    ///
    /// The measured streaming budget is 121% of the working volume. Wide slabs
    /// may need more for overlapping inputs, pilot planes and accumulation.
    /// Thread count, page residency and noise adaptation affect actual use.
    pub fn estimated_peak_bytes(self, shape: [usize; 3], resident_output: bool) -> u64 {
        self.peak_for_threads(shape, resident_output, rayon::current_num_threads())
    }

    fn peak_for_threads(
        self,
        [depth, rows, cols]: [usize; 3],
        resident_output: bool,
        threads: usize,
    ) -> u64 {
        let (config, adaptation) = self.resolve();
        let plane = (rows as u64)
            .saturating_mul(cols as u64)
            .saturating_mul(size_of::<F>() as u64);
        let bytes = plane.saturating_mul(depth as u64);
        if bytes > isize::MAX as u64 {
            return u64::MAX;
        }
        let multiscale =
            super::reference::multiscale_applies(&config, adaptation, (depth, rows, cols));
        let budget = (u128::from(bytes) * 121)
            .div_ceil(100)
            .min(u128::from(u64::MAX)) as u64;
        let slab = config.slab_depth.min(depth);
        let mut size = config.wiener.cube_size;
        let mut radius = config.wiener.search_window / 2;
        if config.sigma == F::zero() {
            if adaptation.escalate_wiener_cube_size && self.detail != 1.0 {
                size = size.max(5);
            }
            if multiscale && adaptation.narrow_search {
                radius = radius.min(super::FINE_SEARCH_WINDOW / 2);
            }
        }
        let halo = config
            .wiener
            .search_window
            .saturating_sub(1)
            .saturating_add(size.saturating_sub(1));
        let pilot = slab.saturating_add(halo).saturating_mul(2).min(depth);
        let input = slab.saturating_add(halo.saturating_mul(2)).min(depth);
        let work = pilot.saturating_add(input).saturating_add(slab);
        let batch = super::tiling::batch_voxel_bound(
            [slab, rows, cols],
            config.wiener.step_size,
            size,
            radius,
            threads,
        );
        let accumulators = batch.saturating_mul(size_of::<(F, F)>() as u64);
        let correction = if multiscale && self.detail < 1.0 {
            (depth / 2 * (rows / 2) * (cols / 2) * size_of::<F>()) as u64
        } else {
            0
        };
        let mut peak = budget.max(
            plane
                .saturating_mul(work as u64)
                .saturating_add(accumulators)
                .saturating_add(correction),
        );
        if self.detail > 0. && self.detail < 1. {
            peak = peak.saturating_add(plane.saturating_mul(pilot.saturating_add(slab) as u64));
        }
        if resident_output {
            peak.saturating_add(bytes)
        } else {
            peak
        }
    }

    /// Resolve the stage parameters and automatic noise policy.
    pub fn resolve(self) -> (Bm4dConfig<F>, Bm4dAdaptation) {
        let (mut config, mut adaptation) = match self.profile {
            Bm4dProfile::Normal => (Bm4dConfig::default(), Bm4dAdaptation::normal_defaults()),
            Bm4dProfile::Modified => (Bm4dConfig::modified_profile(), Bm4dAdaptation::default()),
        };
        adaptation.escalate_max_matches &= self.max_matches.is_none();
        adaptation.escalate_wiener_cube_size &= self.cube_size.is_none();
        adaptation.escalate_threshold &= self.threshold.is_none();
        adaptation.narrow_search &= self.search_window.is_none();
        config.detail = self.detail;
        config.sigma = self.sigma.unwrap_or(config.sigma);
        config.threshold = self.threshold.unwrap_or(config.threshold);
        config.signal_range = self.signal_range;
        config.slab_depth = self.slab_depth.unwrap_or(config.slab_depth);
        for stage in [&mut config.hard, &mut config.wiener] {
            stage.cube_size = self.cube_size.unwrap_or(stage.cube_size);
            stage.step_size = self.step_size.unwrap_or(stage.step_size);
            stage.search_window = self.search_window.unwrap_or(stage.search_window);
            stage.max_matches = self.max_matches.unwrap_or(stage.max_matches);
        }
        (config, adaptation)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peak_counts_the_output_and_one_batch_of_paired_accumulators() {
        let options = Bm4dOptions::<f32> {
            sigma: Some(1.0),
            ..Default::default()
        };
        assert_eq!(options.peak_for_threads([32; 3], false, 1), 640 * 1024);
        let bytes = 32 * 512 * 512 * 4;
        let peak = options.peak_for_threads([32, 512, 512], false, 1);
        assert!(peak >= 3 * bytes + 4 * 24 * 48 * 48 * 8);
        assert!(peak < 4 * bytes);
    }

    #[test]
    fn peak_includes_only_the_retained_coarse_correction() {
        let mut options = Bm4dOptions::<f32>::default();
        let shape = [32, 128, 128];
        let fine = 10 * 1024 * 1024;
        let correction = 16 * 64 * 64 * 4;
        assert_eq!(options.peak_for_threads(shape, false, 8), fine + correction);
        options.detail = 1.0;
        assert_eq!(options.peak_for_threads(shape, false, 8), fine);
        options.detail = 0.0;
        options.sigma = Some(0.1);
        assert_eq!(options.peak_for_threads(shape, false, 8), fine);
    }

    #[test]
    fn peak_includes_overlap_and_resident_output() {
        let shape = [2048, 256, 256];
        let mib = 1 << 20;
        let estimate = Bm4dOptions::<f32>::default().estimated_peak_bytes(shape, false);
        assert!((619 * mib..620 * mib).contains(&estimate));
        assert_eq!(
            Bm4dOptions::<f32>::default().estimated_peak_bytes(shape, true),
            estimate + 512 * mib
        );
        let wide = [32, 2048, 2048];
        let mut options = Bm4dOptions::<f32>::default();
        let one = options.estimated_peak_bytes(wide, false);
        assert!(one > estimate);
        options.detail = 0.5;
        assert!(options.estimated_peak_bytes(wide, false) > one);
        assert_eq!(
            options.estimated_peak_bytes([usize::MAX; 3], true),
            u64::MAX
        );
        assert_eq!(
            Bm4dOptions::<f64>::default().estimated_peak_bytes(shape, false),
            1_299_227_608
        );
    }

    #[test]
    fn detail_is_bounded_in_both_profiles() {
        for profile in [Bm4dProfile::Normal, Bm4dProfile::Modified] {
            for detail in [-0.01, 0., 0.5, 1., 1.01, f64::NAN, f64::INFINITY] {
                let (config, _) = Bm4dOptions::<f32> {
                    profile,
                    detail,
                    ..Default::default()
                }
                .resolve();
                assert_eq!(config.validate().is_ok(), (0.0..=1.0).contains(&detail));
                assert_eq!(config.detail.to_bits(), detail.to_bits());
            }
        }
    }

    #[test]
    fn profiles_preserve_defaults_and_only_pin_explicit_overrides() {
        let mut options = Bm4dOptions::<f64>::default();
        assert_eq!(
            options.resolve(),
            (Bm4dConfig::default(), Bm4dAdaptation::normal_defaults())
        );
        options.profile = Bm4dProfile::Modified;
        assert_eq!(
            options.resolve(),
            (Bm4dConfig::modified_profile(), Bm4dAdaptation::default())
        );
        options.profile = Bm4dProfile::Normal;
        options.threshold = Some(2.7);
        options.search_window = Some(11);
        let (config, policy) = options.resolve();
        assert_eq!(config, Bm4dConfig::default());
        assert_eq!(
            policy,
            Bm4dAdaptation {
                escalate_threshold: false,
                narrow_search: false,
                ..Bm4dAdaptation::normal_defaults()
            }
        );
    }
}
