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

fn worker_bytes<F: Bm3dFloat>(
    shape: [usize; 3],
    config: &Bm4dConfig<F>,
    size: usize,
    radius: usize,
) -> u64 {
    let max_matches = config.wiener.max_matches;
    let caches = if max_matches > 1 {
        let mut slab = shape;
        slab[0] = slab[0].min(config.slab_depth);
        let tile = super::tiling::tile_shape_bound(slab, config.wiener.step_size, size, radius);
        // The Wiener prefix table includes the matching halo and a zero boundary.
        let halo = (2 * radius).saturating_add(size.saturating_sub(1));
        let sums =
            tile.into_iter()
                .zip(shape)
                .fold(size_of::<f64>() as u64, |bytes, (span, extent)| {
                    let len = span.saturating_add(halo.saturating_mul(2)).min(extent);
                    bytes.saturating_mul((len as u64).saturating_add(1))
                });
        let wiener = super::cache::CubeCache::<F>::fixed_bytes(size)
            .saturating_mul(2)
            .saturating_add(sums);
        let hard_size = config.hard.cube_size;
        let tile = super::tiling::tile_shape_bound(slab, config.hard.step_size, hard_size, radius);
        let hard = super::cache::CubeCache::<F>::fixed_bytes(hard_size).saturating_add(
            super::matching::TilePrethreshold::<F>::estimated_bytes(tile, shape, radius, hard_size),
        );
        hard.max(wiener)
    } else {
        0
    };
    // The smaller stage cube admits at least as many origins as the larger one.
    let window = 2 * radius + 1;
    let candidates = shape.into_iter().fold(1_usize, |count, extent| {
        let origins = extent
            .saturating_sub(config.hard.cube_size)
            .saturating_add(1);
        count.saturating_mul(window.min(origins))
    });
    let group = 1_u64 << candidates.min(max_matches).max(1).ilog2();
    let square = group.saturating_mul(group);
    // Haar bases for all powers of two through the largest group stay live.
    let bases = square
        .saturating_add(square / 3)
        .saturating_mul(size_of::<F>() as u64);
    let cubes = group
        .saturating_mul((size as u64).saturating_pow(3))
        .saturating_mul(size_of::<F>() as u64);
    let covariance = if config.sigma == F::zero() && size >= 4 {
        square.saturating_mul(size_of::<f64>() as u64)
    } else {
        0
    };
    // The noisy group and inverse scratch share the peak with either covariance or pilot.
    caches
        .saturating_add(bases)
        .saturating_add(cubes.saturating_mul(2))
        .saturating_add(covariance.max(cubes))
}

impl<F: Bm3dFloat> Bm4dOptions<F> {
    /// Estimate peak bytes for streaming, including an optional in-memory destination.
    ///
    /// The measured streaming budget is 121% of the working volume. Wide slabs
    /// may need more for overlapping inputs, accumulation, caches and group transforms.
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
        let shape = [depth, rows, cols];
        let mixed = self.detail > 0. && self.detail < 1.;
        let worker_depth = if mixed && multiscale {
            super::pyramid::max_pass_depth(depth, slab)
        } else {
            slab
        };
        let workers = super::tiling::active_workers(
            shape,
            worker_depth,
            config.hard.step_size,
            config.hard.cube_size,
            radius,
            threads,
        );
        let scratch = worker_bytes(shape, &config, size, radius).saturating_mul(workers as u64);
        let correction = if multiscale && self.detail < 1.0 {
            (depth / 2 * (rows / 2) * (cols / 2) * size_of::<F>()) as u64
        } else {
            0
        };
        let mut peak = budget.max(
            plane
                .saturating_mul(work as u64)
                .saturating_add(accumulators)
                .saturating_add(scratch)
                .saturating_add(correction),
        );
        if mixed {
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
    fn peak_counts_the_larger_of_hard_and_wiener_caches() {
        let mut options = Bm4dOptions::<f32> {
            sigma: Some(1.0),
            signal_range: Some(1.0),
            cube_size: Some(8),
            max_matches: Some(2),
            slab_depth: Some(24),
            ..Default::default()
        };
        let peak = options.peak_for_threads([24; 3], false, 1);
        assert!((10 << 20..11 << 20).contains(&peak));
        options.max_matches = Some(1);
        assert!(options.peak_for_threads([24; 3], false, 1) < 1 << 20);
    }

    #[test]
    fn mixed_detail_counts_workers_on_the_last_recomposed_range() {
        let options = Bm4dOptions::<f32> {
            detail: 0.5,
            ..Default::default()
        };
        // Nine tiles per z block. The 33-plane final range spans two blocks.
        let peak = |depth, threads| options.peak_for_threads([depth, 128, 128], false, threads);
        assert!(peak(64, 18) > peak(64, 9));
        assert_eq!(peak(64, 18), peak(64, 32));
        assert_eq!(peak(63, 18), peak(63, 9));
        assert!(peak(65, 18) > peak(65, 9));
    }

    #[test]
    fn peak_counts_caches_only_for_active_workers_with_matching() {
        let mut options = Bm4dOptions::<f32> {
            sigma: Some(1.0),
            ..Default::default()
        };
        let one = options.peak_for_threads([32; 3], false, 1);
        assert!(one >= 640 * 1024 + (2 << 20));
        let two = options.peak_for_threads([32; 3], false, 2);
        assert_eq!(two, 2 * one - 640 * 1024);
        assert_eq!(two, options.peak_for_threads([32; 3], false, 8));
        options.max_matches = Some(1);
        assert!(options.peak_for_threads([32; 3], false, 1) < 1 << 20);
    }

    #[test]
    fn peak_bounds_dense_group_bases_by_possible_origins() {
        let mut options = Bm4dOptions::<f32> {
            sigma: Some(1.0),
            search_window: Some(21),
            max_matches: Some(8192),
            ..Default::default()
        };
        let large = options.peak_for_threads([64; 3], false, 1);
        assert!(large >= (8192 * 8192 + 4096 * 4096) * 4);
        options.max_matches = Some(usize::MAX);
        assert_eq!(large, options.peak_for_threads([64; 3], false, 1));
        assert!(options.peak_for_threads([4; 3], false, 8) < 4 << 20);
    }

    #[test]
    fn peak_counts_the_output_and_one_batch_of_paired_accumulators() {
        let options = Bm4dOptions::<f32> {
            sigma: Some(1.0),
            ..Default::default()
        };
        let scratch = worker_bytes([32; 3], &options.resolve().0, 4, 5);
        assert_eq!(
            options.peak_for_threads([32; 3], false, 1),
            640 * 1024 + scratch
        );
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
        let scratch = |opts: Bm4dOptions<f32>, size, radius| {
            8 * worker_bytes(shape, &opts.resolve().0, size, radius)
        };
        assert_eq!(
            options.peak_for_threads(shape, false, 8),
            fine + correction + scratch(options, 5, 3)
        );
        options.detail = 1.0;
        assert_eq!(
            options.peak_for_threads(shape, false, 8),
            fine + scratch(options, 4, 3)
        );
        options.detail = 0.0;
        options.sigma = Some(0.1);
        assert_eq!(
            options.peak_for_threads(shape, false, 8),
            fine + scratch(options, 4, 5)
        );
    }

    #[test]
    fn peak_includes_overlap_and_resident_output() {
        let shape = [2048, 256, 256];
        let mib = 1 << 20;
        let estimate = Bm4dOptions::<f32>::default().peak_for_threads(shape, false, 32);
        assert!((619 * mib..620 * mib).contains(&estimate));
        assert_eq!(
            Bm4dOptions::<f32>::default().peak_for_threads(shape, true, 32),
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
            Bm4dOptions::<f64>::default().peak_for_threads(shape, false, 32),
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
