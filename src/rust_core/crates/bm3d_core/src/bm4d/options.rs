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
    /// Multiplier for estimated noise SD, default 1.
    pub strength: Option<F>,
    pub signal_range: Option<F>,
    pub threshold: Option<F>,
    pub cube_size: Option<usize>,
    pub step_size: Option<usize>,
    pub search_window: Option<usize>,
    pub max_matches: Option<usize>,
    pub slab_depth: Option<usize>,
    /// Integer data rounded from a smooth, noiseless volume; see [`Bm4dConfig::rounded_integers`].
    pub rounded_integers: bool,
}

fn worker_bytes<F: Bm3dFloat>(
    shape: [usize; 3],
    config: &Bm4dConfig<F>,
    size: usize,
    radius: usize,
    hard_matches: usize,
) -> u64 {
    let hard_size = config.hard.cube_size;
    let wiener_matches = config.wiener.max_matches;
    // The smaller stage cube admits at least as many origins as the larger one.
    let window = 2 * radius + 1;
    let candidates = shape.into_iter().fold(1_usize, |count, extent| {
        let origins = extent.saturating_sub(hard_size.min(size)).saturating_add(1);
        count.saturating_mul(window.min(origins))
    });
    let group = |matches: usize| 1_usize << candidates.min(matches).max(1).ilog2();
    let mut slab = shape;
    slab[0] = slab[0].min(config.slab_depth);
    let wiener = if wiener_matches > 1 {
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
        // The noisy and pilot caches.
        super::cache::CubeCache::<F>::retained_bytes(size, group(wiener_matches))
            .saturating_mul(2)
            .saturating_add(sums)
    } else {
        0
    };
    let hard = if hard_matches > 1 {
        let tile = super::tiling::tile_shape_bound(slab, config.hard.step_size, hard_size, radius);
        super::cache::CubeCache::<F>::retained_bytes(hard_size, group(hard_matches)).saturating_add(
            super::matching::TilePrethreshold::<F>::estimated_bytes(tile, shape, radius, hard_size),
        )
    } else {
        0
    };
    let group = group(wiener_matches.max(hard_matches)) as u64;
    let square = group.saturating_mul(group);
    // Haar bases for all powers of two through the largest group stay live.
    let bases = square
        .saturating_add(square / 3)
        .saturating_mul(size_of::<F>() as u64);
    let cubes = group
        .saturating_mul((size.max(hard_size) as u64).saturating_pow(3))
        .saturating_mul(size_of::<F>() as u64);
    let covariance = if config.sigma == F::zero() && size >= 4 {
        square.saturating_mul(size_of::<f64>() as u64)
    } else {
        0
    };
    // The noisy group and inverse scratch share the peak with either covariance or pilot.
    hard.max(wiener)
        .saturating_add(bases)
        .saturating_add(cubes.saturating_mul(2))
        .saturating_add(covariance.max(cubes))
}

// Freed buffers the allocator keeps, as a share of live buffers.
const RETENTION_PERCENT: u64 = 20;

/// Live heap bytes of each phase of one streamed run, excluding the input and output stores.
#[derive(Debug, Default)]
struct Phases {
    /// Noise profile estimation.
    noise: u64,
    /// Reduction of the input to the 2x binned volume.
    binning: u64,
    /// Filtering of the binned volume in memory.
    level: u64,
    /// Full-resolution slabs.
    full: u64,
}

impl Phases {
    fn peak(&self) -> u64 {
        self.noise.max(self.binning).max(self.level).max(self.full)
    }
}

fn stream_peak<F: Bm3dFloat>(
    config: &Bm4dConfig<F>,
    adaptation: Bm4dAdaptation,
    shape: [usize; 3],
    threads: usize,
) -> u64 {
    phases(config, adaptation, shape, threads).peak()
}

fn phases<F: Bm3dFloat>(
    config: &Bm4dConfig<F>,
    adaptation: Bm4dAdaptation,
    [depth, rows, cols]: [usize; 3],
    threads: usize,
) -> Phases {
    let bytes = |d: usize, r: usize, c: usize| {
        (d as u64)
            .saturating_mul(r as u64)
            .saturating_mul(c as u64)
            .saturating_mul(size_of::<F>() as u64)
    };
    let plane = bytes(1, rows, cols);
    let planes = |count: usize| plane.saturating_mul(count as u64);
    let multiscale = super::reference::multiscale_applies(config, adaptation, (depth, rows, cols));
    let slab = config.slab_depth.min(depth);
    let estimated = config.sigma == F::zero();
    let hard_size = config.hard.cube_size;
    let mut size = config.wiener.cube_size;
    let mut hard_matches = config.hard.max_matches;
    let shape = [depth, rows, cols];
    let windows = config.search_windows(adaptation, shape);
    // Only correlated noise, which needs an estimate, enlarges the cube.
    if estimated && adaptation.escalate_wiener_cube_size && config.detail != 1.0 {
        size = size.max(5);
    }
    if adaptation.escalate_max_matches {
        hard_matches = hard_matches.max(32);
    }
    let mixed = config.detail > 0. && config.detail < 1.;
    // Pilot planes and stage bytes of a filter that completes up to `output` planes at a time.
    let filter = |[hard_window, wiener_window]: [usize; 2], output: usize| {
        let radius = (hard_window / 2).max(wiener_window / 2);
        // Each stage reads its search halo on both sides of the planes it filters.
        let halo =
            |window: usize, cube: usize| (window / 2 * 2).saturating_add(cube.saturating_sub(1));
        let (hard_halo, wiener_halo) = (halo(hard_window, hard_size), halo(wiener_window, size));
        let pilot = super::streaming::pilot_planes(depth, slab, wiener_halo, output);
        // The first stage fills the pilot slab by slab.
        let input = slab
            .saturating_add(hard_halo.saturating_mul(2))
            .max(output.saturating_add(wiener_halo.saturating_mul(2)))
            .min(depth);
        let batch = super::tiling::batch_voxel_bound(
            [output, rows, cols],
            config.wiener.step_size,
            size,
            radius,
            threads,
        );
        let accumulators = batch.saturating_mul(size_of::<(F, F)>() as u64);
        let workers = super::tiling::active_workers(
            shape,
            output,
            config.hard.step_size,
            hard_size,
            radius,
            threads,
        );
        let sized = Bm4dConfig {
            slab_depth: output,
            ..*config
        };
        let scratch =
            worker_bytes(shape, &sized, size, radius, hard_matches).saturating_mul(workers as u64);
        // A reader that converts dtype or layout holds a second copy until the stage starts.
        let stage = planes(input).saturating_add(
            planes(input).max(
                planes(output)
                    .saturating_add(accumulators)
                    .saturating_add(scratch),
            ),
        );
        (pilot, stage)
    };
    let (mut pilot, mut stage) = filter(windows, slab);
    // The filters of a blend run in turn, each with its own pilot.
    if mixed {
        let finer = Bm4dConfig {
            detail: 1.0,
            ..*config
        };
        // The finer filter follows the released planes while the recomposer keeps the rest.
        let (output, joined) = if multiscale {
            (
                super::pyramid::max_pass_depth(depth, slab),
                super::pyramid::max_joined_depth(depth, slab),
            )
        } else {
            (slab, slab)
        };
        let (finer_pilot, finer_stage) = filter(finer.search_windows(adaptation, shape), output);
        pilot = pilot.saturating_add(finer_pilot);
        stage = stage.max(finer_stage.saturating_add(planes(joined)));
    }
    let (retained, recompose) = if multiscale && config.detail < 1.0 {
        let pass = super::pyramid::max_pass_depth(depth, slab);
        // The slab joined with up to two held planes, the result and its correction.
        let push = slab
            .saturating_add(2)
            .saturating_add(pass.saturating_mul(2));
        (bytes(depth / 2, rows / 2, cols / 2), planes(push))
    } else {
        (0, 0)
    };
    // Each filter keeps paired weights and means on the four-voxel grid and a tail of planes.
    // The last join overlaps its inputs, every joined result and two recomposer planes.
    let corrects_columns = estimated
        && multiscale
        && adaptation.binned_levels >= 2
        && super::noise::column_map_fits((depth, rows, cols));
    let (columns, tails, joining) = if corrects_columns {
        let filters = 1 + usize::from(mixed);
        let released = super::pyramid::max_pass_depth(depth, slab);
        let tail = super::columns::TAIL_PLANES.min(depth - slab);
        (
            bytes(depth / 4, rows / 4, cols / 4).saturating_mul(2 * filters as u64),
            planes(filters * tail),
            planes(filters * (released + tail) + released + 2),
        )
    } else {
        (0, 0, 0)
    };
    let (noise, kept) = if estimated {
        let sizes = [hard_size, size, config.wiener.cube_size];
        super::noise::NoiseProfile::<F>::estimated_bytes((depth, rows, cols), slab, &sizes, threads)
    } else {
        (0, bytes(depth, 3, 1))
    };
    // Correlated noise keeps a pair table for each stage of each filter.
    let pairs = if estimated {
        let pair = |stage: &super::Bm4dStageParams<F>, cube_size, search_window, max_matches| {
            super::reference::PairCorrelation::estimated_bytes(&super::Bm4dStageParams {
                cube_size,
                search_window,
                max_matches,
                ..*stage
            })
        };
        let wiener_matches = config.wiener.max_matches;
        pair(&config.hard, hard_size, windows[0], hard_matches)
            .saturating_add(pair(&config.wiener, size, windows[1], wiener_matches))
            .saturating_mul(1 + u64::from(mixed))
    } else {
        0
    };
    // The finer filter of a mixed run builds its tables before the binned level.
    let early = if mixed { pairs / 2 } else { 0 };
    let noise = noise.saturating_add(early);
    let kept = kept.saturating_add(early);
    let fine = kept
        .saturating_add(pairs - early)
        .saturating_add(planes(pilot))
        .saturating_add(retained)
        .saturating_add(columns)
        .saturating_add(tails)
        .saturating_add(stage.max(recompose).max(joining));
    if !multiscale {
        return Phases {
            noise,
            full: fine,
            ..Phases::default()
        };
    }
    let half = [depth / 2, rows / 2, cols / 2];
    let binned = bytes(half[0], half[1], half[2]);
    let chunk = (slab / 2).max(1).saturating_mul(2).min(depth / 2 * 2);
    // Each binned chunk is read, possibly converted, and reduced into the binned volume.
    let binning = kept.saturating_add(binned).saturating_add(
        planes(chunk)
            .saturating_mul(2)
            .saturating_add(planes(chunk) / 8),
    );
    let guide = config.binned_guide();
    // The binned input and its estimate stay live while the binned level runs in memory.
    let level = stream_peak(&guide, adaptation.for_binned_level(), half, threads)
        .max(columns.saturating_add(binned / 8));
    Phases {
        noise,
        binning,
        level: kept
            .saturating_add(binned.saturating_mul(2))
            .saturating_add(level),
        full: fine,
    }
}

impl<F: Bm3dFloat> Bm4dOptions<F> {
    /// Estimate the additional RAM of streaming, including an optional in-memory destination.
    ///
    /// Counts live slab, binned-level, accumulator and per-worker buffers plus 20% for
    /// freed buffers the allocator keeps. Excludes memory already in use and mapped files.
    pub fn estimated_peak_bytes(self, shape: [usize; 3], resident_output: bool) -> u64 {
        self.peak_for_threads(shape, resident_output, rayon::current_num_threads())
    }

    fn peak_for_threads(self, shape: [usize; 3], resident_output: bool, threads: usize) -> u64 {
        let buffers = self.buffer_bytes(shape, threads);
        if buffers == u64::MAX {
            return u64::MAX;
        }
        let peak = buffers.saturating_add(buffers / 100 * RETENTION_PERCENT);
        if resident_output {
            let volume = shape.iter().fold(size_of::<F>() as u64, |bytes, &extent| {
                bytes.saturating_mul(extent as u64)
            });
            peak.saturating_add(volume)
        } else {
            peak
        }
    }

    fn buffer_bytes(self, [depth, rows, cols]: [usize; 3], threads: usize) -> u64 {
        let (config, adaptation) = self.resolve();
        let bytes = (rows as u64)
            .saturating_mul(cols as u64)
            .saturating_mul(size_of::<F>() as u64)
            .saturating_mul(depth as u64);
        if bytes > isize::MAX as u64 {
            return u64::MAX;
        }
        let ordinary = stream_peak(&config, adaptation, [depth, rows, cols], threads);
        if !config.rounded_integers || config.sigma != F::zero() {
            return ordinary;
        }
        // Accepted rounding filters at most one level at full search width; fallback is ordinary.
        let single = Bm4dAdaptation {
            binned_levels: 0,
            ..adaptation
        };
        let accepted = stream_peak(&config, single, [depth, rows, cols], threads);
        // The rounding scan holds four planes, a converted copy and their levels.
        let plane = (rows as u64).saturating_mul(cols as u64);
        let scan = plane
            .saturating_mul(8 * size_of::<F>() as u64)
            .saturating_add(plane.saturating_mul(7));
        ordinary.max(accepted).max(scan)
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
        config.strength = self.strength.unwrap_or(config.strength);
        config.threshold = self.threshold.unwrap_or(config.threshold);
        config.signal_range = self.signal_range;
        config.slab_depth = self.slab_depth.unwrap_or(config.slab_depth);
        config.rounded_integers = self.rounded_integers;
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
    use super::super::Bm4dStageParams;
    use super::*;

    #[test]
    fn strength_requires_a_positive_finite_multiplier_and_automatic_sigma() {
        let mut opts = Bm4dOptions::<f32>::default();
        assert_eq!(opts.resolve().0.strength, 1.);
        for strength in [0., -1., f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            opts.strength = Some(strength);
            assert!(opts.resolve().0.validate().is_err());
        }
        opts.strength = Some(0.7);
        let (config, policy) = opts.resolve();
        config.validate().unwrap();
        assert!(super::super::reference::multiscale_applies(
            &config,
            policy,
            (64, 256, 256)
        ));
        opts.sigma = Some(0.3);
        assert!(opts.resolve().0.validate().is_err());
    }

    #[test]
    fn rounded_integers_budgets_the_unnarrowed_single_level() {
        let mut options = Bm4dOptions::<f64> {
            detail: 1.0,
            slab_depth: Some(1),
            cube_size: Some(4),
            max_matches: Some(1),
            ..Default::default()
        };
        let shape = [32, 4096, 4096];
        let ordinary = options.peak_for_threads(shape, false, 1);
        options.rounded_integers = true;
        let rounded = options.peak_for_threads(shape, false, 1);
        // Accepted rounding holds at least 10.125 GiB at search width 11.
        assert!(rounded >= 10_871_635_968, "{rounded}");
        assert!(rounded > ordinary);
        options.sigma = Some(1.0);
        let supplied = options.peak_for_threads(shape, false, 1);
        options.rounded_integers = false;
        assert_eq!(supplied, options.peak_for_threads(shape, false, 1));
    }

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
        let peak = options.buffer_bytes([24; 3], 1);
        assert!((10 << 20..11 << 20).contains(&peak));
        options.max_matches = Some(1);
        assert!(options.buffer_bytes([24; 3], 1) < 1 << 20);
    }

    #[test]
    fn mixed_detail_counts_workers_on_the_last_recomposed_range() {
        let options = Bm4dOptions::<f32> {
            detail: 0.5,
            ..Default::default()
        };
        // Nine tiles per z block. The 33-plane final range spans two blocks.
        let peak = |depth, threads| options.buffer_bytes([depth, 128, 128], threads);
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
        // A supplied sigma keeps only the per-plane SDs: three copies of 32 values.
        let kept = 3 * 32 * 4;
        let one = options.buffer_bytes([32; 3], 1);
        assert!(one >= 640 * 1024 + (2 << 20));
        let two = options.buffer_bytes([32; 3], 2);
        assert_eq!(two, 2 * one - 640 * 1024 - kept);
        assert_eq!(two, options.buffer_bytes([32; 3], 8));
        options.max_matches = Some(1);
        assert!(options.buffer_bytes([32; 3], 1) < 1 << 20);
    }

    #[test]
    fn peak_bounds_dense_group_bases_by_possible_origins() {
        let mut options = Bm4dOptions::<f32> {
            sigma: Some(1.0),
            search_window: Some(21),
            max_matches: Some(8192),
            ..Default::default()
        };
        let large = options.buffer_bytes([64; 3], 1);
        assert!(large >= (8192 * 8192 + 4096 * 4096) * 4);
        options.max_matches = Some(usize::MAX);
        assert_eq!(large, options.buffer_bytes([64; 3], 1));
        assert!(options.buffer_bytes([4; 3], 8) < 4 << 20);
    }

    #[test]
    fn cache_keys_keep_the_origins_of_full_groups() {
        let (config, _) = Bm4dOptions::<f32> {
            sigma: Some(1.0),
            ..Default::default()
        }
        .resolve();
        let wide = Bm4dConfig {
            wiener: Bm4dStageParams {
                max_matches: 64,
                ..config.wiener
            },
            ..config
        };
        let shape = [64, 128, 128];
        // Both Wiener caches of 4096 keys gain 32 origins of three indices each.
        let gained = worker_bytes(shape, &wide, 4, 5, 16) - worker_bytes(shape, &config, 4, 5, 16);
        assert!(gained >= 2 * 4096 * 32 * 24);
    }

    #[test]
    fn peak_counts_the_output_and_one_batch_of_paired_accumulators() {
        let options = Bm4dOptions::<f32> {
            sigma: Some(1.0),
            ..Default::default()
        };
        let scratch = worker_bytes([32; 3], &options.resolve().0, 4, 5, 32);
        assert_eq!(
            options.buffer_bytes([32; 3], 1),
            640 * 1024 + 3 * 32 * 4 + scratch
        );
        let bytes = 32 * 512 * 512 * 4;
        let shape = [32, 512, 512];
        let single = Bm4dOptions {
            detail: 1.0,
            ..options
        };
        let peak = single.buffer_bytes(shape, 1);
        assert!(peak >= 3 * bytes + 4 * 24 * 48 * 48 * 8);
        assert!(peak < 4 * bytes);
        // The guide and its recomposition: the pilot, 98 planes and one eighth of the volume.
        let peak = options.buffer_bytes(shape, 1);
        assert!(peak >= bytes + 98 * 512 * 512 * 4 + bytes / 8);
        assert!(peak < 9 * bytes / 2);
    }

    fn default_phases<F: Bm3dFloat>(
        options: Bm4dOptions<F>,
        shape: [usize; 3],
        threads: usize,
    ) -> Phases {
        let (config, adaptation) = options.resolve();
        phases(&config, adaptation, shape, threads)
    }

    #[test]
    fn only_detail_below_one_keeps_the_coarse_correction() {
        let mut options = Bm4dOptions::<f32>::default();
        let shape = [32, 128, 128];
        let correction = 16 * 64 * 64 * 4;
        let smooth = default_phases(options, shape, 8).full;
        options.detail = 1.0;
        assert!(smooth >= default_phases(options, shape, 8).full + correction);
        options.sigma = Some(0.1);
        let sharp = default_phases(options, shape, 8);
        assert_eq!((sharp.noise, sharp.binning, sharp.level), (0, 0, 0));
        let fine = 10 * 1024 * 1024;
        let scratch = 8 * worker_bytes(shape, &options.resolve().0, 4, 5, 32);
        assert_eq!(options.buffer_bytes(shape, 8), fine + 3 * 32 * 4 + scratch);
        options.detail = 0.0;
        let supplied = default_phases(options, shape, 8);
        // The binned input and its estimate stay live beside the guide's own buffers.
        assert!(supplied.level > 2 * correction && supplied.binning > correction);
    }

    #[test]
    fn a_blend_counts_the_wider_pilot_of_the_finer_filter() {
        let plane = 512 * 512 * 4;
        let added = |search_window| {
            let full = |detail| {
                let options = Bm4dOptions::<f32> {
                    sigma: Some(0.1),
                    detail,
                    search_window,
                    ..Default::default()
                };
                default_phases(options, [512; 3], 1).full
            };
            full(0.5) - full(0.0)
        };
        // Recomposition holds 100 planes at detail 0. A blend adds a pilot for 33 output planes
        // and holds 33 joined planes beside the finer input and its copy.
        assert_eq!(
            added(None),
            (33 + 26 + 32 + 33 + 2 * (33 + 26) - 100) * plane
        );
        assert_eq!(
            added(Some(7)),
            (33 + 18 + 32 + 33 + 2 * (33 + 18) - 100) * plane
        );
    }

    #[test]
    fn a_blend_counts_released_and_kept_planes_of_odd_slabs() {
        let plane = 512 * 512 * 4;
        let full = |depth: usize, slab| {
            let options = Bm4dOptions::<f32> {
                sigma: Some(0.1),
                detail: 0.5,
                slab_depth: Some(slab),
                ..Default::default()
            };
            let kept = depth as u64 * 3 * 4;
            let full = default_phases(options, [depth, 512, 512], 1).full - kept;
            assert_eq!(full % plane, 0);
            full / plane
        };
        // Both pilots, the coarse estimate, the joined planes and the finer input twice. The
        // halos are 9 and 13 planes, and the longest releases 4, 7 and 3.
        assert_eq!(full(64, 3), (3 + 18 + 3) + (4 + 26 + 3) + 8 + 5 + 2 * 30);
        assert_eq!(full(40, 5), (5 + 18 + 5) + (7 + 26 + 5) + 5 + 7 + 2 * 33);
        assert_eq!(full(33, 1), (1 + 18 + 1) + (3 + 26 + 1) + 4 + 3 + 2 * 29);
    }

    #[test]
    fn column_correction_counts_both_tails_and_the_last_join() {
        let options = Bm4dOptions::<f64> {
            detail: 0.5,
            cube_size: Some(2),
            step_size: Some(2),
            search_window: Some(1),
            max_matches: Some(1),
            slab_depth: Some(6),
            ..Default::default()
        };
        let shape = [96, 4096, 4096];
        // Halos are one plane and the longest release is 7. The last join holds both pilots,
        // the coarse estimate, two tails, two joined results, one release and two held planes.
        let live = (6 + 2 + 6) + (7 + 2 + 6) + 12 + 2 * 6 + 2 * (7 + 6) + 7 + 2;
        assert_eq!(live, 88);
        let live = live * 4096 * 4096 * 8;
        assert!(live >= 11 << 30);
        assert!(options.buffer_bytes(shape, 1) >= live);
        assert!(options.peak_for_threads(shape, false, 1) >= live / 5 * 6);
    }

    #[test]
    fn column_buffers_count_only_where_a_column_map_fits() {
        let options = Bm4dOptions::<f32> {
            detail: 0.5,
            ..Default::default()
        };
        let (config, adaptation) = options.resolve();
        // One binned level never corrects columns and needs the same full-resolution slabs.
        let plain = Bm4dAdaptation {
            binned_levels: 1,
            ..adaptation
        };
        let added = |shape| {
            let full = |policy| phases(&config, policy, shape, 1).full;
            full(adaptation) - full(plain)
        };
        // 87 planes give 63 plane differences and 88 give 66. 48 rows are too few for the field.
        for shape in [[64, 512, 512], [87, 512, 512], [96, 48, 1024]] {
            assert_eq!(added(shape), 0, "{shape:?}");
        }
        let grids = 4 * 22 * 128 * 128 * 4;
        assert!(added([88, 512, 512]) >= grids + 12 * 512 * 512 * 4);
        assert!(options.peak_for_threads([64, 512, 512], false, 1) <= 346 << 20);
    }

    #[test]
    fn a_supplied_sigma_takes_no_estimation_buffers_on_any_level() {
        let shape = [64, 256, 256];
        let peaks = |sigma| {
            let options = Bm4dOptions::<f32> {
                sigma,
                ..Default::default()
            };
            default_phases(options, shape, 4)
        };
        let (automatic, supplied) = (peaks(None), peaks(Some(0.1)));
        assert_eq!(supplied.noise, 0);
        for (a, s) in [
            (automatic.level, supplied.level),
            (automatic.binning, supplied.binning),
            (automatic.full, supplied.full),
        ] {
            assert!(s > 0 && s < a, "{s} vs {a}");
        }
    }

    #[test]
    fn noise_estimation_counts_sampled_cube_coefficients() {
        let shape = [64, 256, 256];
        // Sixteen slabs of 4096 blocks, 64 coefficients each.
        let coefficients = 16 * 4096 * 64 * 8;
        let noise = default_phases(Bm4dOptions::<f32>::default(), shape, 1).noise;
        assert!(noise >= coefficients + 16 * 4096 * 64);
        let supplied = Bm4dOptions::<f32> {
            sigma: Some(0.1),
            ..Default::default()
        };
        assert_eq!(default_phases(supplied, shape, 1).noise, 0);
    }

    #[test]
    fn halo_follows_the_narrowed_search_window() {
        let shape = [512; 3];
        let full = |search_window| {
            let options = Bm4dOptions::<f32> {
                search_window,
                ..Default::default()
            };
            default_phases(options, shape, 4).full
        };
        assert_eq!(full(None), full(Some(7)));
        assert!(full(None) < full(Some(11)));
    }

    #[test]
    fn mixed_detail_allocates_its_pilot_after_binning() {
        let shape = [64, 256, 256];
        let binning = |detail| {
            let options = Bm4dOptions::<f32> {
                detail,
                ..Default::default()
            };
            default_phases(options, shape, 4).binning
        };
        // Only the finer filter's pair tables precede binning, not its 82-plane pilot.
        assert!(binning(0.5) - binning(0.0) < 1 << 20);
    }

    #[test]
    fn deep_volumes_peak_while_the_binned_level_runs() {
        let shape = [2048, 256, 256];
        let mib = 1 << 20;
        let binned = 64 * mib;
        let options = Bm4dOptions::<f32>::default();
        // The binned input and its estimate outweigh the full-resolution slabs.
        let level = default_phases(options, shape, 1);
        assert_eq!(level.peak(), level.level);
        assert!(level.level > 2 * binned && level.level < 3 * binned);
        let serial = options.buffer_bytes(shape, 1);
        let estimate = options.buffer_bytes(shape, 32);
        assert!(estimate > serial);
        assert_eq!(
            options.peak_for_threads(shape, false, 32),
            estimate + estimate / 100 * 20
        );
        assert_eq!(
            options.peak_for_threads(shape, true, 32),
            options.peak_for_threads(shape, false, 32) + 512 * mib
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
        let double = Bm4dOptions::<f64>::default().buffer_bytes(shape, 32);
        assert!(double > 4 * binned && double < 2 * estimate);
    }

    #[test]
    fn resident_output_saturates_for_degenerate_shapes() {
        let options = Bm4dOptions::<f32>::default();
        let shape = [usize::MAX, 2, 0];
        assert_eq!(
            options.peak_for_threads(shape, true, 4),
            options.peak_for_threads(shape, false, 4)
        );
    }

    #[test]
    fn one_slab_holds_the_pilot_input_and_a_converted_copy() {
        let shape = [512; 3];
        let bytes = 512 * 512 * 512 * 4;
        let options = Bm4dOptions::<f32> {
            slab_depth: Some(512),
            ..Default::default()
        };
        let peak = options.buffer_bytes(shape, 4);
        assert!(peak >= 4 * bytes && peak < 6 * bytes);
    }

    #[test]
    fn small_volumes_count_one_worker_without_process_overhead() {
        let options = Bm4dOptions::<f64>::default();
        let one = options.buffer_bytes([8, 9, 10], 1);
        let (config, _) = options.resolve();
        let worker = worker_bytes([8, 9, 10], &config, 5, 5, 32);
        // Beyond the worker: slab planes and the pair tables of both stages.
        assert!(one >= worker && one < worker + (2 << 20));
        assert_eq!(options.buffer_bytes([8, 9, 10], 32), one);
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
