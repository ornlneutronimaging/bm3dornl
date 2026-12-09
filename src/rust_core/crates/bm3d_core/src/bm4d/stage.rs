use std::ops::Range;

use ndarray::{Array2, Array3, ArrayView3};
use rayon::prelude::*;

use crate::{Bm3dFloat, pipeline::Bm3dMode};

use super::{
    Bm4dStageParams, ProgressCallback,
    cache::CubeCache,
    matching::{CubeSums, group_origins, group_origins_pruned},
    reference::{extract_group, finite_estimate, hard_threshold, report_progress, wiener_filter},
    tiling::{Accumulator, Tile, tiles},
    transforms::{dct, haar, inverse_cached, transform_with_scratch},
};

pub(super) struct Stage<'a, F: Bm3dFloat> {
    pub noisy: ArrayView3<'a, F>,
    pub pilot: ArrayView3<'a, F>,
    pub mode: Bm3dMode,
    pub sigma: F,
    pub params: &'a Bm4dStageParams<F>,
    pub threshold: F,
    #[cfg(test)]
    fast: bool,
}

impl<'a, F: Bm3dFloat> Stage<'a, F> {
    pub fn new(
        noisy: ArrayView3<'a, F>,
        pilot: ArrayView3<'a, F>,
        mode: Bm3dMode,
        sigma: F,
        params: &'a Bm4dStageParams<F>,
        threshold: F,
    ) -> Self {
        Self {
            noisy,
            pilot,
            mode,
            sigma,
            params,
            threshold,
            #[cfg(test)]
            fast: true,
        }
    }

    pub fn slab(
        &self,
        grid: &[Vec<usize>; 3],
        slab: Range<usize>,
        completed: &mut usize,
        total: usize,
        progress: Option<&ProgressCallback<'_>>,
    ) -> Result<Array3<F>, String> {
        let size = self.params.cube_size;
        let radius = self.params.search_window / 2;
        let spatial = match self.mode {
            Bm3dMode::HardThreshold => haar(size),
            Bm3dMode::Wiener => dct(size),
        };
        let (depth, rows, cols) = self.noisy.dim();
        let mut output = Array3::zeros((slab.len(), rows, cols));
        let tiles = tiles(grid, [depth, rows, cols], slab.clone(), radius, size);
        for batch in tiles.chunks(rayon::current_num_threads()) {
            let accumulators: Vec<_> = batch
                .par_iter()
                .map(|tile| self.filter_tile(tile, &spatial))
                .collect();
            let previous = *completed;
            for (tile, accumulator) in batch.iter().zip(accumulators) {
                accumulator.finish(tile, self.noisy, &mut output.view_mut(), slab.start)?;
                *completed += tile.owned_count;
            }
            if *completed > previous && *completed < total {
                report_progress(progress, *completed, total)?;
            }
        }
        finite_estimate(output)
    }

    fn filter_tile(&self, tile: &Tile<'_>, spatial: &Array2<F>) -> Accumulator<F> {
        let mut accumulator = Accumulator::new(&tile.bounds);
        // Revisit halo references so each voxel receives contributions in reference order.
        let [zs, ys, xs] = tile.references;
        if zs.is_empty() || ys.is_empty() || xs.is_empty() {
            return accumulator;
        }
        let size = self.params.cube_size;
        let fast = {
            #[cfg(test)]
            {
                self.fast
            }
            #[cfg(not(test))]
            {
                true
            }
        };
        let use_cache = fast && self.params.max_matches > 1;
        let sums = if use_cache {
            CubeSums::new(
                self.pilot,
                tile.references,
                self.params.search_window / 2,
                size,
            )
        } else {
            None
        };
        let mut noisy_cache = use_cache.then(|| CubeCache::new(size));
        let mut pilot_cache =
            (use_cache && self.mode == Bm3dMode::Wiener).then(|| CubeCache::new(size));
        let mut scratch = Vec::new();
        let mut matches = Vec::new();
        let mut origins = Vec::new();
        let mut bases = Vec::new();
        for &z in zs {
            for &y in ys {
                for &x in xs {
                    if fast {
                        group_origins_pruned(
                            self.pilot,
                            [z, y, x],
                            self.params,
                            self.mode,
                            sums.as_ref(),
                            &mut matches,
                            &mut origins,
                        );
                    } else {
                        origins = group_origins(self.pilot, [z, y, x], self.params, self.mode);
                    }
                    if !origins.iter().any(|origin| {
                        tile.bounds
                            .iter()
                            .zip(origin)
                            .all(|(range, &start)| start < range.end && start + size > range.start)
                    }) {
                        continue;
                    }
                    let power = origins.len().ilog2() as usize;
                    while bases.len() <= power {
                        bases.push(haar(1 << bases.len()));
                    }
                    let group_basis = &bases[power];
                    let mut forward = |volume, cache: &mut Option<CubeCache<F>>| {
                        if let Some(cache) = cache {
                            cache.group(volume, &origins, spatial, group_basis)
                        } else {
                            let mut group = extract_group(volume, &origins, size);
                            transform_with_scratch(
                                &mut group,
                                spatial,
                                group_basis,
                                false,
                                &mut scratch,
                            );
                            group
                        }
                    };
                    let mut group = forward(self.noisy, &mut noisy_cache);
                    let weight = match self.mode {
                        Bm3dMode::HardThreshold => {
                            hard_threshold(&mut group, self.threshold * self.sigma)
                        }
                        Bm3dMode::Wiener => {
                            let pilot_group = forward(self.pilot, &mut pilot_cache);
                            wiener_filter(&mut group, &pilot_group, self.sigma)
                        }
                    };
                    if fast {
                        inverse_cached(&mut group, spatial, group_basis, &mut scratch);
                    } else {
                        transform_with_scratch(
                            &mut group,
                            spatial,
                            group_basis,
                            true,
                            &mut scratch,
                        );
                    }
                    for (&origin, cube) in origins.iter().zip(group.outer_iter()) {
                        accumulator.add_cube(origin, &tile.bounds, cube, weight);
                    }
                }
            }
        }
        accumulator
    }

    #[cfg(test)]
    fn run(
        &self,
        slab_depth: usize,
        progress: Option<&ProgressCallback<'_>>,
    ) -> Result<Array3<F>, String> {
        use super::reference::{reference_count, reference_grid};
        use ndarray::s;
        let grid = reference_grid(self.noisy, self.params)?;
        let total = reference_count(&grid);
        let mut completed = 0;
        let mut output = Array3::zeros(self.noisy.dim());
        for start in (0..self.noisy.dim().0).step_by(slab_depth) {
            let end = (start + slab_depth).min(self.noisy.dim().0);
            let slab = self.slab(&grid, start..end, &mut completed, total, progress)?;
            output.slice_mut(s![start..end, .., ..]).assign(&slab);
        }
        report_progress(progress, total, total)?;
        Ok(output)
    }
}

#[cfg(test)]
fn bm4d_denoise_phase2<F: Bm3dFloat>(
    volume: ArrayView3<F>,
    config: &super::Bm4dConfig<F>,
) -> Result<Array3<F>, String> {
    super::reference::denoise_with(
        volume,
        config,
        None,
        |noisy, pilot, mode, sigma, params, threshold, progress| {
            let mut stage = Stage::new(noisy, pilot, mode, sigma, params, threshold);
            stage.fast = false;
            stage.run(config.slab_depth, progress)
        },
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::bm4d::{Bm4dConfig, bm4d_denoise, bm4d_denoise_reference};
    use rayon::ThreadPoolBuilder;

    fn check_tiles<F: Bm3dFloat>(tolerance: F) {
        let volume = Array3::from_shape_fn((19, 18, 5), |(z, y, x)| {
            F::from_f64_c(
                0.15 + (z + y + x) as f64 / 63.0
                    + ((z * 113 + y * 71 + x * 37) % 101) as f64 / 1000.0,
            )
        });
        let mut config = Bm4dConfig {
            sigma: F::from_f64_c(0.05),
            slab_depth: volume.dim().0,
            ..Bm4dConfig::default()
        };
        for stage in [&mut config.hard, &mut config.wiener] {
            stage.cube_size = 2;
            stage.step_size = 2;
            stage.search_window = 3;
            stage.max_matches = 4;
        }
        let run = |threads, config: &Bm4dConfig<F>| {
            ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| bm4d_denoise(volume.view(), config, None).unwrap())
        };
        let whole = run(1, &config);
        let phase2 = bm4d_denoise_phase2(volume.view(), &config).unwrap();
        assert!(
            whole
                .iter()
                .zip(&phase2)
                .all(|(&a, &b)| (a - b).abs() <= tolerance)
        );
        let reference = bm4d_denoise_reference(volume.view(), &config, None).unwrap();
        assert!(
            whole
                .iter()
                .zip(&reference)
                .all(|(&a, &b)| (a - b).abs() <= tolerance)
        );
        let bits = |v: F| v.to_f64().unwrap().to_bits();
        let whole_bits = whole.mapv(bits);
        for threads in [2, 4] {
            assert_eq!(whole_bits, run(threads, &config).mapv(bits));
        }
        config.slab_depth = 7;
        assert_eq!(whole_bits, run(4, &config).mapv(bits));
    }

    #[test]
    fn parallel_and_slab_paths_match_f32() {
        check_tiles(1e-5_f32);
    }

    #[test]
    fn parallel_and_slab_paths_match_f64() {
        check_tiles(1e-10_f64);
    }

    #[test]
    fn singleton_groups_match_phases_one_and_two_bitwise() {
        fn check<F: Bm3dFloat>() {
            let volume = Array3::from_shape_fn((12, 7, 6), |(z, y, x)| {
                F::from_f64_c(((z * 13 + y * 31 + x * 17) as f64).sin())
            });
            let mut config = Bm4dConfig {
                sigma: F::from_f64_c(0.2),
                slab_depth: 3,
                ..Bm4dConfig::modified_profile()
            };
            for stage in [&mut config.hard, &mut config.wiener] {
                stage.search_window = 3;
                stage.max_matches = 1;
            }
            let bits = |v: F| v.to_f64().unwrap().to_bits();
            let actual = bm4d_denoise(volume.view(), &config, None)
                .unwrap()
                .mapv(bits);
            let reference = bm4d_denoise_reference(volume.view(), &config, None).unwrap();
            let phase2 = bm4d_denoise_phase2(volume.view(), &config).unwrap();
            assert_eq!(actual, reference.mapv(bits));
            assert_eq!(actual, phase2.mapv(bits));
        }
        check::<f32>();
        check::<f64>();
    }

    #[test]
    fn slab_halo_includes_references_from_adjacent_tiles() {
        let volume = Array3::from_shape_fn((19, 2, 2), |(z, y, x)| {
            1.0_f64 + ((z / 2 + z % 2 * 5 + y * 7 + x * 11) % 17) as f64 / 100.0
        });
        let params = Bm4dStageParams {
            cube_size: 2,
            step_size: 2,
            search_window: 5,
            max_matches: 4,
            match_threshold: 1.0,
        };
        let config = Bm4dConfig {
            sigma: 0.08,
            slab_depth: 3,
            hard: params,
            wiener: params,
            ..Bm4dConfig::default()
        };
        let expected = bm4d_denoise_reference(volume.view(), &config, None).unwrap();
        let actual = bm4d_denoise(volume.view(), &config, None).unwrap();
        assert_eq!(actual.mapv(f64::to_bits), expected.mapv(f64::to_bits));
    }

    #[test]
    fn modified_profile_matches_reference_across_different_stage_halos() {
        let volume = Array3::from_shape_fn((14, 7, 6), |(z, y, x)| {
            ((z * 13 + y * 31 + x * 17) as f64).sin()
        });
        let mut config = Bm4dConfig {
            sigma: 0.2,
            slab_depth: 3,
            ..Bm4dConfig::modified_profile()
        };
        for stage in [&mut config.hard, &mut config.wiener] {
            stage.search_window = 3;
            stage.max_matches = 4;
        }
        let reference = bm4d_denoise_reference(volume.view(), &config, None).unwrap();
        assert_eq!(
            bm4d_denoise(volume.view(), &config, None).unwrap(),
            reference
        );
    }

    #[test]
    fn negligible_wiener_gains_return_zero_for_covered_voxels() {
        let noisy = Array3::from_elem((2, 2, 3), 1.0_f64);
        let pilot = Array3::from_shape_fn((2, 2, 3), |(_, _, x)| if x == 2 { 1.0 } else { 1e-12 });
        let params = Bm4dStageParams {
            cube_size: 2,
            step_size: 1,
            max_matches: 1,
            ..Bm4dStageParams::default()
        };
        let output = Stage {
            noisy: noisy.view(),
            pilot: pilot.view(),
            mode: Bm3dMode::Wiener,
            sigma: 1.0,
            params: &params,
            threshold: 0.0,
            fast: false,
        }
        .run(1, None)
        .unwrap();
        assert_eq!(output[[0, 0, 0]], 0.0);
        assert!((output[[0, 0, 1]] - 2.0 / 3.0).abs() < 1e-11);
    }
}
