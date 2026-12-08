use ndarray::{Array2, Array3, ArrayView3};
use rayon::prelude::*;

use crate::{Bm3dFloat, pipeline::Bm3dMode};

use super::{
    Bm4dConfig, Bm4dStageParams, ProgressCallback,
    matching::group_origins,
    reference::{
        denoise_with, extract_group, finite_estimate, hard_threshold, reference_count,
        reference_grid, report_progress, wiener_filter,
    },
    tiling::{Accumulator, Tile, tiles},
    transforms::{dct, haar, transform_with_scratch},
};

/// Denoise a volume in two slab passes using the current Rayon pool.
///
/// Sigma is in input units. Progress counts reference cubes across both stages
/// and is reported after batches of tiles. A callback error cancels the run.
pub fn bm4d_denoise<F: Bm3dFloat>(
    volume: ArrayView3<F>,
    config: &Bm4dConfig<F>,
    progress: Option<&ProgressCallback<'_>>,
) -> Result<Array3<F>, String> {
    denoise_with(
        volume,
        config,
        progress,
        |noisy, pilot, mode, sigma, params, threshold, progress| {
            Stage {
                noisy,
                pilot,
                mode,
                sigma,
                params,
                threshold,
            }
            .run(config.slab_depth, progress)
        },
    )
}

struct Stage<'a, F: Bm3dFloat> {
    noisy: ArrayView3<'a, F>,
    pilot: ArrayView3<'a, F>,
    mode: Bm3dMode,
    sigma: F,
    params: &'a Bm4dStageParams<F>,
    threshold: F,
}

impl<F: Bm3dFloat> Stage<'_, F> {
    fn run(
        &self,
        slab_depth: usize,
        progress: Option<&ProgressCallback<'_>>,
    ) -> Result<Array3<F>, String> {
        if self
            .noisy
            .iter()
            .chain(self.pilot.iter())
            .any(|v| !v.is_finite())
        {
            return Err("stage inputs must contain only finite values".into());
        }
        let grid = reference_grid(self.noisy, self.params)?;
        let total = reference_count(&grid);
        let size = self.params.cube_size;
        let radius = self.params.search_window / 2;
        let spatial = match self.mode {
            Bm3dMode::HardThreshold => haar(size),
            Bm3dMode::Wiener => dct(size),
        };
        let shape = [0, 1, 2].map(|axis| self.noisy.shape()[axis]);
        let depth = shape[0];
        let slab_depth = slab_depth.min(depth);
        let mut output = Array3::zeros(self.noisy.dim());
        let mut completed = 0;

        for start in (0..depth).step_by(slab_depth) {
            let end = start.saturating_add(slab_depth).min(depth);
            let tiles = tiles(&grid, shape, start..end, radius, size);
            for batch in tiles.chunks(rayon::current_num_threads()) {
                let accumulators: Vec<_> = batch
                    .par_iter()
                    .map_init(Vec::new, |scratch, tile| {
                        self.filter_tile(tile, &spatial, scratch)
                    })
                    .collect();
                let previous = completed;
                for (tile, accumulator) in batch.iter().zip(accumulators) {
                    accumulator.finish(tile, self.noisy, &mut output)?;
                    completed += tile.owned_count;
                }
                if completed > previous && completed < total {
                    report_progress(progress, completed, total)?;
                }
            }
        }
        report_progress(progress, total, total)?;
        finite_estimate(output)
    }

    fn filter_tile(
        &self,
        tile: &Tile<'_>,
        spatial: &Array2<F>,
        scratch: &mut Vec<F>,
    ) -> Accumulator<F> {
        let mut accumulator = Accumulator::new(&tile.bounds);
        // Revisit halo references so each voxel receives contributions in reference order.
        let [zs, ys, xs] = tile.references;
        let size = self.params.cube_size;
        for &z in zs {
            for &y in ys {
                for &x in xs {
                    let origins = group_origins(self.pilot, [z, y, x], self.params, self.mode);
                    if !origins.iter().any(|origin| {
                        tile.bounds
                            .iter()
                            .zip(origin)
                            .all(|(range, &start)| start < range.end && start + size > range.start)
                    }) {
                        continue;
                    }
                    let group_basis = haar(origins.len());
                    let mut group = extract_group(self.noisy, &origins, size);
                    transform_with_scratch(&mut group, spatial, &group_basis, false, scratch);
                    let weight = match self.mode {
                        Bm3dMode::HardThreshold => {
                            hard_threshold(&mut group, self.threshold * self.sigma)
                        }
                        Bm3dMode::Wiener => {
                            let mut pilot_group = extract_group(self.pilot, &origins, size);
                            transform_with_scratch(
                                &mut pilot_group,
                                spatial,
                                &group_basis,
                                false,
                                scratch,
                            );
                            wiener_filter(&mut group, &pilot_group, self.sigma)
                        }
                    };
                    transform_with_scratch(&mut group, spatial, &group_basis, true, scratch);
                    for ((index, dz, dy, dx), &value) in group.indexed_iter() {
                        let [z, y, x] = origins[index];
                        accumulator.add(
                            [z + dz, y + dy, x + dx],
                            &tile.bounds,
                            weight * value,
                            weight,
                        );
                    }
                }
            }
        }
        accumulator
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bm4d::bm4d_denoise_reference;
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
        }
        .run(1, None)
        .unwrap();
        assert_eq!(output[[0, 0, 0]], 0.0);
        assert!((output[[0, 0, 1]] - 2.0 / 3.0).abs() < 1e-11);
    }
}
