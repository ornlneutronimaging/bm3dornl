use ndarray::ArrayView3;

use crate::{Bm3dFloat, pipeline::Bm3dMode};

use super::Bm4dStageParams;

pub(super) type Origin = [usize; 3];

pub(super) fn group_origins<F: Bm3dFloat>(
    volume: ArrayView3<F>,
    reference: Origin,
    params: &Bm4dStageParams<F>,
    mode: Bm3dMode,
) -> Vec<Origin> {
    if params.max_matches == 1 {
        return vec![reference];
    }
    let size = params.cube_size;
    let radius = params.search_window / 2;
    let bounds = [0, 1, 2].map(|axis| {
        reference[axis].saturating_sub(radius)
            ..=reference[axis]
                .saturating_add(radius)
                .min(volume.shape()[axis] - size)
    });

    // Eq. 2–4 and 9. Keep the reference first, including when distances tie.
    let mut matches = Vec::new();
    let [rz, ry, rx] = reference;
    for z in bounds[0].clone() {
        for y in bounds[1].clone() {
            for x in bounds[2].clone() {
                if [z, y, x] == reference {
                    continue;
                }
                let mut squared_error = F::zero();
                for dz in 0..size {
                    for dy in 0..size {
                        for dx in 0..size {
                            let delta = volume[[rz + dz, ry + dy, rx + dx]]
                                - volume[[z + dz, y + dy, x + dx]];
                            squared_error += delta * delta;
                        }
                    }
                }
                let distance = squared_error / F::usize_as(size.pow(3));
                if distance < params.match_threshold
                    || (mode == Bm3dMode::HardThreshold && distance == params.match_threshold)
                {
                    matches.push((distance, [z, y, x]));
                }
            }
        }
    }
    matches.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .expect("accepted distances are finite")
    });
    let cap = (matches.len() + 1).min(params.max_matches);
    let group_size = 1 << cap.ilog2();
    std::iter::once(reference)
        .chain(
            matches
                .into_iter()
                .take(group_size - 1)
                .map(|(_, origin)| origin),
        )
        .collect()
}

/// Cube sums from a summed-volume table. Build per tile to limit both prefix
/// cancellation and the amount of scratch memory per worker.
pub(super) struct CubeSums {
    sums: ndarray::Array3<f64>,
    start: Origin,
    error: f64,
}

impl CubeSums {
    pub fn new<F: Bm3dFloat>(
        volume: ArrayView3<F>,
        references: [&[usize]; 3],
        radius: usize,
        size: usize,
    ) -> Option<Self> {
        let [z, y, x] = references;
        let axes = [z, y, x];
        let start = [0, 1, 2].map(|axis| {
            axes[axis]
                .first()
                .copied()
                .unwrap_or(0)
                .saturating_sub(radius)
        });
        let end = [0, 1, 2].map(|axis| {
            (axes[axis]
                .last()
                .copied()
                .unwrap_or(0)
                .saturating_add(radius))
            .min(volume.shape()[axis] - size)
                + size
        });
        let [nz, ny, nx] = [0, 1, 2].map(|axis| end[axis] - start[axis]);
        let mut prefix = ndarray::Array3::<f64>::zeros((nz + 1, ny + 1, nx + 1));
        let mut max_abs = 0.0_f64;
        for z in 1..=nz {
            for y in 1..=ny {
                let mut row = 0.0;
                for x in 1..=nx {
                    let value = volume[[start[0] + z - 1, start[1] + y - 1, start[2] + x - 1]]
                        .to_f64()
                        .expect("BM4D scalar converts to f64");
                    max_abs = max_abs.max(value.abs());
                    row += value;
                    prefix[[z, y, x]] = row + prefix[[z, y - 1, x]];
                }
            }
        }
        for z in 1..=nz {
            for y in 1..=ny {
                for x in 1..=nx {
                    let previous = prefix[[z - 1, y, x]];
                    prefix[[z, y, x]] += previous;
                }
            }
        }
        // Each prefix has at most nx + ny + nz sequential additions.
        // Bound roundoff in eight prefixes, their inclusion-exclusion, and the
        // difference between two cube sums using the largest absolute prefix.
        let magnitude = max_abs * (nz * ny * nx) as f64;
        let error = 64.0 * f64::EPSILON * (nz + ny + nx + 8) as f64 * magnitude;
        if !error.is_finite() || magnitude >= f64::MAX / 32.0 {
            return None;
        }
        let sums = ndarray::Array3::from_shape_fn(
            (nz + 1 - size, ny + 1 - size, nx + 1 - size),
            |(z, y, x)| {
                let [a, b, c] = [z + size, y + size, x + size];
                ((prefix[[a, b, c]] - prefix[[a, b, x]]) - (prefix[[a, y, c]] - prefix[[a, y, x]]))
                    - ((prefix[[z, b, c]] - prefix[[z, b, x]])
                        - (prefix[[z, y, c]] - prefix[[z, y, x]]))
            },
        );
        Some(Self { sums, start, error })
    }

    fn row(&self, z: usize, y: usize, xs: std::ops::RangeInclusive<usize>) -> &[f64] {
        let shape = self.sums.shape();
        let offset = ((z - self.start[0]) * shape[1] + y - self.start[1]) * shape[2];
        &self.sums.as_slice().expect("contiguous cube sums")
            [offset + *xs.start() - self.start[2]..=offset + *xs.end() - self.start[2]]
    }
}

pub(super) fn group_origins_pruned<F: Bm3dFloat>(
    volume: ArrayView3<F>,
    reference: Origin,
    params: &Bm4dStageParams<F>,
    mode: Bm3dMode,
    sums: Option<&CubeSums>,
    matches: &mut Vec<(F, Origin)>,
    origins: &mut Vec<Origin>,
) {
    if params.cube_size == 4 {
        pruned_search::<F, 4>(volume, reference, params, mode, sums, matches, origins);
    } else {
        pruned_search::<F, 0>(volume, reference, params, mode, sums, matches, origins);
    }
}

fn pruned_search<F: Bm3dFloat, const SIZE: usize>(
    volume: ArrayView3<F>,
    reference: Origin,
    params: &Bm4dStageParams<F>,
    mode: Bm3dMode,
    sums: Option<&CubeSums>,
    matches: &mut Vec<(F, Origin)>,
    origins: &mut Vec<Origin>,
) {
    matches.clear();
    origins.clear();
    origins.push(reference);
    let cap = (1 << params.max_matches.ilog2()) - 1;
    if cap == 0 {
        return;
    }
    let size = if SIZE == 0 { params.cube_size } else { SIZE };
    let count = size.pow(3);
    let n = F::usize_as(count);
    let distance_from_sum = |sum: F| {
        if SIZE == 4 {
            sum * F::from_f64_c(1.0 / 64.0)
        } else {
            sum / n
        }
    };
    let radius = params.search_window / 2;
    let bounds = [0, 1, 2].map(|axis| {
        reference[axis].saturating_sub(radius)
            ..=reference[axis]
                .saturating_add(radius)
                .min(volume.shape()[axis] - size)
    });
    let [rz, ry, rx] = reference;
    let mean_sum = sums.map_or(0.0, |s| s.row(rz, ry, rx..=rx)[0]);
    // Cauchy–Schwarz bounds the RMS by the absolute mean difference.
    // Inflate the search limit for scalar rounding in the direct squared distance.
    let rounding = 4.0 * (count as f64 + 4.0) * F::epsilon().to_f64().unwrap();
    let underflow = 4.0 * F::min_positive_value().to_f64().unwrap();
    let sum_limit = |limit: F| {
        if rounding >= 0.5 {
            return f64::INFINITY;
        }
        let distance = limit.to_f64().unwrap() + underflow;
        count as f64 * (distance / (1.0 - rounding)).sqrt() + sums.map_or(0.0, |s| s.error)
    };
    let mut cutoff = params.match_threshold;
    let mut sum_threshold = sum_limit(cutoff);
    let [_, rows, cols] = [0, 1, 2].map(|axis| volume.shape()[axis]);
    let voxels = volume.as_slice().expect("contiguous slab");
    for z in bounds[0].clone() {
        for y in bounds[1].clone() {
            let cube_sums = sums.map(|s| s.row(z, y, bounds[2].clone()));
            let xs = bounds[2].clone();
            let mut x = *xs.start();
            while x <= *xs.end() {
                let possible = |x| {
                    [z, y, x] != reference
                        && cube_sums.is_none_or(|row| {
                            (mean_sum - row[x - xs.start()]).abs() <= sum_threshold
                        })
                };
                if !possible(x) {
                    x += 1;
                    continue;
                }
                let four = SIZE == 4 && *xs.end() - x >= 3 && (x + 1..x + 4).all(possible);
                let mut distances = [F::infinity(); 4];
                if four {
                    // Accumulate neighbouring candidates independently so each
                    // lane sums voxels in the same order as the scalar oracle.
                    distances = cube_distances::<F, SIZE, 4>(
                        voxels,
                        rows,
                        cols,
                        reference,
                        [z, y, x],
                        size,
                        cutoff,
                        distance_from_sum,
                    );
                } else {
                    [distances[0]] = cube_distances::<F, SIZE, 1>(
                        voxels,
                        rows,
                        cols,
                        reference,
                        [z, y, x],
                        size,
                        cutoff,
                        distance_from_sum,
                    );
                }
                let lanes = if four { 4 } else { 1 };
                for (offset, &distance) in distances[..lanes].iter().enumerate() {
                    if distance > cutoff
                        || (distance == cutoff
                            && (matches.len() == cap || mode == Bm3dMode::Wiener))
                        || !distance.is_finite()
                    {
                        continue;
                    }
                    let index = matches.partition_point(|&(d, _)| d <= distance);
                    if matches.len() == cap {
                        matches.pop();
                    }
                    matches.insert(index, (distance, [z, y, x + offset]));
                    if matches.len() == cap && matches[cap - 1].0 < cutoff {
                        cutoff = matches[cap - 1].0;
                        sum_threshold = sum_limit(cutoff);
                    }
                }
                x += lanes;
            }
        }
    }
    let group_size = 1 << (matches.len() + 1).ilog2();
    origins.extend(matches.iter().take(group_size - 1).map(|&(_, p)| p));
}

#[inline]
fn cube_distances<F: Bm3dFloat, const SIZE: usize, const LANES: usize>(
    voxels: &[F],
    rows: usize,
    cols: usize,
    [rz, ry, rx]: Origin,
    [z, y, x]: Origin,
    size: usize,
    cutoff: F,
    distance_from_sum: impl Fn(F) -> F,
) -> [F; LANES] {
    let size = if SIZE == 0 { size } else { SIZE };
    let mut sums = [F::zero(); LANES];
    for dz in 0..size {
        for dy in 0..size {
            let a = ((rz + dz) * rows + ry + dy) * cols + rx;
            let b = ((z + dz) * rows + y + dy) * cols + x;
            for (dx, &value) in voxels[a..a + size].iter().enumerate() {
                let candidates = &voxels[b + dx..][..LANES];
                for (sum, &candidate) in sums.iter_mut().zip(candidates) {
                    let delta = value - candidate;
                    *sum += delta * delta;
                }
            }
        }
        if sums.iter().all(|&sum| distance_from_sum(sum) > cutoff) {
            return [F::infinity(); LANES];
        }
    }
    sums.map(distance_from_sum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array3;

    #[test]
    fn pruned_matches_keep_the_reference_order_and_threshold_rules() {
        fn check<F: Bm3dFloat>() {
            let volume = Array3::from_shape_fn((7, 8, 9), |(z, y, x)| {
                F::from_f64_c((z / 2 + y + x / 3) as f64 * 0.25 - 1.0)
            });
            for size in [1, 2, 4] {
                let references = [&[0, 3][..]; 3];
                let sums = CubeSums::new(volume.view(), references, 2, size).unwrap();
                let mut matches = Vec::new();
                let mut origins = Vec::new();
                for cap in [1, 3, 8, 128] {
                    for threshold in [0.0, 0.0625, 1.0] {
                        let params = Bm4dStageParams {
                            cube_size: size,
                            search_window: 5,
                            max_matches: cap,
                            match_threshold: F::from_f64_c(threshold),
                            ..Bm4dStageParams::default()
                        };
                        for mode in [Bm3dMode::HardThreshold, Bm3dMode::Wiener] {
                            for reference in [[0, 0, 0], [3, 3, 3]] {
                                group_origins_pruned(
                                    volume.view(),
                                    reference,
                                    &params,
                                    mode,
                                    Some(&sums),
                                    &mut matches,
                                    &mut origins,
                                );
                                assert_eq!(
                                    origins,
                                    group_origins(volume.view(), reference, &params, mode)
                                );
                            }
                        }
                    }
                }
            }
        }
        check::<f32>();
        check::<f64>();
    }

    #[test]
    fn only_hard_thresholding_accepts_exact_distance_ties() {
        let volume = Array3::from_shape_vec((1, 1, 2), vec![0.0_f64, 0.5]).unwrap();
        let params = Bm4dStageParams {
            cube_size: 1,
            step_size: 1,
            max_matches: 2,
            search_window: 3,
            match_threshold: 0.25,
        };
        let reference = [0, 0, 0];
        assert_eq!(
            group_origins(volume.view(), reference, &params, Bm3dMode::HardThreshold),
            vec![reference, [0, 0, 1]],
        );
        assert_eq!(
            group_origins(volume.view(), reference, &params, Bm3dMode::Wiener),
            vec![reference],
        );
    }

    #[test]
    fn group_cap_applies_with_loose_threshold_and_preserves_reference() {
        let volume = Array3::from_elem((16, 16, 16), 1.0);
        let params = Bm4dStageParams {
            search_window: 5,
            match_threshold: 1.0,
            max_matches: 12,
            ..Bm4dStageParams::default()
        };
        let reference = [6, 6, 6];
        let group = group_origins(volume.view(), reference, &params, Bm3dMode::HardThreshold);
        assert_eq!(group.len(), 8);
        assert_eq!(group[0], reference);
        assert!(!group[1..].contains(&reference));
    }
}
