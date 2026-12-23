use std::ops::Range;

use ndarray::{Array3, ArrayView3, ArrayViewMut3, Axis, concatenate, s};
use rayon::prelude::*;

use crate::Bm3dFloat;

/// Smallest axis length for which a coarser level is built.
pub(super) const MIN_PYRAMID_EDGE: usize = 32;

/// Mean of each 2x2x2 block; a trailing odd plane, row or column is dropped.
pub(super) fn bin2<F: Bm3dFloat>(volume: ArrayView3<F>) -> Array3<F> {
    let (depth, rows, cols) = volume.dim();
    let eighth = F::from_f64_c(0.125);
    let dim = (depth / 2, rows / 2, cols / 2);
    let mut values = vec![F::zero(); dim.0 * dim.1 * dim.2];
    if !values.is_empty() {
        values
            .par_chunks_mut(dim.1 * dim.2)
            .enumerate()
            .for_each(|(z, plane)| {
                for (index, slot) in plane.iter_mut().enumerate() {
                    let (y, x) = (index / dim.2, index % dim.2);
                    for dz in 0..2 {
                        for dy in 0..2 {
                            for dx in 0..2 {
                                // Scaled first so a finite block mean cannot overflow.
                                *slot += volume[[2 * z + dz, 2 * y + dy, 2 * x + dx]] * eighth;
                            }
                        }
                    }
                }
            });
    }
    Array3::from_shape_vec(dim, values).expect("one value per binned voxel")
}

// Nearest and second-nearest coarse cell of fine index `i`, clamped to `n` cells.
fn taps(i: usize, n: usize) -> (usize, usize) {
    let near = i / 2;
    if near >= n {
        return (n - 1, n - 1);
    }
    let far = if i.is_multiple_of(2) {
        near.saturating_sub(1)
    } else {
        (near + 1).min(n - 1)
    };
    (near, far)
}

/// Trilinear upsampling by two of fine planes `planes` to `rows` by `cols`, edges replicated.
pub(super) fn upsample2<F: Bm3dFloat>(
    coarse: ArrayView3<F>,
    planes: Range<usize>,
    rows: usize,
    cols: usize,
) -> Array3<F> {
    let (depth, coarse_rows, coarse_cols) = coarse.dim();
    // Cell centers of the two grids are a quarter coarse cell apart.
    let (near, far) = (F::from_f64_c(0.75), F::from_f64_c(0.25));
    let ys: Vec<_> = (0..rows).map(|y| taps(y, coarse_rows)).collect();
    let xs: Vec<_> = (0..cols).map(|x| taps(x, coarse_cols)).collect();
    let mut values = vec![F::zero(); planes.len() * rows * cols];
    if !values.is_empty() {
        values
            .par_chunks_mut(rows * cols)
            .zip(planes.clone())
            .for_each(|(out, z)| {
                let (z0, z1) = taps(z, depth);
                for (row, &(y0, y1)) in out.chunks_exact_mut(cols).zip(&ys) {
                    for (slot, &(x0, x1)) in row.iter_mut().zip(&xs) {
                        let line = |zi: usize, yi: usize| {
                            near * coarse[[zi, yi, x0]] + far * coarse[[zi, yi, x1]]
                        };
                        let plane = |zi: usize| near * line(zi, y0) + far * line(zi, y1);
                        *slot = near * plane(z0) + far * plane(z1);
                    }
                }
            });
    }
    Array3::from_shape_vec((planes.len(), rows, cols), values).expect("one value per fine voxel")
}

pub(super) fn max_pass_depth(depth: usize, slab: usize) -> usize {
    if slab == 0 || depth <= slab {
        return slab.min(depth);
    }
    // Interior pushes release pairs. Each odd slab can finish a pair begun on the preceding slab.
    let last_pair = (depth / 2 * 2).saturating_sub(1);
    let prior = last_pair / slab;
    let interior = slab + usize::from(prior >= 2 && !slab.is_multiple_of(2));
    // The last pair also releases the preceding interpolation plane and any trailing singleton.
    let start = prior * slab;
    let released = (start / 2 * 2).saturating_sub(1);
    interior.max(start.saturating_add(slab).min(depth) - released)
}

/// Largest number of fine planes the recomposer holds for one push, released or kept.
pub(super) fn max_joined_depth(depth: usize, slab: usize) -> usize {
    if depth <= slab {
        return depth;
    }
    // An even end keeps one plane, an odd end two.
    (slab + 1 + slab % 2).min(depth)
}

pub(super) fn coarse_residual<F: Bm3dFloat>(
    mut coarse: ArrayViewMut3<F>,
    fine: ArrayView3<F>,
    protect_edges: bool,
) {
    coarse -= &bin2(fine);
    if !protect_edges {
        return;
    }
    // A lost voxel of half the working span shifts the bin mean by one eighth of that contrast.
    let contrast = F::from_f64_c(0.5);
    let mean_shift = contrast * F::from_f64_c(0.125);
    for (delta, block) in coarse.iter_mut().zip(fine.exact_chunks((2, 2, 2))) {
        if delta.abs() <= mean_shift {
            continue;
        }
        let (lo, hi) = block.fold((F::infinity(), F::neg_infinity()), |(lo, hi), &v| {
            (lo.min(v), hi.max(v))
        });
        if hi - lo > contrast {
            *delta = F::zero();
        }
    }
}

/// Adds the interpolated coarse residual to the fine planes.
///
/// Supply fine planes in order. Each waits for both coarse planes.
/// The optional mask excludes large corrections in high-contrast bins.
///
/// # References
///
/// Burt and Adelson 1983, IEEE Trans. Commun. 31(4);
/// Facciolo, Pierazzo and Morel 2017, SIAM J. Imaging Sci. 10(3).
pub(super) struct Recomposer<F> {
    // Planes below `done` hold the masked residual. The rest hold the coarse estimate.
    correction: Array3<F>,
    protect_edges: bool,
    done: usize,
    held: Option<Array3<F>>,
    held_start: usize,
    depth: usize,
}

impl<F: Bm3dFloat> Recomposer<F> {
    pub fn new(coarse: Array3<F>, depth: usize, protect_edges: bool) -> Self {
        Self {
            correction: coarse,
            protect_edges,
            done: 0,
            held: None,
            held_start: 0,
            depth,
        }
    }

    /// Takes the next fine planes and returns the leading planes that can be completed.
    pub fn push(&mut self, slab: Array3<F>) -> Option<(Range<usize>, Array3<F>)> {
        let held = match self.held.take() {
            Some(held) => {
                let joined = concatenate(Axis(0), &[held.view(), slab.view()])
                    .expect("slabs share rows and columns");
                // Free the slab before the corrected planes and their correction are allocated.
                drop(slab);
                joined
            }
            None => slab,
        };
        let (planes, rows, cols) = held.dim();
        let end = self.held_start + planes;
        let coarse_depth = self.correction.dim().0;
        while self.done < coarse_depth && 2 * self.done + 1 < end {
            let first = 2 * self.done - self.held_start;
            coarse_residual(
                self.correction
                    .slice_mut(s![self.done..self.done + 1, .., ..]),
                held.slice(s![first..first + 2, .., ..]),
                self.protect_edges,
            );
            self.done += 1;
        }
        let ready = (self.held_start..end)
            .take_while(|&z| {
                let (near, far) = taps(z, coarse_depth);
                near.max(far) < self.done
            })
            .count();
        debug_assert!(end < self.depth || ready == planes);
        if ready == 0 {
            self.held = Some(held);
            return None;
        }
        let range = self.held_start..self.held_start + ready;
        let mut out = held.slice(s![..ready, .., ..]).to_owned();
        out += &upsample2(self.correction.view(), range.clone(), rows, cols);
        self.held_start += ready;
        self.held = (ready < planes).then(|| held.slice(s![ready.., .., ..]).to_owned());
        Some((range, out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upsampling_reproduces_a_linear_ramp_and_binning_inverts_it() {
        let fine = Array3::from_shape_fn((8, 6, 10), |(z, y, x)| {
            1.0 + 0.5 * z as f64 - 0.25 * y as f64 + 2.0 * x as f64
        });
        let coarse = bin2(fine.view());
        assert_eq!(coarse.dim(), (4, 3, 5));
        let up = upsample2(coarse.view(), 2..6, 6, 10);
        for ((z, y, x), &value) in up.indexed_iter() {
            if (1..5).contains(&y) && (1..9).contains(&x) {
                assert!((value - fine[[z + 2, y, x]]).abs() < 1e-12);
            }
        }
        let again = bin2(upsample2(coarse.view(), 0..8, 6, 10).view());
        assert!((again[[1, 1, 2]] - coarse[[1, 1, 2]]).abs() < 1e-12);
    }

    #[test]
    fn estimated_pass_depth_matches_the_longest_filter_range() {
        for depth in [32, 33, 62, 63, 64, 65, 66, 95, 96, 97] {
            for slab in [1, 2, 3, 15, 16, 31, 32, 33, 64] {
                let mut recomposer =
                    Recomposer::<f32>::new(Array3::zeros((depth / 2, 1, 1)), depth, false);
                let mut longest = slab.min(depth);
                let (mut joined, mut kept) = (0, 0);
                for start in (0..depth).step_by(slab) {
                    let input = Array3::zeros((slab.min(depth - start), 2, 2));
                    joined = joined.max(kept + input.dim().0);
                    kept += input.dim().0;
                    if let Some((range, _)) = recomposer.push(input) {
                        longest = longest.max(range.len());
                        kept -= range.len();
                    }
                    assert_eq!(kept, recomposer.held.as_ref().map_or(0, |h| h.dim().0));
                }
                assert_eq!(kept, 0);
                assert!(joined <= max_joined_depth(depth, slab));
                if depth >= 4 * slab {
                    assert_eq!(joined, max_joined_depth(depth, slab));
                }
                assert_eq!(
                    max_pass_depth(depth, slab),
                    longest,
                    "{depth} planes, slab {slab}"
                );
            }
        }
    }

    #[test]
    fn mixed_bins_do_not_broadcast_their_residual() {
        for axis in 0..3 {
            for amplitude in [-1.0_f64, 1.0] {
                let mut fine = Array3::zeros((7, 7, 7));
                fine.index_axis_mut(Axis(axis), 3).fill(amplitude);
                let mut coarse = Array3::from_elem((3, 3, 3), 0.125);
                coarse_residual(coarse.view_mut(), fine.view(), true);
                let mut expected = Array3::from_elem((3, 3, 3), 0.125);
                expected.index_axis_mut(Axis(axis), 1).fill(0.0);
                assert_eq!(coarse, expected);
                let mut accurate = bin2(fine.view()) + 0.03125;
                coarse_residual(accurate.view_mut(), fine.view(), true);
                assert!(accurate.iter().all(|&v| v == 0.03125));
            }
        }
    }

    #[test]
    fn masking_requires_both_limits_to_be_exceeded() {
        for sign in [-1.0_f64, 1.0] {
            // In units of 1/256, the limits are 128 and 16. Each bin is half filled.
            let unit = sign / 256.0;
            let fine = Array3::from_shape_fn((2, 2, 10), |(z, _, x)| {
                if z == 0 {
                    0.0
                } else {
                    [130., 126., 130., 128., 130.][x / 2] * unit
                }
            });
            // Bin means are 65, 63, 65, 64, 65.
            let mut coarse = ndarray::array![[[48., 46., 50., 47., 49.]]] * unit;
            coarse_residual(coarse.view_mut(), fine.view(), true);
            assert_eq!(
                coarse,
                ndarray::array![[[0., -17., -15., -17., -16.]]] * unit
            );
        }
    }

    #[test]
    fn slab_recomposition_matches_the_whole_volume() {
        for protect_edges in [false, true] {
            check_slabs::<f32>(protect_edges);
            check_slabs::<f64>(protect_edges);
        }
    }

    fn check_slabs<F: Bm3dFloat>(protect_edges: bool) {
        let mut fine = Array3::from_shape_fn((11, 7, 9), |(z, y, x)| {
            F::from_f64_c(((7 * z + 3 * y + x) % 5) as f64 / 64.0)
        });
        fine[[3, 3, 5]] += F::one();
        let coarse = Array3::from_shape_fn((5, 3, 4), |(z, y, x)| {
            F::from_f64_c((1 + z + 2 * y + 3 * x) as f64 / 512.0)
        });
        let mut residual = &coarse - &bin2(fine.view());
        if protect_edges {
            assert_ne!(residual[[1, 1, 2]], F::zero());
            residual[[1, 1, 2]] = F::zero();
        }
        let mut whole = fine.clone();
        whole += &upsample2(residual.view(), 0..11, 7, 9);
        for slab_depth in [1, 2, 3, 11] {
            let mut recomposer = Recomposer::new(coarse.clone(), 11, protect_edges);
            let mut next = 0;
            for start in (0..11).step_by(slab_depth) {
                let stop = (start + slab_depth).min(11);
                let slab = fine.slice(s![start..stop, .., ..]).to_owned();
                if let Some((range, planes)) = recomposer.push(slab) {
                    assert_eq!(range.start, next);
                    assert_eq!(planes, whole.slice(s![range.clone(), .., ..]));
                    next = range.end;
                }
            }
            assert_eq!(next, 11);
            assert_eq!(recomposer.correction, residual);
        }
    }

    #[test]
    fn binned_recomposition_is_the_binned_fine_plus_the_smoothed_difference() {
        let fine = Array3::from_shape_fn((8, 6, 10), |(z, y, x)| {
            ((5 * z + 7 * y + 3 * x) % 11) as f64
        });
        let coarse = Array3::from_shape_fn((4, 3, 5), |(z, y, x)| ((3 * z + y + 2 * x) % 7) as f64);
        let binned = bin2(fine.view());
        let difference = &coarse - &binned;
        let mut out = fine.clone();
        out += &upsample2(difference.view(), 0..8, 6, 10);
        // Weights 1/8, 3/4, 1/8 along each axis with replicated edges.
        let smooth = |i: usize, n: usize| {
            [
                (i.saturating_sub(1), 0.125),
                (i, 0.75),
                ((i + 1).min(n - 1), 0.125),
            ]
        };
        for ((z, y, x), &value) in bin2(out.view()).indexed_iter() {
            let mut expected = binned[[z, y, x]];
            for (zi, wz) in smooth(z, 4) {
                for (yi, wy) in smooth(y, 3) {
                    for (xi, wx) in smooth(x, 5) {
                        expected += wz * wy * wx * difference[[zi, yi, xi]];
                    }
                }
            }
            assert!((value - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn odd_trailing_samples_replicate_the_last_coarse_cell() {
        let coarse = Array3::from_shape_fn((2, 2, 2), |(z, y, x)| (4 * z + 2 * y + x) as f32);
        let up = upsample2(coarse.view(), 0..5, 5, 5);
        assert_eq!(up[[4, 4, 4]], 7.0);
        assert_eq!(up[[0, 0, 0]], 0.0);
    }
}
