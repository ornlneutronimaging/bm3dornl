use std::ops::Range;

use ndarray::{Array2, Array3, ArrayView3, Axis, concatenate, s};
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

// Blend the debinning correction (Mäkinen et al. 2021, §3.2, step 1) with the mean
// fine residual using the Wiener form of Mäkinen et al. (2020), Eq. 26.
pub(super) fn coarse_update<F: Bm3dFloat>(
    delta: F,
    coarse_residual: F,
    fine_residual: F,
    sigma: F,
    trust: F,
) -> F {
    let scale = sigma / F::from_f64_c(8.0);
    let peak = scale.max(coarse_residual.abs());
    if peak == F::zero() {
        return delta;
    }
    let power = (coarse_residual / peak).powi(2);
    let gain = trust * power / (power + (scale / peak).powi(2));
    (F::one() - gain) * delta + gain * fine_residual
}

fn neighbors(i: usize, n: usize) -> [usize; 3] {
    [i.saturating_sub(1), i, (i + 1).min(n - 1)]
}

/// Adds the interpolated coarse correction to consecutive fine planes.
///
/// A 3×3×3 neighborhood supplies the mean residuals on the binned grid.
/// Interpolation uses the two closest coarse planes with replicated edges.
///
/// # References
///
/// Burt and Adelson 1983, IEEE Trans. Commun. 31(4);
/// Facciolo, Pierazzo and Morel 2017, SIAM J. Imaging Sci. 10(3).
pub(super) struct Recomposer<F> {
    correction: Array3<F>,
    residual: Option<Array3<F>>,
    detail: Option<super::columns::Detail<F>>,
    // The next neighborhood still needs the unweighted differences on this plane.
    pending: Option<Array2<F>>,
    sigma: F,
    done: usize,
    held: Option<Array3<F>>,
    held_start: usize,
    depth: usize,
}

impl<F: Bm3dFloat> Recomposer<F> {
    pub fn new(
        coarse: Array3<F>,
        residual: Option<Array3<F>>,
        depth: usize,
        sigma: F,
        detail: Option<super::columns::Detail<F>>,
    ) -> Self {
        Self {
            correction: coarse,
            residual,
            detail,
            pending: None,
            sigma,
            done: 0,
            held: None,
            held_start: 0,
            depth,
        }
    }

    fn blend(&mut self, z: usize) {
        let (depth, rows, cols) = self.correction.dim();
        let Some(residuals) = &self.residual else {
            return;
        };
        let mut plane = Array2::zeros((rows, cols));
        let scale = F::from_f64_c(1.0 / 27.0);
        for ((y, x), slot) in plane.indexed_iter_mut() {
            let (mut coarse, mut fine) = (F::zero(), F::zero());
            for i in neighbors(z, depth) {
                for j in neighbors(y, rows) {
                    for k in neighbors(x, cols) {
                        let residual = residuals[[i, j, k]];
                        coarse += residual * scale;
                        fine += (residual + self.correction[[i, j, k]]) * scale;
                    }
                }
            }
            let trust = super::columns::Detail::at(self.detail.as_ref(), 2 * y + 1, 2 * x + 1);
            *slot = coarse_update(self.correction[[z, y, x]], coarse, fine, self.sigma, trust);
        }
        if let Some(previous) = self.pending.take() {
            self.correction
                .index_axis_mut(Axis(0), z - 1)
                .assign(&previous);
        }
        if z + 1 == depth {
            self.correction.index_axis_mut(Axis(0), z).assign(&plane);
        } else {
            self.pending = Some(plane);
        }
    }

    /// Takes the next fine planes and returns the leading planes that can be completed.
    pub fn push(&mut self, slab: Array3<F>) -> Option<(Range<usize>, Array3<F>)> {
        let held = match self.held.take() {
            Some(held) => concatenate(Axis(0), &[held.view(), slab.view()])
                .expect("slabs share rows and columns"),
            None => slab,
        };
        let (planes, rows, cols) = held.dim();
        let end = self.held_start + planes;
        let coarse_depth = self.correction.dim().0;
        while self.done < coarse_depth && 2 * self.done + 1 < end {
            let first = 2 * self.done - self.held_start;
            let binned = bin2(held.slice(s![first..first + 2, .., ..]));
            let mut plane = self.correction.index_axis_mut(Axis(0), self.done);
            plane -= &binned.index_axis(Axis(0), 0);
            self.done += 1;
            if self.done >= 2 {
                self.blend(self.done - 2);
            }
            if self.done == coarse_depth {
                self.blend(coarse_depth - 1);
            }
        }
        let complete = if self.residual.is_none() || self.done == coarse_depth {
            self.done
        } else {
            self.done.saturating_sub(2)
        };
        let ready = (self.held_start..end)
            .take_while(|&z| {
                let (near, far) = taps(z, coarse_depth);
                near.max(far) < complete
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
    fn coherent_residual_favors_fine_detail() {
        assert_eq!(coarse_update(1., 0., 2., 1., 1.), 1.);
        assert_eq!(coarse_update(1., 0.125, 2., 1., 1.), 1.5);
        assert!(coarse_update(1., 2., 2., 1., 1.) > 1.99);
        assert_eq!(coarse_update(1., 0., 2., 0., 1.), 1.);
        assert_eq!(coarse_update(1., 2., 2., 1., 0.), 1.);
    }

    #[test]
    fn slab_recomposition_matches_the_whole_volume() {
        let fine = Array3::from_shape_fn((11, 6, 8), |(z, y, x)| ((7 * z + 3 * y + x) % 5) as f64);
        let coarse = Array3::from_shape_fn((5, 3, 4), |(z, y, x)| (z + 2 * y + 3 * x) as f64);
        let residual = coarse.mapv(|v| (v - 6.) / 3.);
        let delta = &coarse - &bin2(fine.view());
        let update = super::super::reference::coarse_correction(&delta, &residual, 1., None);
        let mut whole = fine.clone();
        whole += &upsample2(update.view(), 0..11, 6, 8);
        for slab_depth in [1, 2, 3, 11] {
            let mut recomposer =
                Recomposer::new(coarse.clone(), Some(residual.clone()), 11, 1., None);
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
