use ndarray::{Array2, Array4, ArrayView2, Axis};

use crate::Bm3dFloat;

pub(super) fn haar<F: Bm3dFloat>(size: usize) -> Array2<F> {
    assert!(size.is_power_of_two());
    let mut basis = Array2::zeros((size, size));
    basis.row_mut(0).fill(F::one() / F::usize_as(size).sqrt());
    let mut blocks = 1;
    while blocks < size {
        let width = size / blocks;
        let amplitude = F::one() / F::usize_as(width).sqrt();
        for block in 0..blocks {
            for offset in 0..width {
                basis[[blocks + block, block * width + offset]] = if offset < width / 2 {
                    amplitude
                } else {
                    -amplitude
                };
            }
        }
        blocks *= 2;
    }
    basis
}

pub(super) fn dct<F: Bm3dFloat>(size: usize) -> Array2<F> {
    Array2::from_shape_fn((size, size), |(frequency, position)| {
        let n = F::usize_as(size);
        if frequency == 0 {
            return F::one() / n.sqrt();
        }
        let half = F::from_f64_c(0.5);
        let angle = F::PI * (F::usize_as(position) + half) * F::usize_as(frequency) / n;
        (F::from_f64_c(2.0) / n).sqrt() * angle.cos()
    })
}

fn bessel_i0(x: f64) -> f64 {
    let quarter_sq = 0.25 * x * x;
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..=18 {
        term *= quarter_sq / ((k * k) as f64);
        sum += term;
    }
    sum
}

/// Separable 3D Kaiser window (Dabov et al. 2007, Eq. 10).
pub(super) fn kaiser_window_3d<F: Bm3dFloat>(size: usize, beta: f64) -> ndarray::Array3<F> {
    if size <= 1 {
        let n = size.max(1);
        return ndarray::Array3::from_elem((n, n, n), F::one());
    }
    let denom = bessel_i0(beta);
    let span = (size - 1) as f64;
    let weights_1d: Vec<f64> = (0..size)
        .map(|i| {
            let t = 2.0 * (i as f64) / span - 1.0;
            bessel_i0(beta * (1.0 - t * t).max(0.0).sqrt()) / denom
        })
        .collect();
    ndarray::Array3::from_shape_fn((size, size, size), |(z, y, x)| {
        F::from_f64_c(weights_1d[z] * weights_1d[y] * weights_1d[x])
    })
}

/// Apply separable orthonormal transforms to (match, z, y, x).
pub(super) fn transform<F: Bm3dFloat>(
    coefficients: &mut Array4<F>,
    spatial: &Array2<F>,
    group: &Array2<F>,
    inverse: bool,
) {
    transform_with_scratch(coefficients, spatial, group, inverse, &mut Vec::new());
}

pub(super) fn transform_with_scratch<F: Bm3dFloat>(
    coefficients: &mut Array4<F>,
    spatial: &Array2<F>,
    group: &Array2<F>,
    inverse: bool,
    scratch: &mut Vec<F>,
) {
    for (axis, basis) in [group, spatial, spatial, spatial].into_iter().enumerate() {
        transform_axis(coefficients, axis, basis, inverse, scratch);
    }
}

pub(super) fn transform_axis<F: Bm3dFloat>(
    coefficients: &mut Array4<F>,
    axis: usize,
    basis: &Array2<F>,
    inverse: bool,
    scratch: &mut Vec<F>,
) {
    scratch.resize(basis.nrows(), F::zero());
    let matrix = if inverse { basis.t() } else { basis.view() };
    for mut lane in coefficients.lanes_mut(Axis(axis)) {
        for (value, row) in scratch.iter_mut().zip(matrix.rows()) {
            *value = row.iter().zip(lane.iter()).map(|(&a, &b)| a * b).sum();
        }
        for (value, &transformed) in lane.iter_mut().zip(scratch.iter()) {
            *value = transformed;
        }
    }
}

pub(super) fn spatial_cube<F: Bm3dFloat>(cube: &mut [F], basis: ArrayView2<F>, scratch: &mut [F]) {
    let size = basis.nrows();
    if size == 4 {
        let matrix = [0, 1, 2, 3].map(|row| [0, 1, 2, 3].map(|col| basis[[row, col]]));
        spatial_axis_4::<_, 16>(cube, &matrix);
        spatial_axis_4::<_, 4>(cube, &matrix);
        spatial_axis_4::<_, 1>(cube, &matrix);
        return;
    }
    if size == 5 {
        let matrix = [0, 1, 2, 3, 4].map(|row| [0, 1, 2, 3, 4].map(|col| basis[[row, col]]));
        spatial_axis_5::<_, 25>(cube, &matrix);
        spatial_axis_5::<_, 5>(cube, &matrix);
        spatial_axis_5::<_, 1>(cube, &matrix);
        return;
    }
    for stride in [size * size, size, 1] {
        for start in (0..cube.len()).step_by(stride * size) {
            for offset in 0..stride {
                let lane = &mut cube[start + offset..][..(size - 1) * stride + 1];
                for (value, row) in scratch.iter_mut().zip(basis.rows()) {
                    *value = row
                        .iter()
                        .zip(lane.iter().step_by(stride))
                        .map(|(&a, &b)| a * b)
                        .sum();
                }
                for (value, &transformed) in lane.iter_mut().step_by(stride).zip(scratch.iter()) {
                    *value = transformed;
                }
            }
        }
    }
}

#[inline]
fn spatial_axis_4<F: Bm3dFloat, const STRIDE: usize>(cube: &mut [F], basis: &[[F; 4]; 4]) {
    for block in cube.chunks_exact_mut(STRIDE * 4) {
        for i in 0..STRIDE {
            let input = [
                block[i],
                block[i + STRIDE],
                block[i + 2 * STRIDE],
                block[i + 3 * STRIDE],
            ];
            for (j, row) in basis.iter().enumerate() {
                block[i + j * STRIDE] = F::zero()
                    + row[0] * input[0]
                    + row[1] * input[1]
                    + row[2] * input[2]
                    + row[3] * input[3];
            }
        }
    }
}

#[inline]
fn spatial_axis_5<F: Bm3dFloat, const STRIDE: usize>(cube: &mut [F], basis: &[[F; 5]; 5]) {
    for block in cube.chunks_exact_mut(STRIDE * 5) {
        for i in 0..STRIDE {
            let input = [
                block[i],
                block[i + STRIDE],
                block[i + 2 * STRIDE],
                block[i + 3 * STRIDE],
                block[i + 4 * STRIDE],
            ];
            for (j, row) in basis.iter().enumerate() {
                block[i + j * STRIDE] = F::zero()
                    + row[0] * input[0]
                    + row[1] * input[1]
                    + row[2] * input[2]
                    + row[3] * input[3]
                    + row[4] * input[4];
            }
        }
    }
}

pub(super) fn inverse_cached<F: Bm3dFloat>(
    coefficients: &mut Array4<F>,
    spatial: &Array2<F>,
    group: &Array2<F>,
    scratch: &mut Vec<F>,
) {
    let size = spatial.nrows();
    let cube_len = size.pow(3);
    let count = group.nrows();
    let values = coefficients.as_slice_mut().expect("contiguous group");
    scratch.resize(values.len(), F::zero());
    // Each output of inverse Haar uses the DC row and one row per level.
    for (index, cube) in scratch.chunks_exact_mut(cube_len).enumerate() {
        let dc = group[[0, index]];
        for (value, &coefficient) in cube.iter_mut().zip(&values[..cube_len]) {
            *value = F::zero() + dc * coefficient;
        }
        for level in 0..count.ilog2() {
            let width = count >> level;
            let row = (1 << level) + index / width;
            let amplitude = group[[row, index]];
            for (value, &coefficient) in cube.iter_mut().zip(&values[row * cube_len..][..cube_len])
            {
                *value += amplitude * coefficient;
            }
        }
    }
    values.copy_from_slice(scratch);
    for cube in values.chunks_exact_mut(cube_len) {
        spatial_cube(cube, spatial.t(), &mut scratch[..size]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orthonormal_and_invertible() {
        for basis in (0..=5)
            .map(|power| haar::<f64>(1 << power))
            .chain([dct(4), dct(5)])
        {
            for (row_index, row) in basis.rows().into_iter().enumerate() {
                for (other_index, other) in basis.rows().into_iter().enumerate() {
                    let expected = if row_index == other_index { 1.0 } else { 0.0 };
                    assert!((row.dot(&other) - expected).abs() < 1e-12);
                }
            }
        }

        let original = Array4::from_shape_fn((8, 4, 4, 4), |(g, z, y, x)| {
            ((g * 64 + z * 16 + y * 4 + x) as f64).sin()
        });
        for spatial in [haar(4), dct(4)] {
            let mut group = original.clone();
            let group_basis = haar(8);
            transform(&mut group, &spatial, &group_basis, false);
            transform(&mut group, &spatial, &group_basis, true);
            assert!(
                group
                    .iter()
                    .zip(&original)
                    .all(|(a, b)| (a - b).abs() < 1e-12)
            );
        }
    }

    #[test]
    #[should_panic]
    fn haar_requires_power_of_two() {
        haar::<f64>(3);
    }
}
