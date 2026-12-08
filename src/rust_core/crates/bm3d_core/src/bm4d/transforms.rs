use ndarray::{Array2, Array4, Axis};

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
    scratch.resize(spatial.nrows().max(group.nrows()), F::zero());
    for (axis, basis) in [group, spatial, spatial, spatial].into_iter().enumerate() {
        let matrix = if inverse { basis.t() } else { basis.view() };
        for mut lane in coefficients.lanes_mut(Axis(axis)) {
            let output = &mut scratch[..lane.len()];
            for (value, row) in output.iter_mut().zip(matrix.rows()) {
                *value = row.iter().zip(lane.iter()).map(|(&a, &b)| a * b).sum();
            }
            for (value, &transformed) in lane.iter_mut().zip(output.iter()) {
                *value = transformed;
            }
        }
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
