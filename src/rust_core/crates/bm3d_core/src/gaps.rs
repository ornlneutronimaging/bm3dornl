//! Filling of missing pixels before filtering.

use crate::float_trait::Bm3dFloat;
use ndarray::{Array2, ArrayViewMut1};

/// Interpolate NaN runs linearly and extend the end values to the borders.
fn fill_line<F: Bm3dFloat>(mut line: ArrayViewMut1<'_, F>) {
    let valid: Vec<usize> = (0..line.len()).filter(|&i| !line[i].is_nan()).collect();
    let (Some(&first), Some(&last)) = (valid.first(), valid.last()) else {
        return;
    };
    for i in 0..first {
        line[i] = line[first];
    }
    for i in last + 1..line.len() {
        line[i] = line[last];
    }
    for ends in valid.windows(2) {
        let (a, b) = (ends[0], ends[1]);
        for i in a + 1..b {
            let t = F::from_f64_c((i - a) as f64 / (b - a) as f64);
            line[i] = line[a] + (line[b] - line[a]) * t;
        }
    }
}

/// Fill NaN pixels of a sinogram from the valid views (rows) of the same column.
///
/// A column without a valid pixel is interpolated between its neighbors in each row.
/// An image without a valid pixel becomes zero. Valid pixels do not change.
pub fn fill_nan<F: Bm3dFloat>(image: &mut Array2<F>) {
    image.columns_mut().into_iter().for_each(fill_line);
    if image.iter().any(|v| v.is_nan()) {
        image.rows_mut().into_iter().for_each(fill_line);
        image.mapv_inplace(|v| if v.is_nan() { F::zero() } else { v });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn check<F: Bm3dFloat>() {
        let n = f64::NAN;
        let mut image = array![
            [n, 10.0, n, 4.0],
            [2.0, n, n, 4.0],
            [n, 20.0, n, n],
            [4.0, n, n, 8.0],
        ]
        .mapv(F::from_f64_c);
        fill_nan(&mut image);
        let want = array![
            [2.0, 10.0, 7.0, 4.0],
            [2.0, 15.0, 9.5, 4.0],
            [3.0, 20.0, 13.0, 6.0],
            [4.0, 20.0, 14.0, 8.0],
        ];
        assert_eq!(image, want.mapv(F::from_f64_c));

        let mut empty = Array2::from_elem((2, 3), F::from_f64_c(n));
        fill_nan(&mut empty);
        assert_eq!(empty, Array2::<F>::zeros((2, 3)));
    }

    #[test]
    fn fills_along_views_then_between_columns() {
        check::<f32>();
        check::<f64>();
    }
}
