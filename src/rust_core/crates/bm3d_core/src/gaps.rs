//! Missing pixels of a sinogram, marked by NaN.

use crate::float_trait::Bm3dFloat;
use crate::noise_estimation::estimate_noise_sigma;
use ndarray::{Array2, ArrayView2, ArrayViewMut1, Axis};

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
fn fill_nan<F: Bm3dFloat>(image: &mut Array2<F>) {
    image.columns_mut().into_iter().for_each(fill_line);
    if image.iter().any(|v| v.is_nan()) {
        image.rows_mut().into_iter().for_each(fill_line);
        image.mapv_inplace(|v| if v.is_nan() { F::zero() } else { v });
    }
}

/// Missing pixels of one image. Without any, `fill` and `restore` do nothing.
pub(crate) struct Gaps(Option<Array2<bool>>);

impl Gaps {
    pub(crate) fn find<F: Bm3dFloat>(image: ArrayView2<F>) -> Self {
        let any = image.iter().any(|v| v.is_nan());
        Self(any.then(|| image.mapv(|v| v.is_nan())))
    }

    pub(crate) fn any(&self) -> bool {
        self.0.is_some()
    }

    pub(crate) fn fill<F: Bm3dFloat>(&self, image: &mut Array2<F>) {
        if self.any() {
            fill_nan(image);
        }
    }

    pub(crate) fn restore<F: Bm3dFloat>(&self, image: &mut Array2<F>) {
        if let Some(missing) = &self.0 {
            image.zip_mut_with(missing, |v, &gone| {
                if gone {
                    *v = F::nan();
                }
            });
        }
    }

    /// Estimate the noise of a filled image from the columns that hold data.
    pub(crate) fn noise_sigma<F: Bm3dFloat>(&self, image: ArrayView2<F>) -> F {
        if self.any() {
            // Filled columns carry no noise of their own and would lower the estimate.
            estimate_noise_sigma(image.select(Axis(1), &self.columns(0)).view())
        } else {
            estimate_noise_sigma(image)
        }
    }

    /// Indices of the columns left when every run of empty columns is cut to `width`.
    pub(crate) fn columns(&self, width: usize) -> Vec<usize> {
        let mut run = 0;
        let columns = self.0.iter().flat_map(|missing| missing.columns());
        columns
            .enumerate()
            .filter_map(|(c, column)| {
                run = if column.iter().all(|&gone| gone) {
                    run + 1
                } else {
                    0
                };
                (run <= width).then_some(c)
            })
            .collect()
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

        let mut row = array![[n, 1.0, n, n, n, 5.0, n, n]].mapv(F::from_f64_c);
        let gaps = Gaps::find(row.view());
        assert_eq!(gaps.columns(0), [1, 5]);
        assert_eq!(gaps.columns(2), [0, 1, 2, 3, 5, 6, 7]);
        let before = row.clone();
        gaps.fill(&mut row);
        gaps.restore(&mut row);
        assert!(
            row.iter()
                .zip(&before)
                .all(|(a, b)| a == b || a.is_nan() && b.is_nan())
        );
    }

    #[test]
    fn fills_along_views_then_between_columns() {
        check::<f32>();
        check::<f64>();
    }

    fn check_noise<F: Bm3dFloat>() {
        let streak = |c: usize| (c * 7919 % 101) as f64 / 101.0;
        let image = Array2::from_shape_fn((64, 200), |(_, c)| F::from_f64_c(streak(c)));
        let mut masked = image.clone();
        masked.slice_mut(ndarray::s![.., 50..170]).fill(F::nan());
        let gaps = Gaps::find(masked.view());
        gaps.fill(&mut masked);
        let relative = |sigma: F| {
            (sigma / estimate_noise_sigma(image.view()))
                .to_f64()
                .unwrap()
        };
        assert!((relative(gaps.noise_sigma(masked.view())) - 1.0).abs() < 0.2);
        assert!(relative(estimate_noise_sigma(masked.view())) < 0.5);
    }

    #[test]
    fn empty_columns_do_not_lower_the_noise_estimate() {
        check_noise::<f32>();
        check_noise::<f64>();
    }
}
