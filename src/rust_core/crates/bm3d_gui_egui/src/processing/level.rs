use crate::ui::{AUTO_SIGMA_MAX, MAX_SIGMA_FRACTION};
use ndarray::ArrayView2;

/// Largest gray range that the filter treats as constant.
const CONSTANT_RANGE_MAX: f32 = 1e-10;

/// How a noise level in input units applies to one slice.
#[derive(Debug, PartialEq)]
pub(super) enum Level {
    /// The level as a fraction of the slice's gray range.
    Fraction(f32),
    Constant,
    TooLarge,
    TooSmall,
}

impl Level {
    /// Compare `sigma` with the gray range of `slice`.
    ///
    /// # Errors
    ///
    /// Returns an error if `sigma` is not positive and finite, or if a value or
    /// the gray range of `slice` is infinite. NaN is skipped.
    pub(super) fn of(slice: ArrayView2<f32>, sigma: f32) -> Result<Self, String> {
        if !(sigma > 0.0 && sigma.is_finite()) {
            return Err("Sigma must be positive and finite.".into());
        }
        let (mut min, mut max) = (f32::INFINITY, f32::NEG_INFINITY);
        for &v in slice {
            if v.is_infinite() {
                return Err(INFINITE.into());
            }
            min = min.min(v);
            max = max.max(v);
        }
        if min > max {
            return Ok(Self::Constant);
        }
        let range = max - min;
        if !range.is_finite() {
            return Err("The gray range of the image is not finite.".into());
        }
        if range <= CONSTANT_RANGE_MAX {
            return Ok(Self::Constant);
        }
        let fraction = sigma / range;
        Ok(if fraction > MAX_SIGMA_FRACTION {
            Self::TooLarge
        } else if fraction <= AUTO_SIGMA_MAX {
            Self::TooSmall
        } else {
            Self::Fraction(fraction)
        })
    }
}

pub(super) const INFINITE: &str = "The image contains an infinite value.";

/// What a run did with the slices of its input.
#[derive(Default)]
pub struct SliceCounts {
    pub filtered: usize,
    pub constant: usize,
    pub sigma_too_large: usize,
    pub sigma_too_small: usize,
    /// NaN pixels in all slices.
    pub missing: usize,
    /// The method also removes streaks from the slices it filters.
    pub removes_streaks: bool,
}

impl SliceCounts {
    /// Slices copied because sigma did not suit their gray range.
    pub fn unchanged(&self) -> usize {
        self.sigma_too_large + self.sigma_too_small
    }

    pub fn all_copied(&self) -> bool {
        self.filtered == 0 && self.constant + self.unchanged() > 0
    }

    /// One message for each reason that sigma left slices unfiltered and one for NaN pixels.
    pub fn notes(&self) -> Vec<String> {
        let mut notes = Vec::new();
        for (count, problem, step) in [
            (self.sigma_too_large, "more than half", "Lower"),
            (self.sigma_too_small, "too small for", "Raise"),
        ] {
            let (slices, their, them) = match count {
                0 => continue,
                1 => ("slice", "its", "it"),
                _ => ("slices", "their", "them"),
            };
            notes.push(format!(
                "{count} {slices} left unfiltered: sigma is {problem} {their} gray range. {step} sigma to filter {them}."
            ));
        }
        if self.removes_streaks
            && let Some(last) = notes.last_mut()
        {
            last.push_str(if self.unchanged() == 1 {
                " Streaks in this slice were not removed."
            } else {
                " Streaks in these slices were not removed."
            });
        }
        if self.missing > 0 {
            let (pixels, stay) = match self.missing {
                1 => ("pixel", "It stays"),
                _ => ("pixels", "They stay"),
            };
            notes.push(format!(
                "{} NaN {pixels} in the processed slices. {stay} NaN in the result.",
                self.missing
            ));
        }
        notes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bm3d_core::{Bm3dConfig, RingRemovalMode, bm3d_ring_artifact_removal};
    use ndarray::Array2;

    fn image(min: f32, max: f32) -> Array2<f32> {
        Array2::from_shape_fn((16, 16), |(y, x)| match (7 * y + 3 * x) % 11 {
            0 => min,
            10 => max,
            step => min + (max - min) * step as f32 / 10.0,
        })
    }

    fn level(min: f32, max: f32, sigma: f32) -> Result<Level, String> {
        Level::of(image(min, max).view(), sigma)
    }

    #[test]
    fn sigma_is_compared_with_the_range_of_the_slice() {
        assert_eq!(level(-2000.0, 10000.0, 3000.0), Ok(Level::Fraction(0.25)));
        assert_eq!(level(0.0, 8.0, 4.0), Ok(Level::Fraction(0.5)));
        assert_eq!(level(0.0, 8.0, 4.0f32.next_up()), Ok(Level::TooLarge));
        assert_eq!(level(0.0, 1.0, 1e-6), Ok(Level::TooSmall));
        assert_eq!(
            level(0.0, 1.0, 1e-6f32.next_up()),
            Ok(Level::Fraction(1e-6f32.next_up()))
        );
        assert_eq!(level(7.0, 7.0, 3.0), Ok(Level::Constant));
        // The quotients overflow and underflow float32.
        assert_eq!(level(0.0, 1e-3, f32::MAX), Ok(Level::TooLarge));
        assert_eq!(level(0.0, 1e30, 1e-30), Ok(Level::TooSmall));
    }

    #[test]
    fn nan_does_not_count_for_the_range() {
        let mut slice = image(0.0, 8.0);
        slice[[3, 4]] = f32::NAN;
        assert_eq!(Level::of(slice.view(), 2.0), Ok(Level::Fraction(0.25)));
        slice.fill(f32::NAN);
        assert_eq!(Level::of(slice.view(), 2.0), Ok(Level::Constant));
    }

    #[test]
    fn invalid_levels_and_images_are_refused() {
        for sigma in [0.0, -0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for max in [7.0, 9.0] {
                let error = level(7.0, max, sigma).unwrap_err();
                assert!(error.contains("positive and finite"), "{sigma}: {error}");
            }
        }
        for bad in [f32::INFINITY, f32::NEG_INFINITY] {
            let mut slice = image(0.0, 1.0);
            slice[[3, 4]] = bad;
            assert_eq!(Level::of(slice.view(), 0.1), Err(INFINITE.into()));
        }
        let extremes = ndarray::array![[f32::MIN, f32::MAX], [0.0, 1.0]];
        assert_eq!(
            Level::of(extremes.view(), 1.0),
            Err("The gray range of the image is not finite.".into())
        );
    }

    #[test]
    fn the_cutoffs_are_those_of_the_filter() {
        let filter = |image: &Array2<f32>, sigma_random| {
            let config = Bm3dConfig {
                sigma_random,
                ..Default::default()
            };
            bm3d_ring_artifact_removal(image.view(), RingRemovalMode::Generic, &config).unwrap()
        };
        let slice = image(0.0, 1.0);
        assert_eq!(filter(&slice, AUTO_SIGMA_MAX), filter(&slice, 0.0));
        assert_ne!(
            filter(&slice, AUTO_SIGMA_MAX.next_up()),
            filter(&slice, 0.0)
        );
        for (max, constant) in [
            (CONSTANT_RANGE_MAX, true),
            (CONSTANT_RANGE_MAX.next_up(), false),
        ] {
            let slice = image(0.0, max);
            assert!(slice.iter().any(|&v| v == 0.0) && slice.iter().any(|&v| v == max));
            let flat = filter(&slice, 0.1).iter().all(|&v| v == 0.0);
            assert_eq!(flat, constant);
            let level = Level::of(slice.view(), 0.1 * max).unwrap();
            assert_eq!(level == Level::Constant, constant);
        }
    }
}
