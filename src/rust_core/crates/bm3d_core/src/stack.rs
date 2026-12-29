use crate::{
    Bm3dConfig, Bm3dFloat, Bm3dKernelConfig, Bm3dMode, Bm3dPlans, RingRemovalMode,
    gaps::Gaps,
    pipeline::{KernelScratchPool, run_bm3d_step_with_scratch},
    streak::{streak_profile, streak_profile_and_restoration},
};
use ndarray::{Array1, Array2, ArrayView2, Axis};

fn reflect(i: isize, width: isize) -> usize {
    let x = i.rem_euclid(2 * width);
    x.min(2 * width - 1 - x) as usize
}

// The reduction order affects the last bit of the normalized weights.
fn pairwise_sum(weights: &[f64]) -> f64 {
    if weights.len() > 128 {
        let (left, right) = weights.split_at((weights.len() / 2) / 8 * 8);
        return pairwise_sum(left) + pairwise_sum(right);
    }
    if weights.len() < 8 {
        return weights.iter().sum();
    }
    let mut lanes = [0.0; 8];
    let (groups, tail) = weights.as_chunks::<8>();
    for group in groups {
        for (sum, weight) in lanes.iter_mut().zip(group) {
            *sum += weight;
        }
    }
    let [a, b, c, d, e, f, g, h] = lanes;
    tail.iter()
        .fold(((a + b) + (c + d)) + ((e + f) + (g + h)), |s, x| s + x)
}

fn sigma_map<F: Bm3dFloat>(image: &Array2<F>, config: &Bm3dConfig<f64>) -> Array2<F> {
    let rough = streak_profile(image.view(), F::from_f64_c(5.0), 1, false);
    let sigma = config.sigma_map_smoothing;
    let radius = (4.0 * sigma).round() as isize;
    let weights: Vec<_> = (-radius..=radius)
        .map(|x| (-0.5 / (sigma * sigma) * (x * x) as f64).exp())
        .collect();
    let norm = pairwise_sum(&weights);
    let weights = &weights[radius as usize..];
    let width = rough.len() as isize;
    let at = |x| rough[reflect(x, width)].to_f64().unwrap();
    // Half-sample reflection repeats even when the kernel is wider than the detector.
    let profile = Array1::from_shape_fn(rough.len(), |i| {
        let x = i as isize;
        let mut smooth = at(x) * (weights[0] / norm);
        for d in (1..=radius).rev() {
            smooth += (at(x - d) + at(x + d)) * (weights[d as usize] / norm);
        }
        (rough[i] - F::from_f64_c(smooth)).abs() * F::from_f64_c(config.streak_sigma_scale)
    });
    profile.insert_axis(Axis(0))
}

fn resolve_sigma<F: Bm3dFloat>(sigma: F, estimate: impl FnOnce() -> F) -> F {
    if sigma <= F::from_f64_c(1e-6) {
        estimate()
    } else {
        sigma
    }
}

/// Reusable transform buffers for a sequence of stack planes.
pub struct StackFilter<'a, F: Bm3dFloat> {
    plans: &'a Bm3dPlans<F>,
    scratch: KernelScratchPool<F>,
}

impl<'a, F: Bm3dFloat> StackFilter<'a, F> {
    /// Use plans sized for the configured patch and match count.
    pub fn new(plans: &'a Bm3dPlans<F>) -> Self {
        Self {
            plans,
            scratch: KernelScratchPool::new(),
        }
    }

    /// Filter one single-scale stack plane using the global intensity bounds.
    ///
    /// Bounds and profile weights use double precision before conversion to the pixel type.
    /// NaN marks missing pixels, which the bounds must leave out. They are filled before
    /// filtering and are NaN again in the result.
    ///
    /// # Errors
    /// Accepts only streak and generic modes. Returns an error for other modes,
    /// invalid settings, image dimensions, noise map shape or intensity bounds
    /// or span the pixel type cannot represent.
    pub fn filter_plane(
        &mut self,
        mut image: Array2<F>,
        bounds: (f64, f64),
        mode: RingRemovalMode,
        base: &Bm3dConfig<f64>,
        noise_map: Option<ArrayView2<'_, F>>,
    ) -> Result<Array2<F>, String> {
        if !matches!(mode, RingRemovalMode::Streak | RingRemovalMode::Generic) {
            return Err("Single-scale stacks require streak or generic mode".into());
        }
        base.validate()?;
        crate::pipeline::check_image_size(image.nrows(), image.ncols(), base.patch_size)?;
        let gaps = Gaps::find(image.view());
        gaps.fill(&mut image);
        let lo = F::from_f64_c(bounds.0);
        let range = F::from_f64_c(bounds.1 - bounds.0);
        if bounds.1 > bounds.0 {
            let hi = F::from_f64_c(bounds.1);
            if !(lo.is_finite() && hi.is_finite() && range.is_finite() && range > F::zero()) {
                return Err(
                    "Stack intensity bounds and span must be finite, with a positive span, in the pixel type"
                        .into(),
                );
            }
            image.mapv_inplace(|v| (v - lo) / range);
        }
        let estimated;
        let map = match noise_map {
            Some(map) => map,
            None => {
                if !base.sigma_map_smoothing.is_finite() || base.sigma_map_smoothing <= 0.0 {
                    return Err("sigma_map_smoothing must be finite and positive".into());
                }
                estimated = sigma_map(&image, base);
                estimated.view()
            }
        };
        let streak = mode == RingRemovalMode::Streak;
        let restoration = if streak && image.nrows() > 2 {
            let (profile, restore) = streak_profile_and_restoration(
                image.view(),
                F::from_f64_c(base.streak_sigma_smooth),
                base.streak_iterations,
            );
            image -= &profile;
            Some(restore)
        } else {
            None
        };
        let psd = if streak {
            let n = base.patch_size;
            let width = base.psd_width;
            Array2::from_shape_fn((n, n), |(i, _)| {
                F::from_f64_c((-0.5 * (i.min(n - i) as f64 / width).powi(2)).exp())
            })
        } else {
            Array2::zeros((1, 1))
        };
        let sigma = F::from_f64_c(base.sigma_random);
        let config = Bm3dKernelConfig {
            sigma_random: resolve_sigma(sigma, || gaps.noise_sigma(image.view())),
            patch_size: base.patch_size,
            step_size: base.step_size,
            search_window: base.search_window,
            max_matches: base.max_matches,
            search_step: base
                .search_step
                .unwrap_or(if streak { base.step_size } else { 1 }),
            threshold: F::from_f64_c(base.threshold),
            use_hadamard_fast_path: base.use_hadamard_fast_path,
        };
        let mut pass = |pilot: &Array2<F>, stage| {
            run_bm3d_step_with_scratch(
                image.view(),
                pilot.view(),
                stage,
                psd.view(),
                map,
                &config,
                self.plans,
                &mut self.scratch,
            )
        };
        let pilot = pass(&image, Bm3dMode::HardThreshold)?;
        let mut result = pass(&pilot, Bm3dMode::Wiener)?;
        if bounds.1 > bounds.0 {
            if let Some(restore) = restoration {
                for (col, &offset) in restore.iter().enumerate() {
                    if offset != F::zero() {
                        result.column_mut(col).mapv_inplace(|v| v + offset);
                    }
                }
            }
            result.mapv_inplace(|v| v * range + lo);
        }
        gaps.restore(&mut result);
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manual_sigma_skips_estimation() {
        assert_eq!(
            resolve_sigma(0.025_f32, || panic!("unexpected estimate")),
            0.025
        );
        assert_eq!(resolve_sigma(1e-6_f32, || 0.04), 0.04);
    }

    #[test]
    fn rejects_unsupported_modes() {
        let config = Bm3dConfig::default();
        let plans = Bm3dPlans::<f32>::new(config.patch_size, config.max_matches);
        let mut filter = StackFilter::new(&plans);
        for mode in [
            RingRemovalMode::FourierSvd,
            RingRemovalMode::MultiscaleStreak,
        ] {
            let error = filter
                .filter_plane(Array2::zeros((16, 16)), (0.0, 1.0), mode, &config, None)
                .unwrap_err();
            assert!(error.contains("streak or generic"));
        }
    }

    #[test]
    fn rejects_bounds_or_span_that_overflow_the_pixel_type() {
        let config = Bm3dConfig::default();
        let plans = Bm3dPlans::<f32>::new(config.patch_size, config.max_matches);
        let mut filter = StackFilter::new(&plans);
        for bounds in [(-1e38, 3e38), (4e38, 4.1e38), (3e38, 4e38)] {
            let error = filter
                .filter_plane(
                    Array2::zeros((16, 16)),
                    bounds,
                    RingRemovalMode::Generic,
                    &config,
                    None,
                )
                .unwrap_err();
            assert!(error.contains("span"), "{bounds:?}");
        }
    }
}
