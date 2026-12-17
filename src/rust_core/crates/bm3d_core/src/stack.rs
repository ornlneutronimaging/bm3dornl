use crate::{
    Bm3dConfig, Bm3dFloat, Bm3dKernelConfig, Bm3dMode, Bm3dPlans, RingRemovalMode,
    estimate_noise_sigma, estimate_streak_profile_impl, run_bm3d_step,
};
use ndarray::{Array1, Array2, ArrayView2, Axis};

fn reflect(i: isize, width: isize) -> usize {
    let x = i.rem_euclid(2 * width);
    x.min(2 * width - 1 - x) as usize
}

// The reduction order affects the last bit of the normalized weights.
fn half_sum(weights: &[f64]) -> f64 {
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
    let rough = estimate_streak_profile_impl(image.view(), F::from_f64_c(5.0), 1);
    let sigma = config.sigma_map_smoothing;
    let radius = (4.0 * sigma).round() as isize;
    let weights: Vec<_> = (-radius..=radius)
        .map(|x| (-0.5 / (sigma * sigma) * (x * x) as f64).exp())
        .collect();
    let (left, weights) = weights.split_at(radius as usize);
    let norm = half_sum(left) + half_sum(weights);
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

/// Filter one single-scale stack plane using the global intensity bounds.
///
/// Bounds and profile weights use double precision before conversion to the pixel type.
///
/// # Errors
/// Returns an error for invalid settings, image dimensions or noise map shape.
pub fn filter_stack_plane<F: Bm3dFloat>(
    mut image: Array2<F>,
    bounds: (f64, f64),
    mode: RingRemovalMode,
    base: &Bm3dConfig<f64>,
    noise_map: Option<ArrayView2<'_, F>>,
    plans: &Bm3dPlans<F>,
) -> Result<Array2<F>, String> {
    base.validate()?;
    crate::pipeline::check_image_size(image.nrows(), image.ncols(), base.patch_size)?;
    let lo = F::from_f64_c(bounds.0);
    let range = F::from_f64_c(bounds.1 - bounds.0);
    if bounds.1 > bounds.0 {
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
    let psd = if streak {
        let profile = estimate_streak_profile_impl(
            image.view(),
            F::from_f64_c(base.streak_sigma_smooth),
            base.streak_iterations,
        );
        image -= &profile;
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
        sigma_random: if sigma <= F::from_f64_c(1e-6) {
            estimate_noise_sigma(image.view())
        } else {
            sigma
        },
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
    let pass = |pilot: &Array2<F>, stage| {
        run_bm3d_step(
            image.view(),
            pilot.view(),
            stage,
            psd.view(),
            map,
            &config,
            plans,
        )
    };
    let pilot = pass(&image, Bm3dMode::HardThreshold)?;
    let mut result = pass(&pilot, Bm3dMode::Wiener)?;
    if bounds.1 > bounds.0 {
        result.mapv_inplace(|v| v * range + lo);
    }
    Ok(result)
}
