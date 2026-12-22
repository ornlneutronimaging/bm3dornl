//! Binned levels under a supplied white-noise SD.

use std::cell::RefCell;

use ndarray::{Array3, ArrayView3, s};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, StandardNormal};

use super::*;
use crate::bm4d::{Bm4dRun, bm4d_denoise_streaming_with_info};

const POLICY: Bm4dAdaptation = Bm4dAdaptation::normal_defaults();

fn close<F: Bm3dFloat>(a: F, b: f64) -> bool {
    let tolerance = if size_of::<F>() == 4 { 2e-6 } else { 1e-12 };
    (a.to_f64().unwrap() - b).abs() <= tolerance * b.abs().max(1.0)
}

fn same<F: Bm3dFloat>(a: &Array3<F>, b: &Array3<F>) -> bool {
    a.iter()
        .zip(b)
        .all(|(&a, &b)| close(a, b.to_f64().unwrap()))
}

/// One cube per group and disjoint reference cubes, with the default search windows.
fn single_cubes<F: Bm3dFloat>(sigma: f64) -> Bm4dConfig<F> {
    let mut config = Bm4dConfig {
        sigma: F::from_f64_c(sigma),
        ..Bm4dConfig::default()
    };
    for stage in [&mut config.hard, &mut config.wiener] {
        stage.step_size = 4;
        stage.max_matches = 1;
    }
    config
}

/// Pinned group size and threshold with the default level and window policy.
fn pinned() -> Bm4dAdaptation {
    Bm4dAdaptation {
        escalate_max_matches: false,
        escalate_threshold: false,
        ..POLICY
    }
}

fn noisy<F: Bm3dFloat>(shape: (usize, usize, usize), sd: f64) -> Array3<F> {
    let mut rng = StdRng::seed_from_u64(239);
    Array3::from_shape_fn(shape, |(z, y, x)| {
        let sample: f64 = StandardNormal.sample(&mut rng);
        let step = f64::from(u8::from(x > 60)) + f64::from(u8::from(y > z + 40));
        F::from_f64_c(step + sd * sample)
    })
}

fn streamed<F: Bm3dFloat>(
    volume: ArrayView3<F>,
    config: &Bm4dConfig<F>,
    policy: Bm4dAdaptation,
) -> (Array3<F>, Bm4dRun<F>, usize) {
    let mut out = Array3::zeros(volume.dim());
    let total = RefCell::new(0);
    let report = |_, count| {
        *total.borrow_mut() = count;
        Ok(())
    };
    let run = bm4d_denoise_streaming_with_info(
        volume.dim(),
        config,
        policy,
        Some(&report),
        |range| Ok(volume.slice(s![range, .., ..]).to_owned()),
        |range, slab| {
            out.slice_mut(s![range, .., ..]).assign(&slab);
            Ok(())
        },
    )
    .unwrap();
    (out, run, total.into_inner())
}

#[test]
fn each_level_scales_sigma_by_root_eight_over_its_own_range() {
    fn check<F: Bm3dFloat>() {
        // Odd trailing slices hold outliers. Columns 256 and 257 form the odd column of level 1.
        let volume = Array3::from_shape_fn((65, 257, 259), |(z, y, x)| {
            F::from_f64_c(if z == 64 || y == 256 || x == 258 {
                1000.0
            } else if x >= 256 {
                500.0
            } else if x < 128 {
                [0.0, 8.0, 8.0, 16.0][x % 4]
            } else {
                [16.0, 32.0, 40.0, 56.0][x % 4]
            })
        });
        let seen = RefCell::new(Vec::new());
        denoise_with(
            volume.view(),
            &single_cubes::<F>(3.0),
            pinned(),
            None,
            &|noisy, _, _, noise, _, params, _, _| {
                assert!(!noise.colored);
                seen.borrow_mut().push((
                    noisy.dim(),
                    params.search_window,
                    noise.sigma_global,
                    noisy[[0, 0, 0]],
                    noisy[[0, 0, noisy.dim().2 / 2]],
                ));
                Ok(noisy.to_owned())
            },
        )
        .unwrap();
        // Bin means are 4, 12 | 24, 48 on level 1 and 8 | 36 on level 2.
        let expected = [
            ((16, 64, 64), 11, 3.0 / 8.0 / 28.0, 0.0, 1.0),
            (
                (32, 128, 129),
                7,
                3.0 / 8f64.sqrt() / 44.0,
                0.0,
                20.0 / 44.0,
            ),
            ((65, 257, 259), 7, 3.0 / 1000.0, 0.0, 0.032),
        ];
        let seen = seen.into_inner();
        // Both stages of a level see the same noise level.
        assert_eq!(seen.len(), 6);
        for (stages, (dim, window, sigma, first, middle)) in seen.chunks(2).zip(expected) {
            for &(d, w, s, a, b) in stages {
                assert_eq!((d, w), (dim, window));
                assert!(close(s / F::from_f64_c(sigma), 1.0), "{s:?} vs {sigma}");
                assert!(close(a, first), "{a:?} vs {first}");
                assert!(close(b, middle), "{b:?} vs {middle}");
            }
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
#[ignore = "two binned levels in both engines; run with --ignored"]
fn both_engines_reach_the_closed_form_of_two_binned_levels() {
    fn check<F: Bm3dFloat>() {
        let volume = Array3::from_shape_fn((65, 257, 259), |(z, y, x)| {
            F::from_f64_c(if z == 64 || y == 256 || x == 258 {
                1000.0
            } else if x >= 256 {
                500.0
            } else if x < 128 {
                8.0
            } else {
                36.0
            })
        });
        // On level 2 the range is 28, so the normalized SD is 896 / 8 / 28 = 4.
        let mut config = single_cubes::<F>(896.0);
        config.threshold = F::zero();
        let (stream, run, _) = streamed(volume.view(), &config, pinned());
        assert_eq!(run.primary.unwrap().hard.search_window, 7);
        let reference =
            bm4d_denoise_with_adaptation(volume.view(), &config, pinned(), None).unwrap();
        for out in [&stream, &reference] {
            // A flat 4x4x4 cube of value 1 holds one coefficient, 8. Its gain is 64 / (64 + 16).
            assert!(close(out[[30, 120, 200]], 8.0 + 0.8 * 28.0));
            assert!(close(out[[30, 120, 40]], 8.0));
        }
        assert!(same(&stream, &reference));
    }
    check::<f32>();
    check::<f64>();
}

#[test]
#[ignore = "both engines on a multiscale volume; run with --ignored"]
fn engines_combine_the_fine_filter_with_the_scaled_guide() {
    fn check<F: Bm3dFloat>() {
        let shape = (33, 129, 131);
        let volume = noisy::<F>(shape, 0.2);
        let config = single_cubes::<F>(0.2);
        let (actual, run, _) = streamed(volume.view(), &config, pinned());
        assert_eq!(run.primary.unwrap().wiener.search_window, 7);
        let reference =
            bm4d_denoise_with_adaptation(volume.view(), &config, pinned(), None).unwrap();
        assert!(same(&actual, &reference));

        let single = Bm4dAdaptation {
            binned_levels: 0,
            ..pinned()
        };
        let fine = streamed(volume.view(), &config, single).0;
        let half = bin2(volume.view());
        assert_eq!(half.dim(), (16, 64, 65));
        let combine = |sigma: f64| {
            let guide = Bm4dConfig {
                sigma: F::from_f64_c(sigma),
                ..config
            };
            let mut coarse = streamed(half.view(), &guide, single).0;
            coarse_residual(coarse.view_mut(), fine.view(), false);
            &fine + &upsample2(coarse.view(), 0..shape.0, shape.1, shape.2)
        };
        // One policy level leaves strong edges unprotected, as in `combine`.
        let one = Bm4dAdaptation {
            binned_levels: 1,
            ..pinned()
        };
        let plain = streamed(volume.view(), &config, one).0;
        assert!(same(&plain, &combine(0.2 / 8f64.sqrt())));
        assert!(!same(&plain, &combine(0.2)));
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn guide_and_search_width_are_separate_decisions() {
    let shape = [64, 256, 256];
    let base = Bm4dConfig {
        sigma: 0.1,
        ..Bm4dConfig::<f64>::default()
    };
    let full = Bm4dConfig {
        detail: 1.0,
        ..base
    };
    let typed = Bm4dAdaptation {
        narrow_search: false,
        ..POLICY
    };
    let decide = |config: &Bm4dConfig<f64>, policy, shape| {
        (
            config.binned_levels(policy, shape),
            config.search_windows(policy, shape),
        )
    };
    assert_eq!(decide(&base, POLICY, shape), (2, [7, 7]));
    assert_eq!(decide(&full, POLICY, shape), (0, [11, 11]));
    let mixed = Bm4dConfig {
        detail: 0.5,
        ..base
    };
    assert_eq!(decide(&mixed, POLICY, shape), (2, [7, 7]));
    assert_eq!(decide(&base, typed, shape), (2, [11, 11]));
    assert_eq!(decide(&full, typed, shape), (0, [11, 11]));
    assert_eq!(decide(&base, POLICY, [64, 120, 120]), (0, [11, 11]));
    assert_eq!(
        decide(&base, Bm4dAdaptation::default(), shape),
        (0, [11, 11])
    );
    let automatic = Bm4dConfig {
        detail: 1.0,
        ..Bm4dConfig::default()
    };
    assert_eq!(decide(&automatic, POLICY, shape), (2, [7, 7]));
}

/// Shape, search window and noise SD of every stage call of the reference engine.
fn stage_calls<F: Bm3dFloat>(
    volume: ArrayView3<F>,
    config: &Bm4dConfig<F>,
) -> Vec<((usize, usize, usize), usize, F)> {
    let seen = RefCell::new(Vec::new());
    denoise_with(
        volume,
        config,
        pinned(),
        None,
        &|noisy, _, _, noise, _, params, _, _| {
            assert!(!noise.colored);
            seen.borrow_mut()
                .push((noisy.dim(), params.search_window, noise.sigma_global));
            Ok(noisy.to_owned())
        },
    )
    .unwrap();
    seen.into_inner()
}

const TINY_RANGE: f64 = 0.01;

fn tiny_volume<F: Bm3dFloat>() -> Array3<F> {
    noisy::<F>((32, 128, 128), 0.05).mapv(|v| v * F::from_f64_c(TINY_RANGE))
}

#[test]
fn a_tiny_sigma_stays_supplied_on_every_level() {
    fn check<F: Bm3dFloat>(smallest: F) {
        let volume = tiny_volume::<F>();
        for sigma in [smallest, smallest + smallest, F::min_positive_value()] {
            let mut config = single_cubes::<F>(0.0);
            config.sigma = sigma;
            let mut level = config;
            for _ in 0..2 {
                level = level.binned_guide();
                assert!(level.sigma > F::zero() && level.sigma <= sigma);
            }
            let calls = stage_calls(volume.view(), &config);
            assert_eq!(calls.len(), 4);
            // An estimate would find SDs near 0.05 of the range.
            assert!(
                calls
                    .iter()
                    .all(|c| c.2 > F::zero() && c.2 < F::from_f64_c(1e-6))
            );
        }
        assert_eq!(single_cubes::<F>(0.0).binned_guide().sigma, F::zero());
    }
    check(f32::from_bits(1));
    check(f64::from_bits(1));
}

#[test]
#[ignore = "both engines on a multiscale volume; run with --ignored"]
fn a_tiny_sigma_leaves_the_volume_unchanged() {
    fn check<F: Bm3dFloat>(smallest: F) {
        let volume = tiny_volume::<F>();
        for sigma in [smallest, F::min_positive_value()] {
            let mut config = single_cubes::<F>(0.0);
            config.sigma = sigma;
            let stream = streamed(volume.view(), &config, pinned()).0;
            let reference =
                bm4d_denoise_with_adaptation(volume.view(), &config, pinned(), None).unwrap();
            assert!(same(&stream, &volume) && same(&reference, &volume));
        }
        let automatic = streamed(volume.view(), &single_cubes::<F>(0.0), pinned()).0;
        assert!(!same(&automatic, &volume));
    }
    check(f32::from_bits(1));
    check(f64::from_bits(1));
}

#[test]
fn full_detail_skips_the_guide_and_mixed_detail_keeps_it() {
    fn check<F: Bm3dFloat>() {
        // Every bin averages 0 and 1 in the left half and 2 and 3 in the right half.
        let volume = Array3::from_shape_fn((32, 128, 128), |(_, _, x)| {
            F::from_f64_c((x % 2) as f64 + if x < 64 { 0.0 } else { 2.0 })
        });
        let full = (32, 128, 128);
        let guide = ((16, 64, 64), 11, 0.3 / 8f64.sqrt() / 2.0);
        // The smoother filter searches 7 voxels wide, the finer one 11.
        let (smooth, fine) = ((full, 7, 0.1), (full, 11, 0.09));
        for (detail, expected) in [
            (0.0, vec![guide, smooth]),
            (0.5, vec![guide, smooth, fine]),
            (1.0, vec![fine]),
        ] {
            let config = Bm4dConfig {
                detail,
                ..single_cubes::<F>(0.3)
            };
            let calls = stage_calls(volume.view(), &config);
            assert_eq!(calls.len(), 2 * expected.len());
            for (stages, (dim, window, sigma)) in calls.chunks(2).zip(expected) {
                for &(d, w, s) in stages {
                    assert_eq!((d, w), (dim, window));
                    assert!(close(s, sigma), "{s:?} vs {sigma}");
                }
            }
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
#[ignore = "both engines on a multiscale volume; run with --ignored"]
fn the_finer_filter_is_one_wide_scale_and_the_blend_uses_it() {
    fn check<F: Bm3dFloat>() {
        let volume = noisy::<F>((33, 129, 131), 0.2);
        // Several cubes per group make the output depend on the search width.
        let at = |detail| {
            let mut config = Bm4dConfig {
                detail,
                ..single_cubes::<F>(0.2)
            };
            config.hard.max_matches = 4;
            config.wiener.max_matches = 4;
            config
        };
        let single = Bm4dAdaptation {
            binned_levels: 0,
            ..pinned()
        };
        let (smooth, ..) = streamed(volume.view(), &at(0.0), pinned());
        let (fine, run, _) = streamed(volume.view(), &at(1.0), pinned());
        assert_eq!(run.primary.unwrap().hard.search_window, 11);
        assert_eq!(run.fine_search_window, None);
        assert_eq!(fine, streamed(volume.view(), &at(1.0), single).0);
        let mut narrow = at(1.0);
        narrow.hard.search_window = 7;
        narrow.wiener.search_window = 7;
        assert_ne!(fine, streamed(volume.view(), &narrow, single).0);

        let (mixed, run, _) = streamed(volume.view(), &at(0.5), pinned());
        assert_eq!(run.primary.unwrap().hard.search_window, 7);
        assert_eq!(run.fine_search_window, Some(11));
        let mut expected = smooth;
        blend(&mut expected, &fine, 0.5);
        assert_eq!(mixed, expected);

        let reference = |detail, policy| {
            bm4d_denoise_with_adaptation(volume.view(), &at(detail), policy, None).unwrap()
        };
        let sharp = reference(1.0, pinned());
        assert_eq!(sharp, reference(1.0, single));
        assert!(same(&sharp, &fine));
        let mut expected = reference(0.0, pinned());
        blend(&mut expected, &sharp, 0.5);
        assert_eq!(reference(0.5, pinned()), expected);
    }
    check::<f32>();
    check::<f64>();
}
