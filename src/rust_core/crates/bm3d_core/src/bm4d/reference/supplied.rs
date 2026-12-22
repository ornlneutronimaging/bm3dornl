//! Binned levels under a supplied white-noise SD.

use std::cell::RefCell;

use ndarray::{Array3, ArrayView3, s};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, StandardNormal};

use super::*;
use crate::bm4d::{
    Bm4dOptions, Bm4dRun, bm4d_denoise_streaming_with_info,
    streaming::{PASSES, Pass},
};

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

// Edge of the cubes in the hand-built filter.
const EDGE: usize = 4;

/// Separable orthonormal DCT-II of a cube, or its inverse.
fn dct_cube(mut cube: Vec<f64>, inverse: bool) -> Vec<f64> {
    let n = EDGE as f64;
    let mut basis = [[0.0; EDGE]; EDGE];
    for (k, row) in basis.iter_mut().enumerate() {
        let scale = if k == 0 { 1.0 / n } else { 2.0 / n }.sqrt();
        for (i, value) in row.iter_mut().enumerate() {
            let angle = std::f64::consts::PI * (2 * i + 1) as f64 * k as f64 / (2.0 * n);
            *value = scale * angle.cos();
        }
    }
    for stride in [1, EDGE, EDGE * EDGE] {
        let source = cube.clone();
        for (index, value) in cube.iter_mut().enumerate() {
            let position = index / stride % EDGE;
            let start = index - position * stride;
            *value = (0..EDGE)
                .map(|other| {
                    let weight = if inverse {
                        basis[other][position]
                    } else {
                        basis[position][other]
                    };
                    weight * source[start + other * stride]
                })
                .sum();
        }
    }
    cube
}

/// Disjoint cubes on their own: a hard threshold of 2.7 SD, then the Wiener gain of that pilot.
fn filtered_cubes(volume: &Array3<f64>, sigma: f64) -> Array3<f64> {
    let mut out = volume.clone();
    for mut chunk in out.exact_chunks_mut((EDGE, EDGE, EDGE)) {
        let mut coefficients = dct_cube(chunk.iter().copied().collect(), false);
        for (k, c) in coefficients.iter_mut().enumerate() {
            let pilot = if k > 0 && c.abs() < 2.7 * sigma {
                0.0
            } else {
                *c
            };
            *c *= pilot * pilot / (pilot * pilot + sigma * sigma);
        }
        let cube = dct_cube(coefficients, true);
        chunk.iter_mut().zip(cube).for_each(|(v, c)| *v = c);
    }
    out
}

fn means_of_eight(volume: &Array3<f64>) -> Array3<f64> {
    let (depth, rows, cols) = volume.dim();
    Array3::from_shape_fn((depth / 2, rows / 2, cols / 2), |(z, y, x)| {
        let bin = volume.slice(s![2 * z..2 * z + 2, 2 * y..2 * y + 2, 2 * x..2 * x + 2]);
        bin.sum() / 8.0
    })
}

/// Blend at detail 0.5 of the guided filter at `sigma` and the finer filter at 90% of it.
fn blend_by_hand(volume: &Array3<f64>, sigma: f64) -> Array3<f64> {
    let smooth = filtered_cubes(volume, sigma);
    let guide = filtered_cubes(&means_of_eight(volume), sigma / 8f64.sqrt());
    let residual = guide - means_of_eight(&smooth);
    // The two nearest cells of a fine voxel along one axis, edge cells repeated.
    let cells = |i: usize, n: usize| {
        let side = if i.is_multiple_of(2) { -1 } else { 1 };
        let far = (i as isize / 2 + side).clamp(0, n as isize - 1);
        [(i / 2, 0.75), (far as usize, 0.25)]
    };
    let (depth, rows, cols) = residual.dim();
    let fine = filtered_cubes(volume, 0.9 * sigma);
    Array3::from_shape_fn(volume.dim(), |(z, y, x)| {
        let mut correction = 0.0;
        for (cz, wz) in cells(z, depth) {
            for (cy, wy) in cells(y, rows) {
                for (cx, wx) in cells(x, cols) {
                    correction += wz * wy * wx * residual[[cz, cy, cx]];
                }
            }
        }
        0.75 * (smooth[[z, y, x]] + correction) + 0.25 * fine[[z, y, x]]
    })
}

#[test]
fn both_engines_match_a_hand_built_blend_with_the_right_widths() {
    // The serial reference engine filters once. Its second run only records the settings.
    fn check<F: Bm3dFloat + Default>(typed: Option<usize>, tolerance: f64, filter: bool) {
        let shape = (32, 128, 128);
        let half = (16, 64, 64);
        // Steps of 0.15 leave the edge protection of high-contrast bins idle.
        let volume = noisy::<F>(shape, 0.13).mapv(|v| F::from_f64_c(0.15) * v);
        let sigma = 0.02;
        let (config, policy) = Bm4dOptions::<F> {
            sigma: Some(F::from_f64_c(sigma)),
            detail: 0.5,
            signal_range: Some(F::one()),
            cube_size: Some(EDGE),
            step_size: Some(EDGE),
            max_matches: Some(1),
            search_window: typed,
            slab_depth: Some(13),
            ..Default::default()
        }
        .resolve();
        let expected = blend_by_hand(&volume.mapv(|v| v.to_f64().unwrap()), sigma);
        let agrees = |out: &Array3<F>| {
            out.iter()
                .zip(&expected)
                .all(|(a, b)| (a.to_f64().unwrap() - b).abs() < tolerance)
        };
        let narrow = [typed.unwrap_or(7); 2];
        let wide = [typed.unwrap_or(11); 2];
        let coarse = sigma / 8f64.sqrt();
        let same_passes = |passes: &[Pass], expected: [Pass; 3]| {
            assert_eq!(passes.len(), 3);
            for (a, b) in passes.iter().zip(expected) {
                assert_eq!((a.0, a.1), (b.0, b.1));
                assert!((a.2 / b.2 - 1.0).abs() < 1e-6);
            }
        };

        PASSES.take();
        let (stream, run, _) = streamed(volume.view(), &config, policy);
        assert!(agrees(&stream));
        assert_eq!(run.scales, 2);
        same_passes(
            &PASSES.take(),
            [
                (shape, wide, 0.9 * sigma),
                (half, wide, coarse),
                (shape, narrow, sigma),
            ],
        );

        let stages = RefCell::new(Vec::new());
        let reference = denoise_with(
            volume.view(),
            &config,
            policy,
            None,
            &|noisy, pilot, mode, noise, adaptive, params, threshold, progress| {
                let sigma = noise.sigma_global.to_f64().unwrap();
                stages
                    .borrow_mut()
                    .push((noisy.dim(), params.search_window, sigma));
                if !filter {
                    return Ok(noisy.to_owned());
                }
                run_bm4d_stage_with_noise(
                    noisy, pilot, mode, noise, adaptive, params, threshold, progress,
                )
            },
        );
        assert!(agrees(&reference.unwrap()) || !filter);
        let passes: Vec<_> = stages
            .into_inner()
            .chunks(2)
            .map(|pair| (pair[0].0, [pair[0].1, pair[1].1], pair[1].2))
            .collect();
        same_passes(
            &passes,
            [
                (half, wide, coarse),
                (shape, narrow, sigma),
                (shape, wide, 0.9 * sigma),
            ],
        );
    }
    check::<f64>(None, 1e-12, true);
    // Between the two default widths, so either default would replace it.
    check::<f32>(Some(9), 1e-6, false);
}

#[test]
#[ignore = "two binned levels; run with --ignored"]
fn a_run_counts_the_scales_it_filtered() {
    let shape = (64, 256, 256);
    let count = |detail, value: &dyn Fn(usize) -> f32| {
        let volume = Array3::from_shape_fn(shape, |(_, _, x)| value(x));
        let mut config = single_cubes::<f32>(0.1);
        config.signal_range = Some(1.0);
        config.detail = detail;
        assert_eq!(config.binned_levels(pinned(), shape.into()), 2);
        streamed(volume.view(), &config, pinned()).1.scales
    };
    for detail in [0.0, 0.5] {
        // Binning turns columns of period 2, 4 and 8 constant after one, two and three steps.
        assert_eq!(count(detail, &|x| (x % 2) as f32), 1);
        assert_eq!(count(detail, &|x| (x / 2 % 2) as f32), 2);
        assert_eq!(count(detail, &|x| (x / 4 % 2) as f32), 3);
        assert_eq!(count(detail, &|_| 0.5), 0);
    }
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
