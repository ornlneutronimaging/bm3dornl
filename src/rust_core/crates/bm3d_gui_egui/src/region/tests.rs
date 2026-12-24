use super::*;
use crate::{
    App,
    data::Detector,
    export::{ExportJob, ExportStatus, SaveDataType, SaveFormat, SaveRequest},
};
use ndarray::{Array3, s};
use std::time::{Duration, Instant};

fn wait(mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn input() -> Volume3D {
    Volume3D::from_input(Array3::from_shape_fn((8, 6, 7), |(z, y, x)| {
        ((31 * z + 23 * y + 11 * x) % 37) as f32
    }))
}

#[test]
fn padding_respects_volume_edges_and_slice_axis() {
    let mut app = App::default();
    let input = Volume3D::new(Array3::zeros((72, 76, 84)));
    let b = Bounds {
        start: [0, 31, 40],
        end: [4, 32, 43],
    };
    for axis in 0..3 {
        app.bm3d_params.processing_axis = axis;
        let outer = filter::context(&input, b, &app.bm3d_params).unwrap();
        for a in 0..3 {
            if a == axis {
                assert_eq!(outer.start[a], b.start[a]);
                assert_eq!(outer.end[a], b.end[a]);
            } else {
                assert!(outer.end[a] > b.end[a]);
                assert!(outer.start[a] < b.start[a] || b.start[a] == 0);
            }
        }
    }
    app.bm3d_params.volumetric = true;
    let padded = filter::context(&input, b, &app.bm3d_params).unwrap();
    assert_eq!(padded.start[0], 0);
    assert!(padded.start[1] > 0);
    assert!(padded.start[2] > 0);
    for bad in [
        Bounds {
            start: [0; 3],
            end: [3, 0, 2],
        },
        Bounds {
            start: [0; 3],
            end: [73, 1, 1],
        },
    ] {
        assert!(filter::context(&input, bad, &app.bm3d_params).is_err());
        assert!(input.crop(bad).is_err());
    }
}

#[test]
fn rejected_sigma_blocks_region_until_corrected() {
    let mut app = App::default();
    app.setup_volume(input());
    app.bm3d_params.volumetric = true;
    app.bm3d_params.volume_options.sigma = Some(3.0);
    assert!(!app.test_region_after_sigma_edit("-1"));
    app.open_region();
    assert!(app.region.is_none());
    let source = app.volume.as_ref().unwrap();
    let bounds = Bounds::center(source.original_shape());
    assert!(matches!(Run::start(source, bounds, &app.bm3d_params), Err(e) if e.contains("Sigma")));

    assert!(app.test_region_after_sigma_edit("2"));
    let ctx = egui::Context::default();
    let dialog = app.region.as_mut().unwrap();
    wait(|| {
        dialog.poll(&ctx);
        matches!(dialog.phase, Phase::Editing)
    });
    dialog.start(&app.bm3d_params, true);
    let Phase::Filtering(run) = &mut dialog.phase else {
        panic!("Expected region worker")
    };
    wait(|| {
        let Some((_, result)) = run.poll(&dialog.source).unwrap() else {
            return false;
        };
        let info = result.run_info.unwrap();
        assert_eq!(info["sigma_source"], "supplied");
        assert_eq!(info["sigma"], 2.0);
        true
    });
}

#[test]
fn preview_uses_neighbors_and_preserves_completed_volume() {
    let mut app = App::default();
    let source = input();
    let saved = Volume3D::new(Array3::from_elem((8, 6, 7), -3.));
    app.setup_volume(source.clone());
    app.processed_volume = Some(saved.clone());
    app.bm3d_params.volumetric = true;
    app.open_region();
    assert!(!app.can_start_job());
    let ctx = egui::Context::default();
    let dialog = app.region.as_mut().unwrap();
    wait(|| {
        dialog.poll(&ctx);
        matches!(dialog.phase, Phase::Editing)
    });
    dialog.bounds = Bounds {
        start: [2, 1, 3],
        end: [5, 4, 6],
    };
    dialog.start(&app.bm3d_params, true);
    assert!(matches!(dialog.phase, Phase::Filtering(_)));
    wait(|| {
        dialog.poll(&ctx);
        !matches!(dialog.phase, Phase::Filtering(_))
    });
    assert!(matches!(dialog.phase, Phase::Preview(_)));
    assert_eq!(
        app.processed_volume.as_ref().unwrap().raw_data(),
        saved.raw_data()
    );
    let first = dialog.images.as_ref().unwrap()[0].id();
    app.close_region();
    assert!(app.can_start_job());
    app.bm3d_params.volumetric = false;
    app.open_region();
    let reopened = app.region.as_ref().unwrap();
    assert!(matches!(reopened.phase, Phase::Editing));
    assert_eq!(reopened.images.as_ref().unwrap()[0].id(), first);
    assert_eq!(reopened.bounds.start, [2, 1, 3]);
    app.close_region();
    app.setup_volume(input());
    assert!(app.last_region.is_none());
    assert!(app.region.is_none());
    assert!(app.processed_volume.is_none());
    assert!(app.projections.is_none());
}

#[test]
fn bm4d_crop_matches_full_reference_and_saves_input_coordinates() {
    use bm3d_core::bm4d::bm4d_denoise_reference_with_adaptation;
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    let mut source = input();
    source.detector = Detector::Qhy;
    source.sequence = true;
    source.inputs = (0..8)
        .map(|i| format!("sample_{:04}.tiff", 100 + i * 3).into())
        .collect();
    let mut app = App::default();
    app.bm3d_params.volumetric = true;
    let b = Bounds {
        start: [2, 1, 3],
        end: [5, 4, 6],
    };
    let mut job = Run::start(&source, b, &app.bm3d_params).unwrap();
    assert_eq!(job.context.size(), source.original_shape());
    let mut pair = None;
    wait(|| {
        pair = job.poll(&source).unwrap();
        pair.is_some()
    });
    let (original, result) = pair.unwrap();
    assert_eq!(
        original.raw_data(),
        source.raw_data().slice(s![2..5, 1..4, 3..6])
    );
    let (config, adaptation) = app.bm3d_params.volume_options.resolve();
    let expected =
        bm4d_denoise_reference_with_adaptation(source.raw_data(), &config, adaptation, None)
            .unwrap();
    assert_eq!(result.original_shape(), [3; 3]);
    assert!(
        result
            .raw_data()
            .iter()
            .zip(expected.slice(s![2..5, 1..4, 3..6]))
            .all(|(a, b)| (a - b).abs() < 1e-4)
    );
    let dir = tempfile::tempdir().unwrap();
    for (kind, format) in [
        (SaveDataType::Original, SaveFormat::Tiff),
        (SaveDataType::Processed, SaveFormat::Sequence),
        (SaveDataType::Difference, SaveFormat::Hdf5),
    ] {
        let path = dir.path().join(kind.name());
        let req = SaveRequest::new(path.clone(), kind, format, "/data".into()).unwrap();
        let export = ExportJob::start(req, original.clone(), Some(result.clone()));
        wait(|| match export.poll() {
            None => false,
            Some(status) => {
                assert_eq!(status.unwrap(), ExportStatus::Saved(path.clone()));
                true
            }
        });
        if format == SaveFormat::Hdf5 {
            let f = hdf5_metno::File::open(&path).unwrap();
            let d = f.dataset("/data").unwrap();
            assert_eq!(d.shape(), vec![3; 3]);
            for (key, value) in [
                ("region_start_d1", 1),
                ("region_end_d2", 6),
                ("disk_offset_d2", 2),
                ("disk_end_d2", 5),
            ] {
                assert_eq!(d.attr(key).unwrap().read_scalar::<u64>().unwrap(), value);
            }
            assert!(d.attr("sigma").is_ok());
        } else {
            let file = if format == SaveFormat::Sequence {
                assert_eq!(path.read_dir().unwrap().count(), 3);
                path.join("sample_0106.tiff")
            } else {
                path
            };
            let mut decoder = tiff::decoder::Decoder::new(std::io::BufReader::new(
                std::fs::File::open(file).unwrap(),
            ))
            .unwrap();
            let info: serde_json::Value = serde_json::from_str(
                &decoder
                    .get_tag_ascii_string(tiff::tags::Tag::ImageDescription)
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(info["method"], "BM4D");
            assert_eq!(info["output"], kind.name());
            assert_eq!(info["disk_offset_d0"], 2);
            assert_eq!(info["region_end_d0"], 5);
            assert_eq!(info["context_start_d0"], 0);
        }
    }
}

#[test]
fn plane_previews_match_the_full_result_bit_for_bit() {
    for axis in [0, 1] {
        let mut shape = [12, 3, 80];
        let mut b = Bounds {
            start: [3, 1, 12],
            end: [8, 3, 24],
        };
        shape.swap(1, axis);
        b.start.swap(1, axis);
        b.end.swap(1, axis);
        let source = Volume3D::new(Array3::from_shape_fn(shape, |(a, b, c)| {
            let gain = if [a, b, c][axis] == 0 { 0.08 } else { 1. };
            1. + gain * ((a * 11 + b * 2 + c * 7) % 31) as f32 / 32.
        }));
        for mode in [
            bm3d_core::RingRemovalMode::Streak,
            bm3d_core::RingRemovalMode::MultiscaleStreak,
            bm3d_core::RingRemovalMode::Generic,
            bm3d_core::RingRemovalMode::FourierSvd,
        ] {
            use crate::ui::SigmaUnits::{Data, Fraction};
            for (auto, units) in [(true, Data), (false, Fraction), (false, Data)] {
                if mode == bm3d_core::RingRemovalMode::FourierSvd && !auto {
                    continue;
                }
                let mut app = App::default();
                app.setup_volume(source.clone());
                app.bm3d_params.mode = mode;
                app.bm3d_params.auto_sigma = auto;
                app.bm3d_params.sigma_random = 0.035;
                app.bm3d_params.sigma_data = Some(0.05);
                app.bm3d_params.sigma_units = units;
                app.bm3d_params.patch_size = 4;
                app.bm3d_params.processing_axis = axis;
                app.start_processing(None, true);
                wait(|| {
                    app.poll_processing();
                    !app.processing_manager.is_processing()
                });
                let full = app.processed_volume.as_ref().unwrap();
                let mut job = Run::start(&source, b, &app.bm3d_params).unwrap();
                assert_eq!(
                    job.context,
                    Bounds {
                        start: std::array::from_fn(|i| usize::from(i == axis)),
                        end: shape
                    }
                );
                app.bm3d_params.volumetric = true;
                let mut pair = None;
                wait(|| {
                    pair = job.poll(&source).unwrap();
                    pair.is_some()
                });
                let (_, result) = pair.unwrap();
                assert_eq!(
                    result.raw_data().mapv(f32::to_bits),
                    full.crop(b).unwrap().raw_data().mapv(f32::to_bits),
                    "{mode:?} axis={axis} auto={auto} {units:?}"
                );
                let info = result.run_info.unwrap();
                assert_ne!(info["method"], "BM4D");
                if mode != bm3d_core::RingRemovalMode::FourierSvd {
                    assert_eq!(
                        info["sigma_source"],
                        if auto { "estimated" } else { "supplied" }
                    );
                    let data = !auto
                        && units == Data
                        && mode != bm3d_core::RingRemovalMode::MultiscaleStreak;
                    if data {
                        assert_eq!(info["sigma"].as_f64(), Some(f64::from(0.05f32)));
                        assert_eq!(info["sigma_units"], "input intensity");
                    }
                    assert_eq!(info.get("sigma").is_some(), data);
                    assert_eq!(info.get("sigma_random").is_none(), data);
                    assert!(info.get("unchanged_slices").is_none());
                }
                let count = if mode == bm3d_core::RingRemovalMode::MultiscaleStreak {
                    2
                } else {
                    1
                };
                assert_eq!(info["scale_count"], count);
            }
        }
    }
}

#[test]
fn region_records_and_shows_slices_that_sigma_does_not_suit() {
    let source = Volume3D::from_input(Array3::from_shape_fn((9, 4, 9), |(z, y, x)| {
        ((5 * z + 7 * x) % 11) as f32 * if y == 1 { 1.0 } else { 100.0 }
    }));
    let mut p = App::default().bm3d_params;
    p.mode = bm3d_core::RingRemovalMode::Generic;
    p.auto_sigma = false;
    p.sigma_data = Some(30.0);
    let bounds = Bounds {
        start: [2, 0, 3],
        end: [6, 3, 8],
    };
    let mut job = Run::start(&source, bounds, &p).unwrap();
    let mut pair = None;
    wait(|| {
        pair = job.poll(&source).unwrap();
        pair.is_some()
    });
    let (original, result) = pair.unwrap();
    assert_eq!(result.run_info.as_ref().unwrap()["unchanged_slices"], 1);
    let plane = s![.., 1, ..];
    assert_eq!(
        result.raw_data().slice(plane),
        original.raw_data().slice(plane)
    );
    let ctx = egui::Context::default();
    let mut preview = preview::Preview::new(original, result);
    let mut output = ctx.run_ui(Default::default(), |ui| {
        preview.show(ui, bounds, "Generic");
    });
    output.textures_delta.clear();
    assert!(output.shapes.iter().any(|shape| matches!(
        &shape.shape,
        egui::Shape::Text(text) if text.galley.text().contains("1 slice left unfiltered")
    )));
}

/// Planes along D1 with offsets that keep the volume range far above each plane's.
fn planes(ranges: &[f32]) -> Volume3D {
    Volume3D::from_input(Array3::from_shape_fn((9, ranges.len(), 9), |(z, y, x)| {
        1e4 * y as f32 + ranges[y] * ((5 * z + 7 * x) % 11) as f32 / 10.0
    }))
}

#[test]
fn a_region_record_counts_no_scales_when_every_plane_was_copied() {
    use bm3d_core::RingRemovalMode::{Generic, Streak};
    for mode in [Generic, Streak] {
        for (ranges, unchanged, scales) in [
            ([0.0, 0.0, 0.0], None, 0),
            ([10.0, 20.0, 30.0], Some(3), 0),
            ([1e9, 2e9, 3e9], Some(3), 0),
            ([0.0, 10.0, 2e9], Some(2), 0),
            ([0.0, 10.0, 4000.0], Some(1), 1),
        ] {
            let source = planes(&ranges);
            let mut p = App::default().bm3d_params;
            p.mode = mode;
            p.auto_sigma = false;
            p.sigma_data = Some(100.0);
            let bounds = Bounds {
                start: [1, 0, 2],
                end: [7, 3, 8],
            };
            let mut job = Run::start(&source, bounds, &p).unwrap();
            let mut pair = None;
            wait(|| {
                pair = job.poll(&source).unwrap();
                pair.is_some()
            });
            for volume in <[Volume3D; 2]>::from(pair.unwrap()) {
                let info = volume.run_info.unwrap();
                assert_eq!(info["scale_count"], scales, "{mode:?} {ranges:?}");
                let count = info.get("unchanged_slices").and_then(|v| v.as_u64());
                assert_eq!(count, unchanged, "{mode:?} {ranges:?}");
            }
        }
    }
}

#[test]
fn plane_previews_reuse_the_original_first_plane_for_sigma() {
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .env("BM3D_REUSE_VOLUME_SIGMA", "1")
        .args([
            "--exact",
            "region::tests::plane_previews_match_the_full_result_bit_for_bit",
        ])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "{stdout} {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn bm4d_reports_nonfinite_input_outside_the_selection() {
    let mut data = Array3::ones((27, 28, 29));
    data[[0, 1, 2]] = f32::NAN;
    let source = Volume3D::from_input(data);
    let mut p = App::default().bm3d_params;
    p.volumetric = true;
    p.volume_options.search_window = Some(3);
    let b = Bounds {
        start: [13; 3],
        end: [15; 3],
    };
    let mut job = Run::start(&source, b, &p).unwrap();
    assert_ne!(job.context.start, [0; 3]);
    assert_eq!(
        job.scan_label(3, 27),
        "First scan of the full volume · 3 of 27 planes"
    );
    wait(|| match job.poll(&source) {
        Ok(None) => false,
        Ok(Some(_)) => panic!("Expected a nonfinite input error"),
        Err(message) => {
            assert!(
                message.contains("outside the selected box at D0 1, D1 2, D2 3"),
                "{message}"
            );
            true
        }
    });
}

#[test]
fn fixed_sigma_bm4d_keeps_full_volume_normalization_and_grid() {
    let source = Volume3D::new(Array3::from_shape_fn((27, 28, 29), |(z, y, x)| {
        ((z * 53 + y * 17 + x * 11) % 71) as f32 + z as f32 * 5.
    }));
    let mut app = App::default();
    app.setup_volume(source.clone());
    app.bm3d_params.volumetric = true;
    app.bm3d_params.volume_options.sigma = Some(3.);
    app.bm3d_params.volume_options.search_window = Some(3);
    app.bm3d_params.volume_options.max_matches = Some(4);
    app.start_processing(None, true);
    wait(|| {
        app.poll_processing();
        !app.processing_manager.is_processing()
    });
    let b = Bounds {
        start: [13, 13, 13],
        end: [15, 15, 15],
    };
    let mut job = Run::start(&source, b, &app.bm3d_params).unwrap();
    assert_ne!(job.context.size(), source.original_shape());
    let mut pair = None;
    wait(|| {
        pair = job.poll(&source).unwrap();
        pair.is_some()
    });
    let (_, preview) = pair.unwrap();
    let expected = app.processed_volume.unwrap().crop(b).unwrap();
    assert!(
        preview
            .raw_data()
            .iter()
            .zip(expected.raw_data())
            .all(|(a, b)| (a - b).abs() < 1e-4)
    );
    assert_eq!(preview.run_info.unwrap()["scale_count"], 1);
    let cached = Run::start(&source, b, &app.bm3d_params).unwrap();
    assert_eq!(
        cached.scan_label(1, 27),
        crate::scan_label(1, cached.context.size()[0])
    );
}

#[test]
fn projection_cancel_and_invalid_region_keep_the_original() {
    let mut app = App::default();
    let ctx = egui::Context::default();
    app.setup_volume(input());
    app.save_dialog.open();
    app.open_region();
    assert!(app.region.is_none());
    app.save_dialog.cancel();
    app.open_region();
    app.close_region();
    assert!(app.can_start_job());
    app.open_region();
    let dialog = app.region.as_mut().unwrap();
    wait(|| {
        dialog.poll(&ctx);
        matches!(dialog.phase, Phase::Editing)
    });
    dialog.bounds.end = [0; 3];
    dialog.start(&app.bm3d_params, false);
    assert!(dialog.error.is_some());
    assert!(matches!(dialog.phase, Phase::Editing));
    app.close_region();
    assert_eq!(app.volume.as_ref().unwrap().original_shape(), [8, 6, 7]);
    app.setup_volume(input());
    assert!(app.can_start_job());
}

#[test]
fn reload_replaces_the_box_only_on_success() {
    let mut app = App::default();
    app.open_region();
    assert!(app.region.is_none());
    app.setup_volume(input());
    app.open_region();
    let selection = Bounds {
        start: [3, 0, 2],
        end: [7, 4, 5],
    };
    app.region.as_mut().unwrap().bounds = selection;
    app.close_region();
    app.load_file("unsupported.invalid".into());
    assert!(app.error.is_some());
    assert_eq!(app.last_region, Some(selection));
    let dir = tempfile::tempdir().unwrap();
    app.load_file(dir.path().join("missing.tiff"));
    app.open_region();
    assert!(app.region.is_none());
    use eframe::App as _;
    let ctx = egui::Context::default();
    let mut frame = eframe::Frame::_new_kittest();
    wait(|| {
        ctx.run_ui(Default::default(), |ui| app.ui(ui, &mut frame))
            .textures_delta
            .clear();
        app.loading.is_none()
    });
    assert!(app.error.is_some());
    assert_eq!(app.last_region, Some(selection));
    app.setup_volume(input());
    assert!(app.last_region.is_none());
    app.setup_volume(Volume3D::new(Array3::zeros((4, 5, 6))));
    app.open_region();
    assert_eq!(
        app.region.as_ref().unwrap().bounds,
        Bounds::center([4, 5, 6])
    );
}

#[test]
fn stopped_projection_worker_offers_a_clean_retry() {
    let ctx = egui::Context::default();
    let mut dialog = RegionDialog::open(&Volume3D::new(Array3::zeros((0, 6, 7))), None, None);
    wait(|| {
        dialog.poll(&ctx);
        matches!(dialog.phase, Phase::Failed)
    });
    assert!(dialog.error.is_some());
    let mut retry = RegionDialog::open(&input(), Some(dialog.bounds), None);
    wait(|| {
        retry.poll(&ctx);
        matches!(retry.phase, Phase::Editing)
    });
    assert!(retry.error.is_none());
    assert_eq!(retry.bounds, Bounds::center([8, 6, 7]));
}

#[test]
fn cancellation_and_filter_errors_return_to_the_same_box() {
    let mut app = App::default();
    app.bm3d_params.volumetric = true;
    app.setup_volume(Volume3D::new(Array3::from_elem((24, 24, 24), 4.0)));
    let ctx = egui::Context::default();
    app.open_region();
    let dialog = app.region.as_mut().unwrap();
    wait(|| {
        dialog.poll(&ctx);
        matches!(dialog.phase, Phase::Editing)
    });
    let bounds = dialog.bounds;
    dialog.start(&app.bm3d_params, true);
    let Phase::Filtering(run) = &dialog.phase else {
        panic!("Expected region worker")
    };
    run.manager.request_cancel();
    wait(|| {
        dialog.poll(&ctx);
        !matches!(dialog.phase, Phase::Filtering(_))
    });
    assert!(matches!(dialog.phase, Phase::Editing));
    assert_eq!(dialog.bounds, bounds);
    assert!(dialog.error.is_none());
    app.close_region();
    app.setup_volume(Volume3D::new(Array3::from_elem((6, 6, 6), f32::NAN)));
    app.open_region();
    let dialog = app.region.as_mut().unwrap();
    wait(|| {
        dialog.poll(&ctx);
        matches!(dialog.phase, Phase::Editing)
    });
    let bounds = dialog.bounds;
    dialog.start(&app.bm3d_params, true);
    wait(|| {
        dialog.poll(&ctx);
        !matches!(dialog.phase, Phase::Filtering(_))
    });
    assert!(matches!(dialog.phase, Phase::Editing));
    assert_eq!(dialog.bounds, bounds);
    assert!(dialog.error.is_some());
}

#[test]
fn preview_save_and_escape_are_isolated_from_the_full_result() {
    use eframe::App as _;
    let ctx = egui::Context::default();
    let mut app = App::default();
    let mut frame = eframe::Frame::_new_kittest();
    app.setup_volume(input());
    app.processed_volume = Some(input());
    app.open_region();
    let region = app.region.as_mut().unwrap();
    let crop = region.source.crop(region.bounds).unwrap();
    region.phase = Phase::Preview(Box::new(Preview::new(crop.clone(), crop)));
    let mut key = |app: &mut App, key: egui::Key, modifiers: egui::Modifiers| {
        let event = egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers,
        };
        let raw = egui::RawInput {
            events: vec![event],
            ..Default::default()
        };
        ctx.run_ui(raw, |ui| app.ui(ui, &mut frame))
            .textures_delta
            .clear();
    };
    key(&mut app, egui::Key::S, egui::Modifiers::COMMAND);
    let Phase::Preview(preview) = &app.region.as_ref().unwrap().phase else {
        panic!("Missing preview")
    };
    assert!(preview.save.is_open);
    assert!(!app.save_dialog.is_open);
    key(&mut app, egui::Key::Escape, egui::Modifiers::NONE);
    assert!(app.region.is_some());
    key(&mut app, egui::Key::Escape, egui::Modifiers::NONE);
    let Phase::Preview(preview) = &app.region.as_ref().unwrap().phase else {
        panic!("Missing preview")
    };
    assert!(preview.confirm_close);
    key(&mut app, egui::Key::Escape, egui::Modifiers::NONE);
    assert!(app.region.is_some());
    app.close_region();
    assert_eq!(
        app.processed_volume.as_ref().unwrap().original_shape(),
        [8, 6, 7]
    );

    let mut blocked = input();
    blocked.source_access = crate::data::SourceAccess::NoSave;
    app.setup_volume(blocked);
    key(&mut app, egui::Key::S, egui::Modifiers::COMMAND);
    assert!(!app.save_dialog.is_open);
    app.open_region();
    let region = app.region.as_mut().unwrap();
    let crop = region.source.crop(region.bounds).unwrap();
    region.phase = Phase::Preview(Box::new(Preview::new(crop.clone(), crop)));
    key(&mut app, egui::Key::S, egui::Modifiers::COMMAND);
    let Phase::Preview(preview) = &app.region.as_ref().unwrap().phase else {
        panic!("Missing preview")
    };
    assert!(!preview.save.is_open && !app.save_dialog.is_open);
}

#[test]
fn binned_level_count_and_reference_phase_survive_edge_crops() {
    let input = Volume3D::new(Array3::zeros((36, 132, 136)));
    let mut app = App::default();
    app.bm3d_params.volumetric = true;
    let (cfg, adaptation) = app.bm3d_params.volume_options.resolve();
    assert_eq!(cfg.hard.halo() + cfg.wiener.halo(), 26);
    let levels = cfg.binned_levels(adaptation, input.original_shape());
    assert_eq!(levels, 1);
    for start in [[0, 0, 0], [35, 131, 135]] {
        let b = Bounds {
            start,
            end: start.map(|n| n + 1),
        };
        let outer = filter::context(&input, b, &app.bm3d_params).unwrap();
        assert_eq!(cfg.binned_levels(adaptation, outer.size()), levels);
        assert!(outer.start.iter().all(|n| n.is_multiple_of(6)));
    }
}

#[test]
fn crop_sequence_save_keeps_a_destination_that_appears() {
    use crate::export::hooks::{self, Hook};
    let mut source = input();
    source.sequence = true;
    source.inputs = (0..8).map(|i| format!("scan_{i:03}.tif").into()).collect();
    let crop = source
        .crop(Bounds {
            start: [2, 1, 3],
            end: [5, 4, 6],
        })
        .unwrap();
    let mut preview = Preview::new(crop.clone(), crop.clone());
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("crop");
    hooks::add(&path, Hook::Occupy);
    let req = SaveRequest::new(
        path.clone(),
        SaveDataType::Processed,
        SaveFormat::Sequence,
        String::new(),
    )
    .unwrap();
    preview.save.start(req, crop.clone(), Some(crop), false);
    let ctx = egui::Context::default();
    wait(|| {
        preview.poll_export(&ctx);
        !preview.save.saving()
    });
    assert!(!preview.save.completed());
    assert_eq!(path.read_dir().unwrap().count(), 0);
    let staged: Vec<_> = dir
        .path()
        .read_dir()
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|entry| entry != &path)
        .collect();
    assert_eq!(staged.len(), 1);
    assert!(staged[0].join("scan_004.tif").is_file());
    assert_eq!(staged[0].read_dir().unwrap().count(), 3);
}

#[test]
fn rounded_integer_context_reports_an_upper_scale_bound() {
    let mut p = App::default().bm3d_params;
    p.volumetric = true;
    let size = [32, 128, 128];
    assert_eq!(
        context_label(&p, size),
        "Filtering context [32, 128, 128] · up to 2 scale(s)"
    );
    p.volume_options.rounded_integers = true;
    assert_eq!(
        context_label(&p, size),
        "Filtering context [32, 128, 128] · up to 2 scale(s)"
    );
    p.volume_options.sigma = Some(1.0);
    assert_eq!(
        context_label(&p, size),
        "Filtering context [32, 128, 128] · up to 2 scale(s)"
    );
    p.volume_options.detail = 1.0;
    assert_eq!(
        context_label(&p, size),
        "Filtering context [32, 128, 128] · up to 1 scale(s)"
    );
}

#[test]
fn supplied_sigma_context_covers_the_guide_and_the_wide_finer_filter() {
    let input = Volume3D::new(Array3::zeros((40, 400, 400)));
    let b = Bounds {
        start: [20, 200, 200],
        end: [21, 202, 202],
    };
    let mut p = App::default().bm3d_params;
    p.volumetric = true;
    let automatic = filter::context(&input, b, &p).unwrap();
    p.volume_options.sigma = Some(1.0);
    for detail in [0.0, 0.5] {
        p.volume_options.detail = detail;
        assert_eq!(filter::context(&input, b, &p).unwrap(), automatic);
    }
    // One 11-wide scale needs a halo of 13 voxels per stage and the reference grid of 3.
    p.volume_options.detail = 1.0;
    let sharp = filter::context(&input, b, &p).unwrap();
    assert_eq!((sharp.start[1], sharp.end[1]), (174, 228));
    for a in [1, 2] {
        assert!(automatic.start[a] <= sharp.start[a] && automatic.end[a] >= sharp.end[a]);
    }
}

#[test]
#[ignore = "multiscale volume; run with --ignored"]
fn supplied_sigma_preview_matches_the_full_result_across_scales() {
    let source = Volume3D::new(Array3::from_shape_fn((36, 300, 132), |(z, y, x)| {
        ((z * 53 + y * 17 + x * 11) % 71) as f32 + if y > 150 { 90. } else { 0. }
    }));
    let b = Bounds {
        start: [17, 10, 60],
        end: [20, 14, 70],
    };
    for (detail, scales, width, finer) in
        [(0.0, 2, 7, None), (0.5, 2, 7, Some(11)), (1.0, 1, 11, None)]
    {
        let mut app = App::default();
        app.setup_volume(source.clone());
        app.bm3d_params.volumetric = true;
        let options = &mut app.bm3d_params.volume_options;
        options.sigma = Some(20.);
        // Every scale then shares one gray range in the preview and the full run.
        options.signal_range = Some(200.);
        options.detail = detail;
        options.step_size = Some(4);
        options.max_matches = Some(2);
        app.start_processing(None, true);
        while app.processing_manager.is_processing() {
            app.poll_processing();
            std::thread::sleep(Duration::from_millis(5));
        }
        let mut job = Run::start(&source, b, &app.bm3d_params).unwrap();
        assert!(job.context.size()[1] < 300);
        let (_, preview) = loop {
            if let Some(pair) = job.poll(&source).unwrap() {
                break pair;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        let expected = app.processed_volume.unwrap().crop(b).unwrap();
        assert!(
            preview
                .raw_data()
                .iter()
                .zip(expected.raw_data())
                .all(|(a, b)| (a - b).abs() < 1e-3)
        );
        let info = preview.run_info.unwrap();
        assert_eq!(info["scale_count"], scales);
        assert_eq!(info["effective_search_window"], width);
        assert_eq!(info["fine_search_window"], serde_json::json!(finer));
    }
}
