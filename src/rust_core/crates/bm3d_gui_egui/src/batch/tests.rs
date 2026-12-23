use super::*;
use crate::{App, data::load_hdf5_dataset};
use ndarray::Array3;
use std::path::Path;

fn fixture(path: &Path, shape: (usize, usize, usize)) {
    let file = hdf5_metno::File::create(path).unwrap();
    let data = Array3::from_shape_fn(shape, |(i, j, k)| {
        1. + ((3 * i + 11 * j + 5 * k) % 29) as f32 / 32.
    });
    file.new_dataset_builder()
        .with_data(data.view())
        .create("scan")
        .unwrap();
}

fn args(dir: &Path, method: &str) -> Args {
    let settings = dir.join("settings.toml");
    std::fs::write(
        &settings,
        format!(
            r#"version = 1
method = "{method}"
processing_axis = 1
detector = "as-is"
[plane]
patch_size = 4
num_scales = 1
[region]
start = [1,2,3]
end = [6,4,7]
"#
        ),
    )
    .unwrap();
    Args {
        settings,
        output: dir.join(method),
        inputs: vec![dir.join("one.h5")],
        dataset: None,
        dry_run: false,
        use_region: false,
    }
}

fn leave_fields(app: &mut App, method: &str) {
    use eframe::egui::{Context, Event, PointerButton, Shape};
    let data_units = app.bm3d_params.data_sigma().is_some();
    let ctx = Context::default();
    let mut draw = |events| {
        let mut frame = ctx.run_ui(
            eframe::egui::RawInput {
                events,
                ..Default::default()
            },
            |ui| {
                app.bm3d_params.show(ui, app.volume.as_ref());
            },
        );
        frame.textures_delta.clear();
        frame.shapes
    };
    let fields: &[&str] = match method {
        "fourier-svd" => &["0.04", "1.04"],
        "bm4d" => &["0.004", "0.02003"],
        _ if data_units => &["0.03007", "17", "9"],
        _ => &["0.010005", "17", "9"],
    };
    draw(vec![]);
    for &number in fields {
        for retype in [false, true] {
            let pos = draw(vec![])
                .iter()
                .find_map(|s| match &s.shape {
                    Shape::Text(t) if t.galley.text() == number => {
                        Some(t.pos + t.galley.size() * 0.5)
                    }
                    _ => None,
                })
                .unwrap_or_else(|| panic!("{method}: missing {number}"));
            let click = |pos, pressed| Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: Default::default(),
            };
            draw(vec![
                Event::PointerMoved(pos),
                click(pos, true),
                click(pos, false),
            ]);
            draw(vec![]);
            assert!(ctx.text_edit_focused(), "{method}: focus {number}");
            if retype {
                for ch in number.chars() {
                    draw(vec![Event::Text(ch.to_string())]);
                }
            }
            let blank = eframe::egui::pos2(1800., 1800.);
            draw(vec![
                Event::PointerMoved(blank),
                click(blank, true),
                click(blank, false),
            ]);
            draw(vec![]);
            assert!(!ctx.text_edit_focused(), "{method}: leave {number}");
        }
    }
}

#[test]
fn batch_hdf5_records_accepted_and_fallback_rounding() {
    use hdf5_metno::types::VarLenUnicode;
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let cases = [
        ("one", 0.0, "rounding", None),
        (
            "two",
            0.5,
            "estimated",
            Some("values are not all integers from 0 to 255"),
        ),
    ];
    for (name, offset, ..) in cases {
        let data = Array3::from_shape_fn((8, 8, 8), |(i, j, k)| {
            ((3 * i + 11 * j + 5 * k) % 29) as f32 + offset
        });
        hdf5_metno::File::create(dir.join(format!("{name}.h5")))
            .unwrap()
            .new_dataset_builder()
            .with_data(data.view())
            .create("scan")
            .unwrap();
    }
    let mut a = args(dir, "bm4d");
    a.inputs = vec![dir.join("one.h5"), dir.join("two.h5")];
    let text = std::fs::read_to_string(&a.settings).unwrap();
    let text = text.replace("[region]", "[bm4d]\nrounded_integers = true\n[region]");
    std::fs::write(&a.settings, text).unwrap();
    assert_eq!(execute(&a, &AtomicBool::new(false)), 0);
    for (name, _, source, fallback) in cases {
        let path = a.output.join(format!("{name}_processed.h5"));
        let ds = hdf5_metno::File::open(path)
            .unwrap()
            .dataset("data")
            .unwrap();
        let text = |key: &str| {
            ds.attr(key)
                .unwrap()
                .read_scalar::<VarLenUnicode>()
                .unwrap()
        };
        assert_eq!(
            ds.attr("rounded_integers")
                .unwrap()
                .read_scalar::<u64>()
                .unwrap(),
            1
        );
        assert_eq!(text("sigma_source").as_str(), source);
        match fallback {
            Some(reason) => assert_eq!(text("rounding_fallback").as_str(), reason),
            None => assert!(ds.attr("rounding_fallback").is_err()),
        }
    }
}

#[test]
fn batch_records_the_scales_of_a_supplied_sigma() {
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let a = args(tmp.path(), "bm4d");
    fixture(&a.inputs[0], (32, 128, 128));
    let text = std::fs::read_to_string(&a.settings).unwrap().replace(
        "[region]",
        "[bm4d]\nsigma = 0.2\nstep_size = 4\nmax_matches = 1\n[region]",
    );
    std::fs::write(&a.settings, text).unwrap();
    assert_eq!(execute(&a, &AtomicBool::new(false)), 0);
    let ds = hdf5_metno::File::open(a.output.join("one_processed.h5"))
        .unwrap()
        .dataset("data")
        .unwrap();
    let number = |key: &str| ds.attr(key).unwrap().read_scalar::<u64>().unwrap();
    assert_eq!(number("scale_count"), 2);
    assert_eq!(number("effective_search_window"), 7);
    let source = ds.attr("sigma_source").unwrap();
    let source = source.read_scalar::<hdf5_metno::types::VarLenUnicode>();
    assert_eq!(source.unwrap().as_str(), "supplied");
}

#[test]
fn gui_and_batch_match_bit_for_bit_for_all_methods() {
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fixture(&dir.join("one.h5"), (8, 8, 8));
    for (method, data_units) in [
        ("generic", false),
        ("generic", true),
        ("streak", false),
        ("streak", true),
        ("multiscale-streak", false),
        ("fourier-svd", false),
        ("bm4d", false),
    ] {
        let mut a = args(dir, method);
        let off_grid = std::fs::read_to_string(&a.settings).unwrap().replace(
            "[region]",
            "auto_sigma=false\nsigma_random=0.010005\nfft_alpha=0.04\nnotch_width=1.04\nsearch_window=17\nmax_matches=9\n[bm4d]\nsigma=0.02003\ndetail=0.004\n[region]",
        );
        let off_grid = if data_units {
            a.output = dir.join(format!("{method}-data"));
            off_grid.replace("[bm4d]", "sigma_data=0.03007\n[bm4d]")
        } else {
            off_grid
        };
        std::fs::write(&a.settings, off_grid).unwrap();
        let mut app = App::default();
        app.setup_volume(load_hdf5_dataset(&a.inputs[0], "/scan").unwrap());
        app.install_settings(Settings::read(&a.settings).unwrap())
            .unwrap();
        use eframe::App as _;
        let expected = Settings::read(&a.settings).unwrap().encode().unwrap();
        let ctx = eframe::egui::Context::default();
        let mut frame = eframe::Frame::_new_kittest();
        for expanded in [false, true, false] {
            app.bm3d_params.expand_controls(expanded);
            if expanded {
                leave_fields(&mut app, method);
            }
            ctx.run_ui(Default::default(), |ui| app.ui(ui, &mut frame))
                .textures_delta
                .clear();
            assert_eq!(
                Settings::capture(&app.bm3d_params, app.detector, app.last_region)
                    .encode()
                    .unwrap(),
                expected,
                "{method} expanded={expanded}"
            );
        }
        app.start_processing(None, true);
        let start = std::time::Instant::now();
        while app.processing_manager.is_processing() {
            assert!(start.elapsed().as_secs() < 10);
            app.poll_processing();
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let gui = app.processed_volume.unwrap();
        assert_eq!(execute(&a, &AtomicBool::new(false)), 0, "{method}");
        let output = load_hdf5_dataset(&a.output.join("one_processed.h5"), "/data").unwrap();
        assert_eq!(gui.original_shape(), [8; 3]);
        assert_eq!(
            output.raw_data().mapv(f32::to_bits),
            gui.raw_data().mapv(f32::to_bits),
            "{method}"
        );
        if data_units {
            let file = hdf5_metno::File::open(a.output.join("one_processed.h5")).unwrap();
            let ds = file.dataset("data").unwrap();
            let sigma = ds.attr("sigma").unwrap().read_scalar::<f64>().unwrap();
            assert_eq!(sigma, f64::from(0.03007f32));
            assert!(ds.attr("sigma_random").is_err());
        }
    }
}

#[test]
fn a_batch_record_counts_no_scales_when_every_plane_was_copied() {
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let cases = [
        ("constant", [0.0, 0.0, 0.0], 0),
        ("narrow", [10.0, 20.0, 30.0], 0),
        ("wide", [1e9, 2e9, 3e9], 0),
        ("mixed", [0.0, 10.0, 4000.0], 1),
    ];
    let mut a = args(dir, "generic");
    a.inputs.clear();
    for (name, ranges, _) in cases {
        let path = dir.join(format!("{name}.h5"));
        let data = Array3::from_shape_fn((8, 3, 8), |(z, y, x)| {
            1e4 * y as f32 + ranges[y] * ((5 * z + 7 * x) % 11) as f32 / 10.0
        });
        hdf5_metno::File::create(&path)
            .unwrap()
            .new_dataset_builder()
            .with_data(data.view())
            .create("scan")
            .unwrap();
        a.inputs.push(path);
    }
    let text = std::fs::read_to_string(&a.settings).unwrap();
    let (text, _) = text.split_once("[region]").unwrap();
    std::fs::write(
        &a.settings,
        format!("{text}auto_sigma=false\nsigma_data=100\n"),
    )
    .unwrap();
    assert_eq!(execute(&a, &AtomicBool::new(false)), 0);
    for (name, _, scales) in cases {
        let path = a.output.join(format!("{name}_processed.h5"));
        let file = hdf5_metno::File::open(path).unwrap();
        let attr = file.dataset("data").unwrap().attr("scale_count").unwrap();
        assert_eq!(attr.read_scalar::<u64>().unwrap(), scales, "{name}");
    }
}

#[test]
fn preflight_refuses_a_data_sigma_that_one_input_cannot_have() {
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    for (name, scale) in [("one", 1000.0), ("two", 1.0)] {
        let data = Array3::from_shape_fn((8, 8, 8), |(i, j, k)| {
            ((3 * i + 11 * j + 5 * k) % 29) as f32 * scale
        });
        hdf5_metno::File::create(dir.join(format!("{name}.h5")))
            .unwrap()
            .new_dataset_builder()
            .with_data(data.view())
            .create("scan")
            .unwrap();
    }
    let mut a = args(dir, "generic");
    let text = std::fs::read_to_string(&a.settings).unwrap();
    let text = text.replace("[region]", "auto_sigma=false\nsigma_data=3000\n[region]");
    std::fs::write(&a.settings, text).unwrap();
    a.inputs.push(dir.join("two.h5"));
    let cancel = AtomicBool::new(false);
    let settings = Settings::read(&a.settings).unwrap();
    assert!(plan::preflight(&a, &settings, &cancel).is_err());
    assert_eq!(execute(&a, &cancel), 1);
    assert!(!a.output.exists());
    a.inputs.pop();
    assert_eq!(execute(&a, &cancel), 0);
}

#[test]
fn preflight_and_dry_run_do_not_write_and_a_crop_requires_opt_in() {
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let mut a = args(dir, "generic");
    let cancel = AtomicBool::new(false);
    fixture(&a.inputs[0], (8, 8, 8));
    a.inputs.push(dir.join("two.h5"));
    fixture(&a.inputs[1], (3, 2, 3));
    assert_eq!(execute(&a, &cancel), 1);
    assert!(!a.output.exists());
    a.inputs[1] = a.inputs[0].clone();
    assert_eq!(execute(&a, &cancel), 1);
    a.inputs.pop();
    a.dataset = Some("/missing".into());
    assert_eq!(execute(&a, &cancel), 1);
    a.dataset = Some("/scan".into());
    a.dry_run = true;
    assert_eq!(execute(&a, &cancel), 0);
    assert!(!a.output.exists());
    a.dry_run = false;
    a.use_region = true;
    assert_eq!(execute(&a, &AtomicBool::new(true)), 130);
    assert!(!a.output.exists());
    assert_eq!(execute(&a, &cancel), 0);
    let output = a.output.join("one_processed.h5");
    assert_eq!(
        load_hdf5_dataset(&output, "/data")
            .unwrap()
            .original_shape(),
        [5, 2, 4]
    );
    let bytes = std::fs::read(&output).unwrap();
    assert_eq!(execute(&a, &cancel), 1);
    assert_eq!(std::fs::read(output).unwrap(), bytes);
}

#[test]
fn batch_arguments_require_inputs_output_and_settings() {
    let parse = |s: &str| Args::parse(s.split_whitespace().map(Into::into));
    for bad in [
        "--batch",
        "--batch s a.h5",
        "--batch s --output d",
        "--batch s --output --dry-run a.h5",
        "--batch s --output d --called-from-app x a.h5",
    ] {
        assert!(parse(bad).is_err(), "{bad}");
    }
    let a = parse("--batch s --dry-run --output d --dataset /x a.h5 b.tiff --use-region").unwrap();
    assert!(a.dry_run && a.use_region);
    assert_eq!(a.inputs.len(), 2);
    assert_eq!(a.dataset.as_deref(), Some("/x"));
}

#[test]
fn runtime_error_keeps_completed_outputs_and_runs_the_remaining_inputs() {
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let mut a = args(dir, "bm4d");
    a.inputs.extend([dir.join("bad.h5"), dir.join("last.h5")]);
    for path in &a.inputs {
        fixture(path, (8, 8, 8));
    }
    {
        let file = hdf5_metno::File::open_rw(&a.inputs[1]).unwrap();
        file.dataset("/scan")
            .unwrap()
            .write(&Array3::from_elem((8, 8, 8), f32::NAN))
            .unwrap();
    }
    assert_eq!(execute(&a, &AtomicBool::new(false)), 1);
    for stem in ["one", "last"] {
        let out = a.output.join(format!("{stem}_processed.h5"));
        assert_eq!(
            load_hdf5_dataset(&out, "/data").unwrap().original_shape(),
            [8; 3]
        );
    }
    assert!(!a.output.join("bad_processed.h5").exists());
    assert_eq!(a.output.read_dir().unwrap().count(), 2);
}

#[test]
fn sequence_and_stack_use_their_original_disk_coordinates() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let mut a = args(dir, "generic");
    let seq = dir.join("series");
    std::fs::create_dir(&seq).unwrap();
    for name in ["frame_004.tif", "frame_008.tif"] {
        let file = std::fs::File::create(seq.join(name)).unwrap();
        let mut encoder = tiff::encoder::TiffEncoder::new(file).unwrap();
        encoder
            .write_image::<tiff::encoder::colortype::Gray32Float>(12, 8, &[1.; 96])
            .unwrap();
    }
    let text = std::fs::read_to_string(&a.settings)
        .unwrap()
        .replace("as-is", "qhy")
        .replace("processing_axis = 1", "processing_axis = 0");
    std::fs::write(&a.settings, text).unwrap();
    a.inputs = vec![seq.clone(), seq.join("frame_004.tif")];
    a.output = seq.join("results.tiff");
    assert_eq!(execute(&a, &AtomicBool::new(false)), 0);
    for path in [
        "series_processed/frame_004.tif",
        "series_processed/frame_008.tif",
        "frame_004_processed.tiff",
    ] {
        let file = a.output.join(path);
        let image = crate::data::load_tiff_stack(&file).unwrap();
        assert_eq!(image.original_shape(), [1, 8, 12]);
    }
}

#[test]
fn ambiguous_dataset_requires_explicit_selection() {
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let mut a = args(tmp.path(), "generic");
    fixture(&a.inputs[0], (8, 8, 8));
    {
        let file = hdf5_metno::File::open_rw(&a.inputs[0]).unwrap();
        file.link_soft("/scan", "alias").unwrap();
        file.link_soft("/alias", "indirect").unwrap();
        file.new_dataset::<f32>()
            .shape((8, 8, 8))
            .create("another")
            .unwrap();
    }
    a.dry_run = true;
    let cancel = AtomicBool::new(false);
    assert_eq!(execute(&a, &cancel), 1);
    a.dataset = Some("/scan".into());
    assert_eq!(execute(&a, &cancel), 0);
    assert!(!a.output.exists());
}

#[test]
fn output_under_a_file_and_missing_region_fail_even_in_dry_run() {
    let dir = tempfile::tempdir().unwrap();
    let mut a = args(dir.path(), "generic");
    a.dry_run = true;
    let cancel = AtomicBool::new(false);
    let mut settings = Settings::read(&a.settings).unwrap();
    a.output = a.settings.join("outputs");
    assert!(
        plan::preflight(&a, &settings, &cancel)
            .err()
            .unwrap()
            .contains("directory")
    );
    a.output = dir.path().join("out");
    a.use_region = true;
    settings.region = None;
    assert!(
        plan::preflight(&a, &settings, &cancel)
            .err()
            .unwrap()
            .contains("region")
    );
    assert!(!a.output.exists());
}

#[test]
fn missing_virtual_source_cannot_be_filled_by_another_output() {
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let mut a = args(dir, "generic");
    let shape = (8, 8, 8);
    fixture(&a.inputs[0], shape);
    let virtual_path = dir.join("virtual.h5");
    hdf5_metno::File::create(&virtual_path)
        .unwrap()
        .new_dataset::<f32>()
        .shape(shape)
        .virtual_map("generic/one_processed.h5", "/data", shape, .., shape, ..)
        .create("scan")
        .unwrap();
    a.inputs.push(virtual_path);
    let settings = Settings::read(&a.settings).unwrap();
    let cancel = AtomicBool::new(false);
    for dry_run in [false, true] {
        a.dry_run = dry_run;
        for _ in 0..2 {
            let error = plan::preflight(&a, &settings, &cancel).err().unwrap();
            assert_eq!(error, crate::data::UNKNOWN_SOURCES);
            assert_eq!(execute(&a, &cancel), 1);
            assert!(!a.output.exists());
            a.inputs.reverse();
        }
    }
    a.output = dir.join("elsewhere");
    assert_eq!(execute(&a, &cancel), 1);
    assert!(!a.output.exists());
}

#[test]
fn a_same_shape_replacement_fails_the_second_read() {
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let a = args(tmp.path(), "generic");
    let cancel = AtomicBool::new(false);
    let settings = Settings::read(&a.settings).unwrap();
    fixture(&a.inputs[0], (8, 8, 8));
    let plans = plan::preflight(&a, &settings, &cancel).unwrap();
    std::fs::rename(&a.inputs[0], tmp.path().join("previous.h5")).unwrap();
    fixture(&a.inputs[0], (8, 8, 8));
    let error = plans[0].load(&settings, false, &cancel).err().unwrap();
    assert!(error.contains("changed"), "{error}");
}

#[test]
fn memory_estimate_uses_the_filtering_context() {
    let tmp = tempfile::tempdir().unwrap();
    let a = args(tmp.path(), "bm4d");
    let settings = Settings::read(&a.settings).unwrap();
    let p = settings.parameters();
    let input = Volume3D::new(Array3::zeros((96, 96, 96)));
    let b = settings.check_input(&input, true).unwrap();
    assert_ne!(b.size(), input.original_shape());
    let budget = p.volume_options.estimated_peak_bytes(b.size(), false);
    assert!(plan::memory_warning(&p, b.size(), Some(budget)).is_none());
    assert!(
        plan::memory_warning(&p, b.size(), Some(0))
            .unwrap()
            .contains("BM4D may need")
    );
}

#[test]
fn declared_targets_protect_other_outputs_and_settings_in_every_folder() {
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let mut a = args(dir, "fourier-svd");
    let settings = Settings::read(&a.settings).unwrap();
    let cancel = AtomicBool::new(false);
    let index = dir.join("index.h5");
    let seq = dir.join("sequence");
    std::fs::create_dir(&seq).unwrap();
    let file = std::fs::File::create(seq.join("frame.tif")).unwrap();
    tiff::encoder::TiffEncoder::new(file)
        .unwrap()
        .write_image::<tiff::encoder::colortype::Gray32Float>(12, 8, &[1.; 96])
        .unwrap();
    for (name, other) in [("ONE_PROCESSED.H5", dir.join("one.h5")), ("FRAME.TIF", seq)] {
        if !other.is_dir() {
            fixture(&other, (8, 8, 8));
        }
        fixture(&dir.join(name), (8, 8, 8));
        hdf5_metno::File::create(&index)
            .unwrap()
            .link_external(name, "/scan", "scan")
            .unwrap();
        let before = load_hdf5_dataset(&index, "/scan").unwrap();
        a.dataset = Some("/scan".into());
        a.inputs = vec![other, index.clone()];
        for _ in 0..2 {
            let error = plan::preflight(&a, &settings, &cancel).err().unwrap();
            assert_eq!(error, crate::data::TARGET_CONFLICT);
            assert_eq!(execute(&a, &cancel), 1);
            assert!(!a.output.exists());
            assert_eq!(
                load_hdf5_dataset(&index, "/scan").unwrap().raw_data(),
                before.raw_data()
            );
            a.inputs.reverse();
        }
    }
    fixture(&dir.join("shared.toml"), (8, 8, 8));
    hdf5_metno::File::create(&index)
        .unwrap()
        .link_external("shared.toml", "/scan", "scan")
        .unwrap();
    a.inputs = vec![index];
    let plans = plan::preflight(&a, &settings, &cancel).unwrap();
    let volume = plans[0].load(&settings, false, &cancel).unwrap();
    let path = dir.join("sequence/SHARED.TOML");
    let error = crate::export::SettingsTarget::select(&path, Some(&volume))
        .err()
        .unwrap();
    assert_eq!(error, crate::data::TARGET_CONFLICT);
    assert!(!path.exists());
}

#[cfg(unix)]
#[test]
fn broken_tiff_link_names_the_source() {
    let tmp = tempfile::tempdir().unwrap();
    let link = tmp.path().join("broken.tif");
    std::os::unix::fs::symlink("missing", &link).unwrap();
    let error = crate::data::load_tiff_stack(&link)
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains("broken.tif") && !error.contains("Temporary"),
        "{error}"
    );
    let mut job = crate::data::LoadingJob::start_tiff_sequence(
        tmp.path().to_owned(),
        crate::data::Detector::default(),
    );
    let error = loop {
        if let Some(result) = job.poll() {
            break result.err().unwrap().to_string();
        }
        pause();
    };
    assert!(
        error.contains("broken.tif") && !error.contains("Temporary"),
        "{error}"
    );
}

#[test]
fn batch_sequence_output_keeps_a_destination_that_appears() {
    use crate::export::hooks::{self, Hook};
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let mut a = args(dir, "generic");
    let seq = dir.join("series");
    std::fs::create_dir(&seq).unwrap();
    for name in ["frame_004.tif", "frame_008.tif"] {
        let file = std::fs::File::create(seq.join(name)).unwrap();
        let mut encoder = tiff::encoder::TiffEncoder::new(file).unwrap();
        encoder
            .write_image::<tiff::encoder::colortype::Gray32Float>(12, 8, &[1.; 96])
            .unwrap();
    }
    let text = std::fs::read_to_string(&a.settings)
        .unwrap()
        .replace("processing_axis = 1", "processing_axis = 0");
    std::fs::write(&a.settings, text).unwrap();
    a.inputs = vec![seq];
    let out = a.output.join("series_processed");
    hooks::add(&out, Hook::Occupy);
    assert_eq!(execute(&a, &AtomicBool::new(false)), 1);
    assert_eq!(out.read_dir().unwrap().count(), 0);
    let staged: Vec<_> = a
        .output
        .read_dir()
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|entry| entry != &out)
        .collect();
    assert_eq!(staged.len(), 1);
    assert!(staged[0].join("frame_008.tif").is_file());
}
