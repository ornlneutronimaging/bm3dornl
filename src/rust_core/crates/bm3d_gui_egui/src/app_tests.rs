use super::*;
use ndarray::array;

#[test]
fn launcher_options_accept_explicit_detectors_and_reject_missing_values() {
    let parse = |args: &str| parse_args(args.split_whitespace().map(str::to_owned));
    assert_eq!(parse("").unwrap().detector, Detector::AsIs);
    let opts = parse("--detector QHY data.tif --called-from-app result.h5").unwrap();
    assert_eq!(opts.detector, Detector::Qhy);
    assert_eq!(opts.file, Some("data.tif".into()));
    assert_eq!(opts.return_path, Some("result.h5".into()));
    assert_eq!(
        parse("scan.h5 --dataset /data --detector=Timepix")
            .unwrap()
            .detector,
        Detector::Timepix
    );
    assert_eq!(parse("--detector ccd").unwrap().detector, Detector::Ccd);
    assert_eq!(parse("--detector as-is").unwrap().detector, Detector::AsIs);
    for args in [
        "--detector",
        "--detector=",
        "--detector --help",
        "--detector other",
        "--unknown",
    ] {
        assert!(parse(args).is_err());
    }
}

#[test]
fn independent_windows_follow_their_slices_and_relink_to_the_selected_one() {
    let mut app = App::default();
    app.setup_volume(Volume3D::new(array![[[0., 10.]]]));
    app.processed_volume = Some(Volume3D::new(array![[[40., 60.]]]));
    assert_eq!(app.windows.limits(), [(0., 10.); 2]);
    app.windows.set_linked(false, false);
    app.update_window_level_for_slice();
    assert_eq!(app.windows.limits(), [(0., 10.), (40., 60.)]);
    app.windows
        .edit(true)
        .apply_interval(&array![[40., 60.]], None, 95);
    app.windows
        .edit(false)
        .apply_interval(&array![[0., 10.]], None, 95);
    let manual = [(0.25, 9.75), (40.5, 59.5)];
    for mode in [DisplayMode::Compare, DisplayMode::Single] {
        app.display_mode = mode;
        for view in [ViewMode::Original, ViewMode::Processed] {
            app.view_mode = view;
            app.update_window_level_for_slice();
            assert_eq!(app.windows.limits(), manual);
        }
    }
    app.windows.set_linked(true, true);
    assert_eq!(app.windows.limits(), [manual[1]; 2]);
    app.windows.set_linked(false, true);
    app.windows.edit(false).auto();
    app.update_window_level_for_slice();
    app.windows.set_linked(true, false);
    assert_eq!(app.windows.limits(), [(0., 10.); 2]);
}

#[test]
fn dataset_changes_reset_windows_and_export_only_on_success() {
    let mut app = App {
        detector: Detector::Ccd,
        ..Default::default()
    };
    let mut input = Volume3D::new(array![[[1., 2.]]]);
    input.sequence = true;
    input.inputs = std::sync::Arc::from([PathBuf::from("scan_12.tif")]);
    input.detector = Detector::Ccd;
    app.setup_volume(input.clone());
    app.processed_volume = Some(input.clone());
    app.windows.set_linked(false, true);
    app.save_dialog.format = SaveFormat::Sequence;
    app.save_dialog.open();
    assert!(!app.can_start_job());
    app.save_dialog.cancel();
    assert!(app.can_start_job());
    app.bm3d_params.volumetric = !app.bm3d_params.volumetric;
    app.reset_for_load();
    app.load_file("unsupported.invalid".into());
    assert!(app.error.is_some());
    assert!(app.windows.separate.is_some());
    assert_eq!(app.save_dialog.format, SaveFormat::Sequence);
    assert_eq!(app.volume.as_ref().unwrap().inputs, input.inputs);
    app.setup_volume(input);
    assert!(app.windows.separate.is_none());
    assert_eq!(app.save_dialog.format, SaveFormat::Tiff);
    assert!(app.processed_volume.is_none());
    app.setup_volume(Volume3D::new(array![[[6., 7.]]]));
    assert_eq!(app.detector, Detector::Ccd);
    assert_eq!(app.volume.as_ref().unwrap().detector, Detector::AsIs);
    assert!(app.volume.as_ref().unwrap().inputs.is_empty());
    assert_eq!(app.windows.limits(), [(6., 7.); 2]);
}

#[test]
fn compare_adjustment_invalidates_single_texture_and_histogram() {
    use eframe::App as _;
    let mut app = App::default();
    app.setup_volume(Volume3D::new(array![[[0., 10.], [5., 6.]]]));
    app.processed_volume = Some(Volume3D::new(array![[[10., 0.], [6., 5.]]]));
    app.select_view(ViewMode::Processed);
    app.single_histogram.show = true;
    app.windows.original.apply_interval(
        &app.current_volume().unwrap().get_slice(0).unwrap(),
        None,
        95,
    );
    let ctx = egui::Context::default();
    let mut frame = eframe::Frame::_new_kittest();
    let mut render = |app: &mut App| {
        ctx.run_ui(Default::default(), |ui| app.ui(ui, &mut frame))
            .textures_delta
            .clear();
    };
    render(&mut app);
    assert!(app.single_histogram.has_cached_histogram());
    assert!(app.slice_viewer.has_cached_texture());
    app.windows.set_linked(false, true);
    app.display_mode = DisplayMode::Compare;
    render(&mut app);
    app.select_view(ViewMode::Original);
    assert!(!app.single_histogram.has_cached_histogram());
    assert!(!app.slice_viewer.has_cached_texture());
    app.display_mode = DisplayMode::Single;
    render(&mut app);
    assert!(app.single_histogram.has_cached_histogram());
    assert!(app.slice_viewer.has_cached_texture());
    assert_eq!(app.current_volume().unwrap().raw_data()[[0, 0, 0]], 0.);
}

#[test]
fn rerun_keeps_adjust_and_relinked_auto_uses_original_in_compare() {
    let mut app = App::default();
    app.setup_volume(Volume3D::new(ndarray::Array3::from_shape_fn(
        (8, 8, 8),
        |(i, j, k)| (i + j + k) as f32 + 1.,
    )));
    app.display_mode = DisplayMode::Compare;
    app.windows.set_linked(false, false);
    app.bm3d_params.mode = bm3d_core::RingRemovalMode::Generic;
    app.start_processing(None, true);
    let start = std::time::Instant::now();
    while app.processing_manager.is_processing() {
        app.poll_processing();
        assert!(start.elapsed().as_secs() < 10);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(app.processed_volume.is_some());
    assert_eq!(app.view_mode, ViewMode::Original);
    app.select_view(ViewMode::Processed);
    app.windows.edit(true).set_data_range(40., 50.);
    app.windows.edit(true).auto();
    app.windows.set_linked(true, true);
    app.update_window_level_for_slice();
    assert_eq!(app.windows.limits(), [(1., 15.); 2]);
    app.windows.set_linked(false, false);
    app.display_mode = DisplayMode::Single;
    app.select_view(ViewMode::Original);
    app.start_processing(None, true);
    let start = std::time::Instant::now();
    while app.processing_manager.is_processing() {
        app.poll_processing();
        assert!(start.elapsed().as_secs() < 10);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(app.view_mode, ViewMode::Processed);
}
