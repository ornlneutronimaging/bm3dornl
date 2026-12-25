use super::*;
use crate::data::{SourceAccess, UNKNOWN_SOURCES, load_tiff_stack};
use ndarray::Array3;
use std::time::{SystemTime, UNIX_EPOCH};

struct TempFileCleanup(std::path::PathBuf);

impl Drop for TempFileCleanup {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn estimated_tiff_payload_bytes_uses_checked_arithmetic() {
    assert_eq!(estimated_tiff_payload_bytes((2, 3, 4)), Some(96));
    assert_eq!(
        estimated_tiff_payload_bytes((usize::MAX, usize::MAX, usize::MAX)),
        None
    );
}

#[test]
fn should_use_bigtiff_switches_at_classic_tiff_safety_limit() {
    let safe_pixels = (CLASSIC_TIFF_MAX_SAFE_BYTES / TIFF_GRAY32_FLOAT_BYTES_PER_PIXEL) as usize;
    let too_many_pixels = safe_pixels + 1;

    assert!(!should_use_bigtiff((1, 1, safe_pixels)));
    assert!(should_use_bigtiff((1, 1, too_many_pixels)));
    assert!(should_use_bigtiff((usize::MAX, usize::MAX, usize::MAX)));
}

#[test]
fn tiny_bigtiff_round_trips_through_stack_loader() {
    let data = Array3::from_shape_vec(
        (2, 2, 3),
        vec![
            1.0, 2.0, 3.0, 4.5, 5.5, 6.5, 7.0, 8.0, 9.0, 10.5, 11.5, 12.5,
        ],
    )
    .unwrap();
    let mut path = std::env::temp_dir();
    let unique_id = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    path.push(format!(
        "bm3dornl-bigtiff-test-{}-{}.tiff",
        std::process::id(),
        unique_id
    ));
    let _cleanup = TempFileCleanup(path.clone());

    save_as_tiff(
        &Planes {
            data: data.view(),
            subtract: None,
            info: None,
            progress: &Progress::default(),
        },
        &path,
        true,
    )
    .unwrap();
    let loaded = load_tiff_stack(&path).unwrap();

    assert_eq!(loaded.raw_data().shape(), data.shape());
    assert_eq!(loaded.raw_data(), data.view());
}

#[test]
fn hdf5_in_nested_group_round_trips_through_loader() {
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    let data = Array3::from_shape_fn((2, 3, 4), |(z, y, x)| (z * 12 + y * 4 + x) as f32 + 0.5);
    let mut path = std::env::temp_dir();
    let unique_id = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    path.push(format!(
        "bm3dornl-hdf5-test-{}-{}.h5",
        std::process::id(),
        unique_id
    ));
    let _cleanup = TempFileCleanup(path.clone());

    save_as_hdf5(
        &Planes {
            data: data.view(),
            subtract: None,
            info: None,
            progress: &Progress::default(),
        },
        &path,
        "/exchange/data",
    )
    .unwrap();
    let loaded = crate::data::load_hdf5_dataset(&path, "/exchange/data").unwrap();

    assert_eq!(loaded.raw_data(), data.view());
}

fn difference(path: PathBuf, format: SaveFormat) -> SaveRequest {
    SaveRequest::new(path, SaveDataType::Difference, format, "/data".into()).unwrap()
}

#[test]
fn bm4d_exports_record_the_finished_run() {
    use bm3d_core::bm4d::Bm4dOptions;
    use hdf5_metno::types::VarLenUnicode;
    use tiff::{decoder::Decoder, tags::Tag};

    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let input = Volume3D::new(Array3::from_shape_fn((6, 6, 6), |(a, b, c)| {
        ((31 * a + 23 * b + 11 * c) % 37) as f32
    }));
    let mut manager = crate::processing::ProcessingManager::new();
    manager.start_bm4d(
        input.clone(),
        Bm4dOptions {
            detail: 0.5,
            search_window: Some(3),
            ..Default::default()
        },
    );
    let start = std::time::Instant::now();
    while manager.is_processing() {
        assert!(start.elapsed().as_secs() < 10);
        std::thread::sleep(std::time::Duration::from_millis(1));
        manager.poll_progress();
    }
    let result = manager.take_processed_result().unwrap();
    let save = |kind, format: SaveFormat| {
        let path = dir.path().join(format!("{kind:?}.{}", format.extension()));
        let req = SaveRequest::new(path.clone(), kind, format, "/data".into()).unwrap();
        export(req, &input, Some(&result), &Progress::default()).unwrap();
        path
    };
    let path = save(SaveDataType::Processed, SaveFormat::Tiff);
    let mut reader = Decoder::new(std::fs::File::open(path).unwrap()).unwrap();
    let info: serde_json::Value =
        serde_json::from_str(&reader.get_tag_ascii_string(Tag::ImageDescription).unwrap()).unwrap();
    assert_eq!(info["method"], "BM4D");
    assert_eq!(info["version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(info["detail"], 0.5);
    assert_eq!(info["search_window"], 3);
    assert_eq!(info["sigma_source"], "estimated");
    assert!(info["sigma"].as_f64().unwrap() > 0.);
    let path = save(SaveDataType::Difference, SaveFormat::Hdf5);
    let ds = hdf5_metno::File::open(path)
        .unwrap()
        .dataset("data")
        .unwrap();
    for (name, value) in info.as_object().unwrap() {
        let attr = ds.attr(name).unwrap();
        if name == "output" {
            assert_eq!(
                attr.read_scalar::<VarLenUnicode>().unwrap().as_str(),
                "Difference"
            );
        } else if let Some(text) = value.as_str() {
            assert_eq!(attr.read_scalar::<VarLenUnicode>().unwrap().as_str(), text);
        } else {
            assert!((attr.read_scalar::<f64>().unwrap() - value.as_f64().unwrap()).abs() < 1e-12);
        }
    }
    let path = save(SaveDataType::Original, SaveFormat::Hdf5);
    let ds = hdf5_metno::File::open(path)
        .unwrap()
        .dataset("data")
        .unwrap();
    assert!(ds.attr_names().unwrap().is_empty());
}

#[test]
fn rounded_integer_runs_export_and_read_back_in_both_formats() {
    use bm3d_core::bm4d::Bm4dOptions;
    use hdf5_metno::types::VarLenUnicode;
    use tiff::{decoder::Decoder, tags::Tag};

    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let integers = Array3::from_shape_fn((6, 6, 6), |(a, b, c)| {
        ((31 * a + 23 * b + 11 * c) % 37) as f32
    });
    for (offset, source, fallback) in [
        (0.0, "rounding", None),
        (
            0.5,
            "estimated",
            Some("values are not all integers from 0 to 255"),
        ),
    ] {
        let input = Volume3D::new(&integers + offset);
        let mut manager = crate::processing::ProcessingManager::new();
        manager.start_bm4d(
            input.clone(),
            Bm4dOptions {
                rounded_integers: true,
                ..Default::default()
            },
        );
        let start = std::time::Instant::now();
        while manager.is_processing() {
            assert!(start.elapsed().as_secs() < 10);
            std::thread::sleep(std::time::Duration::from_millis(1));
            manager.poll_progress();
        }
        let result = manager.take_processed_result().unwrap();
        let save = |format: SaveFormat| {
            let path = dir.path().join(format!("{offset}.{}", format.extension()));
            let req = SaveRequest::new(
                path.clone(),
                SaveDataType::Processed,
                format,
                "/data".into(),
            )
            .unwrap();
            export(req, &input, Some(&result), &Progress::default()).unwrap();
            path
        };
        let mut reader =
            Decoder::new(std::fs::File::open(save(SaveFormat::Tiff)).unwrap()).unwrap();
        let info: serde_json::Value =
            serde_json::from_str(&reader.get_tag_ascii_string(Tag::ImageDescription).unwrap())
                .unwrap();
        assert_eq!(info["rounded_integers"], true);
        assert_eq!(info["sigma_source"], source);
        assert_eq!(info["rounding_fallback"].as_str(), fallback);
        let ds = hdf5_metno::File::open(save(SaveFormat::Hdf5))
            .unwrap()
            .dataset("data")
            .unwrap();
        let text = |name: &str| {
            ds.attr(name)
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
        let sigma = ds.attr("sigma").unwrap().read_scalar::<f64>().unwrap();
        assert_eq!(sigma, info["sigma"].as_f64().unwrap());
        match fallback {
            Some(reason) => assert_eq!(text("rounding_fallback").as_str(), reason),
            None => assert!(ds.attr("rounding_fallback").is_err()),
        }
    }
}

#[test]
fn background_difference_counts_written_planes_in_both_formats() {
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let input = Volume3D::new(Array3::from_shape_fn((3, 4, 5), |(z, y, x)| {
        (z * 20 + y * 5 + x) as f32
    }));
    let filtered = Volume3D::new(Array3::from_elem((3, 4, 5), 2.0));
    for format in [SaveFormat::Tiff, SaveFormat::Hdf5] {
        let path = dir.path().join(format.extension());
        let job = ExportJob::start(
            difference(path.clone(), format),
            input.clone(),
            Some(filtered.clone()),
        );
        let outcome = job
            .result
            .recv_timeout(std::time::Duration::from_secs(10))
            .unwrap()
            .unwrap();
        assert_eq!(outcome, ExportStatus::Saved(path.clone()));
        assert_eq!((job.done(), job.total), (3, 3));
        let saved = match format {
            SaveFormat::Sequence => unreachable!(),
            SaveFormat::Tiff => load_tiff_stack(&path).unwrap(),
            SaveFormat::Hdf5 => crate::data::load_hdf5_dataset(&path, "/data").unwrap(),
        };
        assert_eq!(saved.raw_data(), &input.raw_data() - &filtered.raw_data());
    }
}

#[test]
fn cancellation_and_failure_leave_previous_file_intact() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("saved.tiff");
    std::fs::write(&path, b"previous result").unwrap();
    let input = Volume3D::new(Array3::zeros((3, 4, 5)));
    let progress = Progress::default();
    progress.cancel.store(true, Ordering::Relaxed);
    assert_eq!(
        export(
            difference(path.clone(), SaveFormat::Tiff),
            &input,
            Some(&input),
            &progress
        )
        .unwrap(),
        ExportStatus::Cancelled
    );
    assert!(
        export(
            difference(path.clone(), SaveFormat::Tiff),
            &input,
            None,
            &Progress::default()
        )
        .is_err()
    );
    assert_eq!(std::fs::read(path).unwrap(), b"previous result");
    assert_eq!(dir.path().read_dir().unwrap().count(), 1);
}

#[cfg(unix)]
#[test]
fn new_export_uses_the_same_mode_as_a_regular_file() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let control = dir.path().join("ordinary");
    std::fs::File::create(&control).unwrap();
    let path = dir.path().join("new.tiff");
    let input = Volume3D::new(Array3::zeros((3, 4, 5)));
    let status = export(
        difference(path.clone(), SaveFormat::Tiff),
        &input,
        Some(&input),
        &Progress::default(),
    )
    .unwrap();
    assert_eq!(status, ExportStatus::Saved(path.clone()));
    assert_eq!(
        path.metadata().unwrap().permissions().mode() & 0o777,
        control.metadata().unwrap().permissions().mode() & 0o777
    );
}

#[cfg(unix)]
#[test]
fn replaces_write_only_file_without_truncating_it_at_selection() {
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let volume = Volume3D::new(Array3::from_elem((3, 4, 5), 0.25));
    for format in [SaveFormat::Tiff, SaveFormat::Hdf5] {
        let path = dir.path().join(format.extension());
        std::fs::write(&path, b"original").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o200)).unwrap();
        let request = SaveRequest::new(
            path.clone(),
            SaveDataType::Processed,
            format,
            "/data".into(),
        )
        .unwrap();
        assert_eq!(path.metadata().unwrap().len(), b"original".len() as u64);
        let result = export(request, &volume, Some(&volume), &Progress::default()).unwrap();
        assert_eq!(result, ExportStatus::Saved(path.clone()));
        assert_eq!(path.metadata().unwrap().permissions().mode() & 0o777, 0o200);
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        let saved = match format {
            SaveFormat::Sequence => unreachable!(),
            SaveFormat::Tiff => load_tiff_stack(&path).unwrap(),
            SaveFormat::Hdf5 => crate::data::load_hdf5_dataset(&path, "/data").unwrap(),
        };
        assert_eq!(saved.raw_data(), volume.raw_data());
    }
}

#[cfg(unix)]
#[test]
fn replacement_preserves_shared_file_mode() {
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("shared.h5");
    std::fs::write(&path, b"original").unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o660)).unwrap();
    let input = Volume3D::new(Array3::zeros((3, 4, 5)));
    let status = export(
        difference(path.clone(), SaveFormat::Hdf5),
        &input,
        Some(&input),
        &Progress::default(),
    )
    .unwrap();
    assert_eq!(status, ExportStatus::Saved(path.clone()));
    assert_eq!(path.metadata().unwrap().permissions().mode() & 0o777, 0o660);
}

#[test]
fn cancel_after_the_final_plane_publishes_the_complete_export() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("complete.tiff");
    let request = SaveRequest::new(
        path.clone(),
        SaveDataType::Original,
        SaveFormat::Tiff,
        String::new(),
    )
    .unwrap();
    let data = Array3::from_elem((3, 4, 5), 0.75);
    let progress = Progress::default();
    let planes = Planes {
        data: data.view(),
        subtract: None,
        info: None,
        progress: &progress,
    };
    let staging = request.stage().unwrap();
    save_as_tiff(&planes, staging.path(), false).unwrap();
    progress.cancel.store(true, Ordering::Relaxed);
    assert_eq!(
        request.publish(staging, &planes).unwrap(),
        ExportStatus::Saved(path.clone())
    );
    assert_eq!(load_tiff_stack(&path).unwrap().raw_data(), data.view());
}

#[test]
fn file_created_during_export_and_finished_volume_both_survive() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("claimed.tiff");
    let request = SaveRequest::new(
        path.clone(),
        SaveDataType::Original,
        SaveFormat::Tiff,
        String::new(),
    )
    .unwrap();
    let data = Array3::from_elem((3, 4, 5), 0.25);
    let planes = Planes {
        data: data.view(),
        subtract: None,
        info: None,
        progress: &Progress::default(),
    };
    let staging = request.stage().unwrap();
    save_as_tiff(&planes, staging.path(), false).unwrap();
    std::fs::write(&path, b"other file").unwrap();
    let ExportStatus::Conflict { requested, saved } = request.publish(staging, &planes).unwrap()
    else {
        panic!("Expected a destination conflict");
    };
    assert_eq!(requested, path);
    assert_eq!(std::fs::read(path).unwrap(), b"other file");
    assert_eq!(saved.parent(), Some(dir.path()));
    assert_eq!(load_tiff_stack(&saved).unwrap().raw_data(), data.view());
    assert_eq!(dir.path().read_dir().unwrap().count(), 2);
}

#[cfg(unix)]
#[test]
fn read_only_umask_applies_after_encoding() {
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    use std::os::unix::fs::PermissionsExt;
    use std::process::Command;
    const CHILD: &str = "BM3D_TEST_MASK_CHILD";
    if std::env::var_os(CHILD).is_none() {
        // A process-wide umask would affect unrelated tests.
        let result = Command::new("sh")
            .args(["-c", "umask 0222; exec \"$0\" --exact \"$1\""])
            .arg(std::env::current_exe().unwrap())
            .arg(std::thread::current().name().unwrap())
            .env(CHILD, "1")
            .status()
            .unwrap();
        assert!(result.success());
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    let volume = Volume3D::new(Array3::zeros((3, 4, 5)));
    let folder = dir.path().join("slices");
    let regular = dir.path().join("regular");
    std::fs::create_dir(&regular).unwrap();
    let req = difference(folder.clone(), SaveFormat::Sequence);
    assert_eq!(
        export(req, &volume, Some(&volume), &Progress::default()).unwrap(),
        ExportStatus::Saved(folder.clone())
    );
    use std::os::unix::fs::MetadataExt;
    let actual = folder.metadata().unwrap();
    let expected = regular.metadata().unwrap();
    assert_eq!(
        (actual.mode(), actual.gid()),
        (expected.mode(), expected.gid())
    );
    assert_eq!(actual.mode() & 0o777, 0o555);
    let unsupported = dir.path().join("unsupported");
    super::sequence::hooks::add(&unsupported, super::sequence::hooks::Hook::Unsupported);
    let req = difference(unsupported.clone(), SaveFormat::Sequence);
    let ExportStatus::Retained { saved, .. } =
        export(req, &volume, Some(&volume), &Progress::default()).unwrap()
    else {
        panic!("Missing recovery path")
    };
    assert!(unsupported.symlink_metadata().is_err());
    assert_eq!(saved.read_dir().unwrap().count(), 3);
    assert_eq!(saved.metadata().unwrap().mode() & 0o777, 0o700);
    for path in [folder, regular] {
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700)).unwrap();
    }
    for format in [SaveFormat::Tiff, SaveFormat::Hdf5] {
        let path = dir.path().join(format.extension());
        let result = export(
            difference(path.clone(), format),
            &volume,
            Some(&volume),
            &Progress::default(),
        )
        .unwrap();
        assert_eq!(result, ExportStatus::Saved(path.clone()));
        assert_eq!(path.metadata().unwrap().permissions().mode() & 0o777, 0o444);
    }
}

#[cfg(unix)]
#[test]
fn replacement_keeps_the_selected_group() {
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    use std::os::unix::fs::{MetadataExt, chown};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("shared.tiff");
    std::fs::write(&path, b"original").unwrap();
    let primary = path.metadata().unwrap().gid();
    let groups = std::process::Command::new("id").arg("-G").output().unwrap();
    for gid in String::from_utf8_lossy(&groups.stdout)
        .split_whitespace()
        .filter_map(|id| id.parse::<u32>().ok())
    {
        if gid != primary && chown(&path, None, Some(gid)).is_ok() {
            break;
        }
    }
    let expected = path.metadata().unwrap().gid();
    let volume = Volume3D::new(Array3::zeros((3, 4, 5)));
    let result = export(
        difference(path.clone(), SaveFormat::Tiff),
        &volume,
        Some(&volume),
        &Progress::default(),
    )
    .unwrap();
    assert_eq!(result, ExportStatus::Saved(path.clone()));
    assert_eq!(path.metadata().unwrap().gid(), expected);
}

#[test]
fn replacing_the_selected_file_during_encoding_keeps_both_files() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("claimed.tiff");
    std::fs::write(&path, b"approved").unwrap();
    let request = difference(path.clone(), SaveFormat::Tiff);
    let data = Array3::from_elem((3, 4, 5), 0.45);
    let planes = Planes {
        data: data.view(),
        subtract: None,
        info: None,
        progress: &Progress::default(),
    };
    let staging = request.stage().unwrap();
    save_as_tiff(&planes, staging.path(), false).unwrap();
    std::fs::rename(&path, dir.path().join("moved")).unwrap();
    std::fs::write(&path, b"independent").unwrap();
    let ExportStatus::Conflict { requested, saved } = request.publish(staging, &planes).unwrap()
    else {
        panic!("Expected a destination conflict");
    };
    assert_eq!(requested, path);
    assert_eq!(std::fs::read(path).unwrap(), b"independent");
    assert_eq!(load_tiff_stack(&saved).unwrap().raw_data(), data.view());
}

#[cfg(unix)]
#[test]
fn handoff_rejects_links_before_encoding() {
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("target.h5");
    let link = dir.path().join("link.h5");
    std::fs::write(&target, b"protected").unwrap();
    std::os::unix::fs::symlink(&target, &link).unwrap();
    let volume = Volume3D::new(Array3::zeros((3, 4, 5)));
    let mut app = crate::App {
        volume: Some(volume.clone()),
        processed_volume: Some(volume),
        ..Default::default()
    };
    app.return_to_main_app(&link);
    assert!(app.error.is_some());
    assert!(!app.save_dialog.saving());
    assert_eq!(std::fs::read_link(link).unwrap(), target);
    assert_eq!(std::fs::read(target).unwrap(), b"protected");
    assert_eq!(dir.path().read_dir().unwrap().count(), 2);
}

fn loaded(mut job: crate::data::LoadingJob) -> Volume3D {
    let start = std::time::Instant::now();
    loop {
        if let Some(result) = job.poll() {
            return result.unwrap();
        }
        assert!(start.elapsed().as_secs() < 5);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

fn write_slice(path: &Path, offset: f32) {
    let file = std::fs::File::create_new(path).unwrap();
    let mut encoder = tiff::encoder::TiffEncoder::new(file).unwrap();
    encoder
        .write_image::<tiff::encoder::colortype::Gray32Float>(
            3,
            2,
            &[1., 2., 3., 4., 5., 6.].map(|v| v + offset),
        )
        .unwrap();
}

#[test]
fn sequence_preserves_source_order_values_and_run_settings() {
    use crate::data::{Detector, LoadingJob};
    use tiff::{decoder::Decoder, tags::Tag};
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("input");
    std::fs::create_dir(&source).unwrap();
    let names = ["sample_2.TIF", "sample_010.tiff"];
    write_slice(&source.join(names[1]), 10.);
    write_slice(&source.join(names[0]), 0.);
    std::fs::write(source.join("notes.txt"), "ignored").unwrap();
    let input = loaded(LoadingJob::start_tiff_sequence(
        source.clone(),
        Detector::Qhy,
    ));
    assert_eq!(&*input.inputs, &names.map(|name| source.join(name)));
    assert_eq!(input.raw_data().shape(), &[2, 3, 2]);
    assert_eq!(input.raw_data()[[0, 0, 0]], 3.);
    assert_eq!(input.raw_data()[[1, 2, 1]], 14.);
    let mut result = Volume3D::new(&input.raw_data() * 0.25);
    result.run_info = Some(serde_json::json!({"detail":0.5}));
    for (kind, scale) in [
        (SaveDataType::Original, 1.),
        (SaveDataType::Processed, 0.25),
        (SaveDataType::Difference, 0.75),
    ] {
        let path = dir.path().join(kind.name());
        let req =
            SaveRequest::new(path.clone(), kind, SaveFormat::Sequence, String::new()).unwrap();
        let job = ExportJob::start(req, input.clone(), Some(result.clone()));
        assert_eq!(
            job.result
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap()
                .unwrap(),
            ExportStatus::Saved(path.clone())
        );
        assert_eq!((job.done(), job.total), (2, 2));
        assert_eq!(path.read_dir().unwrap().count(), 2);
        for name in names {
            let slice = path.join(name);
            let disk = load_tiff_stack(&source.join(name)).unwrap();
            assert_eq!(
                load_tiff_stack(&slice).unwrap().raw_data(),
                &disk.raw_data() * scale
            );
            let mut decoder =
                Decoder::new(std::io::BufReader::new(std::fs::File::open(slice).unwrap())).unwrap();
            assert_eq!(decoder.colortype().unwrap(), tiff::ColorType::Gray(32));
            assert!(!decoder.more_images());
            if kind != SaveDataType::Original {
                let info: serde_json::Value = serde_json::from_str(
                    &decoder.get_tag_ascii_string(Tag::ImageDescription).unwrap(),
                )
                .unwrap();
                assert_eq!(info, serde_json::json!({"detail":0.5,"output":kind.name()}));
            }
        }
    }
}

#[test]
fn stack_detector_coordinates_and_numbered_slice_round_trip() {
    use crate::data::{Detector, LoadingJob};
    let dir = tempfile::tempdir().unwrap();
    let stack = dir.path().join("image.tif");
    write_slice(&stack, 0.);
    for (detector, expected) in [
        (Detector::AsIs, vec![1., 2., 3., 4., 5., 6.]),
        (Detector::Timepix, vec![1., 4., 2., 5., 3., 6.]),
        (Detector::Ccd, vec![6., 5., 4., 3., 2., 1.]),
        (Detector::Qhy, vec![3., 6., 2., 5., 1., 4.]),
    ] {
        let input = loaded(LoadingJob::start_tiff_stack(stack.clone(), detector));
        assert_eq!(input.raw_data().as_slice().unwrap(), expected);
        let folder = dir.path().join(format!("{detector:?}"));
        let req = SaveRequest::new(
            folder.clone(),
            SaveDataType::Original,
            SaveFormat::Sequence,
            String::new(),
        )
        .unwrap();
        export(req, &input, None, &Progress::default()).unwrap();
        let saved = load_tiff_stack(&folder.join("slice_000000.tif")).unwrap();
        assert_eq!(
            saved.raw_data(),
            load_tiff_stack(&stack).unwrap().raw_data()
        );
    }
}

#[test]
fn sequence_refuses_existing_destinations_and_input_aliases() {
    use crate::data::{Detector, LoadingJob};
    let dir = tempfile::tempdir().unwrap();
    let slice = dir.path().join("source.tif");
    write_slice(&slice, 0.);
    let input = loaded(LoadingJob::start_tiff_sequence(
        dir.path().to_owned(),
        Detector::AsIs,
    ));
    let alias = dir.path().join("alias");
    std::fs::hard_link(&slice, &alias).unwrap();
    for path in [dir.path(), &slice, &alias] {
        assert!(
            SaveRequest::new(
                path.to_owned(),
                SaveDataType::Original,
                SaveFormat::Sequence,
                String::new()
            )
            .is_err()
        );
    }
    for path in [&slice, &alias] {
        let req = SaveRequest::new(
            path.clone(),
            SaveDataType::Original,
            SaveFormat::Tiff,
            String::new(),
        )
        .unwrap();
        assert!(export(req, &input, None, &Progress::default()).is_err());
    }
    #[cfg(unix)]
    {
        let link = dir.path().join("link");
        std::os::unix::fs::symlink(dir.path(), &link).unwrap();
        assert!(
            SaveRequest::new(
                link,
                SaveDataType::Original,
                SaveFormat::Sequence,
                String::new()
            )
            .is_err()
        );
    }
    assert_eq!(load_tiff_stack(&slice).unwrap().raw_data()[[0, 0, 0]], 1.);
}

#[test]
fn sequence_retains_only_complete_exports_on_late_conflict() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("slices");
    let request = || {
        SaveRequest::new(
            path.clone(),
            SaveDataType::Original,
            SaveFormat::Sequence,
            String::new(),
        )
        .unwrap()
    };
    let mut input = Volume3D::new(Array3::zeros((2, 3, 4)));
    let progress = Progress::default();
    progress.cancel.store(true, Ordering::Relaxed);
    assert_eq!(
        export(request(), &input, None, &progress).unwrap(),
        ExportStatus::Cancelled
    );
    assert_eq!(dir.path().read_dir().unwrap().count(), 0);
    input.sequence = true;
    input.inputs = Arc::from([
        PathBuf::from("a/duplicate.tif"),
        PathBuf::from("b/duplicate.tif"),
    ]);
    let progress = Progress::default();
    assert!(export(request(), &input, None, &progress).is_err());
    assert_eq!(progress.done.load(Ordering::Relaxed), 1);
    assert_eq!(dir.path().read_dir().unwrap().count(), 0);
    let req = request();
    std::fs::create_dir(&path).unwrap();
    let input = Volume3D::new(Array3::zeros((2, 3, 4)));
    let ExportStatus::Retained { saved, error } =
        export(req, &input, None, &Progress::default()).unwrap()
    else {
        panic!("Missing recovery path")
    };
    assert!(error.contains(&*path.to_string_lossy()));
    assert!(error.contains(&*saved.to_string_lossy()));
    assert!(
        !saved
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with('.')
    );
    assert_eq!(path.read_dir().unwrap().count(), 0);
    assert_eq!(dir.path().read_dir().unwrap().count(), 2);
    for i in 0..2 {
        assert_eq!(
            load_tiff_stack(&saved.join(format!("slice_{i:06}.tif")))
                .unwrap()
                .original_shape(),
            [1, 3, 4]
        );
    }
}

#[test]
fn hdf5_return_restores_disk_axes_and_hdf5_load_has_numbered_slices() {
    use crate::data::{Detector, LoadingJob};
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let stack = dir.path().join("scan.tif");
    write_slice(&stack, 0.);
    let input = loaded(LoadingJob::start_tiff_stack(stack.clone(), Detector::Qhy));
    let h5 = dir.path().join("return.h5");
    let req = SaveRequest::new(
        h5.clone(),
        SaveDataType::Processed,
        SaveFormat::Hdf5,
        "/data".into(),
    )
    .unwrap();
    export(req, &input, Some(&input), &Progress::default()).unwrap();
    let stored = loaded(LoadingJob::start_hdf5(h5.clone(), "/data".into()));
    assert_eq!(stored.detector, Detector::AsIs);
    assert_eq!(
        stored.raw_data(),
        load_tiff_stack(&stack).unwrap().raw_data()
    );
    let req = SaveRequest::new(
        h5,
        SaveDataType::Processed,
        SaveFormat::Hdf5,
        "/data".into(),
    )
    .unwrap();
    assert!(export(req, &stored, Some(&stored), &Progress::default()).is_err());
    let folder = dir.path().join("planes");
    let req = SaveRequest::new(
        folder.clone(),
        SaveDataType::Original,
        SaveFormat::Sequence,
        String::new(),
    )
    .unwrap();
    export(req, &stored, None, &Progress::default()).unwrap();
    assert_eq!(
        load_tiff_stack(&folder.join("slice_000000.tif"))
            .unwrap()
            .raw_data(),
        stored.raw_data()
    );
}

#[test]
fn failed_publication_keeps_the_finished_file() {
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let data = Array3::from_elem((2, 3, 4), 0.375);
    for format in [SaveFormat::Tiff, SaveFormat::Hdf5] {
        let mut request = SaveRequest::new(
            dir.path().join("output"),
            SaveDataType::Original,
            format,
            "/data".into(),
        )
        .unwrap();
        let planes = Planes {
            data: data.view(),
            subtract: None,
            info: None,
            progress: &Progress::default(),
        };
        let staging = request.stage().unwrap();
        let expected = staging.path().to_owned();
        if format == SaveFormat::Tiff {
            save_as_tiff(&planes, &expected, false).unwrap();
        } else {
            save_as_hdf5(&planes, &expected, "/data").unwrap();
        }
        request.path = dir.path().join("missing").join("output");
        let ExportStatus::Retained { saved, error } = request.publish(staging, &planes).unwrap()
        else {
            panic!("Expected publication failure")
        };
        assert_eq!(saved, expected);
        assert!(!error.is_empty());
        if format == SaveFormat::Tiff {
            assert_eq!(load_tiff_stack(&saved).unwrap().raw_data(), data.view());
        } else {
            let file = hdf5_metno::File::open(saved).unwrap();
            assert_eq!(
                file.dataset("/data").unwrap().read_raw::<f32>().unwrap(),
                data.as_slice().unwrap()
            );
        }
    }
}

#[test]
fn launch_folder_and_reject_renamed_inputs_even_after_reusing_the_name() {
    use crate::data::{Detector, LoadingJob};
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("scan.tif");
    write_slice(&source, 0.);
    let stack = loaded(LoadingJob::start_tiff_stack(source.clone(), Detector::AsIs));
    let mut app = crate::App::default();
    app.open_startup_file(dir.path().to_owned(), None);
    let sequence = loaded(app.loading.take().unwrap());
    assert!(sequence.sequence);
    let moved = dir.path().join("previous.tif");
    std::fs::rename(&source, &moved).unwrap();
    let out = dir.path().join("return.h5");
    std::fs::write(&out, b"old result").unwrap();
    let req = difference(out.clone(), SaveFormat::Hdf5);
    assert_eq!(
        export(req, &stack, Some(&stack), &Progress::default()).unwrap(),
        ExportStatus::Saved(out)
    );
    write_slice(&source, 10.);
    for volume in [stack, sequence] {
        for path in [&source, &moved] {
            let req = difference(path.clone(), SaveFormat::Tiff);
            assert!(export(req, &volume, Some(&volume), &Progress::default()).is_err());
        }
    }
    assert_eq!(load_tiff_stack(&moved).unwrap().raw_data()[[0, 0, 0]], 1.);
}

#[cfg(unix)]
#[test]
fn retargeted_link_cannot_hide_the_loaded_input() {
    use crate::data::{Detector, LoadingJob};
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("scan.tif");
    let other = dir.path().join("second.tif");
    let link = dir.path().join("current.tif");
    write_slice(&file, 0.);
    write_slice(&other, 10.);
    std::os::unix::fs::symlink(&file, &link).unwrap();
    let input = loaded(LoadingJob::start_tiff_stack(link.clone(), Detector::AsIs));
    std::fs::remove_file(&link).unwrap();
    std::os::unix::fs::symlink(other, link).unwrap();
    let req = difference(file.clone(), SaveFormat::Tiff);
    assert!(export(req, &input, Some(&input), &Progress::default()).is_err());
    assert_eq!(load_tiff_stack(&file).unwrap().raw_data()[[0, 0, 0]], 1.);
}

#[test]
fn external_links_and_virtual_datasets_protect_raw_files() {
    use hdf5_metno::File;
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    // Prefix variables make link targets uncertain, so run without them.
    if std::env::var_os("BM3D_KNOWN_SOURCES").is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .env_remove("HDF5_VDS_PREFIX")
            .env_remove("HDF5_EXT_PREFIX")
            .env("BM3D_KNOWN_SOURCES", "1")
            .args([
                "--exact",
                "export::tests::external_links_and_virtual_datasets_protect_raw_files",
            ])
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && stdout.contains("1 passed"),
            "{stdout} {}",
            String::from_utf8_lossy(&out.stderr)
        );
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let raw = dir.path().join("raw.h5");
    let shape = (3, 4, 5);
    {
        let file = File::create(&raw).unwrap();
        file.new_dataset_builder()
            .with_data(Array3::from_elem(shape, 2.5f32).view())
            .create("pixels")
            .unwrap();
    }
    let link = dir.path().join("index.h5");
    File::create(&link)
        .unwrap()
        .link_external("raw.h5", "/pixels", "data")
        .unwrap();
    let virtual_path = dir.path().join("virtual.h5");
    {
        let file = File::create(&virtual_path).unwrap();
        file.new_dataset::<f32>()
            .shape(shape)
            .virtual_map("raw.h5", "/pixels", shape, .., shape, ..)
            .create("data")
            .unwrap();
    }
    for path in [link, virtual_path] {
        let input = loaded(crate::data::LoadingJob::start_hdf5(path, "/data".into()));
        assert_eq!(input.raw_data()[[0, 0, 0]], 2.5);
        assert!(input.inputs.contains(&raw), "{:?}", input.inputs);
        assert!(input.source_access == SourceAccess::Known);
        let request = SaveRequest::new(
            raw.clone(),
            SaveDataType::Processed,
            SaveFormat::Hdf5,
            "/data".into(),
        )
        .unwrap();
        assert!(export(request, &input, Some(&input), &Progress::default()).is_err());
        assert!(File::open(&raw).unwrap().dataset("pixels").is_ok());
    }
    std::fs::copy(&raw, dir.path().join("slice_000000.tif")).unwrap();
    let index = dir.path().join("slices.h5");
    File::create(&index)
        .unwrap()
        .link_external("slice_000000.tif", "/pixels", "data")
        .unwrap();
    let input = loaded(crate::data::LoadingJob::start_hdf5(index, "/data".into()));
    assert!(input.source_access == SourceAccess::Known);
    let folder = dir.path().join("out");
    let result = export(
        difference(folder.clone(), SaveFormat::Sequence),
        &input,
        Some(&input),
        &Progress::default(),
    );
    assert!(
        matches!(result, Err(ref message) if message.contains("slice_000000.tif")
            && message.ends_with(SLICE_ADVICE)),
        "{result:?}"
    );
    assert!(!folder.exists());
}

#[test]
fn missing_virtual_backing_refuses_new_and_existing_destinations() {
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("virtual.h5");
    let shape = (2, 3, 4);
    {
        let file = hdf5_metno::File::create(&path).unwrap();
        file.new_dataset::<f32>()
            .shape(shape)
            .virtual_map("unknown.h5", "/pixels", shape, .., shape, ..)
            .create("data")
            .unwrap();
    }
    let input = loaded(crate::data::LoadingJob::start_hdf5(path, "/data".into()));
    assert!(input.source_access == SourceAccess::NoSave);
    assert!(input.inputs.contains(&dir.path().join("unknown.h5")));
    let new = dir.path().join("output.h5");
    let request = || difference(new.clone(), SaveFormat::Hdf5);
    assert_eq!(
        request().protect_inputs(&input).unwrap_err(),
        UNKNOWN_SOURCES
    );
    std::fs::write(&new, b"existing").unwrap();
    assert!(request().protect_inputs(&input).is_err());
}

#[test]
fn protects_the_replacement_at_a_loaded_path_against_aliases() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("input.tif");
    write_slice(&path, 0.);
    let input = loaded(crate::data::LoadingJob::start_tiff_stack(
        path.clone(),
        crate::Detector::AsIs,
    ));
    std::fs::rename(&path, dir.path().join("previous.tif")).unwrap();
    write_slice(&path, 3.);
    let alias = dir.path().join("replacement.tif");
    std::fs::hard_link(&path, &alias).unwrap();
    assert!(
        difference(alias, SaveFormat::Tiff)
            .protect_inputs(&input)
            .is_err()
    );
}

#[test]
fn chained_links_protect_the_intermediate_file() {
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    hdf5_metno::File::create(path("c.h5"))
        .unwrap()
        .new_dataset::<f32>()
        .shape((2, 3, 4))
        .create("data")
        .unwrap();
    for (a, b) in [("a.h5", "b.h5"), ("b.h5", "c.h5")] {
        hdf5_metno::File::create(path(a))
            .unwrap()
            .link_external(b, "/data", "data")
            .unwrap();
    }
    let input = loaded(crate::data::LoadingJob::start_hdf5(
        path("a.h5"),
        "/data".into(),
    ));
    for name in ["other/B.H5", "other/C.H5"] {
        assert_eq!(
            input.targets.check(&path(name)).unwrap_err(),
            crate::data::TARGET_CONFLICT
        );
    }
    assert!(
        difference(path("b.h5"), SaveFormat::Hdf5)
            .protect_inputs(&input)
            .is_err()
    );
}

#[test]
fn external_prefixes_require_an_unused_output() {
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    if let Ok(name) = std::env::var("BM3D_PREFIX_TEST") {
        let input = loaded(crate::data::LoadingJob::start_hdf5(
            name.into(),
            "/data".into(),
        ));
        assert!(input.source_access == SourceAccess::NewOnly);
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("separate.h5");
        assert!(
            difference(out.clone(), SaveFormat::Hdf5)
                .protect_inputs(&input)
                .is_ok()
        );
        std::fs::write(&out, b"existing").unwrap();
        assert!(
            difference(out, SaveFormat::Hdf5)
                .protect_inputs(&input)
                .is_err()
        );
        let name = if std::env::var_os("HDF5_EXTFILE_PREFIX").is_some() {
            "other/Pixels.bin"
        } else {
            "other/SOURCE.h5"
        };
        assert!(input.targets.check(Path::new(name)).is_err());
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("alternate");
    std::fs::create_dir(&target).unwrap();
    let shape = (2, 3, 4);
    std::fs::write(dir.path().join("pixels.bin"), [0; 96]).unwrap();
    std::fs::write(target.join("pixels.bin"), [0; 96]).unwrap();
    hdf5_metno::File::create(dir.path().join("raw.h5"))
        .unwrap()
        .new_dataset::<f32>()
        .shape(shape)
        .external("pixels.bin", 0, 96)
        .create("data")
        .unwrap();
    hdf5_metno::File::create(target.join("source.h5"))
        .unwrap()
        .new_dataset::<f32>()
        .shape(shape)
        .create("data")
        .unwrap();
    hdf5_metno::File::create(dir.path().join("links.h5"))
        .unwrap()
        .link_external("source.h5", "/data", "data")
        .unwrap();
    for (name, prefix) in [
        ("raw.h5", "HDF5_EXTFILE_PREFIX"),
        ("links.h5", "HDF5_EXT_PREFIX"),
    ] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .current_dir(dir.path())
            .env_remove("HDF5_EXT_PREFIX")
            .env_remove("HDF5_EXTFILE_PREFIX")
            .env("BM3D_PREFIX_TEST", name)
            .env(prefix, &target)
            .args([
                "--exact",
                "export::tests::external_prefixes_require_an_unused_output",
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
}

fn assert_blocked(input: &Volume3D, path: &Path, format: SaveFormat) {
    let reason = if input.source_access == SourceAccess::NoSave {
        UNKNOWN_SOURCES
    } else {
        crate::data::TARGET_CONFLICT
    };
    let req = difference(path.to_owned(), format);
    let result = export(req, input, Some(input), &Progress::default());
    assert!(
        matches!(result,Err(ref message) if message == reason),
        "{result:?}"
    );
    assert!(!path.exists());
}

#[test]
fn fallback_link_keeps_reading_the_original_pixels() {
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    if let Some(path) = std::env::var_os("BM3D_FALLBACK_INDEX") {
        let index = PathBuf::from(path);
        let load = || {
            loaded(crate::data::LoadingJob::start_hdf5(
                index.clone(),
                "/link/data".into(),
            ))
        };
        let original = load();
        assert_eq!(original.raw_data()[[1, 1, 1]], 17.);
        let candidate = index.with_file_name("raw.h5");
        assert_blocked(&original, &candidate, SaveFormat::Hdf5);
        assert_blocked(
            &original,
            &index.with_file_name("RAW.H5"),
            SaveFormat::Sequence,
        );
        let mut app = crate::App::default();
        app.setup_volume(original.clone());
        app.processed_volume = Some(Volume3D::new(Array3::zeros((2, 3, 4))));
        assert_launcher_refused(&mut app, &candidate);
        assert_eq!(load().raw_data(), original.raw_data());
        verify_untraceable_index(&index.with_file_name("nested.h5"), "raw.h5");
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    std::fs::create_dir(dir.join("scans")).unwrap();
    let index = dir.join("scans/index.h5");
    let data = Array3::from_shape_fn((2, 3, 4), |(z, y, x)| (12 * z + 4 * y + x) as f32);
    hdf5_metno::File::create(dir.join("raw.h5"))
        .unwrap()
        .new_dataset_builder()
        .with_data(data.view())
        .create("data")
        .unwrap();
    hdf5_metno::File::create(&index)
        .unwrap()
        .link_external("raw.h5", "/", "link")
        .unwrap();
    hdf5_metno::File::create(dir.join("wrapper.h5"))
        .unwrap()
        .link_external("raw.h5", "/data", "data")
        .unwrap();
    hdf5_metno::File::create(index.with_file_name("nested.h5"))
        .unwrap()
        .new_dataset::<f32>()
        .shape(data.dim())
        .virtual_map("wrapper.h5", "/data", data.dim(), .., data.dim(), ..)
        .create("data")
        .unwrap();
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .current_dir(dir)
        .env_remove("HDF5_VDS_PREFIX")
        .env_remove("HDF5_EXT_PREFIX")
        .env("BM3D_FALLBACK_INDEX", &index)
        .args([
            "--exact",
            "export::tests::fallback_link_keeps_reading_the_original_pixels",
        ])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && stdout.contains("1 passed"),
        "{stdout} {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn missing_virtual_sources_and_later_targets_stay_reserved() {
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let scans = dir.join("scans");
    let results = dir.join("results");
    std::fs::create_dir(&scans).unwrap();
    std::fs::create_dir(&results).unwrap();
    let index = scans.join("index.h5");
    let shape = (3, 3, 4);
    let plane = (1, 3, 4);
    hdf5_metno::File::create(scans.join("present.h5"))
        .unwrap()
        .new_dataset_builder()
        .with_data(Array3::from_elem(plane, 7.5f32).view())
        .create("data")
        .unwrap();
    hdf5_metno::File::create(&index)
        .unwrap()
        .new_dataset::<f32>()
        .shape(shape)
        .virtual_map(
            "../results/raw.h5",
            "/data",
            plane,
            ..,
            shape,
            (0..1, .., ..),
        )
        .virtual_map(
            "slice_000001.tif",
            "/data",
            plane,
            ..,
            shape,
            (1..2, .., ..),
        )
        .virtual_map("present.h5", "/data", plane, .., shape, (2..3, .., ..))
        .create("data")
        .unwrap();
    let load = || {
        loaded(crate::data::LoadingJob::start_hdf5(
            index.clone(),
            "/data".into(),
        ))
    };
    let input = load();
    assert_eq!(input.raw_data()[[2, 0, 0]], 7.5);
    assert_eq!(input.raw_data()[[0, 0, 0]], 0.);
    assert_blocked(&input, &results.join("raw.h5"), SaveFormat::Hdf5);
    assert_blocked(&input, &dir.join("PRESENT.H5"), SaveFormat::Hdf5);
    assert_blocked(&input, &dir.join("slices"), SaveFormat::Sequence);
    assert!(input.source_access == SourceAccess::NoSave);
    assert!(input.targets.check(&dir.join("PRESENT.H5")).is_err());
    let crop = input
        .crop(crate::data::Bounds {
            start: [1, 0, 0],
            end: [3, 3, 4],
        })
        .unwrap();
    assert!(crop.source_access == SourceAccess::NoSave);
    assert_blocked(&crop, &results.join("raw.h5"), SaveFormat::Hdf5);
    assert_blocked(&crop, &results.join("separate.h5"), SaveFormat::Hdf5);
    assert_blocked(&input, &results.join("separate.h5"), SaveFormat::Hdf5);
    assert_eq!(load().raw_data(), input.raw_data());
}

fn verify_untraceable_index(index: &Path, candidate: &str) {
    let load = || {
        loaded(crate::data::LoadingJob::start_hdf5(
            index.to_owned(),
            "/data".into(),
        ))
    };
    let input = load();
    assert_eq!(input.raw_data()[[0, 1, 1]], 5.);
    assert!(input.source_access == SourceAccess::NoSave);
    let mut app = crate::App::default();
    app.setup_volume(input.clone());
    assert_eq!(
        app.error,
        Some(crate::ErrorNotice::new(
            "Saving is unavailable.",
            UNKNOWN_SOURCES
        ))
    );
    assert!(app.saving_blocked());
    assert_blocked(&input, &index.with_file_name(candidate), SaveFormat::Hdf5);
    assert_blocked(
        &input,
        &index.with_file_name("separate.tif"),
        SaveFormat::Tiff,
    );
    assert_blocked(
        &input,
        &index.with_file_name("slices"),
        SaveFormat::Sequence,
    );
    let output = index.with_file_name("return.h5");
    app.processed_volume = Some(input.clone());
    assert_launcher_refused(&mut app, &output);
    let settings = index.with_file_name("settings.toml");
    assert_eq!(
        SettingsTarget::select(&settings, Some(&input))
            .err()
            .unwrap(),
        UNKNOWN_SOURCES
    );
    assert!(!settings.exists());
    assert_eq!(load().raw_data(), input.raw_data());
    app.setup_volume(Volume3D::new(Array3::zeros((2, 3, 4))));
    assert!(app.error.is_none() && !app.saving_blocked());
}

fn assert_launcher_refused(app: &mut crate::App, output: &Path) {
    app.return_to_main_app(output);
    let ctx = eframe::egui::Context::default();
    let start = std::time::Instant::now();
    while app.save_dialog.saving() {
        app.save_dialog.poll_export(&ctx);
        assert!(start.elapsed().as_secs() < 5);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(!output.exists());
}

#[test]
fn virtual_filename_pattern_reserves_future_slices() {
    use hdf5_metno::{Dataspace, Datatype, File, plist::DatasetCreate};
    use hdf5_metno_sys::{
        h5d::{H5Dclose, H5Dcreate2},
        h5p::{H5P_DEFAULT, H5Pset_virtual},
        h5s::{H5S_SELECT_SET, H5S_UNLIMITED, H5Sselect_hyperslab},
    };
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let index = tmp.path().join("index.h5");
    File::create(tmp.path().join("raw_0.h5"))
        .unwrap()
        .new_dataset_builder()
        .with_data(Array3::from_shape_fn((1, 3, 4), |(_, y, x)| (4 * y + x) as f32).view())
        .create("data")
        .unwrap();
    {
        let file = File::create(&index).unwrap();
        let space = Dataspace::try_new((1.., 3, 4)).unwrap();
        let source = Dataspace::try_new((1, 3, 4)).unwrap();
        let ty = Datatype::from_type::<f32>().unwrap();
        let props = DatasetCreate::try_new().unwrap();
        // SAFETY: The three-axis selection and property list stay live through dataset creation.
        hdf5_metno::sync::sync(|| unsafe {
            assert_eq!(
                H5Sselect_hyperslab(
                    space.id(),
                    H5S_SELECT_SET,
                    [0; 3].as_ptr(),
                    // Gaps keep the unlimited block count distinct from an unlimited block size.
                    [2, 1, 1].as_ptr(),
                    [H5S_UNLIMITED, 3, 4].as_ptr(),
                    std::ptr::null()
                ),
                0
            );
            assert_eq!(
                H5Pset_virtual(
                    props.id(),
                    space.id(),
                    c"raw_%b.h5".as_ptr(),
                    c"/data".as_ptr(),
                    source.id()
                ),
                0
            );
            let id = H5Dcreate2(
                file.id(),
                c"data".as_ptr(),
                ty.id(),
                space.id(),
                H5P_DEFAULT,
                props.id(),
                H5P_DEFAULT,
            );
            assert!(id >= 0);
            assert_eq!(H5Dclose(id), 0);
        });
    }
    verify_untraceable_index(&index, "raw_1.h5");
}

#[test]
fn plain_dataset_and_simple_link_allow_new_exports() {
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let raw = dir.join("raw.h5");
    let link = dir.join("index.h5");
    let data = Array3::from_elem((2, 3, 4), 2.5f32);
    hdf5_metno::File::create(&raw)
        .unwrap()
        .new_dataset_builder()
        .with_data(data.view())
        .create("data")
        .unwrap();
    hdf5_metno::File::create(&link)
        .unwrap()
        .link_external("raw.h5", "/data", "data")
        .unwrap();
    for index in [raw, link] {
        let input = loaded(crate::data::LoadingJob::start_hdf5(
            index.clone(),
            "/data".into(),
        ));
        let path = index.with_extension("out.h5");
        let req = SaveRequest::new(
            path.clone(),
            SaveDataType::Original,
            SaveFormat::Hdf5,
            "/data".into(),
        )
        .unwrap();
        assert!(matches!(
            export(req, &input, None, &Progress::default()),
            Ok(ExportStatus::Saved(_))
        ));
        assert_eq!(
            crate::data::load_hdf5_dataset(&path, "/data")
                .unwrap()
                .raw_data(),
            data
        );
    }
}

#[test]
fn sequence_publication_never_replaces_a_destination_that_appears() {
    use super::sequence::hooks::{self, Hook};
    for unsupported in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("slices");
        hooks::add(&path, Hook::Occupy);
        if unsupported {
            hooks::add(&path, Hook::Unsupported);
        }
        let input = Volume3D::new(Array3::zeros((2, 3, 4)));
        let req = difference(path.clone(), SaveFormat::Sequence);
        let ExportStatus::Retained { saved, .. } =
            export(req, &input, Some(&input), &Progress::default()).unwrap()
        else {
            panic!("Missing recovery path")
        };
        assert_eq!(path.read_dir().unwrap().count(), 0);
        assert_eq!(saved.read_dir().unwrap().count(), 2);
    }
}

#[test]
fn unsupported_drive_keeps_every_slice_and_leaves_the_destination_alone() {
    use super::sequence::hooks::{self, Hook};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("slices");
    hooks::add(&path, Hook::Unsupported);
    let input = Volume3D::new(Array3::from_elem((2, 3, 4), 0.5));
    let req = difference(path.clone(), SaveFormat::Sequence);
    let ExportStatus::Retained { saved, error } =
        export(req, &input, Some(&input), &Progress::default()).unwrap()
    else {
        panic!("Missing recovery path")
    };
    assert!(error.starts_with(super::UNSAFE_DRIVE), "{error}");
    assert!(error.contains(&*saved.to_string_lossy()));
    assert!(path.symlink_metadata().is_err());
    assert_eq!(dir.path().read_dir().unwrap().count(), 1);
    for i in 0..2 {
        assert_eq!(
            load_tiff_stack(&saved.join(format!("slice_{i:06}.tif")))
                .unwrap()
                .original_shape(),
            [1, 3, 4]
        );
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(saved.metadata().unwrap().permissions().mode() & 0o077, 0);
    }
}

#[cfg(unix)]
#[test]
fn stage_stays_private_under_a_setgid_parent() {
    use super::sequence::hooks::{self, Hook};
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o2775)).unwrap();
    let input = Volume3D::new(Array3::zeros((2, 3, 4)));
    let path = dir.path().join("slices");
    hooks::add(&path, Hook::Occupy);
    let req = difference(path.clone(), SaveFormat::Sequence);
    let ExportStatus::Retained { saved, .. } =
        export(req, &input, Some(&input), &Progress::default()).unwrap()
    else {
        panic!("Missing recovery path")
    };
    let mode = saved.metadata().unwrap().permissions().mode();
    assert_eq!(mode & 0o077, 0, "{mode:o}");
    let regular = dir.path().join("regular");
    std::fs::create_dir(&regular).unwrap();
    let inherited = regular.metadata().unwrap().permissions().mode() & 0o2000;
    assert_eq!(mode & 0o2000, inherited);
    let published = dir.path().join("published");
    let req = difference(published.clone(), SaveFormat::Sequence);
    assert_eq!(
        export(req, &input, Some(&input), &Progress::default()).unwrap(),
        ExportStatus::Saved(published.clone())
    );
    assert_eq!(
        published.metadata().unwrap().permissions().mode(),
        regular.metadata().unwrap().permissions().mode()
    );
}

#[cfg(unix)]
#[test]
fn replaced_stage_is_never_published_or_widened() {
    use super::sequence::hooks::{self, Hook};
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("slices");
    hooks::add(&path, Hook::SwapStage);
    let input = Volume3D::new(Array3::zeros((2, 3, 4)));
    let req = difference(path.clone(), SaveFormat::Sequence);
    let error = export(req, &input, Some(&input), &Progress::default()).unwrap_err();
    assert!(error.contains("Nothing was published"), "{error}");
    assert!(path.symlink_metadata().is_err());
    for entry in dir.path().read_dir().unwrap() {
        let entry = entry.unwrap().path();
        let mode = entry.metadata().unwrap().permissions().mode();
        if entry.extension().is_some_and(|ext| ext == "moved") {
            assert_eq!(mode & 0o077, 0, "{mode:o}");
            assert_eq!(entry.read_dir().unwrap().count(), 2);
        } else {
            assert_eq!(entry.read_dir().unwrap().count(), 0);
        }
    }
}

#[cfg(unix)]
#[test]
fn failed_permission_change_after_the_move_reports_the_saved_folder() {
    use super::sequence::hooks::{self, Hook};
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("slices");
    hooks::add(&path, Hook::ChmodFails);
    let input = Volume3D::new(Array3::zeros((2, 3, 4)));
    let req = difference(path.clone(), SaveFormat::Sequence);
    let status = export(req, &input, Some(&input), &Progress::default()).unwrap();
    assert!(
        matches!(status, ExportStatus::PermissionsNotSet { path: ref saved, .. } if saved == &path),
        "{status:?}"
    );
    assert_eq!(path.read_dir().unwrap().count(), 2);
    assert_eq!(path.metadata().unwrap().permissions().mode() & 0o077, 0);
    assert_eq!(dir.path().read_dir().unwrap().count(), 1);
}

#[cfg(unix)]
#[test]
fn owner_unreadable_umask_still_saves_sequences() {
    use super::sequence::hooks::{self, Hook};
    use std::os::unix::fs::PermissionsExt;
    const CHILD: &str = "BM3D_TEST_UNREADABLE_CHILD";
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    if std::env::var_os(CHILD).is_none() {
        // A process-wide umask would affect unrelated tests.
        let result = std::process::Command::new("sh")
            .args(["-c", "umask 0400; exec \"$0\" --exact \"$1\""])
            .arg(std::env::current_exe().unwrap())
            .arg(std::thread::current().name().unwrap())
            .env(CHILD, "1")
            .status()
            .unwrap();
        assert!(result.success());
        return;
    }
    let mode = |path: &Path| path.metadata().unwrap().permissions().mode();
    let open = |path: &Path| {
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700)).unwrap();
    };
    let dir = tempfile::tempdir().unwrap();
    open(dir.path());
    let volume = Volume3D::new(Array3::zeros((3, 4, 5)));
    let regular = dir.path().join("regular");
    std::fs::create_dir(&regular).unwrap();
    let folder = dir.path().join("slices");
    let req = difference(folder.clone(), SaveFormat::Sequence);
    assert_eq!(
        export(req, &volume, Some(&volume), &Progress::default()).unwrap(),
        ExportStatus::Saved(folder.clone())
    );
    assert_eq!(mode(&folder), mode(&regular));
    open(&folder);
    assert_eq!(folder.read_dir().unwrap().count(), 3);
    let unsupported = dir.path().join("unsupported");
    hooks::add(&unsupported, Hook::Unsupported);
    let req = difference(unsupported.clone(), SaveFormat::Sequence);
    let ExportStatus::Retained { saved, .. } =
        export(req, &volume, Some(&volume), &Progress::default()).unwrap()
    else {
        panic!("Missing recovery path")
    };
    assert!(unsupported.symlink_metadata().is_err());
    assert_eq!(mode(&saved) & 0o777, 0o700);
    assert_eq!(saved.read_dir().unwrap().count(), 3);
    open(&regular);
}

#[test]
fn failed_move_reports_the_stage_only_while_its_name_refers_to_it() {
    use super::sequence::hooks::{self, Hook};
    for swapped in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("slices");
        hooks::add(&path, Hook::Occupy);
        if swapped {
            hooks::add(&path, Hook::SwapAfterFailure);
        }
        let input = Volume3D::new(Array3::zeros((2, 3, 4)));
        let req = difference(path.clone(), SaveFormat::Sequence);
        let result = export(req, &input, Some(&input), &Progress::default());
        if swapped {
            let error = result.unwrap_err();
            assert!(error.contains("find its staging folder"), "{error}");
            assert!(error.contains(&*path.to_string_lossy()), "{error}");
        } else {
            let ExportStatus::Retained { saved, .. } = result.unwrap() else {
                panic!("Missing recovery path")
            };
            assert_eq!(saved.read_dir().unwrap().count(), 2);
        }
        assert_eq!(path.read_dir().unwrap().count(), 0);
    }
}
