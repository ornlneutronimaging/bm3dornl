use super::*;
use crate::data::load_tiff_stack;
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
    SaveRequest::new(path, SaveDataType::Difference, format, "/data".into())
}

#[test]
fn background_difference_counts_written_planes_in_both_formats() {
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
fn replacement_preserves_shared_file_mode() {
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
    );
    let data = Array3::from_elem((3, 4, 5), 0.75);
    let progress = Progress::default();
    let planes = Planes {
        data: data.view(),
        subtract: None,
        progress: &progress,
    };
    let staging = request.stage().unwrap();
    save_as_tiff(&planes, &staging, false).unwrap();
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
    );
    let data = Array3::from_elem((3, 4, 5), 0.25);
    let planes = Planes {
        data: data.view(),
        subtract: None,
        progress: &Progress::default(),
    };
    let staging = request.stage().unwrap();
    save_as_tiff(&planes, &staging, false).unwrap();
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
