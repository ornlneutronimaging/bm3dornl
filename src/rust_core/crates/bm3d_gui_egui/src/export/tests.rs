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
    SaveRequest {
        path,
        format,
        data_type: SaveDataType::Difference,
        hdf5_dataset_path: "/data".into(),
    }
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
        assert_eq!(outcome.as_ref(), Some(&path));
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
    assert!(
        export(
            difference(path.clone(), SaveFormat::Tiff),
            &input,
            Some(&input),
            &progress
        )
        .unwrap()
        .is_none()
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
