use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;

use bm3d_core::bm4d::{Bm4dIntensity, Bm4dOptions, bm4d_denoise_streaming_in_range};
use bm3d_io::VolumeWriter;
use ndarray::s;

use super::{ProcessingProgress, Volume3D};

fn storage_error(error: std::io::Error) -> String {
    format!("Temporary volume storage: {error}")
}

pub(super) fn outcome(result: Result<Option<Volume3D>, String>) -> ProcessingProgress {
    match result {
        Ok(Some(result)) => ProcessingProgress::Finished { result },
        Ok(None) => ProcessingProgress::Cancelled,
        Err(message) => ProcessingProgress::Error(message),
    }
}

pub(super) fn filter(
    input: &Volume3D,
    options: Bm4dOptions<f32>,
    cancel: &AtomicBool,
    tx: &Sender<ProcessingProgress>,
) -> Result<Option<Volume3D>, String> {
    filter_with_progress(input, options, cancel, |done, total| {
        tx.send(ProcessingProgress::Volume { done, total })
            .map_err(|_| "Viewer closed".to_string())
    })
}

pub(super) fn filter_with_progress(
    input: &Volume3D,
    options: Bm4dOptions<f32>,
    cancel: &AtomicBool,
    report: impl Fn(usize, usize) -> Result<(), String>,
) -> Result<Option<Volume3D>, String> {
    let (config, adaptation) = options.resolve();
    let source = input.raw_data();
    let mut output = VolumeWriter::new().map_err(storage_error)?;
    let stopped = std::cell::Cell::new(false);
    let check = || {
        if cancel.load(Ordering::Relaxed) {
            stopped.set(true);
            Err("Cancelled".to_string())
        } else {
            Ok(())
        }
    };
    let filtering = std::cell::Cell::new(false);
    let progress = |done, total| {
        check()?;
        filtering.set(true);
        report(done, total)
    };
    let mut scanned = 0;
    let mut written = 0;
    let full = input.full_data();
    let intensity = if full.dim() != source.dim() && config.signal_range.is_none() {
        if let Some(&cached) = input.intensity.get() {
            Some(cached)
        } else {
            let (_, rows, cols) = full.dim();
            let depth = config
                .slab_depth
                .min((64 * 1024 * 1024 / 4 / rows / cols).max(1));
            let measured = Bm4dIntensity::measure(full.dim().into(), depth, |range| {
                check()?;
                scanned += range.len();
                report(scanned, 0)?;
                Ok(full.slice(s![range, .., ..]).to_owned())
            });
            if stopped.get() {
                return Ok(None);
            }
            let measured = measured?;
            let _ = input.intensity.set(measured);
            Some(measured)
        }
    } else {
        None
    };
    let status = bm4d_denoise_streaming_in_range(
        source.dim(),
        &config,
        adaptation,
        intensity,
        Some(&progress),
        |range| {
            check()?;
            let slab = source.slice(s![range.clone(), .., ..]).to_owned();
            if !filtering.get() {
                scanned += range.len();
                report(scanned, 0)?;
            }
            Ok(slab)
        },
        |range, slab| {
            check()?;
            if range.start != written || range.len() != slab.dim().0 {
                return Err("Unexpected BM4D slab order".into());
            }
            output
                .append(slab.as_slice().ok_or("Non-contiguous BM4D slab")?)
                .map_err(storage_error)?;
            written = range.end;
            Ok(())
        },
    );
    if stopped.get() {
        return Ok(None);
    }
    let run = status?;
    let mapped = output.finish(source.dim()).map_err(storage_error)?;
    let mut volume = Volume3D::new(mapped);
    let scales = run.scales;
    let mut info = bm3d_io::bm4d_metadata(options, run);
    info[super::SCALE_COUNT] = scales.into();
    volume.run_info = Some(info);
    Ok(Some(volume))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bm3d_core::bm4d::{Bm4dAdaptation, Bm4dConfig, bm4d_denoise_reference_with_adaptation};
    use ndarray::Array3;

    #[test]
    fn streamed_volume_matches_oracle_in_storage_order() {
        for detail in [0.0, 0.5, 1.0] {
            check_streamed_volume(detail);
        }
    }

    fn check_streamed_volume(detail: f64) {
        let data = Array3::from_shape_fn((8, 6, 7), |(z, y, x)| {
            ((31 * z + 23 * y + 11 * x) % 37) as f32
        });
        let expected = bm4d_denoise_reference_with_adaptation(
            data.view(),
            &Bm4dConfig {
                detail,
                ..Default::default()
            },
            Bm4dAdaptation::normal_defaults(),
            None,
        )
        .unwrap();
        let input = Volume3D::from_input(data);
        let (tx, rx) = std::sync::mpsc::channel();
        let options = Bm4dOptions {
            detail,
            slab_depth: Some(2),
            ..Default::default()
        };
        let result = filter(&input, options, &AtomicBool::new(false), &tx)
            .unwrap()
            .unwrap();
        assert!(
            result
                .raw_data()
                .iter()
                .zip(&expected)
                .all(|(a, b)| (a - b).abs() < 1e-4)
        );
        let mut updates = rx.try_iter();
        for expected in [2, 4, 6, 8] {
            assert!(
                matches!(updates.next(), Some(ProcessingProgress::Volume { done, total: 0 }) if done == expected)
            );
            assert_eq!(
                crate::scan_label(expected, 8),
                format!("First scan · {expected} of 8 planes")
            );
        }
        assert!(crate::scan_label(10, 8).contains("total unknown"));
        assert!(
            matches!(updates.last(), Some(ProcessingProgress::Volume { done, total }) if done==total && total>0)
        );
    }

    #[test]
    fn rounded_integer_setting_reaches_the_run_information() {
        let data = Array3::from_shape_fn((8, 6, 7), |(z, y, x)| {
            ((31 * z + 23 * y + 11 * x) % 37) as f32
        });
        let info = |data: &Array3<f32>, rounded_integers| {
            let (tx, _rx) = std::sync::mpsc::channel();
            let options = Bm4dOptions {
                rounded_integers,
                ..Default::default()
            };
            let input = Volume3D::from_input(data.clone());
            let result = filter(&input, options, &AtomicBool::new(false), &tx);
            result.unwrap().unwrap().run_info.unwrap()
        };
        let default = info(&data, false);
        assert_eq!(default["sigma_source"], "estimated");
        assert!(default.get("rounded_integers").is_none());
        let rounded = info(&data, true);
        assert_eq!(rounded["sigma_source"], "rounding");
        assert_eq!(rounded["rounded_integers"], true);
        let fallback = info(&(&data + 0.5), true);
        assert_eq!(fallback["sigma_source"], "estimated");
        assert_eq!(
            fallback["rounding_fallback"],
            "values are not all integers from 0 to 255"
        );
    }

    #[test]
    fn supplied_sigma_records_the_scales_and_width_of_the_run() {
        // Every group is one cube, which keeps the multiscale volume cheap.
        let data = Array3::from_shape_fn((32, 128, 128), |(z, y, x)| {
            ((31 * z + 23 * y + 11 * x) % 37) as f32
        });
        let input = Volume3D::from_input(data);
        for (detail, scales, width, finer) in [(0.5, 2, 7, Some(11)), (1.0, 1, 11, None)] {
            let (tx, _rx) = std::sync::mpsc::channel();
            let options = Bm4dOptions {
                sigma: Some(2.0),
                detail,
                step_size: Some(4),
                max_matches: Some(1),
                ..Default::default()
            };
            let result = filter(&input, options, &AtomicBool::new(false), &tx);
            let info = result.unwrap().unwrap().run_info.unwrap();
            assert_eq!(info["sigma_source"], "supplied");
            assert_eq!(info[super::super::SCALE_COUNT], scales);
            assert_eq!(info["effective_search_window"], width);
            assert_eq!(info["fine_search_window"], serde_json::json!(finer));
        }
    }

    #[test]
    fn saved_files_count_only_the_scales_that_ran() {
        use crate::export::{ExportJob, SaveDataType, SaveFormat, SaveRequest};
        let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
        // Every 2x2x2 mean of alternating columns is 0.5, so the guide is constant.
        let data = Array3::from_shape_fn((32, 128, 128), |(_, _, x)| (x % 2) as f32);
        let input = Volume3D::from_input(data);
        let options = Bm4dOptions {
            sigma: Some(0.1),
            signal_range: Some(1.0),
            detail: 0.5,
            step_size: Some(4),
            max_matches: Some(1),
            ..Default::default()
        };
        let (config, adaptation) = options.resolve();
        assert_eq!(config.binned_levels(adaptation, [32, 128, 128]), 1);
        let (tx, _rx) = std::sync::mpsc::channel();
        let result = filter(&input, options, &AtomicBool::new(false), &tx);
        let result = result.unwrap().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let save = |format, name| {
            let path = dir.path().join(name);
            let request = SaveRequest::new(
                path.clone(),
                SaveDataType::Processed,
                format,
                "/data".into(),
            );
            let job = ExportJob::start(request.unwrap(), input.clone(), Some(result.clone()));
            loop {
                if let Some(status) = job.poll() {
                    status.unwrap();
                    return path;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };
        let file = hdf5_metno::File::open(save(SaveFormat::Hdf5, "out.h5")).unwrap();
        let count = file.dataset("/data").unwrap().attr("scale_count").unwrap();
        assert_eq!(count.read_scalar::<u64>().unwrap(), 1);
        let file = std::fs::File::open(save(SaveFormat::Tiff, "out.tiff")).unwrap();
        let mut decoder = tiff::decoder::Decoder::new(std::io::BufReader::new(file)).unwrap();
        let text = decoder.get_tag_ascii_string(tiff::tags::Tag::ImageDescription);
        let info: serde_json::Value = serde_json::from_str(&text.unwrap()).unwrap();
        assert_eq!(info["scale_count"], 1);
    }

    #[test]
    fn cancel_at_a_read_stops_the_worker() {
        let input = Volume3D::new(Array3::zeros((5, 5, 5)));
        let (tx, _rx) = std::sync::mpsc::channel();
        let result = filter(&input, Bm4dOptions::default(), &AtomicBool::new(true), &tx);
        assert!(matches!(outcome(result), ProcessingProgress::Cancelled));
    }

    #[test]
    fn late_cancel_preserves_the_result() {
        let input = Volume3D::new(Array3::zeros((5, 5, 5)));
        let (tx, _rx) = std::sync::mpsc::channel();
        let cancel = AtomicBool::new(false);
        let result = filter(&input, Bm4dOptions::default(), &cancel, &tx);
        cancel.store(true, Ordering::Relaxed);
        assert!(matches!(
            outcome(result),
            ProcessingProgress::Finished { .. }
        ));
    }

    #[test]
    fn late_cancel_preserves_the_error() {
        let input = Volume3D::new(Array3::zeros((3, 5, 5)));
        let (tx, _rx) = std::sync::mpsc::channel();
        let cancel = AtomicBool::new(false);
        let result = filter(&input, Bm4dOptions::default(), &cancel, &tx);
        cancel.store(true, Ordering::Relaxed);
        assert!(
            matches!(outcome(result), ProcessingProgress::Error(msg) if msg.contains("cube_size"))
        );
    }
}
