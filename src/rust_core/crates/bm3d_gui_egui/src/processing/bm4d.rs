use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;

use bm3d_core::bm4d::{Bm4dOptions, bm4d_denoise_streaming_with_adaptation};
use bm3d_io::VolumeWriter;
use ndarray::s;

use super::{ProcessingProgress, Volume3D};

fn storage_error(error: std::io::Error) -> String {
    format!("Temporary volume storage: {error}")
}

pub(super) fn filter(
    input: &Volume3D,
    options: Bm4dOptions<f32>,
    cancel: &AtomicBool,
    tx: &Sender<ProcessingProgress>,
) -> Result<Volume3D, String> {
    let (config, adaptation) = options.resolve();
    let source = input.raw_data();
    let mut output = VolumeWriter::new().map_err(storage_error)?;
    let check = || {
        if cancel.load(Ordering::Relaxed) {
            Err("Cancelled".to_string())
        } else {
            Ok(())
        }
    };
    let filtering = std::cell::Cell::new(false);
    let progress = |done, total| {
        check()?;
        filtering.set(true);
        tx.send(ProcessingProgress::Volume { done, total })
            .map_err(|_| "Viewer closed".to_string())
    };
    let mut scanned = 0;
    let mut written = 0;
    bm4d_denoise_streaming_with_adaptation(
        source.dim(),
        &config,
        adaptation,
        Some(&progress),
        |range| {
            check()?;
            let slab = source.slice(s![range.clone(), .., ..]).to_owned();
            if !filtering.get() {
                scanned += range.len();
                tx.send(ProcessingProgress::Volume {
                    done: scanned,
                    total: 0,
                })
                .map_err(|_| "Viewer closed".to_string())?;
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
    )?;
    check()?;
    let mapped = output.finish(source.dim()).map_err(storage_error)?;
    Ok(Volume3D::new(mapped))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bm3d_core::bm4d::{Bm4dAdaptation, Bm4dConfig, bm4d_denoise_reference_with_adaptation};
    use ndarray::Array3;

    #[test]
    fn streamed_volume_matches_oracle_in_storage_order() {
        let data = Array3::from_shape_fn((8, 6, 7), |(z, y, x)| {
            ((31 * z + 23 * y + 11 * x) % 37) as f32
        });
        let expected = bm4d_denoise_reference_with_adaptation(
            data.view(),
            &Bm4dConfig::default(),
            Bm4dAdaptation::normal_defaults(),
            None,
        )
        .unwrap();
        let input = Volume3D::from_input(data);
        let (tx, rx) = std::sync::mpsc::channel();
        let options = Bm4dOptions {
            slab_depth: Some(2),
            ..Default::default()
        };
        let result = filter(&input, options, &AtomicBool::new(false), &tx).unwrap();
        assert!(
            result
                .raw_data()
                .iter()
                .zip(&expected)
                .all(|(a, b)| (a - b).abs() < 1e-4)
        );
        assert!(
            matches!(rx.try_iter().last(), Some(ProcessingProgress::Volume { done, total }) if done==total && total>0)
        );
        assert!(filter(&input, options, &AtomicBool::new(true), &tx).is_err());
    }
}
