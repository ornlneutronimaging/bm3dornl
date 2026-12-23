use std::fs::File;
use std::io::{self, Write};

use bm3d_core::{
    Bm3dFloat,
    bm4d::{Bm4dOptions, Bm4dProfile, Bm4dRun},
};
use memmap2::Mmap;
use ndarray::ArrayView3;
use serde_json::{Value, json};

/// Available physical memory in bytes, if the operating system reports it.
pub fn available_memory() -> Option<u64> {
    let mut system = sysinfo::System::new();
    system.refresh_memory_specifics(sysinfo::MemoryRefreshKind::nothing().with_ram());
    (system.total_memory() > 0).then(|| system.available_memory())
}

/// Describe a BM4D memory shortfall or unknown capacity, with both amounts in the same units.
pub fn bm4d_memory_warning(peak: u64, available: Option<u64>) -> Option<String> {
    if available.is_some_and(|n| peak <= n) {
        return None;
    }
    let (scale, unit) = match peak {
        0..1024 => (1, "B"),
        1024..1_048_576 => (1024, "KiB"),
        1_048_576..1_073_741_824 => (1 << 20, "MiB"),
        _ => (1 << 30, "GiB"),
    };
    let amount = |bytes: u64| format!("{:.2} {unit}", bytes as f64 / scale as f64);
    let capacity = available.map_or_else(
        || "RAM information unavailable".to_string(),
        |n| format!("{} available", amount(n)),
    );
    Some(format!(
        "BM4D may need {} of RAM ({capacity}). Try a smaller crop or a machine with more RAM.",
        amount(peak)
    ))
}

/// Record user settings and the full-resolution parameters chosen during filtering.
///
/// Supplied sigma, threshold and signal range reflect the working floating-point precision.
pub fn bm4d_metadata<F: Bm3dFloat>(options: Bm4dOptions<F>, run: Bm4dRun<F>) -> Value {
    let (config, _) = options.resolve();
    let mut info = json!({
        "method": "BM4D",
        "version": env!("CARGO_PKG_VERSION"),
        "precision": if size_of::<F>() == 4 { "float32" } else { "float64" },
        "profile": match options.profile { Bm4dProfile::Normal => "normal", Bm4dProfile::Modified => "modified" },
        "detail": options.detail,
        "strength": config.strength.to_f64(),
        "sigma": run.sigma,
        "sigma_source": if config.sigma == F::zero() { "estimated" } else { "supplied" },
        "sigma_units": "input intensity",
        "signal_range": options.signal_range.and_then(|v| v.to_f64()),
        "threshold": options.threshold.and_then(|v| v.to_f64()),
        "cube_size": options.cube_size,
        "search_window": options.search_window,
        "max_matches": options.max_matches,
        "step_size": config.hard.step_size,
        "slab_depth": config.slab_depth,
    });
    for value in info.as_object_mut().unwrap().values_mut() {
        if value.is_null() {
            *value = json!("auto");
        }
    }
    if let Some(params) = run.primary {
        info["hard_cube_size"] = json!(params.hard.cube_size);
        info["wiener_cube_size"] = json!(params.wiener.cube_size);
        info["hard_max_matches"] = json!(params.hard.max_matches);
        info["wiener_max_matches"] = json!(params.wiener.max_matches);
        info["effective_threshold"] = json!(params.threshold.to_f64());
        info["effective_search_window"] = json!(params.hard.search_window);
    }
    if let Some(size) = run.fine_wiener_cube_size {
        info["fine_wiener_cube_size"] = json!(size);
    }
    if let Some(width) = run.fine_search_window {
        info["fine_search_window"] = json!(width);
    }
    if options.rounded_integers {
        info["rounded_integers"] = json!(true);
        if run.rounding {
            info["sigma_source"] = json!("rounding");
        }
        if let Some(reason) = run.rounding_fallback {
            info["rounding_fallback"] = json!(reason);
        }
    }
    info
}

/// Private, sequential float32 storage in axis-0 order.
pub struct VolumeWriter {
    file: File,
}

impl VolumeWriter {
    pub fn new() -> io::Result<Self> {
        Ok(Self {
            file: tempfile::tempfile()?,
        })
    }

    pub fn append(&mut self, values: &[f32]) -> io::Result<()> {
        self.file.write_all(bytemuck::cast_slice(values))
    }

    pub fn finish(self, shape: (usize, usize, usize)) -> io::Result<MappedVolume> {
        self.file.sync_data()?;
        // SAFETY: the unnamed file has a single writer, consumed here.
        let map = unsafe { Mmap::map(&self.file)? };
        let data = bytemuck::try_cast_slice::<u8, f32>(&map)
            .map_err(|_| io::Error::other("Invalid float32 storage"))?;
        ArrayView3::from_shape(shape, data).map_err(io::Error::other)?;
        if shape.0 * shape.1 * shape.2 != data.len() {
            return Err(io::Error::other("Unexpected volume length"));
        }
        Ok(MappedVolume { map, shape })
    }
}

/// Immutable, contiguous volume backed by a temporary file.
pub struct MappedVolume {
    map: Mmap,
    shape: (usize, usize, usize),
}

impl MappedVolume {
    pub fn view(&self) -> ArrayView3<'_, f32> {
        ArrayView3::from_shape(self.shape, bytemuck::cast_slice(&self.map))
            .expect("validated immutable mapping")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporary_volume_survives_writer_close() {
        let mut writer = VolumeWriter::new().unwrap();
        writer.append(&[1., 2.]).unwrap();
        writer.append(&[3., 4.]).unwrap();
        let mapped = writer.finish((2, 1, 2)).unwrap();
        assert_eq!(mapped.view()[[1, 0, 1]], 4.);
        assert_eq!(mapped.view().as_slice().unwrap(), &[1., 2., 3., 4.]);
    }

    #[test]
    fn rejects_incomplete_output() {
        let mut writer = VolumeWriter::new().unwrap();
        writer.append(&[1., 2.]).unwrap();
        assert!(writer.finish((2, 1, 2)).is_err());
    }
}
