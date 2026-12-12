use crate::data::Volume3D;
use ndarray::{ArrayView2, ArrayView3};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
    mpsc,
};
use tempfile::NamedTempFile;

const TIFF_GRAY32_FLOAT_BYTES_PER_PIXEL: u64 = std::mem::size_of::<f32>() as u64;
const CLASSIC_TIFF_SAFETY_MARGIN_BYTES: u64 = 64 * 1024 * 1024;
const CLASSIC_TIFF_MAX_SAFE_BYTES: u64 = u32::MAX as u64 - CLASSIC_TIFF_SAFETY_MARGIN_BYTES;

/// What data to save
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SaveDataType {
    #[default]
    Original,
    Processed,
    Difference,
}

impl SaveDataType {
    pub fn name(&self) -> &'static str {
        match self {
            SaveDataType::Original => "Original",
            SaveDataType::Processed => "Processed",
            SaveDataType::Difference => "Difference",
        }
    }
}

/// Output format
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SaveFormat {
    #[default]
    Tiff,
    Hdf5,
}

impl SaveFormat {
    pub fn name(&self) -> &'static str {
        match self {
            SaveFormat::Tiff => "TIFF Stack",
            SaveFormat::Hdf5 => "HDF5",
        }
    }

    pub fn extension(&self) -> &'static str {
        match self {
            SaveFormat::Tiff => "tiff",
            SaveFormat::Hdf5 => "h5",
        }
    }
}

/// Request to save data
#[derive(Debug, Clone)]
pub struct SaveRequest {
    pub path: PathBuf,
    pub data_type: SaveDataType,
    pub format: SaveFormat,
    pub hdf5_dataset_path: String,
}

type Outcome = Result<Option<PathBuf>, String>;

#[derive(Default)]
struct Progress {
    done: AtomicUsize,
    cancel: AtomicBool,
}

pub struct ExportJob {
    pub total: usize,
    progress: Arc<Progress>,
    result: mpsc::Receiver<Outcome>,
}

impl ExportJob {
    pub fn start(request: SaveRequest, original: Volume3D, processed: Option<Volume3D>) -> Self {
        let progress = Arc::new(Progress::default());
        let worker = progress.clone();
        let total = original.original_shape()[0];
        let (tx, result) = mpsc::channel();
        std::thread::spawn(move || {
            let status = export(request, &original, processed.as_ref(), &worker);
            let _ = tx.send(status);
        });
        Self {
            total,
            progress,
            result,
        }
    }

    pub fn cancel(&self) {
        self.progress.cancel.store(true, Ordering::Relaxed);
    }

    pub fn done(&self) -> usize {
        self.progress.done.load(Ordering::Relaxed)
    }

    pub fn poll(&self) -> Option<Outcome> {
        match self.result.try_recv() {
            Ok(status) => Some(status),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => Some(Err("Export worker stopped.".into())),
        }
    }
}

fn export(
    request: SaveRequest,
    original: &Volume3D,
    processed: Option<&Volume3D>,
    progress: &Progress,
) -> Outcome {
    let mut data = original.raw_data();
    let mut subtract = None;
    if request.data_type != SaveDataType::Original {
        let result = processed
            .ok_or("No processed volume available.")?
            .raw_data();
        if result.dim() != data.dim() {
            return Err("The volumes have different shapes.".into());
        }
        if request.data_type == SaveDataType::Difference {
            subtract = Some(result);
        } else {
            data = result;
        }
    }
    let planes = Planes {
        data,
        subtract,
        progress,
    };
    let dir = request.path.parent().ok_or("Missing output directory.")?;
    let staging = NamedTempFile::new_in(dir)
        .map_err(|e| e.to_string())?
        .into_temp_path();
    match request.format {
        SaveFormat::Tiff => save_as_tiff(&planes, &staging, should_use_bigtiff(data.dim()))?,
        SaveFormat::Hdf5 => save_as_hdf5(&planes, &staging, &request.hdf5_dataset_path)?,
    }
    if progress.cancel.load(Ordering::Relaxed) {
        return Ok(None);
    }
    staging.persist(&request.path).map_err(|e| e.to_string())?;
    Ok(Some(request.path))
}

struct Planes<'a> {
    data: ArrayView3<'a, f32>,
    subtract: Option<ArrayView3<'a, f32>>,
    progress: &'a Progress,
}

impl Planes<'_> {
    fn write(
        &self,
        mut emit: impl FnMut(usize, ArrayView2<'_, f32>) -> Result<(), String>,
    ) -> Result<(), String> {
        for (index, plane) in self.data.outer_iter().enumerate() {
            if self.progress.cancel.load(Ordering::Relaxed) {
                break;
            }
            if let Some(other) = &self.subtract {
                let difference = &plane - &other.index_axis(ndarray::Axis(0), index);
                emit(index, difference.view())?;
            } else {
                emit(index, plane)?;
            }
            self.progress.done.store(index + 1, Ordering::Relaxed);
        }
        Ok(())
    }
}

fn estimated_tiff_payload_bytes((num_slices, height, width): (usize, usize, usize)) -> Option<u64> {
    let num_slices = u64::try_from(num_slices).ok()?;
    let height = u64::try_from(height).ok()?;
    let width = u64::try_from(width).ok()?;

    num_slices
        .checked_mul(height)?
        .checked_mul(width)?
        .checked_mul(TIFF_GRAY32_FLOAT_BYTES_PER_PIXEL)
}

fn should_use_bigtiff(dim: (usize, usize, usize)) -> bool {
    match estimated_tiff_payload_bytes(dim) {
        Some(bytes) => bytes > CLASSIC_TIFF_MAX_SAFE_BYTES,
        None => true,
    }
}

fn save_as_tiff(planes: &Planes<'_>, path: &Path, big: bool) -> Result<(), String> {
    use tiff::encoder::TiffEncoder;
    let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
    let mut writer = std::io::BufWriter::new(file);
    if big {
        let mut encoder = TiffEncoder::new_big(&mut writer).map_err(|e| e.to_string())?;
        write_tiff_pages(planes, &mut encoder)?;
    } else {
        let mut encoder = TiffEncoder::new(&mut writer).map_err(|e| e.to_string())?;
        write_tiff_pages(planes, &mut encoder)?;
    }
    writer.flush().map_err(|e| e.to_string())
}

fn write_tiff_pages<W, K>(
    planes: &Planes<'_>,
    encoder: &mut tiff::encoder::TiffEncoder<W, K>,
) -> Result<(), String>
where
    W: std::io::Write + std::io::Seek,
    K: tiff::encoder::TiffKind,
{
    use tiff::encoder::colortype::Gray32Float;
    let (_, height, width) = planes.data.dim();
    let width = u32::try_from(width).map_err(|_| "TIFF width exceeds u32 limit")?;
    let height = u32::try_from(height).map_err(|_| "TIFF height exceeds u32 limit")?;
    planes.write(|index, plane| {
        let page = plane.as_standard_layout();
        encoder
            .write_image::<Gray32Float>(
                width,
                height,
                page.as_slice().ok_or("Non-contiguous TIFF page")?,
            )
            .map_err(|e| format!("Failed to write TIFF page {index}: {e}"))
    })
}

fn save_as_hdf5(planes: &Planes<'_>, path: &Path, dataset_path: &str) -> Result<(), String> {
    use hdf5_metno::File as H5File;

    let file = H5File::create(path).map_err(|e| format!("Failed to create HDF5 file: {}", e))?;

    // Create parent groups if needed
    let parts: Vec<&str> = dataset_path.trim_start_matches('/').split('/').collect();
    if parts.len() > 1 {
        let mut current_path = String::new();
        for part in &parts[..parts.len() - 1] {
            current_path.push('/');
            current_path.push_str(part);
            if file.group(&current_path).is_err() {
                file.create_group(&current_path)
                    .map_err(|e| format!("Failed to create group {}: {}", current_path, e))?;
            }
        }
    }

    let dataset = file
        .new_dataset::<f32>()
        .shape(planes.data.dim())
        .create(dataset_path)
        .map_err(|e| format!("Failed to create dataset: {e}"))?;
    planes.write(|index, plane| {
        dataset
            .write_slice(plane.as_standard_layout().view(), (index, .., ..))
            .map_err(|e| format!("Failed to write HDF5 plane {index}: {e}"))
    })?;
    file.flush().map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests;
