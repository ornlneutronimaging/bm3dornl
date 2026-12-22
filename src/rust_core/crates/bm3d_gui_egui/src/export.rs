use crate::data::Volume3D;
use ndarray::{ArrayView2, ArrayView3};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
    mpsc,
};
mod destination;
mod sequence;
pub use destination::SaveRequest;
pub(crate) use destination::SettingsTarget;
#[cfg(test)]
pub(crate) use sequence::hooks;
pub(crate) use sequence::{SLICE_ADVICE, UNSAFE_DRIVE};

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
    Sequence,
    Hdf5,
}

impl SaveFormat {
    pub fn name(&self) -> &'static str {
        match self {
            SaveFormat::Tiff => "TIFF Stack",
            SaveFormat::Sequence => "TIFF sequence",
            SaveFormat::Hdf5 => "HDF5",
        }
    }

    pub fn extension(&self) -> &'static str {
        match self {
            SaveFormat::Tiff | SaveFormat::Sequence => "tiff",
            SaveFormat::Hdf5 => "h5",
        }
    }
}

#[derive(Debug, PartialEq)]
pub enum ExportStatus {
    Saved(PathBuf),
    Cancelled,
    Retained {
        saved: PathBuf,
        error: String,
    },
    /// Published at `path`, which stays owner-only because its permissions could not be set.
    PermissionsNotSet {
        path: PathBuf,
        error: String,
    },
    Conflict {
        requested: PathBuf,
        saved: PathBuf,
    },
}

type Outcome = Result<ExportStatus, String>;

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
        let (job, tx) = Self::channel(original.original_shape()[0]);
        let worker = job.progress.clone();
        crate::diagnostics::info(format_args!(
            "Save started format={:?} data={:?} shape={:?}",
            request.format,
            request.data_type,
            original.original_shape()
        ));
        std::thread::spawn(move || {
            let status = export(request, &original, processed.as_ref(), &worker);
            let outcome = match &status {
                Ok(ExportStatus::Saved(_)) => "completed",
                Ok(ExportStatus::Cancelled) => "cancelled",
                Ok(ExportStatus::Retained { .. }) => "completed with an error",
                Ok(ExportStatus::PermissionsNotSet { .. }) => "completed without permissions",
                Ok(ExportStatus::Conflict { .. }) => "completed under another name",
                Err(_) => "failed",
            };
            let _ = tx.send(status);
            drop((original, processed));
            crate::diagnostics::info(format_args!("Save {outcome}"));
        });
        job
    }

    pub(crate) fn channel(total: usize) -> (Self, mpsc::Sender<Outcome>) {
        let (tx, result) = mpsc::channel();
        (
            Self {
                total,
                progress: Arc::default(),
                result,
            },
            tx,
        )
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
    request.protect_inputs(original)?;
    let mut data = original.detector.disk_order(original.raw_data());
    let mut subtract = None;
    let mut info = original.run_info.clone();
    if request.data_type != SaveDataType::Original {
        let volume = processed.ok_or("No processed volume available.")?;
        info = volume.run_info.clone();
        let result = original.detector.disk_order(volume.raw_data());
        if result.dim() != data.dim() {
            return Err("The volumes have different shapes.".into());
        }
        if request.data_type == SaveDataType::Difference {
            subtract = Some(result);
        } else {
            data = result;
        }
    }
    if let Some(metadata) = &mut info {
        metadata["output"] = request.data_type.name().into();
    }
    let planes = Planes {
        data,
        info: info.as_ref(),
        subtract,
        progress,
    };
    if request.format == SaveFormat::Sequence {
        return sequence::save(&request.path, original, &planes);
    }
    let staging = request.stage()?;
    if request.format == SaveFormat::Tiff {
        save_as_tiff(&planes, staging.path(), should_use_bigtiff(data.dim()))?;
    } else {
        save_as_hdf5(&planes, staging.path(), &request.hdf5_dataset_path)?;
    }
    request.publish(staging, &planes)
}

struct Planes<'a> {
    data: ArrayView3<'a, f32>,
    info: Option<&'a serde_json::Value>,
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
    let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
    encode_tiff(planes, file, big)
}

fn encode_tiff(planes: &Planes<'_>, file: std::fs::File, big: bool) -> Result<(), String> {
    use tiff::encoder::TiffEncoder;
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
        let mut image = encoder
            .new_image::<Gray32Float>(width, height)
            .map_err(|e| e.to_string())?;
        if index == 0
            && let Some(info) = planes.info
        {
            image
                .encoder()
                .write_tag(tiff::tags::Tag::ImageDescription, info.to_string().as_str())
                .map_err(|e| format!("Failed to write TIFF metadata: {e}"))?;
        }
        image
            .write_data(page.as_slice().ok_or("Non-contiguous TIFF page")?)
            .map_err(|e| format!("Failed to write TIFF page {index}: {e}"))
    })
}

fn write_attributes(
    dataset: &hdf5_metno::Dataset,
    info: &serde_json::Value,
) -> hdf5_metno::Result<()> {
    use hdf5_metno::types::VarLenUnicode;
    for (name, value) in info.as_object().ok_or("Expected BM4D settings")? {
        // HDF5 attributes store booleans as 0 or 1.
        if let Some(n) = value.as_u64().or(value.as_bool().map(u64::from)) {
            dataset
                .new_attr::<u64>()
                .create(name.as_str())?
                .write_scalar(&n)?;
        } else if let Some(n) = value.as_f64() {
            dataset
                .new_attr::<f64>()
                .create(name.as_str())?
                .write_scalar(&n)?;
        } else {
            let text = value
                .as_str()
                .ok_or("Invalid BM4D attribute")?
                .parse::<VarLenUnicode>()
                .map_err(|e| e.to_string())?;
            dataset
                .new_attr::<VarLenUnicode>()
                .create(name.as_str())?
                .write_scalar(&text)?;
        }
    }
    Ok(())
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
    if let Some(info) = planes.info {
        write_attributes(&dataset, info)
            .map_err(|e| format!("Failed to write HDF5 metadata: {e}"))?;
    }
    planes.write(|index, plane| {
        dataset
            .write_slice(plane.as_standard_layout().view(), (index, .., ..))
            .map_err(|e| format!("Failed to write HDF5 plane {index}: {e}"))
    })?;
    file.flush().map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests;
