use bm3d_io::VolumeWriter;
use ndarray::Array3;
use std::fs::{self, File};
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, channel};
use tiff::ColorType;
use tiff::decoder::{Decoder, DecodingResult};

use super::{Detector, FileId, Volume3D, open_hdf5};

/// Extract numeric chunks from a string for natural sorting.
/// Returns a vector of (is_numeric, value) pairs where value is either
/// the numeric value or the lowercase string chunk.
fn natural_sort_key(s: &str) -> Vec<(bool, i64, String)> {
    let mut result = Vec::new();
    let mut current_chunk = String::new();
    let mut is_numeric = false;

    for c in s.chars() {
        let c_is_digit = c.is_ascii_digit();
        if current_chunk.is_empty() {
            is_numeric = c_is_digit;
            current_chunk.push(c);
        } else if c_is_digit == is_numeric {
            current_chunk.push(c);
        } else {
            // Transition between numeric and non-numeric
            if is_numeric {
                let num: i64 = current_chunk.parse().unwrap_or(0);
                result.push((true, num, String::new()));
            } else {
                result.push((false, 0, current_chunk.to_lowercase()));
            }
            current_chunk = c.to_string();
            is_numeric = c_is_digit;
        }
    }

    if !current_chunk.is_empty() {
        if is_numeric {
            let num: i64 = current_chunk.parse().unwrap_or(0);
            result.push((true, num, String::new()));
        } else {
            result.push((false, 0, current_chunk.to_lowercase()));
        }
    }

    result
}

/// Compare two strings using natural sort order.
/// Numbers are compared numerically, text is compared lexicographically.
fn natural_compare(a: &str, b: &str) -> std::cmp::Ordering {
    let key_a = natural_sort_key(a);
    let key_b = natural_sort_key(b);

    for (chunk_a, chunk_b) in key_a.iter().zip(key_b.iter()) {
        let ord = match (chunk_a.0, chunk_b.0) {
            (true, true) => chunk_a.1.cmp(&chunk_b.1),
            (false, false) => chunk_a.2.cmp(&chunk_b.2),
            (true, false) => std::cmp::Ordering::Less, // Numbers before text
            (false, true) => std::cmp::Ordering::Greater,
        };
        if ord != std::cmp::Ordering::Equal {
            return ord;
        }
    }

    key_a.len().cmp(&key_b.len())
}

#[derive(Debug)]
pub enum DataLoadError {
    IoError(String),
    Hdf5Error(String),
    TiffError(String),
    InvalidDimensions(String),
    UnsupportedDataType(String),
}

impl From<std::io::Error> for DataLoadError {
    fn from(err: std::io::Error) -> Self {
        Self::IoError(format!("Temporary volume storage: {err}"))
    }
}

impl std::fmt::Display for DataLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::IoError(s) => write!(f, "IO error: {}", s),
            Self::Hdf5Error(s) => write!(f, "HDF5 error: {}", s),
            Self::TiffError(s) => write!(f, "TIFF error: {}", s),
            Self::InvalidDimensions(s) => write!(f, "Invalid dimensions: {}", s),
            Self::UnsupportedDataType(s) => write!(f, "Unsupported data type: {}", s),
        }
    }
}

/// Load a 3D dataset from an HDF5 file.
#[cfg(test)]
pub fn load_hdf5_dataset(path: &Path, dataset_path: &str) -> Result<Volume3D, DataLoadError> {
    let file = open_hdf5(path).map_err(|e| DataLoadError::Hdf5Error(e.to_string()))?;

    let dataset = file
        .dataset(dataset_path)
        .map_err(|e| DataLoadError::Hdf5Error(e.to_string()))?;

    let shape = dataset.shape();
    if shape.len() != 3 {
        return Err(DataLoadError::InvalidDimensions(format!(
            "Expected 3D dataset, got {}D with shape {:?}",
            shape.len(),
            shape
        )));
    }

    // Try to read as various types and convert to f32
    if let Ok(arr) = dataset.read::<f32, ndarray::Ix3>() {
        return Ok(Volume3D::from_input(arr));
    }
    if let Ok(arr) = dataset.read::<f64, ndarray::Ix3>() {
        return Ok(Volume3D::from_input(arr.mapv(|v| v as f32)));
    }
    if let Ok(arr) = dataset.read::<u16, ndarray::Ix3>() {
        return Ok(Volume3D::from_input(arr.mapv(|v| v as f32)));
    }
    if let Ok(arr) = dataset.read::<i16, ndarray::Ix3>() {
        return Ok(Volume3D::from_input(arr.mapv(|v| v as f32)));
    }
    if let Ok(arr) = dataset.read::<u32, ndarray::Ix3>() {
        return Ok(Volume3D::from_input(arr.mapv(|v| v as f32)));
    }
    if let Ok(arr) = dataset.read::<i32, ndarray::Ix3>() {
        return Ok(Volume3D::from_input(arr.mapv(|v| v as f32)));
    }
    if let Ok(arr) = dataset.read::<u8, ndarray::Ix3>() {
        return Ok(Volume3D::from_input(arr.mapv(|v| v as f32)));
    }
    Err(DataLoadError::UnsupportedDataType(
        "Could not read dataset as f32, f64, u16, i16, u32, i32, or u8".to_string(),
    ))
}

fn read_hdf5_slab(
    reader: &hdf5_metno::Reader<'_>,
    planes: std::ops::Range<usize>,
) -> hdf5_metno::Result<Array3<f32>> {
    let region = ndarray::s![planes, .., ..];
    reader.read_slice(region).or_else(|_| {
        reader
            .read_slice::<f64, _, ndarray::Ix3>(region)
            .map(|a| a.mapv(|v| v as f32))
    })
}

/// Load a 3D HDF5 dataset in blocks and count completed planes.
///
/// Blocks align to chunk depth when the decoded block fits in 64 MiB.
/// Each read holds at least one plane.
fn load_hdf5_dataset_with_progress(
    path: &Path,
    dataset_path: &str,
    done: &AtomicUsize,
    total: &AtomicUsize,
    cancel: &AtomicBool,
) -> Result<Volume3D, DataLoadError> {
    let source = File::open(path)?;
    let id = FileId::read(&source)?;
    let file = open_hdf5(path).map_err(|e| DataLoadError::Hdf5Error(e.to_string()))?;
    if FileId::read(&File::open(path)?)? != id {
        return Err(DataLoadError::IoError(
            "Input changed while opening HDF5 data.".into(),
        ));
    }
    let dataset = file
        .dataset(dataset_path)
        .map_err(|e| DataLoadError::Hdf5Error(e.to_string()))?;
    let shape = dataset.shape();
    let [n, h, w] = shape.as_slice() else {
        return Err(DataLoadError::InvalidDimensions(format!(
            "Expected 3D dataset, got {}D with shape {:?}",
            shape.len(),
            shape
        )));
    };
    let sources = super::hdf5_sources::Sources::collect(path, id, &file, dataset_path, &dataset);
    let (n, h, w) = (*n, *h, *w);
    total.store(n, Ordering::Relaxed);

    // Smallest multiple of the chunk depth that is at least 32 slices.
    let chunk_depth = dataset
        .chunk()
        .and_then(|c| c.first().copied())
        .unwrap_or(1)
        .max(1);
    let block = chunk_depth * 32usize.div_ceil(chunk_depth);

    let block = block.min((64 * 1024 * 1024 / 4 / h.max(1) / w.max(1)).max(1));
    let mut data = VolumeWriter::new()?;
    let reader = dataset.as_reader();
    let mut i0 = 0usize;
    while i0 < n {
        check_cancel(cancel)?;
        let i1 = (i0 + block).min(n);
        let slab =
            read_hdf5_slab(&reader, i0..i1).map_err(|e| DataLoadError::Hdf5Error(e.to_string()))?;
        data.append(
            slab.as_slice()
                .ok_or_else(|| DataLoadError::InvalidDimensions("Non-contiguous slab".into()))?,
        )?;
        done.fetch_add(i1 - i0, Ordering::Relaxed);
        i0 = i1;
    }
    let mut volume = Volume3D::from_input(data.finish((n, h, w))?);
    sources.attach(&mut volume);
    Ok(volume)
}

/// Paths of every 3-D dataset in the file, in tree order — used to auto-load
/// a file that contains exactly one candidate.
pub fn find_3d_datasets(entries: &[Hdf5Entry]) -> Vec<String> {
    let mut paths = Vec::new();
    for entry in entries {
        match entry {
            Hdf5Entry::Group { children, .. } => paths.extend(find_3d_datasets(children)),
            Hdf5Entry::Dataset { path, shape, .. } => {
                if shape.len() == 3 {
                    paths.push(path.clone());
                }
            }
        }
    }
    paths
}

/// What a [`LoadingJob`] is reading.
enum LoadSource {
    Hdf5 { path: PathBuf, dataset: String },
    TiffStack(PathBuf),
    TiffSequence(PathBuf),
}

/// A volume load running on a background thread, so the UI can show a
/// progress bar. `progress()` is (slices done, total);
/// total stays 0 while unknown (TIFF page counts).
pub struct LoadingJob {
    rx: Receiver<Result<Volume3D, DataLoadError>>,
    cancel: Arc<AtomicBool>,
    done: Arc<AtomicUsize>,
    total: Arc<AtomicUsize>,
    /// The file (or folder) being loaded, shown next to the bar and kept
    /// as the app's `file_path` once loaded.
    pub source: PathBuf,
}

fn check_cancel(cancel: &AtomicBool) -> Result<(), DataLoadError> {
    if cancel.load(Ordering::Relaxed) {
        Err(DataLoadError::IoError("Load cancelled.".into()))
    } else {
        Ok(())
    }
}

impl LoadingJob {
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
    pub fn start_hdf5(path: PathBuf, dataset: String) -> Self {
        Self::start(LoadSource::Hdf5 { path, dataset }, Detector::AsIs)
    }

    pub fn start_tiff_stack(path: PathBuf, detector: Detector) -> Self {
        Self::start(LoadSource::TiffStack(path), detector)
    }

    pub fn start_tiff_sequence(folder: PathBuf, detector: Detector) -> Self {
        Self::start(LoadSource::TiffSequence(folder), detector)
    }

    fn start(source: LoadSource, detector: Detector) -> Self {
        let done = Arc::new(AtomicUsize::new(0));
        let total = Arc::new(AtomicUsize::new(0));
        let (tx, rx) = channel();
        let source_path = match &source {
            LoadSource::Hdf5 { path, .. } => path.clone(),
            LoadSource::TiffStack(path) => path.clone(),
            LoadSource::TiffSequence(folder) => folder.clone(),
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let thread_cancel = cancel.clone();
        let thread_done = Arc::clone(&done);
        let thread_total = Arc::clone(&total);
        std::thread::spawn(move || {
            let result = match &source {
                LoadSource::Hdf5 { path, dataset } => load_hdf5_dataset_with_progress(
                    path,
                    dataset,
                    &thread_done,
                    &thread_total,
                    &thread_cancel,
                ),
                LoadSource::TiffStack(path) => {
                    load_tiff_stack_with_progress(path, &thread_done, &thread_cancel, detector)
                }
                LoadSource::TiffSequence(folder) => load_tiff_sequence(
                    folder,
                    &thread_done,
                    &thread_total,
                    &thread_cancel,
                    detector,
                ),
            };
            let _ = tx.send(result.map(|mut volume| {
                if let LoadSource::TiffStack(path) = source {
                    volume.inputs = Arc::from([path]);
                }
                volume
            }));
        });
        Self {
            rx,
            cancel,
            done,
            total,
            source: source_path,
        }
    }

    pub fn progress(&self) -> (usize, usize) {
        (
            self.done.load(Ordering::Relaxed),
            self.total.load(Ordering::Relaxed),
        )
    }

    pub fn poll(&mut self) -> Option<Result<Volume3D, DataLoadError>> {
        match self.rx.try_recv() {
            Ok(result) => Some(result),
            Err(std::sync::mpsc::TryRecvError::Empty) => None,
            Err(_) => Some(Err(DataLoadError::IoError("Loading thread stopped".into()))),
        }
    }
}

/// Load a multi-page TIFF as a 3D volume.
/// Shape will be [num_pages, height, width].
#[cfg(test)]
pub fn load_tiff_stack(path: &Path) -> Result<Volume3D, DataLoadError> {
    load_tiff_stack_with_progress(
        path,
        &AtomicUsize::new(0),
        &AtomicBool::new(false),
        Detector::AsIs,
    )
}

fn open_tiff(path: &Path) -> Result<(File, FileId), DataLoadError> {
    let error = |err| DataLoadError::IoError(format!("Cannot open {}: {err}", path.display()));
    let file = File::open(path).map_err(error)?;
    let id = FileId::read(&file).map_err(error)?;
    Ok((file, id))
}

fn load_tiff_stack_with_progress(
    path: &Path,
    done: &AtomicUsize,
    cancel: &AtomicBool,
    detector: Detector,
) -> Result<Volume3D, DataLoadError> {
    let (file, id) = open_tiff(path)?;
    let reader = BufReader::new(file);
    let mut decoder = Decoder::new(reader).map_err(|e| DataLoadError::TiffError(e.to_string()))?;

    let mut pages = VolumeWriter::new()?;
    let mut num_pages = 0;
    let mut width = 0usize;
    let mut height = 0usize;

    loop {
        check_cancel(cancel)?;
        let (w, h) = decoder
            .dimensions()
            .map_err(|e| DataLoadError::TiffError(e.to_string()))?;
        let color_type = decoder
            .colortype()
            .map_err(|e| DataLoadError::TiffError(e.to_string()))?;

        // Only support grayscale
        if !matches!(
            color_type,
            ColorType::Gray(8) | ColorType::Gray(16) | ColorType::Gray(32)
        ) {
            return Err(DataLoadError::UnsupportedDataType(format!(
                "Unsupported TIFF color type: {:?}. Only grayscale supported.",
                color_type
            )));
        }

        if num_pages == 0 {
            width = w as usize;
            height = h as usize;
        } else if w as usize != width || h as usize != height {
            return Err(DataLoadError::InvalidDimensions(format!(
                "TIFF pages have inconsistent dimensions: expected {}x{}, got {}x{}",
                width, height, w, h
            )));
        }

        let image_data = decoder
            .read_image()
            .map_err(|e| DataLoadError::TiffError(e.to_string()))?;

        let page_f32: Vec<f32> = match image_data {
            DecodingResult::U8(data) => data.into_iter().map(|v| v as f32).collect(),
            DecodingResult::U16(data) => data.into_iter().map(|v| v as f32).collect(),
            DecodingResult::U32(data) => data.into_iter().map(|v| v as f32).collect(),
            DecodingResult::U64(data) => data.into_iter().map(|v| v as f32).collect(),
            DecodingResult::I8(data) => data.into_iter().map(|v| v as f32).collect(),
            DecodingResult::I16(data) => data.into_iter().map(|v| v as f32).collect(),
            DecodingResult::I32(data) => data.into_iter().map(|v| v as f32).collect(),
            DecodingResult::I64(data) => data.into_iter().map(|v| v as f32).collect(),
            DecodingResult::F16(data) => data.into_iter().map(f32::from).collect(),
            DecodingResult::F32(data) => data,
            DecodingResult::F64(data) => data.into_iter().map(|v| v as f32).collect(),
        };

        detector.append(&mut pages, &page_f32, height, width)?;
        num_pages += 1;
        done.store(num_pages, Ordering::Relaxed);

        // Try to move to next page
        if decoder.more_images() {
            decoder
                .next_image()
                .map_err(|e| DataLoadError::TiffError(e.to_string()))?;
        } else {
            break;
        }
    }

    let mut volume = Volume3D::from_input(pages.finish(detector.shape(num_pages, height, width))?);
    volume.input_ids = Arc::from([id]);
    volume.detector = detector;
    Ok(volume)
}

/// Load a sequence of TIFF files from a folder as a 3D volume.
/// Files are sorted using natural sort order (img_1, img_2, img_10).
/// Only .tif and .tiff files are included; other files are silently ignored.
/// Shape is [num_files, height, width] after detector orientation.
fn load_tiff_sequence(
    folder: &Path,
    done: &AtomicUsize,
    total: &AtomicUsize,
    cancel: &AtomicBool,
    detector: Detector,
) -> Result<Volume3D, DataLoadError> {
    let mut tiff_paths = Vec::new();
    let folder_error =
        |err| DataLoadError::IoError(format!("Cannot read {}: {err}", folder.display()));
    for entry in fs::read_dir(folder).map_err(folder_error)? {
        check_cancel(cancel)?;
        let path = entry.map_err(folder_error)?.path();
        if crate::is_tiff(&path)
            && path
                .metadata()
                .map_err(|err| {
                    DataLoadError::IoError(format!("Cannot inspect {}: {err}", path.display()))
                })?
                .is_file()
        {
            tiff_paths.push(path);
        }
    }

    if tiff_paths.is_empty() {
        return Err(DataLoadError::TiffError(
            "No TIFF files found in folder".to_string(),
        ));
    }

    // Sort using natural sort order
    tiff_paths.sort_by(|a, b| {
        let name_a = a.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let name_b = b.file_name().and_then(|n| n.to_str()).unwrap_or("");
        natural_compare(name_a, name_b).then_with(|| a.cmp(b))
    });

    // Load each TIFF file
    let mut images = VolumeWriter::new()?;
    total.store(tiff_paths.len(), Ordering::Relaxed);
    let mut width = 0usize;
    let mut height = 0usize;

    let mut ids = Vec::with_capacity(tiff_paths.len());
    for (idx, path) in tiff_paths.iter().enumerate() {
        check_cancel(cancel)?;
        let (file, id) = open_tiff(path)?;
        ids.push(id);
        let reader = BufReader::new(file);
        let mut decoder = Decoder::new(reader).map_err(|e| {
            DataLoadError::TiffError(format!("Failed to decode {:?}: {}", path.file_name(), e))
        })?;

        let (w, h) = decoder.dimensions().map_err(|e| {
            DataLoadError::TiffError(format!(
                "Failed to get dimensions of {:?}: {}",
                path.file_name(),
                e
            ))
        })?;

        let color_type = decoder.colortype().map_err(|e| {
            DataLoadError::TiffError(format!(
                "Failed to get color type of {:?}: {}",
                path.file_name(),
                e
            ))
        })?;

        // Only support grayscale
        if !matches!(
            color_type,
            ColorType::Gray(8) | ColorType::Gray(16) | ColorType::Gray(32)
        ) {
            return Err(DataLoadError::UnsupportedDataType(format!(
                "Unsupported TIFF color type in {:?}: {:?}. Only grayscale supported.",
                path.file_name(),
                color_type
            )));
        }

        // Check dimensions consistency
        if idx == 0 {
            width = w as usize;
            height = h as usize;
        } else if w as usize != width || h as usize != height {
            return Err(DataLoadError::InvalidDimensions(format!(
                "TIFF {:?} has dimensions {}x{}, expected {}x{} (based on first file)",
                path.file_name(),
                w,
                h,
                width,
                height
            )));
        }

        let image_data = decoder.read_image().map_err(|e| {
            DataLoadError::TiffError(format!("Failed to read {:?}: {}", path.file_name(), e))
        })?;

        let image_f32: Vec<f32> = match image_data {
            DecodingResult::U8(data) => data.into_iter().map(|v| v as f32).collect(),
            DecodingResult::U16(data) => data.into_iter().map(|v| v as f32).collect(),
            DecodingResult::U32(data) => data.into_iter().map(|v| v as f32).collect(),
            DecodingResult::U64(data) => data.into_iter().map(|v| v as f32).collect(),
            DecodingResult::I8(data) => data.into_iter().map(|v| v as f32).collect(),
            DecodingResult::I16(data) => data.into_iter().map(|v| v as f32).collect(),
            DecodingResult::I32(data) => data.into_iter().map(|v| v as f32).collect(),
            DecodingResult::I64(data) => data.into_iter().map(|v| v as f32).collect(),
            DecodingResult::F16(data) => data.into_iter().map(f32::from).collect(),
            DecodingResult::F32(data) => data,
            DecodingResult::F64(data) => data.into_iter().map(|v| v as f32).collect(),
        };

        detector.append(&mut images, &image_f32, height, width)?;
        done.store(idx + 1, Ordering::Relaxed);
    }

    let mut volume =
        Volume3D::from_input(images.finish(detector.shape(tiff_paths.len(), height, width))?);
    volume.detector = detector;
    volume.sequence = true;
    volume.input_ids = ids.into();
    volume.inputs = tiff_paths.into();
    Ok(volume)
}

/// Information about an HDF5 entry for tree display.
#[derive(Debug, Clone)]
pub enum Hdf5Entry {
    Group {
        name: String,
        path: String,
        children: Vec<Hdf5Entry>,
    },
    Dataset {
        name: String,
        path: String,
        shape: Vec<usize>,
        dtype: String,
    },
}

/// Build a tree structure of an HDF5 file.
pub fn build_hdf5_tree(path: &Path) -> Result<Vec<Hdf5Entry>, DataLoadError> {
    let file = open_hdf5(path).map_err(|e| DataLoadError::Hdf5Error(e.to_string()))?;
    build_group_tree(&file, "/")
}

fn build_group_tree(
    group: &hdf5_metno::Group,
    prefix: &str,
) -> Result<Vec<Hdf5Entry>, DataLoadError> {
    let member_names = group
        .member_names()
        .map_err(|e| DataLoadError::Hdf5Error(e.to_string()))?;

    let mut entries = Vec::new();

    for name in member_names {
        let full_path = if prefix == "/" {
            format!("/{}", name)
        } else {
            format!("{}/{}", prefix, name)
        };

        if let Ok(subgroup) = group.group(&name) {
            let children = build_group_tree(&subgroup, &full_path)?;
            entries.push(Hdf5Entry::Group {
                name: name.clone(),
                path: full_path,
                children,
            });
        } else if let Ok(dataset) = group.dataset(&name) {
            let shape: Vec<usize> = dataset.shape().to_vec();
            let dtype = dataset
                .dtype()
                .and_then(|d| d.to_descriptor())
                .map(|d| d.to_string())
                .unwrap_or_else(|_| "unknown type".to_string());
            entries.push(Hdf5Entry::Dataset {
                name: name.clone(),
                path: full_path,
                shape,
                dtype,
            });
        }
    }

    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hdf5_metno::File as H5File;

    #[test]
    fn test_natural_sort_simple() {
        let mut files = vec!["img_2.tif", "img_10.tif", "img_1.tif"];
        files.sort_by(|a, b| natural_compare(a, b));
        assert_eq!(files, vec!["img_1.tif", "img_2.tif", "img_10.tif"]);
    }

    #[test]
    fn test_natural_sort_complex() {
        let mut files = vec![
            "img_1.tif",
            "img_10.tif",
            "img_11.tif",
            "img_2.tif",
            "img_20.tif",
            "img_3.tif",
        ];
        files.sort_by(|a, b| natural_compare(a, b));
        assert_eq!(
            files,
            vec![
                "img_1.tif",
                "img_2.tif",
                "img_3.tif",
                "img_10.tif",
                "img_11.tif",
                "img_20.tif"
            ]
        );
    }

    #[test]
    fn test_natural_sort_zero_padded() {
        let mut files = vec!["slice_0010.tif", "slice_0001.tif", "slice_0002.tif"];
        files.sort_by(|a, b| natural_compare(a, b));
        assert_eq!(
            files,
            vec!["slice_0001.tif", "slice_0002.tif", "slice_0010.tif"]
        );
    }

    #[test]
    fn test_natural_sort_mixed_case() {
        let mut files = vec!["IMG_2.tif", "img_1.tif", "Img_10.tif"];
        files.sort_by(|a, b| natural_compare(a, b));
        assert_eq!(files, vec!["img_1.tif", "IMG_2.tif", "Img_10.tif"]);
    }

    #[test]
    fn hdf5_slab_falls_back_to_f64_and_rejects_strings() {
        let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let file = H5File::create(dir.path().join("types.h5")).unwrap();
        let values = ndarray::array![[[1.0_f64, 2.0]], [[-3.5, 4.25]]];
        let doubles = file
            .new_dataset_builder()
            .with_data(&values)
            .create("values")
            .unwrap();
        // HDF5 can otherwise convert doubles during the first read.
        let reader = doubles.as_reader().no_convert();
        let slab = read_hdf5_slab(&reader, 1..2).unwrap();
        assert_eq!(slab, ndarray::array![[[-3.5_f32, 4.25]]]);

        let strings = file
            .new_dataset::<hdf5_metno::types::FixedAscii<8>>()
            .shape((1, 1, 1))
            .create("labels")
            .unwrap();
        assert!(read_hdf5_slab(&strings.as_reader(), 0..1).is_err());
    }

    #[test]
    fn enum_wider_than_eight_bytes_is_listed_as_unknown() {
        use hdf5_metno_sys::{h5d::*, h5p::H5P_DEFAULT, h5s::*, h5t::*};
        let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("wide.h5");
        let file = H5File::create(&path).unwrap();
        // SAFETY: Each identifier is checked before use, and the member value has 16 bytes.
        hdf5_metno::sync::sync(|| unsafe {
            let base = H5Tcopy(*H5T_STD_I32LE);
            assert!(base >= 0 && H5Tset_size(base, 16) >= 0);
            assert!(H5Tset_precision(base, 128) >= 0);
            let wide = H5Tenum_create(base);
            let member = [1_u8; 16];
            assert!(wide >= 0 && H5Tget_size(wide) == 16);
            assert!(H5Tenum_insert(wide, c"one".as_ptr(), member.as_ptr().cast()) >= 0);
            let space = H5Screate_simple(3, [1, 1, 1].as_ptr(), std::ptr::null());
            assert!(space >= 0);
            let (name, plist) = (c"wide".as_ptr(), H5P_DEFAULT);
            let dataset = H5Dcreate2(file.id(), name, wide, space, plist, plist, plist);
            assert!(dataset >= 0);
            H5Dclose(dataset);
            H5Sclose(space);
            H5Tclose(wide);
            H5Tclose(base);
        });
        drop(file);

        let entries = build_hdf5_tree(&path).unwrap();
        let [Hdf5Entry::Dataset { shape, dtype, .. }] = entries.as_slice() else {
            panic!("expected one dataset");
        };
        assert_eq!(shape, &[1, 1, 1]);
        assert_eq!(dtype, "unknown type");
        let (done, total) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let cancel = AtomicBool::new(false);
        let result = load_hdf5_dataset_with_progress(&path, "/wide", &done, &total, &cancel);
        let error = result.err().unwrap().to_string();
        assert!(
            error.contains("Invalid size of integer datatype"),
            "{error}"
        );
        assert_eq!(total.load(Ordering::Relaxed), 1);
        assert_eq!(done.load(Ordering::Relaxed), 0);
    }

    /// The block-wise progress loader must return exactly what the
    /// whole-array reader returns — including when the slice count is not a
    /// multiple of the block — and count every slice into the progress
    /// counter. Uses a gzip-chunked dataset whose chunks span several
    /// slices, the layout the blocks are aligned to.
    #[test]
    fn progress_loader_matches_bulk_reader_on_chunked_file() {
        let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
        let dir =
            std::env::temp_dir().join(format!("bm3d_loader_block_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("chunked.h5");
        let _ = std::fs::remove_file(&path);

        let (n, h, w) = (71usize, 6usize, 5usize); // 71 = 3*19 + 14: partial tail block
        let data: Vec<f32> = (0..n * h * w).map(|v| v as f32 * 0.25).collect();
        let arr = Array3::from_shape_vec((n, h, w), data).unwrap();
        {
            let file = H5File::create(&path).unwrap();
            file.new_dataset::<f32>()
                .shape((n, h, w))
                .chunk((19, h, w))
                .deflate(4)
                .create("vol")
                .unwrap()
                .write(&arr)
                .unwrap();
        }

        let done = AtomicUsize::new(0);
        let total = AtomicUsize::new(0);
        let via_blocks =
            load_hdf5_dataset_with_progress(&path, "vol", &done, &total, &AtomicBool::new(false))
                .unwrap();
        let via_bulk = load_hdf5_dataset(&path, "vol").unwrap();

        assert_eq!(total.load(Ordering::Relaxed), n);
        assert_eq!(done.load(Ordering::Relaxed), n);
        assert_eq!(via_blocks.raw_data(), via_bulk.raw_data());
        assert_eq!(via_blocks.raw_data(), arr.view());

        let _ = std::fs::remove_file(&path);
    }
}
