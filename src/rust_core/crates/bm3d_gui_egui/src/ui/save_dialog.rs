use crate::ui::colors;
use eframe::egui;
use ndarray::ArrayView3;
use std::path::PathBuf;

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

/// Save progress state
#[derive(Debug, Clone, Default)]
pub enum SaveState {
    #[default]
    Idle,
    Completed {
        path: PathBuf,
    },
    Error(String),
}

/// Save dialog state and UI
pub struct SaveDialog {
    pub is_open: bool,
    pub data_type: SaveDataType,
    pub format: SaveFormat,
    pub hdf5_dataset_path: String,
    pub state: SaveState,
}

impl Default for SaveDialog {
    fn default() -> Self {
        Self::new()
    }
}

impl SaveDialog {
    pub fn new() -> Self {
        Self {
            is_open: false,
            data_type: SaveDataType::default(),
            format: SaveFormat::default(),
            hdf5_dataset_path: "/data".to_string(),
            state: SaveState::Idle,
        }
    }

    pub fn open(&mut self) {
        self.is_open = true;
        self.state = SaveState::Idle;
    }

    pub fn close(&mut self) {
        self.is_open = false;
    }

    /// Show save dialog. Returns Some(SaveRequest) if user confirms save.
    pub fn show(&mut self, ctx: &egui::Context, has_processed: bool) -> Option<SaveRequest> {
        if !self.is_open {
            return None;
        }

        let mut save_request = None;
        let mut should_close = false;

        egui::Window::new("Save Volume")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.set_min_width(300.0);

                match &self.state {
                    SaveState::Completed { path } => {
                        ui.colored_label(
                            colors::success(ui),
                            format!("✓ Saved to: {}", path.display()),
                        );
                        ui.add_space(10.0);
                        if ui.button("Close").clicked() {
                            should_close = true;
                        }
                    }
                    SaveState::Error(msg) => {
                        ui.colored_label(colors::error(ui), format!("✗ Error: {}", msg));
                        ui.label("Check that the folder exists and is writable, then save again.");
                        ui.add_space(10.0);
                        if ui.button("Close").clicked() {
                            should_close = true;
                        }
                    }
                    SaveState::Idle => {
                        // Data type selection
                        ui.horizontal(|ui| {
                            ui.label("Data:")
                                .on_hover_text("Select which data to save");
                            egui::ComboBox::from_id_salt("save_data_type")
                                .selected_text(self.data_type.name())
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut self.data_type,
                                        SaveDataType::Original,
                                        "Original",
                                    ).on_hover_text("Save the original input data");
                                    ui.add_enabled_ui(has_processed, |ui| {
                                        ui.selectable_value(
                                            &mut self.data_type,
                                            SaveDataType::Processed,
                                            "Processed",
                                        ).on_hover_text("Save the last completed result");
                                        ui.selectable_value(
                                            &mut self.data_type,
                                            SaveDataType::Difference,
                                            "Difference (Original - Processed)",
                                        ).on_hover_text("Save the difference between original and processed");
                                    });
                                });
                        });

                        // Reset to Original if no processed data
                        if !has_processed
                            && (self.data_type == SaveDataType::Processed
                                || self.data_type == SaveDataType::Difference)
                        {
                            self.data_type = SaveDataType::Original;
                        }

                        ui.add_space(5.0);

                        // Format selection
                        ui.horizontal(|ui| {
                            ui.label("Format:")
                                .on_hover_text("Select output file format");
                            egui::ComboBox::from_id_salt("save_format")
                                .selected_text(self.format.name())
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(&mut self.format, SaveFormat::Tiff, "TIFF Stack")
                                        .on_hover_text("Multi-page TIFF with 32-bit float values; large stacks are saved as BigTIFF automatically");
                                    ui.selectable_value(&mut self.format, SaveFormat::Hdf5, "HDF5")
                                        .on_hover_text("HDF5 file with single dataset");
                                });
                        });

                        // HDF5-specific options
                        if self.format == SaveFormat::Hdf5 {
                            ui.add_space(5.0);
                            ui.horizontal(|ui| {
                                ui.label("Dataset path:")
                                    .on_hover_text("Path within HDF5 file where data will be stored (e.g., /data or /entry/data)");
                                ui.text_edit_singleline(&mut self.hdf5_dataset_path);
                            });
                        }

                        ui.add_space(15.0);

                        // Action buttons
                        ui.horizontal(|ui| {
                            if ui.button("Cancel").clicked() {
                                should_close = true;
                            }

                            ui.add_space(10.0);

                            if ui.button("Save...")
                                .on_hover_text("Choose file location and save")
                                .clicked() {
                                // Open file dialog
                                let filter_name = self.format.name();
                                let filter_ext = self.format.extension();

                                if let Some(path) = rfd::FileDialog::new()
                                    .add_filter(filter_name, &[filter_ext])
                                    .set_file_name(format!("volume.{}", filter_ext))
                                    .save_file()
                                {
                                    save_request = Some(SaveRequest {
                                        path,
                                        data_type: self.data_type,
                                        format: self.format,
                                        hdf5_dataset_path: self.hdf5_dataset_path.clone(),
                                    });
                                }
                            }
                        });
                    }
                }
            });

        if should_close {
            self.close();
        }

        save_request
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

/// Save volume data to file
pub fn save_volume(data: ArrayView3<'_, f32>, request: &SaveRequest) -> Result<(), String> {
    match request.format {
        SaveFormat::Tiff => save_as_tiff(data, &request.path),
        SaveFormat::Hdf5 => save_as_hdf5(data, &request.path, &request.hdf5_dataset_path),
    }
}

fn save_as_tiff(data: ArrayView3<'_, f32>, path: &PathBuf) -> Result<(), String> {
    if should_use_bigtiff(data.dim()) {
        save_as_bigtiff(data, path)
    } else {
        save_as_classic_tiff(data, path)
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

fn save_as_classic_tiff(data: ArrayView3<'_, f32>, path: &PathBuf) -> Result<(), String> {
    use std::fs::File;
    use std::io::BufWriter;
    use tiff::encoder::TiffEncoder;

    let file = File::create(path).map_err(|e| format!("Failed to create file: {}", e))?;
    let writer = BufWriter::new(file);

    let mut encoder =
        TiffEncoder::new(writer).map_err(|e| format!("Failed to create TIFF encoder: {}", e))?;

    write_tiff_pages(data, &mut encoder)
}

fn save_as_bigtiff(data: ArrayView3<'_, f32>, path: &PathBuf) -> Result<(), String> {
    use std::fs::File;
    use std::io::BufWriter;
    use tiff::encoder::TiffEncoder;

    let file = File::create(path).map_err(|e| format!("Failed to create file: {}", e))?;
    let writer = BufWriter::new(file);

    let mut encoder = TiffEncoder::new_big(writer)
        .map_err(|e| format!("Failed to create BigTIFF encoder: {}", e))?;

    write_tiff_pages(data, &mut encoder)
}

fn write_tiff_pages<W, K>(
    data: ArrayView3<'_, f32>,
    encoder: &mut tiff::encoder::TiffEncoder<W, K>,
) -> Result<(), String>
where
    W: std::io::Write + std::io::Seek,
    K: tiff::encoder::TiffKind,
{
    use std::borrow::Cow;
    use tiff::encoder::colortype::Gray32Float;

    let (num_slices, height, width) = data.dim();
    let width = u32::try_from(width).map_err(|_| "TIFF width exceeds u32 limit".to_string())?;
    let height = u32::try_from(height).map_err(|_| "TIFF height exceeds u32 limit".to_string())?;

    for slice_idx in 0..num_slices {
        let slice = data.slice(ndarray::s![slice_idx, .., ..]);
        let slice_data: Cow<'_, [f32]> = match slice.as_slice_memory_order() {
            Some(values) => Cow::Borrowed(values),
            None => Cow::Owned(slice.iter().copied().collect()),
        };

        encoder
            .write_image::<Gray32Float>(width, height, &slice_data)
            .map_err(|e| format!("Failed to write TIFF page {}: {}", slice_idx, e))?;
    }

    Ok(())
}

fn save_as_hdf5(
    data: ArrayView3<'_, f32>,
    path: &PathBuf,
    dataset_path: &str,
) -> Result<(), String> {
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

    // Create dataset
    let builder = file.new_dataset_builder();
    builder
        .with_data(data)
        .create(dataset_path)
        .map_err(|e| format!("Failed to create dataset: {}", e))?;

    Ok(())
}

/// Compute the difference volume (original minus processed).
pub fn compute_difference(
    original: ArrayView3<'_, f32>,
    processed: ArrayView3<'_, f32>,
) -> Result<bm3d_io::MappedVolume, String> {
    let mut writer = bm3d_io::VolumeWriter::new().map_err(|e| e.to_string())?;
    for (a, b) in original.outer_iter().zip(processed.outer_iter()) {
        let plane = &a - &b;
        writer
            .append(plane.as_slice().ok_or("Non-contiguous difference plane")?)
            .map_err(|e| e.to_string())?;
    }
    writer.finish(original.dim()).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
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
        let safe_pixels =
            (CLASSIC_TIFF_MAX_SAFE_BYTES / TIFF_GRAY32_FLOAT_BYTES_PER_PIXEL) as usize;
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

        save_as_bigtiff(data.view(), &path).unwrap();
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

        save_as_hdf5(data.view(), &path, "/exchange/data").unwrap();
        let loaded = crate::data::load_hdf5_dataset(&path, "/exchange/data").unwrap();

        assert_eq!(loaded.raw_data(), data.view());
    }
}
