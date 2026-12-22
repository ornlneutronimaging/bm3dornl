// Windows: build a GUI-subsystem exe, so double-clicking it opens no console window.
#![cfg_attr(windows, windows_subsystem = "windows")]

#[cfg(test)]
mod app_tests;
mod batch;
mod data;
mod diagnostics;
mod export;
mod processing;
mod region;
mod settings;
mod ui;

// A subprocess can inherit another test's HDF5 file lock across exec.
#[cfg(test)]
static HDF5_OR_SPAWN: std::sync::Mutex<()> = std::sync::Mutex::new(());

use data::{Detector, LoadingJob, Volume3D, build_hdf5_tree, find_3d_datasets};
use eframe::egui;
use export::{SaveDataType, SaveFormat, SaveRequest};
use processing::{ProcessingManager, ProcessingState};
use std::path::PathBuf;
use ui::{
    AxisMappingWidget, Bm3dParameters, ColormapSelector, CompareView, CompareViewHistogram,
    ErrorNotice, Hdf5TreeBrowser, SaveDialog, SingleViewHistogram, SliceViewer, Windows, colors,
};

/// Load application icon from embedded PNG (256x256)
fn load_icon() -> Option<egui::IconData> {
    let icon_bytes = include_bytes!("../../../../../resources/bm3dornl_icon_256.png");
    let image = image::load_from_memory(icon_bytes).ok()?.into_rgba8();
    let (width, height) = image.dimensions();
    Some(egui::IconData {
        rgba: image.into_raw(),
        width,
        height,
    })
}

const USAGE: &str = "\
bm3dornl-gui — BM3D and BM4D volume denoising and ring removal

USAGE:
  bm3dornl-gui [OPTIONS] [FILE]
  bm3dornl-gui --batch settings.toml --output DIR [--dataset PATH] [--use-region] [--dry-run] INPUT...

ARGS:
  FILE  Volume to open on startup: an HDF5 file (.h5/.hdf5/.nxs), a
        multi-page TIFF stack (.tif/.tiff) or a TIFF sequence folder.
        An HDF5 file containing exactly one 3D dataset is loaded directly
        (with a progress bar); otherwise the dataset browser opens.

OPTIONS:
  -d, --dataset <PATH>       HDF5 dataset to load from FILE (e.g.
                             /projections), skipping the dataset browser
  --called-from-app <FILE>   Launched by another application: adds a
                             \"Return data to main application\" button that
                             writes the processed volume to FILE (HDF5,
                             dataset /data) and closes the tool. Use a regular
                             file path. Symbolic links are rejected.
  --detector <NAME>          Orient TIFF pages for timepix, ccd, qhy or as-is
                             (default). HDF5 inputs retain their stored axes.
  --batch <FILE>             Run without a window using TOML settings
  --output <DIR>             Write new processed files here
  --dry-run                  Check inputs and list outputs without filtering
  --use-region               Save only the filtered test box
  -h, --help                 Show this help
";

const OPEN_SHORTCUT: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::COMMAND, egui::Key::O);
const SAVE_SHORTCUT: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::COMMAND, egui::Key::S);
const PROCESS_SHORTCUT: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::COMMAND, egui::Key::Enter);
const CANCEL_SHORTCUT: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::NONE, egui::Key::Escape);

#[derive(Default, Debug)]
struct Options {
    file: Option<PathBuf>,
    dataset: Option<String>,
    return_path: Option<PathBuf>,
    detector: Detector,
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Options, String> {
    let mut options = Options::default();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                attach_parent_console(Stream::Stdout);
                print!("{USAGE}");
                std::process::exit(0);
            }
            "-d" | "--dataset" => match args.next() {
                Some(path) => options.dataset = Some(path),
                None => return Err("--dataset requires a dataset path".into()),
            },
            "--called-from-app" => match args.next() {
                Some(path) => options.return_path = Some(PathBuf::from(path)),
                None => return Err("--called-from-app requires an output file path".into()),
            },
            "--detector" => options.detector = Detector::parse(&args.next().unwrap_or_default())?,
            _ if arg.starts_with("--detector=") => {
                options.detector = Detector::parse(&arg["--detector=".len()..])?
            }
            _ if arg.starts_with('-') => return Err(format!("unknown option {arg}")),
            _ => options.file = Some(PathBuf::from(arg)),
        }
    }
    Ok(options)
}

/// Print an argument error and the usage text to stderr, then exit with code 2.
fn usage_error(message: &str) -> ! {
    diagnostics::error("Invalid command-line arguments.");
    attach_parent_console(Stream::Stderr);
    use std::io::Write;
    let _ = writeln!(std::io::stderr(), "{message}\n\n{USAGE}");
    std::process::exit(2);
}

/// The standard stream about to be written.
#[derive(Clone, Copy)]
enum Stream {
    Stdout,
    Stderr,
}

/// Windows: a GUI-subsystem exe starts without a console. Attach to the terminal
/// that started it so `--help` and argument errors print there. This runs only
/// right before the process prints and exits, so a running GUI is never attached:
/// closing that terminal or pressing Ctrl+C in it does not end the GUI. A stream
/// the caller already set (a pipe or a file) is left alone.
#[cfg(windows)]
fn attach_parent_console(stream: Stream) {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Console::{
        ATTACH_PARENT_PROCESS, AttachConsole, GetStdHandle, STD_ERROR_HANDLE, STD_OUTPUT_HANDLE,
    };
    let id = match stream {
        Stream::Stdout => STD_OUTPUT_HANDLE,
        Stream::Stderr => STD_ERROR_HANDLE,
    };
    // SAFETY: Win32 calls with constant arguments and no pointers passed in.
    unsafe {
        let handle = GetStdHandle(id);
        if handle.is_null() || handle == INVALID_HANDLE_VALUE {
            AttachConsole(ATTACH_PARENT_PROCESS);
        }
    }
}

#[cfg(not(windows))]
fn attach_parent_console(_stream: Stream) {}

fn is_tiff(path: &std::path::Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("tif") || e.eq_ignore_ascii_case("tiff"))
}

/// Warn under a result with slices that the data-unit sigma did not suit.
pub(crate) fn unchanged_slices_note(result: &Volume3D) -> Option<String> {
    let count = result.unchanged_slices;
    let (noun, their) = if count == 1 {
        ("slice", "its")
    } else {
        ("slices", "their")
    };
    (count > 0).then(|| {
        format!("{count} {noun} left unchanged: {their} gray range is under 2 or at least 1,000,000 times sigma.")
    })
}

/// Warn under a result whose requested rounding estimate was not applied.
pub(crate) fn rounding_fallback_note(ui: &mut egui::Ui, info: &serde_json::Value) {
    if let Some(reason) = info["rounding_fallback"].as_str() {
        ui.colored_label(
            ui::colors::warning(ui),
            format!("⚠ Rounded integer data not applied: {reason}"),
        );
    }
}

fn main() -> eframe::Result<()> {
    diagnostics::install();
    if std::env::args_os().skip(1).any(|arg| arg == "--batch") {
        let status = batch::main(std::env::args_os().skip(1));
        match status {
            0 => diagnostics::info(format_args!("Batch completed")),
            130 => diagnostics::info(format_args!("Batch interrupted")),
            _ => diagnostics::error("Batch failed."),
        }
        std::process::exit(status);
    }
    let Options {
        file: startup_file,
        dataset: startup_dataset,
        return_path,
        detector,
    } = parse_args(std::env::args().skip(1)).unwrap_or_else(|err| usage_error(&err));
    // Writes log records to stderr only when RUST_LOG asks for them.
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("off")).init();
    let mut viewport = egui::ViewportBuilder::default().with_inner_size([1400.0, 900.0]);

    // Set application icon if available
    if let Some(icon) = load_icon() {
        viewport = viewport.with_icon(std::sync::Arc::new(icon));
    }

    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };
    eframe::run_native(
        "bm3dornl - BM3D and BM4D Denoising and Ring Removal",
        options,
        Box::new(move |_cc| {
            let mut app = App {
                return_path,
                detector,
                ..Default::default()
            };
            if let Some(file) = startup_file {
                app.open_startup_file(file, startup_dataset);
            }
            Ok(Box::new(app))
        }),
    )
    .inspect_err(|_| diagnostics::error("GUI startup or event loop failed."))
}

/// Which volume to display in single view mode
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum ViewMode {
    #[default]
    Original,
    Processed,
}

/// Display mode: single image or side-by-side comparison
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum DisplayMode {
    #[default]
    Single,
    Compare,
}

struct App {
    settings_job: Option<settings::SettingsJob>,
    pending_settings: bool,
    region: Option<region::RegionDialog>,
    pending_region: bool,
    last_region: Option<data::Bounds>,
    projections: Option<[egui::TextureHandle; 3]>,
    detector: Detector,
    // Data state
    volume: Option<Volume3D>,
    processed_volume: Option<Volume3D>,
    file_path: Option<PathBuf>,

    // HDF5 browsing state
    hdf5_tree: Option<Hdf5TreeBrowser>,
    pending_hdf5_path: Option<PathBuf>,

    // UI components
    axis_mapping_widget: Option<AxisMappingWidget>,
    slice_viewer: SliceViewer,
    compare_view: CompareView,
    colormap_selector: ColormapSelector,
    windows: Windows,

    // Histogram overlays
    single_histogram: SingleViewHistogram,
    compare_histogram: CompareViewHistogram,

    // Processing
    bm3d_params: Bm3dParameters,
    processing_manager: ProcessingManager,
    pending_memory_override: Option<bool>,
    memory_warning: Option<String>,
    view_mode: ViewMode,
    display_mode: DisplayMode,

    // Save dialog
    save_dialog: SaveDialog,

    // Display options
    keep_aspect_ratio: bool,

    error: Option<ErrorNotice>,

    // A volume load in progress (background thread + progress bar).
    loading: Option<LoadingJob>,

    // Set when launched with --called-from-app: where the "Return data to
    // main application" button writes the processed volume.
    return_path: Option<PathBuf>,
}

fn scan_label(done: usize, depth: usize) -> String {
    if done <= depth {
        format!("First scan · {done} of {depth} planes")
    } else {
        format!("Scanning · {done} plane reads · total unknown")
    }
}

impl Default for App {
    fn default() -> Self {
        Self {
            settings_job: None,
            pending_settings: false,
            region: None,
            pending_region: false,
            last_region: None,
            projections: None,
            detector: Detector::default(),
            volume: None,
            processed_volume: None,
            file_path: None,
            hdf5_tree: None,
            pending_hdf5_path: None,
            axis_mapping_widget: None,
            slice_viewer: SliceViewer::default(),
            compare_view: CompareView::default(),
            colormap_selector: ColormapSelector::default(),
            windows: Windows::default(),
            single_histogram: SingleViewHistogram::new(),
            compare_histogram: CompareViewHistogram::new(),
            bm3d_params: Bm3dParameters::default(),
            processing_manager: ProcessingManager::default(),
            pending_memory_override: None,
            memory_warning: None,
            view_mode: ViewMode::default(),
            display_mode: DisplayMode::default(),
            save_dialog: SaveDialog::default(),
            keep_aspect_ratio: true, // Default to maintaining aspect ratio
            error: None,
            loading: None,
            return_path: None,
        }
    }
}

impl App {
    fn open_file_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Volume files", &["h5", "hdf5", "nxs", "tif", "tiff"])
            .add_filter("HDF5 files", &["h5", "hdf5", "nxs"])
            .add_filter("TIFF files", &["tif", "tiff"])
            .pick_file()
        {
            self.load_file(path);
        }
    }

    fn open_tiff_sequence_dialog(&mut self) {
        if let Some(folder) = rfd::FileDialog::new()
            .set_title("Select folder containing TIFF sequence")
            .pick_folder()
        {
            self.load_tiff_sequence(folder);
        }
    }

    /// Clear pending dataset selection before opening another file.
    fn reset_for_load(&mut self) {
        self.error = None;
        self.hdf5_tree = None;
        self.pending_hdf5_path = None;
    }

    fn load_tiff_sequence(&mut self, folder: PathBuf) {
        self.reset_for_load();
        self.loading = Some(LoadingJob::start_tiff_sequence(folder, self.detector));
    }

    /// Open a startup TIFF stack, TIFF sequence folder or HDF5 file.
    ///
    /// HDF5 opens the requested or sole 3D dataset directly. Otherwise the dataset browser opens.
    fn open_startup_file(&mut self, path: PathBuf, dataset: Option<String>) {
        if path.is_dir() {
            self.load_tiff_sequence(path);
            return;
        }
        let extension = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_lowercase();
        match extension.as_str() {
            "h5" | "hdf5" | "nxs" => {
                let dataset = dataset.or_else(|| {
                    // No dataset requested: a file with exactly one 3D
                    // dataset is unambiguous.
                    let entries = build_hdf5_tree(&path).ok()?;
                    let mut candidates = find_3d_datasets(&entries);
                    (candidates.len() == 1).then(|| candidates.remove(0))
                });
                match dataset {
                    Some(dataset) => {
                        self.reset_for_load();
                        self.loading = Some(LoadingJob::start_hdf5(path, dataset));
                    }
                    None => self.load_file(path),
                }
            }
            _ => self.load_file(path),
        }
    }

    fn load_file(&mut self, path: PathBuf) {
        self.reset_for_load();

        let extension = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_lowercase();

        match extension.as_str() {
            "h5" | "hdf5" | "nxs" => match build_hdf5_tree(&path) {
                Ok(entries) => {
                    self.hdf5_tree = Some(Hdf5TreeBrowser::new(entries));
                    self.pending_hdf5_path = Some(path.clone());
                }
                Err(e) => {
                    self.error = Some(
                        ErrorNotice::new(
                            "Could not open the HDF5 file.",
                            "Check that the file is complete and readable.",
                        )
                        .with_details(e),
                    );
                }
            },
            "tif" | "tiff" => {
                self.loading = Some(LoadingJob::start_tiff_stack(path, self.detector));
            }
            _ => {
                self.error = Some(ErrorNotice::custom(
                    "Unsupported file type.",
                    format!("Cannot open .{} files.", extension),
                    "Open an HDF5 (.h5, .hdf5, .nxs) or TIFF (.tif, .tiff) file.",
                ));
            }
        }
    }

    fn load_hdf5_dataset(&mut self, dataset_path: &str) {
        if let Some(file_path) = &self.pending_hdf5_path {
            self.hdf5_tree = None;
            self.loading = Some(LoadingJob::start_hdf5(
                file_path.clone(),
                dataset_path.to_owned(),
            ));
        }
    }

    fn setup_volume(&mut self, volume: Volume3D) {
        self.reset_for_load();
        self.processing_manager.reset();
        self.region = None;
        self.pending_region = false;
        self.projections = None;
        let invalid_region = self.volume.is_none()
            && self
                .last_region
                .is_some_and(|bounds| !bounds.fits(volume.original_shape()));
        if self.volume.is_some() || invalid_region {
            self.last_region = None;
        }
        self.windows = Windows::default();
        self.save_dialog = SaveDialog::default();
        let shape = volume.original_shape();
        diagnostics::info(format_args!("Loaded shape={shape:?}"));
        self.axis_mapping_widget = Some(AxisMappingWidget::new(shape));

        self.windows.original.update(&volume, 0);
        if volume.source_access == data::SourceAccess::NoSave {
            let reason = if invalid_region {
                "Saving is unavailable. The saved region also exceeds the input shape."
            } else {
                "Saving is unavailable."
            };
            self.error = Some(ErrorNotice::new(reason, data::UNKNOWN_SOURCES));
        } else if invalid_region {
            self.error = Some(ErrorNotice::new(
                "Saved region exceeds the input shape.",
                "Select a new test region.",
            ));
        }
        self.volume = Some(volume);
        self.memory_warning = None;
        self.processed_volume = None;
        self.slice_viewer.reset();
        self.compare_view.reset();
        self.single_histogram.reset();
        self.compare_histogram.reset();
        self.view_mode = ViewMode::Original;
        self.display_mode = DisplayMode::Single;
    }

    fn update_window_level_for_slice(&mut self) {
        let slice_index = if self.display_mode == DisplayMode::Compare {
            self.compare_view.current_slice()
        } else {
            self.slice_viewer.current_slice()
        };

        if let Some(separate) = &mut self.windows.separate {
            if let Some(vol) = &self.processed_volume {
                separate.update(vol, slice_index);
            }
            if let Some(vol) = &self.volume {
                self.windows.original.update(vol, slice_index);
            }
        } else {
            let processed =
                self.display_mode == DisplayMode::Single && self.view_mode == ViewMode::Processed;
            if let Some(vol) = if processed {
                &self.processed_volume
            } else {
                &self.volume
            } {
                self.windows.original.update(vol, slice_index);
            }
        }
    }

    fn select_view(&mut self, view: ViewMode) {
        if view != self.view_mode {
            self.view_mode = view;
            self.slice_viewer.invalidate_texture();
            self.single_histogram.reset();
            self.update_window_level_for_slice();
        }
    }

    fn current_volume(&self) -> Option<&Volume3D> {
        match self.view_mode {
            ViewMode::Original => self.volume.as_ref(),
            ViewMode::Processed => self.processed_volume.as_ref().or(self.volume.as_ref()),
        }
    }

    fn poll_processing(&mut self) {
        let was_running = self.processing_manager.is_processing();
        self.processing_manager.poll_progress();
        if was_running && let ProcessingState::Error(message) = self.processing_manager.state() {
            let step = if message.starts_with("Temporary volume storage") {
                "Check free space and permissions in the temporary folder."
            } else if self.bm3d_params.volumetric
                && self
                    .bm3d_params
                    .volume_options
                    .sigma
                    .is_some_and(|s| s > 0.0)
                && message.starts_with("normalized sigma")
            {
                "Sigma is too large for the signal range. Reduce Sigma in Expert mode."
            } else if message.contains("finite") {
                "Check the input for NaN, infinity or extreme values."
            } else if self.bm3d_params.volumetric {
                "Check the volume dimensions and Expert mode settings, then retry."
            } else {
                "Check the processing axis and parameters."
            };
            self.error = Some(ErrorNotice::new("Processing failed.", step).with_details(message));
            diagnostics::info(format_args!("{step}"));
        } else if was_running
            && matches!(self.processing_manager.state(), ProcessingState::Cancelled)
        {
            diagnostics::info(format_args!("Processing cancelled"));
        }

        if matches!(self.processing_manager.state(), ProcessingState::Completed)
            && let Some(result) = self.processing_manager.take_processed_result()
        {
            diagnostics::info(format_args!("Processing completed"));
            let mut processed = result;
            if let Some(original) = &self.volume {
                processed.set_axis_mapping(original.axis_mapping());
            }
            self.processed_volume = Some(processed);
            self.save_dialog.data_type = SaveDataType::Processed;
            self.slice_viewer.invalidate_texture();
            self.compare_view.invalidate_textures();
            self.single_histogram.reset();
            self.compare_histogram.reset();
            if self.display_mode == DisplayMode::Single {
                self.view_mode = ViewMode::Processed;
            }
            self.update_window_level_for_slice();
        }
    }

    fn open_region(&mut self) {
        if self.can_start_job()
            && let Some(source) = &self.volume
            && self.bm3d_params.validation_error(Some(source)).is_none()
        {
            self.memory_warning = None;
            self.region = Some(region::RegionDialog::open(
                source,
                self.last_region,
                self.projections.take(),
            ));
        }
    }

    fn close_region(&mut self) {
        if let Some(dialog) = self.region.take() {
            self.last_region = Some(dialog.bounds);
            self.projections = dialog.images;
        }
    }

    fn can_start_job(&self) -> bool {
        self.settings_job.is_none()
            && self.region.is_none()
            && !self.save_dialog.is_open
            && !self.processing_manager.is_processing()
            && self.loading.is_none()
            && self.hdf5_tree.is_none()
    }

    fn start_processing(&mut self, available: Option<u64>, run_anyway: bool) {
        if self
            .bm3d_params
            .validation_error(self.volume.as_ref())
            .is_some()
            || !self.can_start_job()
        {
            return;
        }
        if let Some(vol) = &self.volume {
            self.error = None;
            self.memory_warning = None;
            if self.bm3d_params.volumetric {
                let peak = self
                    .bm3d_params
                    .volume_options
                    .estimated_peak_bytes(vol.original_shape(), false);
                if !run_anyway && let Some(message) = bm3d_io::bm4d_memory_warning(peak, available)
                {
                    self.memory_warning = Some(message);
                    return;
                }
                self.processing_manager
                    .start_bm4d(vol.clone(), self.bm3d_params.volume_options);
                return;
            }
            self.processing_manager
                .start_processing(vol.clone(), self.bm3d_params.plane_filter());
        }
    }

    fn saving_blocked(&self) -> bool {
        self.volume
            .as_ref()
            .is_some_and(|input| input.source_access == data::SourceAccess::NoSave)
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if self.save_dialog.is_open {
            if ctx.input_mut(|i| i.consume_shortcut(&CANCEL_SHORTCUT)) {
                self.save_dialog.cancel();
            }
            return;
        }
        if self.loading.is_none()
            && !self.processing_manager.is_processing()
            && ctx.input_mut(|i| i.consume_shortcut(&OPEN_SHORTCUT))
        {
            self.open_file_dialog();
        }
        if self.volume.is_none() {
            return;
        }
        if !self.saving_blocked()
            && self.can_start_job()
            && ctx.input_mut(|i| i.consume_shortcut(&SAVE_SHORTCUT))
        {
            self.save_dialog.open();
        }
        if self.processing_manager.is_processing()
            && ctx.input_mut(|i| i.consume_shortcut(&CANCEL_SHORTCUT))
        {
            self.processing_manager.request_cancel();
        }
    }

    fn show_processing_panel(&mut self, ui: &mut egui::Ui, available_memory: fn() -> Option<u64>) {
        let process_hint = ui.ctx().format_shortcut(&PROCESS_SHORTCUT);
        let border = if ui.visuals().dark_mode {
            egui::Color32::from_gray(168)
        } else {
            egui::Color32::from_gray(112)
        };
        ui.visuals_mut().widgets.inactive.bg_stroke = egui::Stroke::new(1.0, border);
        ui.heading("Processing");
        ui.separator();

        ui.add_space(6.0);
        if self.processing_manager.is_processing() {
            let (done, total, unit) = match *self.processing_manager.state() {
                ProcessingState::Processing {
                    current_slice,
                    total_slices,
                } => (current_slice, total_slices, "slices"),
                ProcessingState::Volume { done, total } => (done, total, "reference cubes"),
                _ => unreachable!(),
            };
            if self.bm3d_params.volumetric {
                ui.strong("BM4D");
            }
            if total > 0 {
                ui.label(format!("{done} of {total} {unit}"));
                ui.add(
                    egui::ProgressBar::new(done as f32 / total as f32)
                        .fill(colors::original(ui))
                        .animate(false),
                );
            } else if self.bm3d_params.volumetric {
                if let Some(vol) = &self.volume {
                    ui.label(scan_label(done, vol.original_shape()[0]));
                }
            } else {
                ui.label("Preparing slices…");
            }
            if self.processing_manager.cancelling() {
                ui.label("Cancelling…");
            } else if ui
                .button("Cancel")
                .on_hover_text("Stop processing (Esc)")
                .clicked()
            {
                self.processing_manager.request_cancel();
            }
        } else {
            let pending = self
                .pending_memory_override
                .take()
                .filter(|_| self.can_start_job());
            let pending_region = std::mem::take(&mut self.pending_region) && self.can_start_job();
            if pending.is_some() || pending_region {
                ui.memory_mut(|memory| memory.stop_text_input());
            }
            let shortcut =
                self.can_start_job() && ui.input_mut(|i| i.consume_shortcut(&PROCESS_SHORTCUT));
            let editing = ui.ctx().text_edit_focused();
            if self.bm3d_params.show(ui, self.volume.as_ref()) {
                self.memory_warning = None;
            }
            if self.bm3d_params.volumetric
                && let Some(info) = self
                    .processed_volume
                    .as_ref()
                    .and_then(|v| v.run_info.as_ref())
                && let Some(sigma) = info["sigma"].as_f64()
            {
                let source = match info["sigma_source"].as_str() {
                    Some("estimated") => "Estimated",
                    Some("rounding") => "Rounding",
                    _ => "Supplied",
                };
                let value = if sigma == 0.0 || (1e-3..1e6).contains(&sigma) {
                    egui::emath::format_with_decimals_in_range(sigma, 0..=5)
                } else {
                    format!("{sigma:.4e}")
                };
                ui.label(format!(
                    "Last result · {source} sigma {value} (input units)"
                ));
                rounding_fallback_note(ui, info);
            }
            ui.add_space(8.0);
            match self.processing_manager.state() {
                ProcessingState::Completed => {
                    ui.colored_label(colors::success(ui), "Processing complete");
                    if let Some(note) = self
                        .processed_volume
                        .as_ref()
                        .and_then(unchanged_slices_note)
                    {
                        ui.colored_label(colors::warning(ui), format!("⚠ {note}"));
                    }
                }
                ProcessingState::Cancelled => {
                    ui.colored_label(colors::warning(ui), "Processing cancelled");
                }
                ProcessingState::Error(_) => {
                    ui.colored_label(colors::error(ui), "Processing failed");
                }
                _ => {}
            }
            let error = self.bm3d_params.validation_error(self.volume.as_ref());
            let can_process = error.is_none() && self.can_start_job();
            if let Some(message) = &error {
                ui.label(message);
            }
            let override_requested = if let Some(message) = &self.memory_warning {
                ui.label(message);
                let proceed = ui
                    .add_enabled(can_process, egui::Button::new("Run anyway"))
                    .clicked();
                if ui.button("Cancel").clicked() {
                    self.memory_warning = None;
                }
                proceed
            } else {
                false
            };
            let clicked = self.memory_warning.is_none()
                && ui
                    .add_enabled(can_process, egui::Button::new("Process"))
                    .on_hover_text(format!("Run the selected method ({process_hint})"))
                    .clicked();
            if ui
                .add_enabled(
                    can_process
                        && !clicked
                        && !shortcut
                        && pending.is_none()
                        && !override_requested,
                    egui::Button::new("Test region…"),
                )
                .on_hover_text(
                    "Select a smaller box on three mean projections and preview this method",
                )
                .clicked()
            {
                self.pending_region = true;
                ui.ctx().request_discard("Commit settings for the preview");
                ui.ctx().request_repaint();
            }
            if pending_region {
                self.open_region();
                ui.ctx().request_repaint();
            } else if (clicked || shortcut || override_requested) && editing {
                // Numeric editors commit on the pass that observes focus loss.
                self.pending_memory_override = Some(override_requested);
                ui.ctx()
                    .request_discard("Commit the active parameter before processing");
                ui.ctx().request_repaint();
            } else if pending.is_some() || clicked || shortcut || override_requested {
                let available = if self.bm3d_params.volumetric {
                    available_memory()
                } else {
                    None
                };
                // A changed parameter invalidates the warning the user accepted.
                let run_anyway =
                    override_requested || (pending == Some(true) && self.memory_warning.is_some());
                self.start_processing(available, run_anyway);
                ui.ctx().request_repaint();
            }
        }
        ui.add_space(10.0);
        ui.separator();

        // View controls
        ui.heading("View");

        let has_processed = self.processed_volume.is_some();

        // Display mode toggle (Single / Compare)
        ui.horizontal(|ui| {
            ui.label("Display:")
                .on_hover_text("Switch between single image and side-by-side comparison");
            if ui
                .selectable_value(&mut self.display_mode, DisplayMode::Single, "Single")
                .on_hover_text("View one image at a time")
                .clicked()
            {
                self.update_window_level_for_slice();
            }

            ui.add_enabled_ui(has_processed, |ui| {
                if ui
                    .selectable_value(&mut self.display_mode, DisplayMode::Compare, "Compare")
                    .on_hover_text("Show original, processed, and difference side by side")
                    .clicked()
                {
                    self.update_window_level_for_slice();
                }
            });
        });

        // Single view: Original/Processed toggle
        if self.display_mode == DisplayMode::Single {
            ui.horizontal(|ui| {
                ui.label("View:")
                    .on_hover_text("Select which volume to display");
                if ui
                    .selectable_label(self.view_mode == ViewMode::Original, "Original")
                    .on_hover_text("View the original input data")
                    .clicked()
                {
                    self.select_view(ViewMode::Original);
                }

                ui.add_enabled_ui(has_processed, |ui| {
                    if ui
                        .selectable_label(self.view_mode == ViewMode::Processed, "Processed")
                        .on_hover_text("View the last completed result")
                        .clicked()
                    {
                        self.select_view(ViewMode::Processed);
                    }
                });
            });
        }

        // Reset view mode if no processed data
        if !has_processed {
            if self.view_mode == ViewMode::Processed {
                self.view_mode = ViewMode::Original;
            }
            if self.display_mode == DisplayMode::Compare {
                self.display_mode = DisplayMode::Single;
            }
        }

        ui.add_space(10.0);
        ui.separator();

        // Save button
        ui.heading("Export");
        if self.saving_blocked() {
            ui.label(data::UNKNOWN_SOURCES);
            return;
        }
        if ui
            .add_enabled(self.can_start_job(), egui::Button::new("💾 Save..."))
            .on_hover_text(format!(
                "Save processed data to file ({})",
                ui.ctx().format_shortcut(&SAVE_SHORTCUT)
            ))
            .clicked()
        {
            self.save_dialog.open();
        }

        // Launched by another application: one click sends the processed
        // volume back and closes the tool.
        if let Some(return_path) = self.return_path.clone() {
            ui.add_space(6.0);
            let has_processed = self.processed_volume.is_some();
            let clicked = ui
                .add_enabled(
                    has_processed && self.can_start_job(),
                    egui::Button::new("⏎ Return data to main application"),
                )
                .on_hover_text(format!(
                    "write the processed data to {} and close this tool — the main \
                     application picks it up from there",
                    return_path.display()
                ))
                .on_disabled_hover_text("process the data first")
                .clicked();
            if clicked {
                self.return_to_main_app(&return_path);
            }
        }
    }

    /// Write the processed volume to the `--called-from-app` path and close
    /// the tool, so the launching application can import it.
    fn return_to_main_app(&mut self, path: &std::path::Path) {
        let Some(original) = &self.volume else {
            return;
        };
        let request = match SaveRequest::new(
            path.to_path_buf(),
            SaveDataType::Processed,
            SaveFormat::Hdf5,
            "/data".into(),
        ) {
            Ok(request) => request,
            Err(message) => {
                self.error = Some(
                    ErrorNotice::custom(
                        "Invalid return destination.",
                        message,
                        "Ask the launcher to supply a regular file path for --called-from-app.",
                    )
                    .with_details(path.display()),
                );
                return;
            }
        };
        self.save_dialog.start(
            request,
            original.clone(),
            self.processed_volume.clone(),
            true,
        );
    }
}

impl eframe::App for App {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_settings(ctx);
        self.save_dialog.poll_export(ctx);
        if let Some(dialog) = &mut self.region {
            dialog.logic(ctx);
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = &ui.ctx().clone();
        if let Some(dialog) = &mut self.region {
            if dialog.show(ui, &self.bm3d_params) {
                self.close_region();
                ctx.request_repaint();
            }
            return;
        }
        if self.settings_job.is_some() {
            egui::CentralPanel::default().show(ui, |ui| {
                ui.label("Waiting for settings…");
            });
            return;
        }
        let save_settings = std::mem::take(&mut self.pending_settings);
        if save_settings {
            ui.memory_mut(|m| m.stop_text_input());
        }
        self.handle_shortcuts(ctx);

        // A volume load in progress: fold the result in when done, show a
        // progress bar meanwhile.
        if let Some(job) = &mut self.loading {
            match job.poll() {
                Some(Ok(volume)) => {
                    let source = job.source.clone();
                    self.loading = None;
                    self.setup_volume(volume);
                    self.file_path = Some(source);
                }
                Some(Err(e)) => {
                    self.error = Some(
                        ErrorNotice::new(
                            "Could not load the data.",
                            "Check that the file is complete, or choose another dataset.",
                        )
                        .with_details(e),
                    );
                    self.loading = None;
                }
                None => {
                    let (done, total) = job.progress();
                    let name = job
                        .source
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("data")
                        .to_owned();
                    egui::Window::new("Loading data")
                        .collapsible(false)
                        .resizable(false)
                        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                        .show(ctx, |ui| {
                            ui.set_min_width(360.0);
                            ui.label(format!("Loading {}…", name));
                            if total > 0 {
                                ui.add(
                                    egui::ProgressBar::new(done as f32 / total as f32)
                                        .show_percentage()
                                        .text(format!("slice {} / {}", done, total)),
                                );
                            } else {
                                ui.label(format!("{done} planes read"));
                            }
                        });
                    ctx.request_repaint_after(std::time::Duration::from_millis(100));
                }
            }
        }

        self.poll_processing();

        // Request repaint while processing
        if self.processing_manager.is_processing() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }

        // Save dialog
        let has_processed = self.processed_volume.is_some();
        if let Some(request) = self.save_dialog.show(ctx, has_processed, false)
            && let Some(original) = &self.volume
        {
            self.save_dialog.start(
                request,
                original.clone(),
                self.processed_volume.clone(),
                false,
            );
        }

        // Top panel
        egui::Panel::top("top_panel").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading("bm3dornl");
                ui.separator();

                // Dropdown menu for file opening options
                ui.add_enabled_ui(
                    self.loading.is_none()
                        && !self.processing_manager.is_processing()
                        && !self.save_dialog.is_open,
                    |ui| {
                        ui.menu_button("📂 Open ▾", |ui| {
                            if ui
                                .add(
                                    egui::Button::new("Open File...")
                                        .shortcut_text(ui.ctx().format_shortcut(&OPEN_SHORTCUT)),
                                )
                                .on_hover_text("Load a single TIFF stack or HDF5 file")
                                .clicked()
                            {
                                ui.close();
                                self.open_file_dialog();
                            }
                            if ui
                                .button("Import TIFF Sequence...")
                                .on_hover_text(
                                    "Load a folder of individual TIFF files as a 3D stack",
                                )
                                .clicked()
                            {
                                ui.close();
                                self.open_tiff_sequence_dialog();
                            }
                        });
                    },
                );
                self.settings_controls(ui);
                diagnostics::menu(ui);
                if let Some(path) = &self.file_path {
                    ui.separator();
                    ui.label(format!(
                        "File: {}",
                        path.file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("unknown")
                    ));
                }

                if let Some(vol) = self.current_volume() {
                    let shape = vol.original_shape();
                    ui.separator();
                    ui.label(format!("Shape: [{}, {}, {}]", shape[0], shape[1], shape[2]));
                }

                // Display mode indicator
                ui.separator();
                match self.display_mode {
                    DisplayMode::Single => match self.view_mode {
                        ViewMode::Original => ui.label("Viewing: Original"),
                        ViewMode::Processed => ui.label("Viewing: Processed"),
                    },
                    DisplayMode::Compare => ui.label("Viewing: Compare"),
                };

                // Version display (right-aligned)
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(format!("v{}", env!("CARGO_PKG_VERSION")))
                        .on_hover_text("bm3dornl version");
                });
            });
        });
        if let Some(error) = &mut self.error {
            let mut open = true;
            let mut dismissed = false;
            egui::Window::new("Action needed")
                .open(&mut open)
                .collapsible(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    dismissed = error.show(ui);
                });
            if dismissed || !open {
                self.error = None;
            }
        }

        // Left panel for HDF5 tree (if browsing)
        if self.hdf5_tree.is_some() {
            egui::Panel::left("hdf5_tree_panel")
                .resizable(true)
                .default_size(300.0)
                .show(ui, |ui| {
                    ui.heading("Select Dataset");
                    ui.separator();

                    if ui.button("Cancel").clicked() {
                        self.reset_for_load();
                        return;
                    }
                    ui.label("Select a 3D dataset to load:");
                    ui.add_space(5.0);

                    let mut dataset_to_load: Option<String> = None;

                    if let Some(tree) = &mut self.hdf5_tree
                        && let Some(selection) = tree.show(ui)
                    {
                        if selection.shape.len() == 3 {
                            dataset_to_load = Some(selection.dataset_path);
                        } else {
                            self.error = Some(ErrorNotice::custom(
                                "Invalid dataset dimensions.",
                                format!("This dataset is {}D.", selection.shape.len()),
                                "Choose a 3D dataset.",
                            ));
                        }
                    }

                    ui.add_space(10.0);
                    if let Some(tree) = &self.hdf5_tree
                        && let Some(selected) = tree.selected_path()
                        && ui
                            .button(format!("Load: {}", selected))
                            .on_hover_text("Load the selected dataset for viewing and processing")
                            .clicked()
                    {
                        dataset_to_load = Some(selected.clone());
                    }

                    if let Some(path) = dataset_to_load {
                        self.load_hdf5_dataset(&path);
                    }
                });
        }

        // Right panel for processing controls (when volume loaded)
        if self.volume.is_some() {
            egui::Panel::right("processing_panel")
                .resizable(true)
                .default_size(250.0)
                .show(ui, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        self.show_processing_panel(ui, bm3d_io::available_memory)
                    });
                });
        }

        if save_settings {
            self.save_parameters();
        }

        // Main central panel
        egui::CentralPanel::default().show(ui, |ui| {
            if self.current_volume().is_some() {
                // Axis mapping controls
                let mut mapping_changed = false;
                if let Some(widget) = &mut self.axis_mapping_widget {
                    mapping_changed = widget.show(ui);
                }

                // Apply mapping changes to both volumes
                if mapping_changed {
                    if let Some(widget) = &self.axis_mapping_widget {
                        let mapping = widget.mapping();
                        if let Some(vol) = &mut self.volume {
                            vol.set_axis_mapping(mapping);
                        }
                        if let Some(vol) = &mut self.processed_volume {
                            vol.set_axis_mapping(mapping);
                        }
                    }
                    self.single_histogram.reset();
                    self.compare_histogram.reset();
                    self.compare_view.reset(); // Reset compare view textures
                    self.update_window_level_for_slice();
                }

                ui.separator();

                ui.horizontal_wrapped(|ui| {
                    self.colormap_selector.show(ui);
                    ui.separator();
                    if self.processed_volume.is_some() {
                        let mut linked = self.windows.separate.is_none();
                        if ui.checkbox(&mut linked, "Link windows")
                            .on_hover_text("Share display limits between Original and Processed. Linking keeps the selected manual limits. In Compare, Auto uses Original.")
                            .changed() {
                            self.windows.set_linked(linked, self.view_mode == ViewMode::Processed);
                            self.update_window_level_for_slice();
                        }
                        if !linked && self.display_mode == DisplayMode::Compare {
                            let label=ui.label("Adjust");
                            for (view,name) in [(ViewMode::Original,"Original"),(ViewMode::Processed,"Processed")] {
                                if ui.selectable_label(self.view_mode==view,name)
                                    .labelled_by(label.id)
                                    .accessible_name(format!("Adjust {name} window")).clicked(){
                                    self.select_view(view);
                                }
                            }
                        }
                    }
                    ui.separator();
                    ui.checkbox(&mut self.keep_aspect_ratio, "1:1 Aspect")
                        .on_hover_text("Maintain equal aspect ratio for image display");
                });
                let interval = ui.horizontal_wrapped(|ui| {
                    let name = if self.display_mode==DisplayMode::Compare && self.windows.separate.is_none(){
                        "Shared"
                    }else if self.view_mode==ViewMode::Processed {"Processed"} else {"Original"};
                    self.windows.edit(self.view_mode == ViewMode::Processed).show(ui,name)
                }).inner;

                ui.separator();

                // Display based on mode
                match self.display_mode {
                    DisplayMode::Single => {
                        // Single slice viewer
                        let vol_ref = match self.view_mode {
                            ViewMode::Original => self.volume.as_ref(),
                            ViewMode::Processed => {
                                self.processed_volume.as_ref().or(self.volume.as_ref())
                            }
                        };

                        if let Some(vol) = vol_ref {
                            let window = self.windows.edit(self.view_mode == ViewMode::Processed);
                            let colormap = self.colormap_selector.current();
                            let slice_index = self.slice_viewer.current_slice();

                            // Get slice data for histogram and cursor tracking
                            let slice_data = vol.get_slice(slice_index);

                            // Get ROI from slice viewer
                            let roi = self.slice_viewer.roi().copied();

                            if let (Some(percent), Some(slice)) = (interval, slice_data.as_ref()) {
                                window.apply_interval(slice, roi.as_ref(), percent);
                            }

                            // Show histogram panel with ROI support
                            let mut clear_roi_clicked = false;
                            let cursor_in_roi = self.slice_viewer.is_cursor_in_roi();
                            self.single_histogram.show_with_roi(
                                ui,
                                slice_data.as_ref(),
                                slice_index,
                                roi.as_ref(),
                                &mut clear_roi_clicked,
                                &mut self.slice_viewer.roi_mode,
                                cursor_in_roi,
                                (window.min, window.max),
                            );

                            // Handle Clear ROI button click
                            if clear_roi_clicked {
                                self.slice_viewer.clear_roi();
                            }

                            // Show slice viewer with cursor tracking
                            let slice_changed = self.slice_viewer.show_with_slice_data(
                                ui,
                                vol,
                                slice_data.as_ref(),
                                colormap,
                                window,
                                self.keep_aspect_ratio,
                            );

                            if slice_changed {
                                self.update_window_level_for_slice();
                            }
                        }
                    }
                    DisplayMode::Compare => {
                        // Three-panel comparison view
                        if self.processed_volume.is_some()
                            && let Some(orig) = &self.volume
                            && self.compare_view.show_navigation(ui, orig)
                        {
                            self.update_window_level_for_slice();
                        }
                        if let (Some(orig), Some(proc)) = (&self.volume, &self.processed_volume) {
                            let colormap = self.colormap_selector.current();
                            let slice_index = self.compare_view.current_slice();

                            // Get slice data for histograms and cursor tracking
                            let orig_slice = orig.get_slice(slice_index);
                            let proc_slice = proc.get_slice(slice_index);

                            let (Some(orig_slice), Some(proc_slice)) = (orig_slice, proc_slice)
                            else {
                                ui.label("No slice available for comparison.");
                                return;
                            };

                            // Get ROI from compare view
                            let roi = self.compare_view.roi().copied();

                            if let Some(percent) = interval {
                                let processed = self.windows.separate.is_some() && self.view_mode == ViewMode::Processed;
                                let slice = if processed { &proc_slice } else { &orig_slice };
                                self.windows.edit(processed).apply_interval(slice,roi.as_ref(),percent);
                            }
                            let diff_limit = self.compare_view.prepare_textures(
                                ui.ctx(),
                                &orig_slice,
                                &proc_slice,
                                colormap,
                                &self.windows,
                            );

                            // Show histogram panel with ROI support
                            let mut clear_roi_clicked = false;
                            let cursor_in_roi = self.compare_view.is_cursor_in_roi();
                            self.compare_histogram.show_with_roi(
                                ui,
                                Some(&orig_slice),
                                Some(&proc_slice),
                                slice_index,
                                roi.as_ref(),
                                &mut clear_roi_clicked,
                                &mut self.compare_view.roi_mode,
                                cursor_in_roi,
                                self.windows.limits(),
                                diff_limit,
                            );

                            // Handle Clear ROI button click
                            if clear_roi_clicked {
                                self.compare_view.clear_roi();
                            }

                            // Show compare view with cursor tracking
                            self.compare_view.show_with_slice_data(
                                ui,
                                orig,
                                &orig_slice,
                                &proc_slice,
                                colormap,
                                &self.windows,
                                self.keep_aspect_ratio,
                            );
                        }
                    }
                }
            } else if self.hdf5_tree.is_none() {
                ui.vertical_centered(|ui| {
                    ui.add_space(100.0);
                    ui.heading("No volume loaded");
                    ui.add_space(20.0);
                    ui.label("Click 'Open' menu to load data:");
                    ui.add_space(10.0);
                    ui.label("Supported formats:");
                    ui.label("• Multi-page TIFF (.tif, .tiff)");
                    ui.label("• TIFF sequence (folder of individual TIFFs)");
                    ui.label("• HDF5 (.h5, .hdf5, .nxs)");
                    ui.add_space(20.0);
                    ui.label("Controls:");
                    ui.label("• Mouse wheel: Zoom in/out");
                    ui.label("• Click + drag: Pan image");
                    ui.label("• Slider: Navigate slices");
                });
            }
        });
    }
}
