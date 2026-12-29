mod bm4d;
mod level;
use crate::data::Volume3D;
use bm3d_core::bm4d::Bm4dOptions;
use bm3d_core::orchestration::bm3d_ring_artifact_removal_with_plans;
use bm3d_core::{
    Bm3dPlans, MultiscaleConfig, RingRemovalMode, bm3d_ring_artifact_removal, estimate_noise_sigma,
    fourier_svd::fourier_svd_removal, multiscale_bm3d_streak_removal,
    multiscale_bm3d_streak_removal_with_plans,
};
use level::Level;
pub use level::SliceCounts;
use ndarray::{Array2, Array3, Axis};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::{self, JoinHandle};

pub(crate) const SCALE_COUNT: &str = "scale_count";
const REUSE_VOLUME_SIGMA_ENV: &str = "BM3D_REUSE_VOLUME_SIGMA";

fn resolve_reuse_volume_sigma() -> bool {
    std::env::var(REUSE_VOLUME_SIGMA_ENV)
        .ok()
        .map(|value| {
            let v = value.trim();
            v == "1"
                || v.eq_ignore_ascii_case("true")
                || v.eq_ignore_ascii_case("yes")
                || v.eq_ignore_ascii_case("on")
        })
        .unwrap_or(false)
}

/// Progress update from processing thread.
pub enum ProcessingProgress {
    Volume {
        done: usize,
        total: usize,
    },
    /// Processing started
    Started {
        total_slices: usize,
    },
    /// Slice completed
    SliceComplete {
        slice_index: usize,
        total_slices: usize,
    },
    /// Processing finished successfully
    Finished {
        result: Volume3D,
    },
    /// Processing was cancelled
    Cancelled,
    /// Error occurred
    Error(String),
}

/// A filter applied to each slice perpendicular to one axis.
pub struct PlaneFilter {
    pub mode: RingRemovalMode,
    pub config: MultiscaleConfig<f32>,
    pub use_multiscale: bool,
    pub slice_axis: usize,
    /// Noise standard deviation in input units, replacing `sigma_random` on eligible slices.
    pub sigma_data: Option<f32>,
}

/// Check that the planes perpendicular to `axis` hold at least one patch.
pub(crate) fn check_plane_size(
    shape: [usize; 3],
    axis: usize,
    patch_size: usize,
) -> Result<(), String> {
    if (0..3).any(|a| a != axis && shape[a] < patch_size) {
        return Err("Processing planes are smaller than the patch. Choose a smaller patch.".into());
    }
    Ok(())
}

/// Processing state for UI.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum ProcessingState {
    #[default]
    Idle,
    Processing {
        current_slice: usize,
        total_slices: usize,
    },
    Volume {
        done: usize,
        total: usize,
    },
    Completed,
    Cancelled,
    Error(String),
}

/// Manager for background processing.
pub struct ProcessingManager {
    /// Current processing state
    state: ProcessingState,
    /// Channel to receive progress updates
    progress_rx: Option<Receiver<ProcessingProgress>>,
    /// Cancel flag shared with worker thread
    cancel_flag: Arc<AtomicBool>,
    /// Handle to worker thread
    worker_handle: Option<JoinHandle<()>>,
    /// Processed result
    processed_result: Option<Volume3D>,
}

impl Default for ProcessingManager {
    fn default() -> Self {
        Self::new()
    }
}

impl ProcessingManager {
    pub fn new() -> Self {
        Self {
            state: ProcessingState::Idle,
            progress_rx: None,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            worker_handle: None,
            processed_result: None,
        }
    }

    pub fn state(&self) -> &ProcessingState {
        &self.state
    }

    pub fn is_processing(&self) -> bool {
        matches!(
            self.state,
            ProcessingState::Processing { .. } | ProcessingState::Volume { .. }
        )
    }

    pub fn take_processed_result(&mut self) -> Option<Volume3D> {
        self.processed_result.take()
    }

    pub fn start_bm4d(&mut self, input: Volume3D, options: Bm4dOptions<f32>) {
        self.reset();
        crate::diagnostics::info(format_args!(
            "BM4D shape={:?} {options:?}",
            input.original_shape()
        ));
        let (tx, rx) = channel();
        self.progress_rx = Some(rx);
        self.cancel_flag = Arc::new(AtomicBool::new(false));
        let cancel = self.cancel_flag.clone();
        self.state = ProcessingState::Volume { done: 0, total: 0 };
        self.worker_handle = Some(thread::spawn(move || {
            let outcome = bm4d::outcome(bm4d::filter(&input, options, &cancel, &tx));
            let _ = tx.send(outcome);
        }));
    }

    pub fn cancel_requested(&self) -> bool {
        self.cancel_flag.load(Ordering::Relaxed)
    }

    pub fn cancelling(&self) -> bool {
        self.is_processing() && self.cancel_requested()
    }

    pub fn request_cancel(&self) {
        self.cancel_flag.store(true, Ordering::Relaxed);
    }

    /// Start processing the input volume.
    ///
    /// Each 2D slice perpendicular to `filter.slice_axis` will be processed as a sinogram.
    /// For tomography data [angles, Y, X], use slice_axis=1 (Y) to process
    /// each [angles, X] sinogram.
    pub fn start_processing(&mut self, input: Volume3D, filter: PlaneFilter) {
        // Cancel any existing processing
        self.cancel();
        let PlaneFilter {
            mode,
            config,
            use_multiscale,
            slice_axis,
            sigma_data,
        } = &filter;
        crate::diagnostics::info(format_args!(
            "BM3D shape={:?} axis={slice_axis} mode={mode:?} multiscale={use_multiscale} sigma_data={sigma_data:?} {config:?}",
            input.original_shape()
        ));

        // Reset state
        self.cancel_flag = Arc::new(AtomicBool::new(false));
        self.processed_result = None;

        // Create channel for progress updates
        let (tx, rx) = channel();
        self.progress_rx = Some(rx);

        // Clone cancel flag for worker
        let cancel_flag = self.cancel_flag.clone();

        // Spawn worker thread
        let handle = thread::spawn(move || {
            process_volume_worker(input, filter, tx, cancel_flag);
        });

        self.worker_handle = Some(handle);
        self.state = ProcessingState::Processing {
            current_slice: 0,
            total_slices: 0,
        };
    }

    /// Request cancellation of current processing.
    ///
    /// Joins the worker, then drains its remaining progress messages so the
    /// terminal outcome reaches the state machine. Draining also preserves a
    /// result from a worker that finished just before the flag was seen.
    pub fn cancel(&mut self) {
        self.cancel_flag.store(true, Ordering::SeqCst);

        // Wait for worker to finish
        let join_result = self.worker_handle.take().map(|handle| handle.join());

        if let Some(rx) = self.progress_rx.take() {
            while let Ok(progress) = rx.try_recv() {
                self.apply_progress(progress);
            }
        }

        if join_result.is_some()
            && matches!(
                self.state,
                ProcessingState::Processing { .. } | ProcessingState::Volume { .. }
            )
        {
            self.state = match join_result {
                Some(Err(_)) => ProcessingState::Error(
                    "processing thread panicked before reporting a result".to_string(),
                ),
                _ => ProcessingState::Cancelled,
            };
        }
    }

    /// Apply one progress message to the state machine. Returns true when the
    /// message is terminal (worker finished, cancelled, or errored).
    fn apply_progress(&mut self, progress: ProcessingProgress) -> bool {
        match progress {
            ProcessingProgress::Volume { done, total } => {
                self.state = ProcessingState::Volume { done, total };
                false
            }
            ProcessingProgress::Started { total_slices } => {
                self.state = ProcessingState::Processing {
                    current_slice: 0,
                    total_slices,
                };
                false
            }
            ProcessingProgress::SliceComplete {
                slice_index,
                total_slices,
            } => {
                self.state = ProcessingState::Processing {
                    current_slice: slice_index + 1,
                    total_slices,
                };
                false
            }
            ProcessingProgress::Finished { result } => {
                self.processed_result = Some(result);
                self.state = ProcessingState::Completed;
                true
            }
            ProcessingProgress::Cancelled => {
                self.state = ProcessingState::Cancelled;
                true
            }
            ProcessingProgress::Error(msg) => {
                self.state = ProcessingState::Error(msg);
                true
            }
        }
    }

    /// Poll for progress updates. Call this each frame.
    pub fn poll_progress(&mut self) {
        let Some(rx) = self.progress_rx.take() else {
            return;
        };
        loop {
            let message = match rx.try_recv() {
                Ok(message) => message,
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    self.progress_rx = Some(rx);
                    return;
                }
                Err(_) => ProcessingProgress::Error("Processing thread stopped".into()),
            };
            if self.apply_progress(message) {
                self.worker_handle = None;
                return;
            }
        }
    }

    /// Reset state to idle.
    pub fn reset(&mut self) {
        self.cancel();
        self.state = ProcessingState::Idle;
        self.processed_result = None;
    }
}

/// Worker function that runs in background thread.
/// Processes the volume by iterating over `slice_axis` and applying BM3D to each 2D slice.
fn process_volume_worker(
    input: Volume3D,
    filter: PlaneFilter,
    tx: Sender<ProcessingProgress>,
    cancel_flag: Arc<AtomicBool>,
) {
    let PlaneFilter {
        mode,
        mut config,
        use_multiscale,
        slice_axis,
        sigma_data,
    } = filter;
    let first_slice = input.first_slice(slice_axis);
    if mode != RingRemovalMode::FourierSvd
        && let Err(error) = check_plane_size(
            input.original_shape(),
            slice_axis,
            config.bm3d_config.patch_size,
        )
    {
        let _ = tx.send(ProcessingProgress::Error(error));
        return;
    }
    let full = input.full_data();
    let input = input.raw_data();
    let shape = input.shape();
    let num_slices = shape[slice_axis];
    let shared_plans = if mode != RingRemovalMode::FourierSvd {
        Some(Bm3dPlans::new(
            config.bm3d_config.patch_size,
            config.bm3d_config.max_matches,
        ))
    } else {
        None
    };
    if mode != RingRemovalMode::FourierSvd
        && sigma_data.is_none()
        && config.bm3d_config.sigma_random <= 1e-6
        && num_slices > 0
        && resolve_reuse_volume_sigma()
    {
        let first_slice = full.index_axis(Axis(slice_axis), 0);
        let estimated = estimate_noise_sigma(first_slice).max(1e-3);
        config.bm3d_config.sigma_random = estimated;
    }

    let slice_error = |index: usize, error: String| {
        let number = first_slice + index + 1;
        ProcessingProgress::Error(format!("Failed to process slice {number}: {error}"))
    };
    if sigma_data.is_some()
        && let Some(index) = input
            .axis_iter(Axis(slice_axis))
            .position(|slice| slice.iter().any(|v| v.is_infinite()))
    {
        let _ = tx.send(slice_error(index, level::INFINITE.into()));
        return;
    }

    // Send start message
    if tx
        .send(ProcessingProgress::Started {
            total_slices: num_slices,
        })
        .is_err()
    {
        return;
    }

    // Allocate output with same shape as input
    let mut output = Array3::<f32>::zeros(input.raw_dim());
    let mut slice_buffer = if num_slices > 0 {
        let first_slice = input.index_axis(Axis(slice_axis), 0);
        Array2::<f32>::zeros(first_slice.dim())
    } else {
        Array2::<f32>::zeros((0, 0))
    };

    let mut counts = SliceCounts {
        removes_streaks: mode == RingRemovalMode::Streak,
        ..Default::default()
    };

    // Process slice by slice along the specified axis
    for slice_idx in 0..num_slices {
        // Check for cancellation
        if cancel_flag.load(Ordering::SeqCst) {
            let _ = tx.send(ProcessingProgress::Cancelled);
            return;
        }

        // Extract 2D slice along the slice_axis
        let slice_2d = input.index_axis(Axis(slice_axis), slice_idx);

        slice_buffer.assign(&slice_2d);
        counts.missing += slice_buffer.iter().filter(|v| v.is_nan()).count();
        let slice_view = slice_buffer.view();

        if let Some(sigma) = sigma_data {
            let level = match Level::of(slice_view, sigma) {
                Ok(level) => level,
                Err(error) => {
                    let _ = tx.send(slice_error(slice_idx, error));
                    return;
                }
            };
            // Below its limits the core estimates sigma. Above them the filter
            // suppresses the slice mean.
            let copied = match level {
                Level::Fraction(fraction) => {
                    config.bm3d_config.sigma_random = fraction;
                    None
                }
                Level::Constant => Some(&mut counts.constant),
                Level::TooLarge => Some(&mut counts.sigma_too_large),
                Level::TooSmall => Some(&mut counts.sigma_too_small),
            };
            if let Some(count) = copied {
                *count += 1;
                output
                    .index_axis_mut(Axis(slice_axis), slice_idx)
                    .assign(&slice_view);
                let progress = ProcessingProgress::SliceComplete {
                    slice_index: slice_idx,
                    total_slices: num_slices,
                };
                if tx.send(progress).is_err() {
                    return;
                }
                continue;
            }
        }

        // Process slice
        let result = match mode {
            // Generic mode always uses standard BM3D
            RingRemovalMode::Generic => {
                if let Some(plans) = shared_plans.as_ref() {
                    bm3d_ring_artifact_removal_with_plans(
                        slice_view,
                        mode,
                        &config.bm3d_config,
                        plans,
                    )
                } else {
                    bm3d_ring_artifact_removal(slice_view, mode, &config.bm3d_config)
                }
            }
            // Streak mode can use Multiscale if enabled via use_multiscale flag
            RingRemovalMode::Streak => {
                if use_multiscale {
                    if let Some(plans) = shared_plans.as_ref() {
                        multiscale_bm3d_streak_removal_with_plans(slice_view, &config, plans)
                    } else {
                        multiscale_bm3d_streak_removal(slice_view, &config)
                    }
                } else if let Some(plans) = shared_plans.as_ref() {
                    bm3d_ring_artifact_removal_with_plans(
                        slice_view,
                        mode,
                        &config.bm3d_config,
                        plans,
                    )
                } else {
                    bm3d_ring_artifact_removal(slice_view, mode, &config.bm3d_config)
                }
            }
            // MultiscaleStreak mode always uses multiscale processing
            RingRemovalMode::MultiscaleStreak => {
                if let Some(plans) = shared_plans.as_ref() {
                    multiscale_bm3d_streak_removal_with_plans(slice_view, &config, plans)
                } else {
                    multiscale_bm3d_streak_removal(slice_view, &config)
                }
            }
            RingRemovalMode::FourierSvd => {
                // Fourier-SVD requires f64 for precision
                let slice_f64 = slice_view.mapv(|x| x as f64);
                let fft_alpha = config.bm3d_config.fft_alpha as f64;
                let notch_width = config.bm3d_config.notch_width as f64;
                let result_f64 = fourier_svd_removal(slice_f64.view(), fft_alpha, notch_width);
                // Convert back to f32
                Ok(result_f64.mapv(|x| x as f32))
            }
        };

        match result {
            Ok(processed) => {
                counts.filtered += 1;
                // Copy result back to output at the correct position
                let mut out_slice = output.index_axis_mut(Axis(slice_axis), slice_idx);
                out_slice.assign(&processed);
            }
            Err(e) => {
                let _ = tx.send(slice_error(slice_idx, e));
                return;
            }
        }

        // Send progress update
        if tx
            .send(ProcessingProgress::SliceComplete {
                slice_index: slice_idx,
                total_slices: num_slices,
            })
            .is_err()
        {
            return;
        }
    }

    // Send completion
    let mut result = Volume3D::new(output);
    result.slice_counts = Arc::new(counts);
    let _ = tx.send(ProcessingProgress::Finished { result });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_filter() -> PlaneFilter {
        let mut config = MultiscaleConfig::<f32>::default();
        // Explicit sigma: keep the worker off the auto-estimation path.
        config.bm3d_config.sigma_random = 0.1;
        PlaneFilter {
            mode: RingRemovalMode::Streak,
            config,
            use_multiscale: false,
            slice_axis: 0,
            sigma_data: None,
        }
    }

    fn run(input: &Volume3D, filter: PlaneFilter) -> Result<Volume3D, String> {
        let mut manager = ProcessingManager::new();
        manager.start_processing(input.clone(), filter);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while manager.is_processing() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(1));
            manager.poll_progress();
        }
        match manager.state() {
            ProcessingState::Error(message) => Err(message.clone()),
            _ => Ok(manager.take_processed_result().unwrap()),
        }
    }

    /// 16-bit counts with one gray range per slice along `axis`.
    fn counts(axis: usize, ranges: &[f32]) -> Array3<f32> {
        let mut shape = [20, 22, 24];
        shape[axis] = ranges.len();
        Array3::from_shape_fn(shape, |(z, y, x)| {
            let level = (z * 7919 + y * 1047 + x * 31337 + z * y * x * 17) % 101;
            (900.0 + ranges[[z, y, x][axis]] * level as f32 / 100.0).round()
        })
    }

    fn data_params(mode: RingRemovalMode, axis: usize) -> crate::ui::Bm3dParameters {
        let mut params = crate::ui::Bm3dParameters::default();
        params.mode = mode;
        params.auto_sigma = false;
        params.sigma_random = 0.035;
        params.sigma_data = Some(3000.0);
        params.processing_axis = axis;
        params
    }

    #[test]
    fn data_sigma_is_the_same_level_on_slices_with_different_ranges() {
        for mode in [RingRemovalMode::Generic, RingRemovalMode::Streak] {
            for axis in 0..3 {
                let data = counts(axis, &[60000.0, 24000.0, 7000.0]);
                let input = Volume3D::from_input(data.clone());
                let params = data_params(mode, axis);
                let result = run(&input, params.plane_filter()).unwrap();
                assert_eq!(result.slice_counts.filtered, 3);
                for (i, slice) in data.axis_iter(Axis(axis)).enumerate() {
                    let slice = slice.to_owned();
                    let direct = |range: f32| {
                        let mut config = params.to_config();
                        config.sigma_random = 3000.0 / range;
                        bm3d_ring_artifact_removal(slice.view(), mode, &config).unwrap()
                    };
                    let min = slice.iter().copied().fold(f32::INFINITY, f32::min);
                    let max = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let filtered = result.raw_data().index_axis_move(Axis(axis), i).to_owned();
                    assert_eq!(
                        filtered,
                        direct(max - min),
                        "{mode:?} axis={axis} slice={i}"
                    );
                    if i > 0 {
                        assert_ne!(filtered, direct(60000.0));
                    }
                }
            }
        }
    }

    #[test]
    fn a_fraction_run_ignores_the_stored_data_sigma() {
        let data = counts(0, &[60000.0, 7000.0]);
        for mode in [RingRemovalMode::Generic, RingRemovalMode::Streak] {
            let mut params = data_params(mode, 0);
            params.sigma_units = crate::ui::SigmaUnits::Fraction;
            let result = run(&Volume3D::from_input(data.clone()), params.plane_filter()).unwrap();
            assert_eq!(params.to_config().sigma_random, 0.035);
            for (slice, filtered) in data.outer_iter().zip(result.raw_data().outer_iter()) {
                let expected = bm3d_ring_artifact_removal(slice, mode, &params.to_config());
                assert_eq!(filtered, expected.unwrap());
            }
        }
    }

    #[test]
    fn slices_that_sigma_does_not_suit_are_copied_and_counted() {
        // 3000 is over half of 5000 and below one millionth of 4e9.
        let data = counts(0, &[0.0, 5000.0, 60000.0, 4e9]);
        let input = Volume3D::from_input(data.clone());
        for mode in [RingRemovalMode::Generic, RingRemovalMode::Streak] {
            let result = run(&input, data_params(mode, 0).plane_filter()).unwrap();
            for (i, slice) in data.outer_iter().enumerate() {
                let same = result.raw_data().index_axis(Axis(0), i) == slice;
                assert_eq!(same, i != 2, "{mode:?} slice {i}");
            }
            let counts = &result.slice_counts;
            assert_eq!(
                (
                    counts.filtered,
                    counts.constant,
                    counts.sigma_too_large,
                    counts.sigma_too_small
                ),
                (1, 1, 1, 1)
            );
        }
    }

    #[test]
    fn planes_smaller_than_the_patch_are_refused_before_any_copy() {
        for mode in [RingRemovalMode::Generic, RingRemovalMode::Streak] {
            for axis in 0..3 {
                let mut params = data_params(mode, axis);
                params.sigma_data = Some(1.0);
                let volume = |shape: [usize; 3]| {
                    Volume3D::from_input(Array3::from_shape_fn(shape, |(z, y, x)| {
                        100.0 * ([z, y, x][axis] % 2) as f32
                    }))
                };
                let mut shape = [8; 3];
                shape[axis] = 3;
                let input = volume(shape);
                let result = run(&input, params.plane_filter()).unwrap();
                assert_eq!(result.raw_data(), input.raw_data());
                for short in (0..3).filter(|&a| a != axis) {
                    let mut shape = shape;
                    shape[short] = 1;
                    let error = run(&volume(shape), params.plane_filter()).err();
                    let error = error.unwrap_or_else(|| panic!("{mode:?} {axis} {shape:?}"));
                    assert!(error.contains("smaller than the patch"), "{error}");
                }
            }
        }
    }

    fn panel_text(app: &mut crate::App) -> String {
        use eframe::egui;
        let ctx = egui::Context::default();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(4000.0, 2000.0),
            )),
            ..Default::default()
        };
        let mut output = ctx.run_ui(input, |ui| app.show_processing_panel(ui, || None));
        output.textures_delta.clear();
        let text = output.shapes.iter().filter_map(|shape| match &shape.shape {
            egui::Shape::Text(text) => Some(text.galley.text().to_owned()),
            _ => None,
        });
        text.collect::<Vec<_>>().join("\n")
    }

    fn warnings(app: &mut crate::App) -> Vec<String> {
        let text = panel_text(app);
        let lines = text.lines().filter_map(|line| line.strip_prefix("⚠ "));
        lines.map(str::to_owned).collect()
    }

    fn finish(app: &mut crate::App) {
        while app.processing_manager.is_processing() {
            std::thread::sleep(std::time::Duration::from_millis(1));
            app.poll_processing();
        }
    }

    const TWO_TOO_LARGE: &str = "2 slices left unfiltered: sigma is more than half their gray range. Lower sigma to filter them.";
    const ONE_TOO_SMALL: &str =
        "1 slice left unfiltered: sigma is too small for its gray range. Raise sigma to filter it.";

    #[test]
    fn the_unfiltered_note_names_each_case() {
        use RingRemovalMode::{Generic, Streak};
        let with = |note: &str, streaks: &str| format!("{note} Streaks in {streaks} not removed.");
        for (mode, ranges, expected) in [
            (
                Generic,
                &[5000.0, 0.0, 60000.0, 4000.0][..],
                vec![TWO_TOO_LARGE.to_owned()],
            ),
            (Generic, &[4e9, 60000.0], vec![ONE_TOO_SMALL.to_owned()]),
            (
                Generic,
                &[4000.0, 4e9, 60000.0, 5000.0],
                vec![TWO_TOO_LARGE.to_owned(), ONE_TOO_SMALL.to_owned()],
            ),
            (
                Streak,
                &[4000.0, 4e9, 60000.0, 5000.0],
                vec![
                    TWO_TOO_LARGE.to_owned(),
                    with(ONE_TOO_SMALL, "these slices were"),
                ],
            ),
            (
                Streak,
                &[4e9, 60000.0],
                vec![with(ONE_TOO_SMALL, "this slice were")],
            ),
            (Generic, &[0.0, 60000.0], vec![]),
        ] {
            let mut app = crate::App::default();
            app.setup_volume(Volume3D::from_input(counts(1, ranges)));
            app.bm3d_params = data_params(mode, 1);
            app.start_processing(None, true);
            finish(&mut app);
            assert_eq!(warnings(&mut app), expected, "{mode:?} {ranges:?}");
        }
    }

    #[test]
    fn the_unfiltered_note_stays_until_a_run_replaces_the_result() {
        let mut ranges = [60000.0; 40];
        ranges[3] = 5000.0;
        ranges[7] = 4000.0;
        let mut app = crate::App::default();
        app.setup_volume(Volume3D::from_input(counts(1, &ranges)));
        app.bm3d_params = data_params(RingRemovalMode::Generic, 1);
        app.start_processing(None, true);
        finish(&mut app);
        assert_eq!(warnings(&mut app), [TWO_TOO_LARGE]);
        let kept = [format!("Last result · {TWO_TOO_LARGE}")];

        app.bm3d_params.sigma_data = Some(1000.0);
        app.start_processing(None, true);
        app.processing_manager.request_cancel();
        finish(&mut app);
        assert_eq!(app.processing_manager.state(), &ProcessingState::Cancelled);
        assert_eq!(warnings(&mut app), kept);

        let input = app.volume.take().unwrap();
        let small = crate::data::Bounds {
            start: [0; 3],
            end: [7, 40, 24],
        };
        app.volume = Some(input.crop(small).unwrap());
        app.start_processing(None, true);
        finish(&mut app);
        assert!(matches!(
            app.processing_manager.state(),
            ProcessingState::Error(_)
        ));
        assert_eq!(warnings(&mut app), kept);

        app.volume = Some(input);
        app.start_processing(None, true);
        finish(&mut app);
        assert_eq!(app.processing_manager.state(), &ProcessingState::Completed);
        assert_eq!(warnings(&mut app), Vec::<String>::new());
        assert!(!panel_text(&mut app).contains("Last result"));
    }

    #[test]
    fn data_sigma_stops_at_infinite_slices_and_a_fraction_does_not() {
        for bad in [f32::INFINITY, f32::NEG_INFINITY] {
            let mut data = counts(1, &[60000.0; 4]);
            data[[3, 0, 5]] = f32::NAN;
            data[[3, 2, 5]] = bad;
            let mut params = data_params(RingRemovalMode::Generic, 1);
            for input in [Volume3D::from_input(data.clone()), Volume3D::new(data)] {
                let error = run(&input, params.plane_filter()).err().unwrap();
                assert!(error.contains("slice 3:"), "{error}");
                let bounds = crate::data::Bounds {
                    start: [0, 1, 0],
                    end: input.original_shape(),
                };
                let crop = input.crop(bounds).unwrap();
                let cropped = run(&crop, params.plane_filter()).err().unwrap();
                assert_eq!(cropped, error);
                let clean = crate::data::Bounds {
                    end: [20, 2, 24],
                    ..bounds
                };
                let crop = input.crop(clean).unwrap();
                assert!(run(&crop, params.plane_filter()).is_ok());
                assert!(error.contains("infinite value"), "{error}");
            }
            let mut app = crate::App {
                bm3d_params: data_params(RingRemovalMode::Generic, 1),
                ..Default::default()
            };
            let mut data = counts(1, &[60000.0; 4]);
            data[[3, 2, 5]] = bad;
            app.setup_volume(Volume3D::from_input(data.clone()));
            app.start_processing(None, true);
            while app.processing_manager.is_processing() {
                std::thread::sleep(std::time::Duration::from_millis(1));
                app.poll_processing();
            }
            let step = "Check the input for NaN, infinity or extreme values.";
            assert!(format!("{:?}", app.error).contains(step));
            params.sigma_units = crate::ui::SigmaUnits::Fraction;
            assert!(run(&Volume3D::from_input(data), params.plane_filter()).is_ok());
        }
    }

    #[test]
    fn nan_pixels_are_counted_and_filled_for_every_method_and_noise_setting() {
        use crate::ui::SigmaUnits;
        let mut data = counts(1, &[60000.0, 5000.0, 60000.0, 60000.0]);
        data[[3, 0, 5]] = f32::NAN;
        data[[4, 1, 5]] = f32::NAN;
        data.index_axis_mut(Axis(1), 2).fill(f32::NAN);
        let missing = 2 + 20 * 24;
        for mode in [
            RingRemovalMode::Generic,
            RingRemovalMode::Streak,
            RingRemovalMode::MultiscaleStreak,
            RingRemovalMode::FourierSvd,
        ] {
            for (auto, units) in [
                (true, SigmaUnits::Fraction),
                (false, SigmaUnits::Fraction),
                (false, SigmaUnits::Data),
            ] {
                let mut params = data_params(mode, 1);
                params.auto_sigma = auto;
                params.sigma_units = units;
                let mut app = crate::App {
                    bm3d_params: params,
                    ..Default::default()
                };
                app.setup_volume(Volume3D::from_input(data.clone()));
                app.start_processing(None, true);
                finish(&mut app);
                let note = format!(
                    "{missing} NaN pixels in the processed slices. They stay NaN in the result."
                );
                assert!(
                    warnings(&mut app).contains(&note),
                    "{mode:?} {auto} {units:?}"
                );
                let result = app.processed_volume.unwrap();
                for (before, after) in data.iter().zip(result.raw_data()) {
                    assert_eq!(before.is_nan(), after.is_nan(), "{mode:?} {auto} {units:?}");
                }
                let changed = |z: usize, x: usize| result.raw_data()[[z, 0, x]] != data[[z, 0, x]];
                assert!((2..5).any(|z| changed(z, 4)), "{mode:?} {auto} {units:?}");
            }
        }
    }

    /// Cancelling mid-run must leave a state the UI can act on.
    #[test]
    fn cancel_leaves_an_actionable_state() {
        let volume = Array3::<f32>::from_elem((64, 64, 65), 0.5);
        let mut manager = ProcessingManager::new();
        manager.start_processing(Volume3D::new(volume), test_filter());
        manager.cancel();
        assert!(
            !manager.is_processing(),
            "cancel left the manager stuck in Processing: {:?}",
            manager.state()
        );
        assert!(matches!(
            manager.state(),
            ProcessingState::Cancelled | ProcessingState::Completed
        ));
    }

    /// A worker that finished before the cancel request must keep its result:
    /// the drain applies the Finished message.
    #[test]
    fn cancel_after_completion_keeps_the_result() {
        let volume = Array3::<f32>::from_elem((2, 32, 33), 0.5);
        let mut manager = ProcessingManager::new();
        manager.start_processing(Volume3D::new(volume), test_filter());
        // Wait for the worker to finish before cancelling, so the drain
        // decides the outcome.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while manager
            .worker_handle
            .as_ref()
            .is_some_and(|handle| !handle.is_finished())
            && std::time::Instant::now() < deadline
        {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        manager.cancel();
        assert!(matches!(manager.state(), ProcessingState::Completed));
        assert!(manager.take_processed_result().is_some());
    }

    /// The normal completion path through poll_progress works.
    #[test]
    fn poll_reaches_completed_and_delivers_result() {
        let volume = Array3::<f32>::from_elem((2, 32, 33), 0.5);
        let mut manager = ProcessingManager::new();
        manager.start_processing(Volume3D::new(volume), test_filter());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while manager.is_processing() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(20));
            manager.poll_progress();
        }
        assert!(matches!(manager.state(), ProcessingState::Completed));
        assert!(manager.take_processed_result().is_some());
    }

    #[test]
    fn run_anyway_survives_committing_a_focused_editor() {
        use eframe::egui::{self, Event, Role, accesskit};

        let mut app = crate::App::default();
        app.bm3d_params.volumetric = true;
        app.volume = Some(Volume3D::from_input(Array3::ones((6, 6, 6))));
        app.start_processing(Some(1), false);
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut frame = |events| {
            let input = egui::RawInput {
                events,
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| app.show_processing_panel(ui, || Some(1)));
            output.textures_delta.clear();
            output.platform_output.accesskit_update.unwrap()
        };
        let initial = frame(vec![]);
        let id = |tree: &accesskit::TreeUpdate, role, label| {
            tree.nodes
                .iter()
                .find(|(_, n)| n.role() == role && n.label() == Some(label))
                .unwrap()
                .0
        };
        let action = |target_node, action| {
            Event::AccessKitActionRequest(accesskit::ActionRequest {
                action,
                target_tree: initial.tree_id,
                target_node,
                data: None,
            })
        };
        frame(vec![action(
            id(&initial, Role::CheckBox, "Expert mode"),
            accesskit::Action::Click,
        )]);
        let tree = frame(vec![]);
        let slider = id(&tree, Role::Slider, "Detail");
        let (editor, _) = tree
            .nodes
            .iter()
            .find(|(_, n)| n.role() == Role::SpinButton && n.labelled_by().contains(&slider))
            .unwrap();
        frame(vec![action(*editor, accesskit::Action::Focus)]);
        frame(vec![action(
            id(&tree, Role::Button, "Run anyway"),
            accesskit::Action::Click,
        )]);
        frame(vec![]);
        assert!(app.processing_manager.is_processing());
        assert!(app.memory_warning.is_none());
        app.processing_manager.cancel();
    }

    #[test]
    fn bm4d_warning_holds_the_run_until_overridden() {
        let mut app = crate::App::default();
        app.bm3d_params.volumetric = true;
        app.volume = Some(Volume3D::from_input(Array3::ones((6, 6, 6))));
        app.start_processing(Some(1), false);
        assert!(!app.processing_manager.is_processing());
        assert!(app.memory_warning.as_ref().unwrap().contains("crop"));
        app.start_processing(Some(1), true);
        assert!(app.processing_manager.is_processing());
        assert!(app.memory_warning.is_none());
        app.processing_manager.cancel();
    }

    #[test]
    fn cancel_during_second_detail_pass_discards_the_volume() {
        let mut manager = ProcessingManager::new();
        let data = Array3::from_shape_fn((8, 8, 8), |(z, y, x)| {
            ((31 * z + 23 * y + 11 * x) % 37) as f32
        });
        // With one slab and equal grids, the second filter starts halfway through.
        let options = Bm4dOptions {
            detail: 0.5,
            sigma: Some(1.0),
            slab_depth: Some(8),
            ..Default::default()
        };
        let (tx, rx) = channel();
        manager.progress_rx = Some(rx);
        let result = bm4d::filter_with_progress(
            &Volume3D::new(data),
            options,
            &manager.cancel_flag,
            |done, total| {
                tx.send(ProcessingProgress::Volume { done, total }).unwrap();
                if done > total / 2 && done < total {
                    manager.request_cancel();
                }
                Ok(())
            },
        );
        assert!(matches!(result, Ok(None)));
        tx.send(bm4d::outcome(result)).unwrap();
        manager.poll_progress();
        assert_eq!(manager.state(), &ProcessingState::Cancelled);
        assert!(manager.take_processed_result().is_none());
        assert!(!manager.cancelling());
        assert!(manager.progress_rx.is_none());
    }

    #[test]
    fn automatic_sigma_errors_point_to_the_input() {
        for sigma in [None, Some(0.0)] {
            let mut app = crate::App::default();
            app.bm3d_params.volumetric = true;
            app.bm3d_params.volume_options.sigma = sigma;
            let (tx, rx) = channel();
            app.processing_manager.progress_rx = Some(rx);
            app.processing_manager.state = ProcessingState::Volume { done: 0, total: 0 };
            let message = "normalized sigma must be finite and nonnegative";
            tx.send(ProcessingProgress::Error(message.into())).unwrap();
            app.poll_processing();
            assert_eq!(
                app.error,
                Some(
                    crate::ErrorNotice::new(
                        "Processing failed.",
                        "Check the input for NaN, infinity or extreme values.",
                    )
                    .with_details(message)
                )
            );
        }
    }

    #[test]
    fn bm4d_retries_keep_the_last_good_volume_until_success() {
        let mut app = crate::App::default();
        app.bm3d_params.volumetric = true;
        app.windows.set_linked(false, true);
        app.windows
            .edit(false)
            .apply_interval(&ndarray::array![[4., 8.]], None, 95);
        app.save_dialog.format = crate::SaveFormat::Sequence;
        let mut run = |value: f32, cancel: bool, expected: f32| {
            let input = Volume3D::new(Array3::from_elem((5, 5, 5), value));
            app.volume = Some(input.clone());
            let (tx, rx) = channel();
            app.processing_manager.progress_rx = Some(rx);
            app.processing_manager.state = ProcessingState::Volume { done: 0, total: 0 };
            let status = bm4d::filter(
                &input,
                Bm4dOptions::default(),
                &AtomicBool::new(cancel),
                &tx,
            );
            tx.send(bm4d::outcome(status)).unwrap();
            app.poll_processing();
            assert_eq!(app.windows.limits(), [(4.1, 7.9), (expected, expected)]);
            assert_eq!(app.save_dialog.format, crate::SaveFormat::Sequence);
            assert!(
                app.processed_volume
                    .as_ref()
                    .unwrap()
                    .raw_data()
                    .iter()
                    .all(|&v| v == expected)
            );
            app.processing_manager.state().clone()
        };
        assert_eq!(run(1.0, false, 1.0), ProcessingState::Completed);
        assert!(matches!(
            run(f32::NAN, false, 1.0),
            ProcessingState::Error(_)
        ));
        assert_eq!(run(2.0, true, 1.0), ProcessingState::Cancelled);
        assert_eq!(run(3.0, false, 3.0), ProcessingState::Completed);
    }
}
