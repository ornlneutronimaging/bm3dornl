mod bm4d;
use crate::data::Volume3D;
use bm3d_core::bm4d::Bm4dOptions;
use bm3d_core::orchestration::bm3d_ring_artifact_removal_with_plans;
use bm3d_core::{
    Bm3dPlans, MultiscaleConfig, RingRemovalMode, bm3d_ring_artifact_removal, estimate_noise_sigma,
    fourier_svd::fourier_svd_removal, multiscale_bm3d_streak_removal,
    multiscale_bm3d_streak_removal_with_plans,
};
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
    /// `slice_axis` specifies which axis to iterate over for processing.
    /// Each 2D slice perpendicular to this axis will be processed as a sinogram.
    /// For tomography data [angles, Y, X], use slice_axis=1 (Y) to process
    /// each [angles, X] sinogram.
    pub fn start_processing(
        &mut self,
        input: Volume3D,
        mode: RingRemovalMode,
        config: MultiscaleConfig<f32>,
        use_multiscale: bool,
        slice_axis: usize,
    ) {
        // Cancel any existing processing
        self.cancel();
        crate::diagnostics::info(format_args!(
            "BM3D shape={:?} axis={slice_axis} mode={mode:?} multiscale={use_multiscale} {config:?}",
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
            process_volume_worker(
                input,
                mode,
                config,
                use_multiscale,
                slice_axis,
                tx,
                cancel_flag,
            );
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
    mode: RingRemovalMode,
    config: MultiscaleConfig<f32>,
    use_multiscale: bool,
    slice_axis: usize,
    tx: Sender<ProcessingProgress>,
    cancel_flag: Arc<AtomicBool>,
) {
    let mut config = config;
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
        && config.bm3d_config.sigma_random <= 1e-6
        && num_slices > 0
        && resolve_reuse_volume_sigma()
    {
        let first_slice = full.index_axis(Axis(slice_axis), 0);
        let estimated = estimate_noise_sigma(first_slice).max(1e-3);
        config.bm3d_config.sigma_random = estimated;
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
        let slice_view = slice_buffer.view();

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
                // Copy result back to output at the correct position
                let mut out_slice = output.index_axis_mut(Axis(slice_axis), slice_idx);
                out_slice.assign(&processed);
            }
            Err(e) => {
                let _ = tx.send(ProcessingProgress::Error(format!(
                    "Failed to process slice {}: {}",
                    slice_idx, e
                )));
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
    let _ = tx.send(ProcessingProgress::Finished {
        result: Volume3D::new(output),
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config() -> MultiscaleConfig<f32> {
        let mut config = MultiscaleConfig::<f32>::default();
        // Explicit sigma: keep the worker off the auto-estimation path.
        config.bm3d_config.sigma_random = 0.1;
        config
    }

    /// Cancelling mid-run must leave a state the UI can act on.
    #[test]
    fn cancel_leaves_an_actionable_state() {
        let volume = Array3::<f32>::from_elem((64, 64, 65), 0.5);
        let mut manager = ProcessingManager::new();
        manager.start_processing(
            Volume3D::new(volume),
            RingRemovalMode::Streak,
            test_config(),
            false,
            0,
        );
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
        manager.start_processing(
            Volume3D::new(volume),
            RingRemovalMode::Streak,
            test_config(),
            false,
            0,
        );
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
        manager.start_processing(
            Volume3D::new(volume),
            RingRemovalMode::Streak,
            test_config(),
            false,
            0,
        );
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
