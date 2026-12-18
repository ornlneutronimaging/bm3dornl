use crate::data::Volume3D;
use crate::export::{ExportJob, ExportStatus, SaveDataType, SaveFormat, SaveRequest};
use crate::ui::{ErrorNotice, colors};
use eframe::egui;
use std::path::PathBuf;

/// Save progress state
#[derive(Default)]
enum SaveState {
    #[default]
    Idle,
    Completed {
        path: PathBuf,
    },
    Saving(ExportJob),
    Error(ErrorNotice),
}

/// Save dialog state and UI
pub struct SaveDialog {
    pub is_open: bool,
    pub data_type: SaveDataType,
    pub format: SaveFormat,
    pub hdf5_dataset_path: String,
    state: SaveState,
    return_to_app: bool,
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
            return_to_app: false,
        }
    }

    pub fn completed(&self) -> bool {
        matches!(self.state, SaveState::Completed { .. })
    }

    pub fn saving(&self) -> bool {
        matches!(self.state, SaveState::Saving(_))
    }

    pub fn start(
        &mut self,
        request: SaveRequest,
        original: Volume3D,
        processed: Option<Volume3D>,
        return_to_app: bool,
    ) {
        self.return_to_app = return_to_app;
        self.is_open = true;
        self.state = SaveState::Saving(ExportJob::start(request, original, processed));
    }

    pub fn cancel(&mut self) {
        if let SaveState::Saving(job) = &self.state {
            job.cancel();
        } else {
            self.close();
        }
    }

    pub fn open(&mut self) {
        if self.saving() {
            return;
        }
        self.is_open = true;
        self.state = SaveState::Idle;
    }

    pub fn close(&mut self) {
        self.is_open = false;
    }

    pub fn poll_export(&mut self, ctx: &egui::Context) {
        if let SaveState::Saving(job) = &self.state {
            if let Some(result) = job.poll() {
                self.state = match result {
                    Ok(ExportStatus::Saved(path)) => {
                        if self.return_to_app {
                            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                        }
                        SaveState::Completed { path }
                    }
                    Ok(ExportStatus::Cancelled) => SaveState::Idle,
                    Ok(ExportStatus::PermissionsNotSet { path, error }) => SaveState::Error(
                        ErrorNotice::custom(
                            "Could not set TIFF sequence permissions.",
                            format!("The slices were saved in {}.", path.display()),
                            "Its permissions could not be set, so only you can open it. Change its permissions to share it.",
                        )
                        .with_details(error),
                    ),
                    Ok(ExportStatus::Retained {saved,error}) if error.starts_with(crate::export::UNSAFE_DRIVE) => SaveState::Error(
                        ErrorNotice::new(crate::export::UNSAFE_DRIVE, format!("The slices are saved in {}. Rename it yourself.",saved.display())).with_details(error)
                    ),
                    Ok(ExportStatus::Retained { saved, error }) => {
                        let summary = if self.return_to_app {
                            "Could not return data to the main application."
                        } else {
                            "Could not publish the export."
                        };
                        SaveState::Error(
                            ErrorNotice::new(summary, format!("Complete export kept at {}", saved.display()))
                                .with_details(format!("{error}\nSaved export: {}", saved.display())),
                        )
                    }
                    Ok(ExportStatus::Conflict { requested, saved }) => SaveState::Error(
                        ErrorNotice::new(
                            "The destination changed during export. Your export was saved separately.",
                            format!(
                                "Your export is named {} in the same folder.",
                                saved.file_name().unwrap_or_default().to_string_lossy()
                            ),
                        )
                        .with_details(format!(
                            "Requested path: {}\nSaved export: {}",
                            requested.display(),
                            saved.display()
                        )),
                    ),
                    Err(message) if message.ends_with(crate::export::SLICE_ADVICE) => SaveState::Error(
                        ErrorNotice::new("Could not save the TIFF sequence.",message),
                    ),
                    Err(message) if matches!(message.as_str(), crate::data::TARGET_CONFLICT | crate::data::UNKNOWN_SOURCES) => SaveState::Error(
                        ErrorNotice::new("Could not save the volume.",message),
                    ),
                    Err(message) => SaveState::Error(
                        ErrorNotice::new(
                            "Could not save the volume.",
                            "Choose a new destination away from the inputs. Check free space and write permissions.",
                        )
                        .with_details(message),
                    ),
                };
            } else {
                if ctx.input(|i| i.viewport().close_requested()) {
                    ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                }
                ctx.request_repaint_after(std::time::Duration::from_millis(100));
            }
        }
    }

    fn request(&mut self, path: PathBuf) -> Option<SaveRequest> {
        match SaveRequest::new(
            path,
            self.data_type,
            self.format,
            self.hdf5_dataset_path.clone(),
        ) {
            Ok(request) => Some(request),
            Err(message) => {
                let advice = if self.format == SaveFormat::Sequence {
                    "Existing destinations are protected."
                } else {
                    "Choose a regular file or a new path."
                };
                self.state = SaveState::Error(ErrorNotice::custom(
                    "Invalid export destination.",
                    message,
                    advice,
                ));
                None
            }
        }
    }

    /// Show save dialog. Returns Some(SaveRequest) if user confirms save.
    pub fn show(
        &mut self,
        ctx: &egui::Context,
        has_processed: bool,
        crop: bool,
    ) -> Option<SaveRequest> {
        if !self.is_open {
            return None;
        }

        let mut save_request = None;
        let mut should_close = false;

        egui::Window::new(if crop {"Save region crop"} else {"Save Volume"})
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.set_min_width(300.0);
                if crop {ui.label("Only the selected region will be saved.");}

                match &mut self.state {
                    SaveState::Saving(job) => {
                        let done = job.done();
                        let total = job.total;
                        let text = if done == total {
                            format!("Wrote {total} planes. Finishing export…")
                        } else {
                            format!("Saved {done} of {total} planes")
                        };
                        ui.label(text);
                        ui.add(egui::ProgressBar::new(done as f32 / total.max(1) as f32));
                        if ui.button("Cancel export").clicked() {
                            job.cancel();
                        }
                    }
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
                    SaveState::Error(notice) => {
                        should_close = notice.show(ui) || ui.button("Close").clicked();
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
                            let label=ui.label("Format:").on_hover_text("Select output file format");
                            egui::ComboBox::from_id_salt("save_format")
                                .selected_text(self.format.name())
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(&mut self.format, SaveFormat::Tiff, "TIFF Stack")
                                        .on_hover_text("Multi-page TIFF with 32-bit float values; large stacks are saved as BigTIFF automatically");
                                    ui.selectable_value(&mut self.format, SaveFormat::Sequence, "TIFF sequence")
                                        .on_hover_text("One 32-bit float TIFF per slice in a new folder");
                                    ui.selectable_value(&mut self.format, SaveFormat::Hdf5, "HDF5")
                                        .on_hover_text("HDF5 file with single dataset");
                                }).response.labelled_by(label.id);
                        });

                        if self.format == SaveFormat::Sequence {
                            ui.label("Name a new folder for the slices.\nSource names are kept when available.");
                        }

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

                            let sequence = self.format == SaveFormat::Sequence;
                            if ui.button(if sequence {"Save folder…"} else {"Save..."}).clicked() {
                                let dialog = rfd::FileDialog::new();
                                let dialog = if sequence {
                                    dialog.set_title("Name a new TIFF sequence folder").set_file_name(if crop {"crop-slices"} else {"slices"})
                                } else {
                                    let ext = self.format.extension();
                                    dialog.add_filter(self.format.name(), &[ext]).set_file_name(format!("{}.{ext}",if crop {"crop"}else{"volume"}))
                                };
                                if let Some(path) = dialog.save_file() {
                                    save_request = self.request(path);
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

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use eframe::App as _;
    use egui::{ViewportCommand, ViewportEvent, ViewportId};

    pub(crate) fn sequence_permissions_notice() -> ErrorNotice {
        let (job, tx) = ExportJob::channel(1);
        let mut dialog = SaveDialog {
            format: SaveFormat::Sequence,
            state: SaveState::Saving(job),
            ..Default::default()
        };
        tx.send(Ok(ExportStatus::PermissionsNotSet {
            path: "private/slices".into(),
            error: "private error details".into(),
        }))
        .unwrap();
        dialog.poll_export(&egui::Context::default());
        let SaveState::Error(notice) = dialog.state else {
            panic!("Expected a permissions warning")
        };
        notice
    }

    #[test]
    fn sequence_permissions_notice_keeps_the_path_and_error_on_screen() {
        assert_eq!(sequence_permissions_notice(), ErrorNotice::new(
            "The slices were saved in private/slices.",
            "Its permissions could not be set, so only you can open it. Change its permissions to share it.",
        ).with_details("private error details"));
    }

    pub(crate) fn sequence_destination_notice() -> ErrorNotice {
        let dir = tempfile::tempdir().unwrap();
        let mut dialog = SaveDialog {
            format: SaveFormat::Sequence,
            ..Default::default()
        };
        assert!(dialog.request(dir.path().to_owned()).is_none());
        let SaveState::Error(notice) = dialog.state else {
            panic!("Expected a destination warning")
        };
        notice
    }

    #[test]
    fn sequence_destination_notice_explains_existing_folder_protection() {
        assert_eq!(
            sequence_destination_notice(),
            ErrorNotice::new(
                "Choose a new folder name. TIFF sequences cannot replace existing folders or files.",
                "Existing destinations are protected.",
            )
        );
    }

    #[test]
    fn sequence_export_vetoes_close_until_cancellation_finishes() {
        let mut app = crate::App::default();
        let mut frame = eframe::Frame::_new_kittest();
        let ctx = egui::Context::default();
        let mut input = egui::RawInput::default();
        input
            .viewports
            .entry(ViewportId::ROOT)
            .or_default()
            .events
            .push(ViewportEvent::Close);
        app.save_dialog.open();
        app.save_dialog.format = SaveFormat::Sequence;
        let (job, tx) = ExportJob::channel(3);
        app.save_dialog.state = SaveState::Saving(job);
        app.save_dialog.cancel();
        assert!(app.save_dialog.saving());
        assert!(!app.can_start_job());
        let output = ctx.run_logic(&input, |ctx| app.logic(ctx, &mut frame));
        assert!(
            output.viewport_commands[&ViewportId::ROOT].contains(&ViewportCommand::CancelClose)
        );
        tx.send(Ok(ExportStatus::Cancelled)).unwrap();
        app.save_dialog.poll_export(&ctx);
        assert!(matches!(app.save_dialog.state, SaveState::Idle));
        assert_eq!(app.save_dialog.format, SaveFormat::Sequence);
        app.save_dialog.cancel();
        assert!(app.can_start_job());
    }

    #[test]
    fn dialog_sequence_save_keeps_a_destination_that_appears() {
        use crate::export::hooks::{self, Hook};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("slices");
        hooks::add(&path, Hook::Occupy);
        let request = SaveRequest::new(
            path.clone(),
            crate::export::SaveDataType::Processed,
            SaveFormat::Sequence,
            String::new(),
        )
        .unwrap();
        let volume = Volume3D::new(ndarray::Array3::zeros((2, 3, 4)));
        let mut dialog = SaveDialog::default();
        dialog.start(request, volume.clone(), Some(volume), false);
        let ctx = egui::Context::default();
        let start = std::time::Instant::now();
        while dialog.saving() {
            dialog.poll_export(&ctx);
            assert!(start.elapsed().as_secs() < 5);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(matches!(dialog.state, SaveState::Error(_)));
        assert_eq!(path.read_dir().unwrap().count(), 0);
        let staged: Vec<_> = dir
            .path()
            .read_dir()
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|entry| entry != &path)
            .collect();
        assert_eq!(staged.len(), 1);
        assert_eq!(staged[0].read_dir().unwrap().count(), 2);
    }

    #[test]
    fn hidden_export_vetoes_close_and_only_returns_after_success() {
        let ctx = egui::Context::default();
        let mut app = crate::App::default();
        let mut frame = eframe::Frame::_new_kittest();
        let mut input = egui::RawInput::default();
        let viewport = input.viewports.entry(ViewportId::ROOT).or_default();
        viewport.minimized = Some(true);
        viewport.events.push(ViewportEvent::Close);
        let (job, tx) = ExportJob::channel(4);
        app.save_dialog.state = SaveState::Saving(job);
        app.save_dialog.return_to_app = true;
        let output = ctx.run_logic(&input, |ctx| app.logic(ctx, &mut frame));
        assert!(
            output.viewport_commands[&ViewportId::ROOT].contains(&ViewportCommand::CancelClose)
        );
        tx.send(Ok(ExportStatus::Cancelled)).unwrap();
        let output = ctx.run_logic(&egui::RawInput::default(), |ctx| app.logic(ctx, &mut frame));
        assert!(
            output
                .viewport_commands
                .values()
                .all(|cmds| !cmds.contains(&ViewportCommand::Close))
        );
        let (job, tx) = ExportJob::channel(4);
        app.save_dialog.state = SaveState::Saving(job);
        tx.send(Ok(ExportStatus::Retained {
            saved: "recovery.h5".into(),
            error: "Cannot rename".into(),
        }))
        .unwrap();
        let output = ctx.run_logic(&egui::RawInput::default(), |ctx| app.logic(ctx, &mut frame));
        assert!(
            output
                .viewport_commands
                .values()
                .all(|cmds| !cmds.contains(&ViewportCommand::Close))
        );
        let SaveState::Error(notice) = &app.save_dialog.state else {
            panic!("Expected a return error")
        };
        assert_eq!(
            notice,
            &ErrorNotice::new(
                "Could not return data to the main application.",
                "Complete export kept at recovery.h5",
            )
            .with_details("Cannot rename\nSaved export: recovery.h5")
        );
        let (job, tx) = ExportJob::channel(4);
        app.save_dialog.state = SaveState::Saving(job);
        tx.send(Ok(ExportStatus::Saved("completed.h5".into())))
            .unwrap();
        let output = ctx.run_logic(&egui::RawInput::default(), |ctx| app.logic(ctx, &mut frame));
        assert!(output.viewport_commands[&ViewportId::ROOT].contains(&ViewportCommand::Close));
    }
}
