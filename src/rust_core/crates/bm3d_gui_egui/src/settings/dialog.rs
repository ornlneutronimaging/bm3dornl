use super::Settings;
use crate::{App, data::Volume3D, ui::ErrorNotice};
use eframe::egui;
use std::{path::Path, sync::mpsc};

enum Action {
    Loaded(Box<Settings>),
    Saved,
    Cancelled,
}

type Outcome = Result<Action, String>;
pub struct SettingsJob {
    result: mpsc::Receiver<Outcome>,
}

fn write(path: &Path, text: &str, input: Option<&Volume3D>) -> Result<(), String> {
    if !path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("toml"))
    {
        return Err("Choose a file with the .toml extension.".into());
    }
    crate::export::SettingsTarget::select(path, input)?.write(text)
}

fn choose(save: Option<Settings>, input: Option<&Volume3D>) -> Outcome {
    let dialog = rfd::FileDialog::new().add_filter("TOML settings", &["toml"]);
    if let Some(settings) = save {
        let text = settings.encode()?;
        if let Some(path) = dialog
            .set_title("Save settings")
            .set_file_name("settings.toml")
            .save_file()
        {
            write(&path, &text, input)?;
            return Ok(Action::Saved);
        }
    } else if let Some(path) = dialog.set_title("Load settings").pick_file() {
        return Settings::read(&path).map(Box::new).map(Action::Loaded);
    }
    Ok(Action::Cancelled)
}

impl App {
    pub(crate) fn install_settings(&mut self, s: Settings) -> Result<(), String> {
        if let Some(input) = &self.volume {
            s.check_input(input, s.region.is_some())?;
        }
        s.apply(&mut self.bm3d_params);
        self.detector = s.detector;
        self.last_region = s.region;
        self.memory_warning = None;
        self.pending_memory_override = None;
        self.pending_region = false;
        self.error = None;
        Ok(())
    }

    pub(crate) fn settings_controls(&mut self, ui: &mut egui::Ui) {
        ui.add_enabled_ui(self.can_start_job(), |ui| {
            if ui
                .button("Load settings…")
                .on_hover_text("Load a TOML file. Load detector settings before opening TIFF data.")
                .clicked()
            {
                self.begin_settings(None);
                ui.ctx().request_repaint();
            }
            let hint = if self.last_region.is_some() {
                "Save method, detector and test region as TOML"
            } else {
                "Save method and detector settings as TOML"
            };
            if ui
                .add_enabled(!self.saving_blocked(), egui::Button::new("Save settings…"))
                .on_hover_text(hint)
                .on_disabled_hover_text(if self.saving_blocked() {
                    crate::data::UNKNOWN_SOURCES
                } else {
                    "Wait for the current job to finish."
                })
                .clicked()
            {
                self.pending_settings = true;
                ui.ctx().request_discard("Commit parameters before saving");
                ui.ctx().request_repaint();
            }
        });
    }

    fn begin_settings(&mut self, save: Option<Settings>) {
        let (tx, result) = mpsc::channel();
        self.settings_job = Some(SettingsJob { result });
        let input = self.volume.clone();
        std::thread::spawn(move || {
            let _ = tx.send(choose(save, input.as_ref()));
        });
    }

    pub(crate) fn save_parameters(&mut self) {
        if self.can_start_job() && !self.saving_blocked() {
            if let Some(message) = self.bm3d_params.validation_error(None) {
                self.error = Some(ErrorNotice::new("Cannot save settings.", message));
                return;
            }
            self.begin_settings(Some(Settings::capture(
                &self.bm3d_params,
                self.detector,
                self.last_region,
            )));
        }
    }

    pub(crate) fn poll_settings(&mut self, ctx: &egui::Context) {
        let Some(job) = &self.settings_job else {
            return;
        };
        if ctx.input(|i| i.viewport().close_requested()) {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
        }
        let result = match job.result.try_recv() {
            Ok(action) => action,
            Err(mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(std::time::Duration::from_millis(100));
                return;
            }
            Err(mpsc::TryRecvError::Disconnected) => Err("Settings worker stopped.".into()),
        };
        self.settings_job = None;
        let result = result.and_then(|action| match action {
            Action::Loaded(s) => self.install_settings(*s),
            Action::Saved | Action::Cancelled => Ok(()),
        });
        if let Err(message) = result {
            self.error = Some(ErrorNotice::new(
                "Could not apply or save settings.",
                message,
            ));
        }
        ctx.request_repaint();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_worker_guards_close_cancel_and_failed_reads() {
        let mut app = App::default();
        let ctx = egui::Context::default();
        let (tx, result) = mpsc::channel();
        app.settings_job = Some(SettingsJob { result });
        assert!(!app.can_start_job());
        let mut input = egui::RawInput::default();
        input
            .viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .events
            .push(egui::ViewportEvent::Close);
        let output = ctx.run_logic(&input, |ctx| app.poll_settings(ctx));
        assert!(
            output.viewport_commands[&egui::ViewportId::ROOT]
                .contains(&egui::ViewportCommand::CancelClose)
        );
        tx.send(Ok(Action::Cancelled)).unwrap();
        app.poll_settings(&ctx);
        assert!(app.can_start_job());
        assert!(app.error.is_none());
        let (tx, result) = mpsc::channel();
        app.settings_job = Some(SettingsJob { result });
        let mode = app.bm3d_params.mode;
        tx.send(Err("invalid version".into())).unwrap();
        app.poll_settings(&ctx);
        assert_eq!(app.bm3d_params.mode, mode);
        assert!(app.error.is_some());
    }

    #[test]
    fn settings_conflict_keeps_both_files() {
        for exists in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("new.toml");
            if exists {
                std::fs::write(&path, "original").unwrap();
            }
            let target = crate::export::SettingsTarget::select(&path, None).unwrap();
            if exists {
                std::fs::rename(&path, dir.path().join("previous")).unwrap();
            }
            std::fs::write(&path, "other").unwrap();
            let error = target.write("mine").unwrap_err();
            assert_eq!(std::fs::read_to_string(&path).unwrap(), "other");
            let kept = dir
                .path()
                .read_dir()
                .unwrap()
                .flatten()
                .find(|p| p.file_name().to_string_lossy().starts_with("bm3dornl-"))
                .unwrap()
                .path();
            assert!(error.contains(&*kept.to_string_lossy()));
            assert_eq!(std::fs::read_to_string(kept).unwrap(), "mine");
        }
    }

    #[cfg(unix)]
    #[test]
    fn settings_inherit_creation_and_replacement_permissions() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let dir = tempfile::tempdir().unwrap();
        let reference = dir.path().join("reference");
        std::fs::write(&reference, "").unwrap();
        let attrs = |path: &Path| {
            let m = path.metadata().unwrap();
            (m.mode() & 0o777, m.gid())
        };
        let path = dir.path().join("test.toml");
        write(&path, "first", None).unwrap();
        assert_eq!(attrs(&path), attrs(&reference));
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o664)).unwrap();
        let before = attrs(&path);
        write(&path, "second", None).unwrap();
        assert_eq!(attrs(&path), before);
    }

    #[test]
    fn settings_cannot_replace_a_renamed_volume_or_unresolved_source() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.toml");
        std::fs::write(&path, b"input").unwrap();
        let mut source = Volume3D::new(ndarray::Array3::zeros((1, 2, 3)));
        source.input_ids =
            std::sync::Arc::from([
                crate::data::FileId::read(&std::fs::File::open(&path).unwrap()).unwrap(),
            ]);
        assert!(write(&path, "settings", Some(&source)).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"input");
        let other = dir.path().join("new.toml");
        source.source_access = crate::data::SourceAccess::NewOnly;
        write(&other, "new", Some(&source)).unwrap();
        assert!(write(&other, "replacement", Some(&source)).is_err());
        source.source_access = crate::data::SourceAccess::NoSave;
        for target in [&other, &dir.path().join("unrelated.toml")] {
            assert_eq!(
                write(target, "blocked", Some(&source)).unwrap_err(),
                crate::data::UNKNOWN_SOURCES
            );
        }
        let mut app = App {
            last_region: Some(crate::data::Bounds::center([10, 10, 10])),
            ..Default::default()
        };
        app.setup_volume(source);
        assert!(app.last_region.is_none());
        assert_eq!(
            app.error,
            Some(ErrorNotice::new(
                "Saving is unavailable. The saved region also exceeds the input shape.",
                crate::data::UNKNOWN_SOURCES
            ))
        );
        app.save_parameters();
        assert!(app.settings_job.is_none());
        assert_eq!(std::fs::read(&other).unwrap(), b"new");
        assert_eq!(dir.path().read_dir().unwrap().count(), 2);
    }

    #[test]
    fn save_writes_only_toml_and_round_trips_the_selected_region() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.toml");
        let bounds = crate::data::Bounds::center([8, 10, 12]);
        let s = Settings::capture(&Default::default(), crate::Detector::Ccd, Some(bounds));
        let text = s.encode().unwrap();
        write(&path, &text, None).unwrap();
        write(&path, &text, None).unwrap();
        let restored = Settings::read(&path).unwrap();
        assert_eq!(restored.region, Some(bounds));
        assert_eq!(restored.detector, crate::Detector::Ccd);
        assert_eq!(restored.encode().unwrap(), text);
        let data = dir.path().join("data.tiff");
        std::fs::write(&data, b"data").unwrap();
        assert!(write(&data, &text, None).is_err());
        assert_eq!(std::fs::read(&data).unwrap(), b"data");
        assert_eq!(dir.path().read_dir().unwrap().count(), 2);
    }
}
