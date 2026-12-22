use crate::{
    CANCEL_SHORTCUT, SAVE_SHORTCUT,
    data::{Bounds, Volume3D},
    export::SaveDataType,
    ui::{ColormapSelector, CompareView, SaveDialog, Windows},
};
use eframe::egui;

pub(super) struct Preview {
    original: Volume3D,
    result: Volume3D,
    view: CompareView,
    windows: Windows,
    pub save: SaveDialog,
    saved: bool,
    pub confirm_close: bool,
}

pub(super) enum Action {
    Stay,
    Edit,
    Close,
}

impl Preview {
    pub fn new(original: Volume3D, result: Volume3D) -> Self {
        let mut save = SaveDialog::new();
        save.data_type = SaveDataType::Processed;
        let mut windows = Windows::default();
        windows.original.update(&original, 0);
        Self {
            original,
            result,
            view: CompareView::new(),
            windows,
            save,
            saved: false,
            confirm_close: false,
        }
    }

    pub fn poll_export(&mut self, ctx: &egui::Context) {
        self.save.poll_export(ctx);
        self.saved |= self.save.completed() && self.save.data_type == SaveDataType::Processed;
    }

    pub fn show(&mut self, ui: &mut egui::Ui, bounds: Bounds, method: &str) -> Action {
        let mut action = Action::Stay;
        let can_save = self.original.source_access != crate::data::SourceAccess::NoSave;
        let ctx = ui.ctx().clone();
        let esc = ctx.input_mut(|i| i.consume_shortcut(&CANCEL_SHORTCUT));
        if self.confirm_close {
            egui::Modal::new(egui::Id::unique("discard_region")).show(&ctx, |ui| {
                ui.heading("Discard unsaved region preview?");
                ui.label("The full result will stay unchanged.");
                ui.horizontal(|ui| {
                    if ui.button("Keep preview").clicked() || esc {
                        self.confirm_close = false;
                    }
                    if ui.button("Discard preview").clicked() {
                        action = Action::Close;
                    }
                });
            });
            ui.disable();
        } else if self.save.is_open {
            if esc {
                self.save.cancel();
            }
            ui.disable();
        } else if esc {
            if self.saved {
                return Action::Close;
            }
            self.confirm_close = true;
            ctx.request_repaint();
            ui.disable();
        } else if can_save && ctx.input_mut(|i| i.consume_shortcut(&SAVE_SHORTCUT)) {
            self.save.open();
        }
        ui.horizontal_wrapped(|ui| {
            ui.heading(format!("Region preview · {method}"));
            if ui.button("Edit region").clicked() {
                action = Action::Edit;
            }
            if ui
                .add_enabled(can_save, egui::Button::new("Save crop…"))
                .on_disabled_hover_text(crate::data::UNKNOWN_SOURCES)
                .clicked()
            {
                self.save.open();
            }
            if ui.button("Back to full volume").clicked() {
                action = Action::Close;
            }
        });
        if !can_save {
            ui.label(crate::data::UNKNOWN_SOURCES);
        }
        let [a, b, c] = bounds.size();
        ui.horizontal_wrapped(|ui| {
            ui.strong(format!("{a} × {b} × {c} voxels"));
            for axis in 0..3 {
                ui.label(format!(
                    "D{axis}  {}–{}",
                    bounds.start[axis] + 1,
                    bounds.end[axis]
                ));
            }
            ui.label("Full result unchanged");
        });
        if let Some(info) = &self.result.run_info {
            crate::rounding_fallback_note(ui, info);
        }
        if let Some(note) = crate::unchanged_slices_note(&self.result) {
            ui.colored_label(crate::ui::colors::warning(ui), format!("⚠ {note}"));
        }
        ui.separator();
        if self.view.show_navigation(ui, &self.original) {
            self.windows
                .original
                .update(&self.original, self.view.current_slice());
        }
        let index = self.view.current_slice();
        let axis = self.original.axis_mapping().slice_axis;
        ui.label(format!(
            "Input D{axis} slice {}",
            bounds.start[axis] + index + 1
        ));
        if let (Some(original), Some(result)) =
            (self.original.get_slice(index), self.result.get_slice(index))
        {
            let interval = ui
                .horizontal_wrapped(|ui| self.windows.original.show(ui, "Shared"))
                .inner;
            if let Some(percent) = interval {
                self.windows
                    .original
                    .apply_interval(&original, self.view.roi(), percent);
            }
            let colormap = ColormapSelector::default().current();
            self.view
                .prepare_textures(&ctx, &original, &result, colormap, &self.windows);
            self.view.show_with_slice_data(
                ui,
                &self.original,
                &original,
                &result,
                colormap,
                &self.windows,
                true,
            );
        }
        if let Some(request) = self.save.show(&ctx, true, true) {
            self.save.start(
                request,
                self.original.clone(),
                Some(self.result.clone()),
                false,
            );
        }
        if self.save.is_open {
            Action::Stay
        } else {
            action
        }
    }
}
