pub(crate) mod filter;
mod preview;
mod projections;
mod selection;

use crate::{
    CANCEL_SHORTCUT, PROCESS_SHORTCUT,
    data::{Bounds, Volume3D},
    processing::ProcessingState,
    ui::{Bm3dParameters, ErrorNotice},
};
use eframe::egui;
use filter::Run;
use preview::{Action, Preview};
use projections::Projections;
use selection::Selection;

enum Phase {
    Projecting(Projections),
    Failed,
    Editing,
    Filtering(Box<Run>),
    Preview(Box<Preview>),
}

pub struct RegionDialog {
    source: Volume3D,
    pub bounds: Bounds,
    phase: Phase,
    pub images: Option<[egui::TextureHandle; 3]>,
    selection: Selection,
    warning: Option<String>,
    pending: Option<bool>,
    error: Option<ErrorNotice>,
}

impl RegionDialog {
    pub fn open(
        source: &Volume3D,
        previous: Option<Bounds>,
        images: Option<[egui::TextureHandle; 3]>,
    ) -> Self {
        let shape = source.original_shape();
        Self {
            source: source.clone(),
            bounds: previous
                .filter(|b| b.fits(shape))
                .unwrap_or_else(|| Bounds::center(shape)),
            phase: if images.is_some() {
                Phase::Editing
            } else {
                Phase::Projecting(Projections::start(source.clone()))
            },
            images,
            selection: Selection::default(),
            warning: None,
            pending: None,
            error: None,
        }
    }

    pub fn logic(&mut self, ctx: &egui::Context) {
        if let Phase::Preview(view) = &mut self.phase {
            view.poll_export(ctx);
        }
    }

    fn poll(&mut self, ctx: &egui::Context) {
        match &mut self.phase {
            Phase::Projecting(job) => match job.poll() {
                Ok(Some(images)) => {
                    self.images = Some(images.map(|image| {
                        ctx.load_texture("Mean projection", image, Default::default())
                    }));
                    self.phase = Phase::Editing;
                }
                Ok(None) => (),
                Err(e) => {
                    self.error = Some(ErrorNotice::new("Cannot calculate projections.", e));
                    self.phase = Phase::Failed;
                }
            },
            Phase::Filtering(job) => match job.poll(&self.source) {
                Ok(Some(_)) if job.manager.cancel_requested() => {
                    crate::diagnostics::info(format_args!("Region cancelled"));
                    self.phase = Phase::Editing
                }
                Ok(Some((original, filtered))) => {
                    crate::diagnostics::info(format_args!("Region completed"));
                    self.phase = Phase::Preview(Box::new(Preview::new(original, filtered)))
                }
                Ok(None) if *job.manager.state() == ProcessingState::Cancelled => {
                    crate::diagnostics::info(format_args!("Region cancelled"));
                    self.phase = Phase::Editing
                }
                Ok(None) => (),
                Err(e) => {
                    self.error = Some(ErrorNotice::new("Could not process the region.", e));
                    self.phase = Phase::Editing;
                }
            },
            _ => (),
        }
        if matches!(self.phase, Phase::Projecting(_) | Phase::Filtering(_)) {
            ctx.request_repaint_after(std::time::Duration::from_millis(80));
        }
    }

    fn start(&mut self, p: &Bm3dParameters, override_warning: bool) {
        if !matches!(self.phase, Phase::Editing) {
            return;
        }
        self.error = None;
        if p.volumetric
            && !override_warning
            && let Ok(outer) = filter::context(&self.source, self.bounds, p)
        {
            let peak = p.volume_options.estimated_peak_bytes(outer.size(), false);
            self.warning = bm3d_io::bm4d_memory_warning(peak, bm3d_io::available_memory());
            if self.warning.is_some() {
                return;
            }
        }
        self.warning = None;
        match Run::start(&self.source, self.bounds, p) {
            Ok(job) => self.phase = Phase::Filtering(Box::new(job)),
            Err(e) => self.error = Some(ErrorNotice::new("Cannot start the preview.", e)),
        }
    }

    fn edit(&mut self, ui: &mut egui::Ui, p: &Bm3dParameters) -> bool {
        let shape = self.source.original_shape();
        ui.label("Drag on any mean projection or enter first and last slices, counting from 1.");
        ui.add_space(8.);
        let previous = self.bounds;
        let pending = self.pending.take();
        if pending.is_some() {
            ui.memory_mut(|m| m.stop_text_input());
        }
        let editing = ui.ctx().text_edit_focused();
        self.selection
            .show(ui, self.images.as_ref().unwrap(), &mut self.bounds, shape);
        if previous != self.bounds {
            self.warning = None;
            self.error = None;
        }
        ui.add_space(8.);
        if p.volumetric {
            ui.label("BM4D uses the full volume's gray range at full resolution. With automatic sigma, it estimates noise from the selected region and its neighbors. Coarser scales also measure their gray range locally, so a preview can differ from a full run.");
            if let Ok(outer) = filter::context(&self.source, self.bounds, p) {
                ui.label(context_label(p, outer.size()));
            }
        } else {
            ui.label("Complete planes are filtered for the selected slices, using the full plane range and scales.");
        }
        ui.label("Only the selected box appears in the preview and saved crop.");
        let mut close = false;
        let error = filter::context(&self.source, self.bounds, p).err();
        if let Some(message) = &error {
            ui.label(message);
        }
        ui.add_space(8.);
        let mut proceed = false;
        let mut click = false;
        ui.horizontal_wrapped(|ui| {
            if let Some(message) = &self.warning {
                ui.label(message);
                proceed = ui.button("Run anyway").clicked();
                if ui.button("Cancel").clicked() {
                    self.warning = None;
                }
            } else {
                click = ui
                    .add_enabled(
                        error.is_none(),
                        egui::Button::new("Process region").selected(true),
                    )
                    .clicked()
                    || ui.input_mut(|i| i.consume_shortcut(&PROCESS_SHORTCUT));
                close = ui.button("Close").clicked();
            }
        });
        if !close && error.is_none() && (pending.is_some() || click || proceed) {
            if editing && pending.is_none() {
                self.pending = Some(proceed);
                ui.ctx().request_discard("Commit region bounds");
            } else {
                self.start(
                    p,
                    (proceed || pending == Some(true)) && self.warning.is_some(),
                );
            }
            ui.ctx().request_repaint();
        }
        close
    }

    pub fn show(&mut self, ui: &mut egui::Ui, p: &Bm3dParameters) -> bool {
        let ctx = ui.ctx().clone();
        self.poll(&ctx);
        let method = p.method_label();
        if let Phase::Preview(preview) = &mut self.phase {
            let action = egui::CentralPanel::default()
                .show(ui, |ui| preview.show(ui, self.bounds, method))
                .inner;
            match action {
                Action::Edit => self.phase = Phase::Editing,
                Action::Close => return true,
                Action::Stay => (),
            }
            return false;
        }
        let escape = ctx.input_mut(|i| i.consume_shortcut(&CANCEL_SHORTCUT));
        let mut close = false;
        egui::CentralPanel::default().show(ui, |_| {});
        egui::Modal::new(egui::Id::unique("region_dialog")).show(&ctx, |ui| {
            ui.set_width((ctx.content_rect().width() - 48.).clamp(240., 980.));
            ui.set_max_height((ctx.content_rect().height() - 48.).max(140.));
            ui.heading(format!("Test region · {method}"));
            ui.separator();
            egui::ScrollArea::vertical()
                .max_height((ctx.content_rect().height() - 100.).max(100.))
                .show(ui, |ui| {
                    if let Some(error) = &mut self.error
                        && error.show(ui)
                    {
                        self.error = None;
                    }
                    match &self.phase {
                        Phase::Projecting(job) => {
                            let total = self.source.original_shape()[0];
                            bar(ui, job.done(), total, "planes projected");
                            close = escape || ui.button("Cancel").clicked();
                        }
                        Phase::Failed => close = escape || ui.button("Close").clicked(),
                        Phase::Editing => close = escape || self.edit(ui, p),
                        Phase::Filtering(job) => {
                            match *job.manager.state() {
                                ProcessingState::Volume { done, total: 0 } => {
                                    ui.label(job.scan_label(done, self.source.original_shape()[0]));
                                }
                                ProcessingState::Volume { done, total } => {
                                    bar(ui, done, total, "reference cubes")
                                }
                                ProcessingState::Processing {
                                    current_slice,
                                    total_slices,
                                } => bar(ui, current_slice, total_slices, "slices"),
                                _ => (),
                            }
                            if job.manager.cancelling() {
                                ui.label("Cancelling…");
                            } else if escape || ui.button("Cancel").clicked() {
                                job.manager.request_cancel();
                            }
                        }
                        Phase::Preview(_) => unreachable!(),
                    }
                });
        });
        close
    }
}

fn bar(ui: &mut egui::Ui, done: usize, total: usize, unit: &str) {
    if total == 0 {
        ui.label("Preparing slices…");
        return;
    }
    ui.label(format!("{done} of {total} {unit}"));
    ui.add(egui::ProgressBar::new(done as f32 / total as f32).animate(false));
}

/// Context size and scale count; accepted rounding filters one scale, so others are an upper bound.
fn context_label(p: &Bm3dParameters, size: [usize; 3]) -> String {
    let (cfg, adaptation) = p.volume_options.resolve();
    let scales = cfg.binned_levels(adaptation, size) + 1;
    let bound = if cfg.rounded_integers && cfg.sigma == 0.0 && scales > 1 {
        "up to "
    } else {
        ""
    };
    format!("Filtering context {size:?} · {bound}{scales} scale(s)")
}
#[cfg(test)]
mod tests;
