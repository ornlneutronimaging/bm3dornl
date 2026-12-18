use crate::ui::colors;
use eframe::egui;

/// An error shown under the top bar: a summary, what to do next, and the
/// full message one click away.
#[derive(Debug, Clone, PartialEq)]
pub struct ErrorNotice {
    summary: String,
    next_step: String,
    details: Option<String>,
    show_details: bool,
}

impl ErrorNotice {
    pub fn new(summary: &'static str, next_step: impl Into<String>) -> Self {
        Self::custom(summary, summary, next_step)
    }

    pub fn custom(
        log_message: &'static str,
        summary: impl Into<String>,
        next_step: impl Into<String>,
    ) -> Self {
        crate::diagnostics::error(log_message);
        Self {
            summary: summary.into(),
            next_step: next_step.into(),
            details: None,
            show_details: false,
        }
    }

    /// Attach the full error message, shown on request.
    pub fn with_details(mut self, details: impl ToString) -> Self {
        self.details = Some(details.to_string());
        self
    }

    /// Show the notice. Returns true when the user dismisses it.
    pub fn show(&mut self, ui: &mut egui::Ui) -> bool {
        let mut dismissed = false;
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(colors::error(ui), format!("⚠ {}", self.summary));
            ui.label(&self.next_step);
            if self.details.is_some() {
                ui.toggle_value(&mut self.show_details, "Details")
                    .on_hover_text("Show the full error message");
            }
            if ui
                .small_button("×")
                .on_hover_text("Dismiss this message")
                .clicked()
            {
                dismissed = true;
            }
        });

        if self.show_details
            && let Some(details) = &self.details
        {
            ui.horizontal_wrapped(|ui| {
                ui.add(
                    egui::Label::new(egui::RichText::new(details).monospace().small())
                        .selectable(true),
                );
                if ui
                    .small_button("Copy")
                    .on_hover_text("Copy the message, with your home folder shown as ~")
                    .clicked()
                {
                    ui.ctx()
                        .copy_text(redact_home(details, home_dir().as_deref()));
                }
            });
        }
        dismissed
    }
}

fn home_dir() -> Option<String> {
    std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .ok()
}

/// Replace the home folder, which holds the user name, with `~`.
fn redact_home(text: &str, home: Option<&str>) -> String {
    match home.map(|home| home.trim_end_matches(['/', '\\'])) {
        Some(home) if !home.is_empty() => text.replace(home, "~"),
        _ => text.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redact_home_hides_the_home_folder() {
        let text = "Failed to read /home/alice/data/scan.h5: truncated";
        assert_eq!(
            redact_home(text, Some("/home/alice/")),
            "Failed to read ~/data/scan.h5: truncated"
        );
        assert_eq!(redact_home(text, None), text);
        assert_eq!(redact_home(text, Some("/")), text);
    }
}
