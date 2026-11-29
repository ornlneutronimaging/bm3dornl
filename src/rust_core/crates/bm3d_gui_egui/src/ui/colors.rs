//! Theme-aware colors. Text colors reach 4.5:1 contrast against the panel
//! fill in both themes.

use eframe::egui;

fn pick(ui: &egui::Ui, dark: egui::Color32, light: egui::Color32) -> egui::Color32 {
    if ui.visuals().dark_mode { dark } else { light }
}

/// Text color for a finished action.
pub fn success(ui: &egui::Ui) -> egui::Color32 {
    pick(
        ui,
        egui::Color32::from_rgb(0x3f, 0xb9, 0x50),
        egui::Color32::from_rgb(0x1a, 0x7f, 0x37),
    )
}

/// Text color for a warning that needs no immediate action.
pub fn warning(ui: &egui::Ui) -> egui::Color32 {
    pick(
        ui,
        egui::Color32::from_rgb(0xd2, 0x99, 0x22),
        egui::Color32::from_rgb(0x9a, 0x67, 0x00),
    )
}

/// Text color for an error.
pub fn error(ui: &egui::Ui) -> egui::Color32 {
    pick(
        ui,
        egui::Color32::from_rgb(0xf8, 0x51, 0x49),
        egui::Color32::from_rgb(0xcf, 0x22, 0x2e),
    )
}

/// Get ROI indicator color (for text labels showing ROI coordinates).
/// Uses amber/gold tones that work in both themes.
pub fn roi_label(ui: &egui::Ui, hovering: bool) -> egui::Color32 {
    let dark_mode = ui.visuals().dark_mode;
    if hovering {
        // Hovering: brighter/more saturated
        if dark_mode {
            egui::Color32::from_rgb(255, 180, 50) // Bright gold
        } else {
            egui::Color32::from_rgb(140, 75, 0) // Dark amber
        }
    } else {
        // Normal: slightly muted
        if dark_mode {
            egui::Color32::from_rgb(230, 160, 40) // Gold
        } else {
            egui::Color32::from_rgb(160, 90, 0) // Brown/amber
        }
    }
}

/// Get original data color (for histograms, labels).
pub fn original(ui: &egui::Ui) -> egui::Color32 {
    if ui.visuals().dark_mode {
        egui::Color32::from_rgb(100, 149, 237) // Cornflower blue
    } else {
        egui::Color32::from_rgb(30, 80, 180) // Darker blue for light mode
    }
}

/// Get processed data color (for histograms, labels).
pub fn processed(ui: &egui::Ui) -> egui::Color32 {
    if ui.visuals().dark_mode {
        egui::Color32::from_rgb(255, 140, 0) // Dark orange
    } else {
        egui::Color32::from_rgb(180, 70, 0) // Darker orange for light mode
    }
}

/// Get difference data color (for histograms, labels).
pub fn difference(ui: &egui::Ui) -> egui::Color32 {
    if ui.visuals().dark_mode {
        egui::Color32::from_rgb(235, 100, 100) // Lighter crimson
    } else {
        egui::Color32::from_rgb(180, 20, 40) // Darker crimson for light mode
    }
}

/// Get histogram bar color with transparency.
pub fn histogram_bar(ui: &egui::Ui, alpha: u8) -> egui::Color32 {
    let base = original(ui);
    egui::Color32::from_rgba_unmultiplied(base.r(), base.g(), base.b(), alpha)
}

/// Get original histogram bar color with transparency.
pub fn original_bar(ui: &egui::Ui, alpha: u8) -> egui::Color32 {
    let base = original(ui);
    egui::Color32::from_rgba_unmultiplied(base.r(), base.g(), base.b(), alpha)
}

/// Get processed histogram bar color with transparency.
pub fn processed_bar(ui: &egui::Ui, alpha: u8) -> egui::Color32 {
    let base = processed(ui);
    egui::Color32::from_rgba_unmultiplied(base.r(), base.g(), base.b(), alpha)
}

/// Get difference histogram bar color with transparency.
pub fn difference_bar(ui: &egui::Ui, alpha: u8) -> egui::Color32 {
    let base = difference(ui);
    egui::Color32::from_rgba_unmultiplied(base.r(), base.g(), base.b(), alpha)
}
