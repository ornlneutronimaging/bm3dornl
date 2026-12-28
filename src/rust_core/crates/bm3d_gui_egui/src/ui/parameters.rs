mod bm4d;
mod sigma;
use bm3d_core::bm4d::Bm4dOptions;
use bm3d_core::{Bm3dConfig, MultiscaleConfig, RingRemovalMode};
pub(crate) use sigma::rounds_to_zero;

use super::method_info::show_method_info;
use crate::processing::PlaneFilter;
use eframe::egui;
use std::fmt::{Display, LowerExp};
use std::ops::RangeInclusive;

/// The unit of the manual sigma in the Generic and Streak methods.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SigmaUnits {
    #[default]
    Data,
    Fraction,
}

#[derive(Clone, Copy, PartialEq)]
struct Selection {
    volumetric: bool,
    mode: RingRemovalMode,
    units: SigmaUnits,
}

/// BM3D processing parameters with method-specific UI panels.
pub struct Bm3dParameters {
    pub volumetric: bool,
    pub volume_options: Bm4dOptions<f32>,
    invalid_sigma: bool,
    expert: bool,
    finish_expert_edit: bool,
    /// Applied once the visible editors have committed their text.
    deferred: Option<Selection>,
    pub mode: RingRemovalMode,

    // Common parameters
    /// Manual sigma as a fraction of the slice range, or in the log units of Multiscale Streak.
    pub sigma_random: f32,
    /// Manual sigma in the units of the loaded data, once the user or a file sets it.
    pub sigma_data: Option<f32>,
    pub sigma_units: SigmaUnits,
    /// Automatically estimate sigma from image data
    pub auto_sigma: bool,

    // BM3D block-matching parameters (Generic, Streak, MultiscaleStreak)
    pub patch_size: usize,
    pub search_window: usize,
    pub max_matches: usize,
    /// Speed-first transform mode (8x8 Hadamard); can increase block artifacts.
    pub use_hadamard_fast_mode: bool,
    /// Which axis to iterate over for sinogram processing (0, 1, or 2).
    /// Default is 1 (Y axis) for standard tomography data [angles, Y, X].
    pub processing_axis: usize,

    // Fourier-SVD parameters
    pub fft_alpha: f32,
    pub notch_width: f32,

    // Multi-scale parameters (MultiscaleStreak mode)
    pub num_scales: usize, // 0 = auto
    /// The loaded data is already log-transformed (attenuation), so the
    /// multiscale pipeline must not apply its own logarithm.
    pub log_domain_input: bool,

    // UI state
    show_advanced: bool,
}

/// Sigma tooltip for `mode`: what Auto measures and what a manual value does.
fn sigma_tooltip(mode: RingRemovalMode, units: SigmaUnits) -> &'static str {
    match (mode, units) {
        (RingRemovalMode::Generic, SigmaUnits::Data) => {
            "Noise standard deviation in the units of the loaded data.\n\
             Slices whose gray range suits it are filtered at this level.\n\
             Set it by hand for this mode: Auto measures streak amplitude,\n\
             which is too low to remove white noise.\n\
             Too high a value removes sample detail.\n\
             Supports scientific notation (e.g., 5e-3)"
        }
        (RingRemovalMode::Generic, SigmaUnits::Fraction) => {
            "Noise standard deviation as a fraction of the processing slice range.\n\
             The 0.5 limit corresponds to half that range.\n\
             Set it by hand for this mode: Auto measures streak amplitude,\n\
             which is too low to remove white noise.\n\
             Too high a value removes sample detail.\n\
             Supports scientific notation (e.g., 5e-3)"
        }
        (RingRemovalMode::MultiscaleStreak, _) => {
            "Streak level in log-data units, from 0 to 0.5.\n\
             With automatic Scales, planes under 80 pixels wide have no\n\
             coarse scale. It is then a fraction of the logged plane's range.\n\
             Auto, or a manual value of 0, estimates it from the data.\n\
             A manual value sets the streak-detection thresholds.\n\
             Supports scientific notation (e.g., 5e-3)"
        }
        (_, SigmaUnits::Data) => {
            "Noise standard deviation in the units of the loaded data.\n\
             Slices whose gray range suits it are filtered at this level.\n\
             Auto, or a manual value of 0, estimates it from the data.\n\
             A manual value also denoises the image itself;\n\
             too high a value removes sample detail.\n\
             Supports scientific notation (e.g., 5e-3)"
        }
        (_, SigmaUnits::Fraction) => {
            "Noise standard deviation as a fraction of the processing slice range.\n\
             The 0.5 limit corresponds to half that range.\n\
             Auto, or a manual value of 0, estimates it from the data.\n\
             A manual value also denoises the image itself;\n\
             too high a value removes sample detail.\n\
             Supports scientific notation (e.g., 5e-3)"
        }
    }
}

/// A `sigma_random` at or below this value is estimated from the data.
pub(crate) const AUTO_SIGMA_MAX: f32 = 1e-6;
/// Data cannot show a standard deviation above half its range, though the noise can be larger.
pub(crate) const MAX_SIGMA_FRACTION: f32 = 0.5;

/// Format sigma in data units using the input volume span.
fn sigma_in_data_units(sigma: f32, intensity_span: f64) -> String {
    let units = f64::from(sigma) * intensity_span;
    if units == 0.0 || (1e-3..1e6).contains(&units) {
        egui::emath::format_with_decimals_in_range(units, 0..=4)
    } else {
        format!("{units:.3e}")
    }
}

/// Format every digit of `value`, so that the sigma field reads back the same number.
fn exact<T: Display + LowerExp + Copy + Into<f64>>(value: T) -> String {
    let size: f64 = value.into();
    if size == 0.0 || (1e-3..1e6).contains(&size) {
        value.to_string()
    } else {
        format!("{value:e}")
    }
}

/// Format a volume range to seven significant digits.
fn volume_range(span: f64) -> String {
    exact(format!("{span:.6e}").parse().unwrap_or(span))
}

impl Default for Bm3dParameters {
    fn default() -> Self {
        let bm3d_default = Bm3dConfig::<f32>::default();
        let multiscale_default = MultiscaleConfig::<f32>::default();

        Self {
            volumetric: false,
            volume_options: Bm4dOptions::default(),
            invalid_sigma: false,
            expert: false,
            finish_expert_edit: false,
            deferred: None,
            mode: RingRemovalMode::default(),
            sigma_random: bm3d_default.sigma_random,
            sigma_data: None,
            sigma_units: SigmaUnits::default(),
            auto_sigma: true,
            patch_size: bm3d_default.patch_size,
            search_window: bm3d_default.search_window,
            max_matches: bm3d_default.max_matches,
            use_hadamard_fast_mode: false,
            processing_axis: 1, // Default: Y axis (middle dimension)
            fft_alpha: bm3d_default.fft_alpha,
            notch_width: bm3d_default.notch_width,
            num_scales: multiscale_default.num_scales.unwrap_or(0),
            log_domain_input: multiscale_default.log_domain_input,
            show_advanced: false,
        }
    }
}

// The slider snaps edits to tenths if the parsed value differs even by f64 roundoff.
fn parse_slider_value(text: &str) -> Option<f64> {
    text.trim()
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite())
        .map(f64::from)
}

impl Bm3dParameters {
    pub(crate) fn set_volume_options(&mut self, options: Bm4dOptions<f32>) {
        self.volume_options = options;
        self.invalid_sigma = false;
    }

    #[cfg(test)]
    pub(crate) fn expand_controls(&mut self, open: bool) {
        self.show_advanced = open;
        self.expert = open;
    }

    pub fn validation_error(&self, volume: Option<&crate::data::Volume3D>) -> Option<String> {
        if !self.volumetric {
            return self.plane_sigma_error(volume.and_then(crate::data::Volume3D::intensity_span));
        }
        if self.invalid_sigma {
            return Some(
                "Sigma unchanged. In Expert mode, enter a finite, nonnegative float32 value or uncheck Sigma for automatic estimation.".into(),
            );
        }
        bm4d::validate(self.volume_options, volume?.original_shape()).err()
    }

    fn uses_data_units(&self) -> bool {
        matches!(
            self.mode,
            RingRemovalMode::Generic | RingRemovalMode::Streak
        ) && self.sigma_units == SigmaUnits::Data
    }

    /// Manual sigma in data units, when the selected method uses one.
    pub fn data_sigma(&self) -> Option<f32> {
        self.sigma_data
            .filter(|&sigma| sigma > 0.0 && !self.auto_sigma && self.uses_data_units())
    }

    /// The data-unit sigma to store: a set value, or the zero that the selected method shows.
    pub fn saved_data_sigma(&self) -> Option<f32> {
        if self.sigma_units == SigmaUnits::Fraction {
            return None;
        }
        let shown = self.uses_data_units() && !(self.volumetric && self.auto_sigma);
        self.sigma_data.or(shown.then_some(0.0))
    }

    /// Positive values that the sigma field accepts.
    fn sigma_range(&self, volume_span: Option<f64>) -> RangeInclusive<f32> {
        if !self.uses_data_units() {
            return AUTO_SIGMA_MAX.next_up()..=MAX_SIGMA_FRACTION;
        }
        let limit = volume_span
            .filter(|&span| span > 0.0)
            .map_or(f32::MAX, |span| {
                (span * f64::from(MAX_SIGMA_FRACTION)) as f32
            });
        sigma::SMALLEST..=limit
    }

    fn plane_sigma_error(&self, volume_span: Option<f64>) -> Option<String> {
        let limit = *self.sigma_range(volume_span).end();
        if self.auto_sigma || !(self.invalid_sigma || self.data_sigma() > Some(limit)) {
            return None;
        }
        let problem = if self.invalid_sigma {
            "Sigma unchanged."
        } else {
            "Sigma is too large for this data."
        };
        let step = if self.uses_multiscale() {
            format!("Enter 0 to estimate, or a number above {AUTO_SIGMA_MAX:e} up to {limit}.")
        } else if !self.uses_data_units() {
            format!(
                "Enter 0 to estimate, a number above {AUTO_SIGMA_MAX:e} up to {limit}, or choose Data units."
            )
        } else if limit < f32::MAX {
            format!(
                "Enter a number from 0 to {} (half the volume range, the largest SD this data can show), or check Auto.",
                exact(limit)
            )
        } else {
            "Enter a finite, nonnegative number, or check Auto.".into()
        };
        Some(format!("{problem} {step}"))
    }

    /// The slice filter selected by these parameters.
    pub fn plane_filter(&self) -> PlaneFilter {
        PlaneFilter {
            mode: self.mode,
            config: self.to_multiscale_config(),
            use_multiscale: self.uses_multiscale(),
            slice_axis: self.processing_axis,
            sigma_data: self.data_sigma(),
        }
    }

    /// Convert to bm3d_core config.
    pub fn to_config(&self) -> Bm3dConfig<f32> {
        let default = Bm3dConfig::<f32>::default();
        let sigma = if self.auto_sigma || self.uses_data_units() {
            0.0
        } else {
            self.sigma_random
        };

        Bm3dConfig {
            sigma_random: sigma,
            patch_size: self.patch_size,
            step_size: self.patch_size / 2, // Standard: half patch size
            search_window: self.search_window,
            max_matches: self.max_matches,
            fft_alpha: self.fft_alpha,
            notch_width: self.notch_width,
            use_hadamard_fast_path: Some(self.use_hadamard_fast_mode),
            ..default
        }
    }

    /// Convert to multiscale config
    pub fn to_multiscale_config(&self) -> MultiscaleConfig<f32> {
        let bm3d_config = self.to_config();
        let default = MultiscaleConfig::<f32>::default();

        MultiscaleConfig {
            bm3d_config,
            num_scales: if self.num_scales > 0 {
                Some(self.num_scales)
            } else {
                None
            },
            log_domain_input: self.log_domain_input,
            ..default
        }
    }

    /// Returns true if the current mode uses multiscale processing
    pub fn uses_multiscale(&self) -> bool {
        self.mode == RingRemovalMode::MultiscaleStreak
    }

    /// Show parameter controls. Returns true if any parameter changed.
    pub fn show(&mut self, ui: &mut egui::Ui, volume: Option<&crate::data::Volume3D>) -> bool {
        let volume_span = volume.and_then(crate::data::Volume3D::intensity_span);
        let mut changed = false;

        let deferred = self.deferred.take();
        let before = self.selection();
        let had_expert_controls = self.volumetric && self.expert;
        let keep_editor = std::mem::take(&mut self.finish_expert_edit) || had_expert_controls;
        changed |= self.show_mode_selection(ui);
        if !before.volumetric && self.selection() != before && ui.ctx().text_edit_focused() {
            let next = self.selection();
            self.select(before);
            self.defer(ui, next);
        }
        if self.volumetric || keep_editor {
            let previous = self.volume_options;
            bm4d::show(
                ui,
                &mut self.volume_options,
                &mut self.expert,
                &mut self.invalid_sigma,
                keep_editor,
                volume.map(|v| v.original_shape()),
            );
            if had_expert_controls && !(self.volumetric && self.expert) {
                // Read the last keystroke before focus loss commits the edit on the next pass.
                if ui.ctx().text_edit_focused() {
                    ui.memory_mut(|memory| memory.stop_text_input());
                    self.finish_expert_edit = true;
                }
                ui.ctx().request_discard("Hide the BM4D expert controls");
                ui.ctx().request_repaint();
            }
            return changed || previous != self.volume_options;
        }

        show_method_info(ui, self.mode);

        ui.add_space(4.0);
        ui.separator();
        ui.add_space(4.0);

        // Method-specific parameter panels
        match self.mode {
            RingRemovalMode::FourierSvd => {
                changed |= self.show_fourier_svd_params(ui);
            }
            RingRemovalMode::MultiscaleStreak => {
                changed |= self.show_multiscale_streak_params(ui);
            }
            RingRemovalMode::Streak | RingRemovalMode::Generic => {
                changed |= self.show_bm3d_params(ui, volume_span);
            }
        }
        if let Some(next) = deferred {
            self.select(next);
            ui.ctx().request_repaint();
        }

        changed
    }

    fn selection(&self) -> Selection {
        Selection {
            volumetric: self.volumetric,
            mode: self.mode,
            units: self.sigma_units,
        }
    }

    fn select(&mut self, next: Selection) {
        if next != self.selection() {
            self.invalid_sigma = false;
        }
        self.volumetric = next.volumetric;
        self.mode = next.mode;
        if next.units != self.sigma_units && next.units == SigmaUnits::Data {
            self.sigma_data.get_or_insert(0.0);
        }
        self.sigma_units = next.units;
    }

    /// Commit the focused editor under the current selection before applying `next`.
    fn defer(&mut self, ui: &egui::Ui, next: Selection) {
        self.deferred = Some(next);
        ui.memory_mut(|memory| memory.stop_text_input());
        ui.ctx()
            .request_discard("Commit the active parameter before switching");
        ui.ctx().request_repaint();
    }

    const METHODS: [(Option<RingRemovalMode>, &'static str, &'static str); 5] = [
        (
            Some(RingRemovalMode::MultiscaleStreak),
            "Multiscale Streak",
            "Narrow stripes; wide bands can stay (experimental)",
        ),
        (
            Some(RingRemovalMode::Streak),
            "Streak",
            "Narrow streaks in sinograms",
        ),
        (
            Some(RingRemovalMode::Generic),
            "Generic",
            "Denoise independent planes with BM3D",
        ),
        (
            None,
            "BM4D",
            "Denoise a reconstructed volume across all three axes",
        ),
        (
            Some(RingRemovalMode::FourierSvd),
            "Fourier-SVD",
            "Fast FFT-guided SVD destriping",
        ),
    ];

    pub fn method_label(&self) -> &'static str {
        let selected = (!self.volumetric).then_some(self.mode);
        Self::METHODS.iter().find(|m| m.0 == selected).unwrap().1
    }

    /// Show mode selection dropdown
    fn show_mode_selection(&mut self, ui: &mut egui::Ui) -> bool {
        let previous = (self.volumetric, self.mode);
        let mut selected = (!self.volumetric).then_some(self.mode);
        let label = self.method_label();
        ui.horizontal(|ui| {
            let title = ui.label("Method");
            egui::ComboBox::from_id_salt("bm3d_mode")
                .selected_text(label)
                .show_ui(ui, |ui| {
                    for (method, name, hint) in Self::METHODS {
                        ui.selectable_value(&mut selected, method, name)
                            .on_hover_text(hint);
                    }
                })
                .response
                .labelled_by(title.id);
        });
        self.volumetric = selected.is_none();
        if let Some(mode) = selected {
            self.mode = mode;
        }
        if (self.volumetric, self.mode) != previous {
            self.invalid_sigma = false;
        }
        (self.volumetric, self.mode) != previous
    }

    /// Show Fourier-SVD specific parameters (NO advanced section)
    fn show_fourier_svd_params(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;

        ui.label("Fourier-SVD Parameters")
            .on_hover_text("Fast FFT-guided SVD destriping algorithm");

        ui.horizontal(|ui| {
            ui.label("FFT Alpha:").on_hover_text(
                "FFT Trust Factor (0.0 - 5.0).\n\
                 Higher = more aggressive streak detection.\n\
                 1.0 = standard.",
            );
            if ui
                .add(
                    egui::Slider::new(&mut self.fft_alpha, 0.0..=5.0)
                        .step_by(0.1)
                        .clamping(egui::SliderClamping::Edits)
                        .custom_formatter(|v, _| (v as f32).to_string())
                        .custom_parser(parse_slider_value)
                        .update_while_editing(false),
                )
                .changed()
            {
                changed = true;
            }
        });

        ui.horizontal(|ui| {
            ui.label("Notch Width:").on_hover_text(
                "Selectivity of vertical frequency notch filter.\n\
                 Larger = accepts more off-axis frequencies.",
            );
            if ui
                .add(
                    egui::Slider::new(&mut self.notch_width, 0.5..=5.0)
                        .step_by(0.1)
                        .clamping(egui::SliderClamping::Edits)
                        .custom_formatter(|v, _| (v as f32).to_string())
                        .custom_parser(parse_slider_value)
                        .update_while_editing(false),
                )
                .changed()
            {
                changed = true;
            }
        });

        // Processing axis (needed for volume processing)
        ui.add_space(4.0);
        changed |= self.show_processing_axis(ui);

        changed
    }

    /// Show MultiscaleStreak parameters: sigma + scales in Tier 1, BM3D in Advanced
    fn show_multiscale_streak_params(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;

        // Tier 1: Sigma and Scales
        changed |= self.show_sigma_control(ui, None);

        ui.horizontal(|ui| {
            ui.label("Scales:").on_hover_text(
                "Number of pyramid scales for multi-scale processing.\n\
                 0 = Auto (recommended): automatically determines based on image width.\n\
                 Higher values add coarser levels and are slower.\n\
                 Wide bands can stay when the object moves with the angle.",
            );
            if ui
                .add(egui::DragValue::new(&mut self.num_scales).range(0..=6))
                .changed()
            {
                changed = true;
            }
            if self.num_scales == 0 {
                ui.label("(Auto)");
            }
        });

        // Input domain. The multiscale model works on log-transformed data and
        // applies the logarithm itself.
        ui.label("Input data:").on_hover_text(
            "The quantity the loaded data holds. Check the open-beam background:\n\
             about 1 means transmission, about 0 means attenuation.",
        );
        if ui
            .radio_value(
                &mut self.log_domain_input,
                false,
                "Transmission (background ≈ 1)",
            )
            .on_hover_text(
                "Normalized I/I0: open beam ≈ 1, sample dark.\n\
                 The pipeline takes the logarithm itself, so detector-gain streaks are\n\
                 removed as multiplicative errors. The Difference panel then follows\n\
                 the sample's shape, which is expected.\n\
                 Choosing this for attenuation data takes a second logarithm and the\n\
                 output is unusable.",
            )
            .changed()
        {
            changed = true;
        }
        if ui
            .radio_value(
                &mut self.log_domain_input,
                true,
                "Attenuation (background ≈ 0)",
            )
            .on_hover_text(
                "-ln(I/I0): open beam ≈ 0, sample bright. The logarithm is skipped.\n\
                 Choosing this for transmission data removes streaks as additive\n\
                 offsets: the Difference panel looks cleaner, but dense regions are\n\
                 over-corrected and rings appear after reconstruction.",
            )
            .changed()
        {
            changed = true;
        }

        ui.add_space(4.0);

        // Advanced section with BM3D params
        changed |= self.show_advanced_bm3d_section(ui);

        changed
    }

    /// Show BM3D parameters for Streak and Generic modes
    fn show_bm3d_params(&mut self, ui: &mut egui::Ui, volume_span: Option<f64>) -> bool {
        let mut changed = false;

        // Tier 1: Sigma only
        changed |= self.show_sigma_control(ui, volume_span);

        ui.add_space(4.0);

        // Advanced section with BM3D params
        changed |= self.show_advanced_bm3d_section(ui);

        changed
    }

    /// Show the Auto checkbox, the sigma editor and, where offered, its units.
    fn show_sigma_control(&mut self, ui: &mut egui::Ui, volume_span: Option<f64>) -> bool {
        let mut changed = false;

        let tooltip = sigma_tooltip(self.mode, self.sigma_units);
        let label = if self.uses_multiscale() {
            "Sigma (log scale)"
        } else {
            "Sigma (noise SD)"
        };
        let label = ui.label(label).on_hover_text(tooltip);
        let range = self.sigma_range(volume_span);
        let mut units = self.sigma_units;
        ui.horizontal_wrapped(|ui| {
            // Auto sigma checkbox
            if ui
                .checkbox(&mut self.auto_sigma, "Auto")
                .on_hover_text("Automatically estimate noise level from image data")
                .changed()
            {
                changed = true;
                if !self.auto_sigma && self.uses_data_units() {
                    self.sigma_data.get_or_insert(0.0);
                }
            }

            // Disable drag value if auto is selected
            ui.add_enabled_ui(!self.auto_sigma, |ui| {
                let data_units = self.uses_data_units();
                let mut data = self.sigma_data.unwrap_or(0.0);
                let (value, span) = if data_units {
                    let span = volume_span.filter(|&span| span > 0.0);
                    (&mut data, span.unwrap_or(1.0))
                } else {
                    (&mut self.sigma_random, 1.0)
                };
                let edited = sigma::editor(ui, value, range, 1e-4 * span, &mut self.invalid_sigma)
                    .labelled_by(label.id)
                    .on_hover_text(tooltip)
                    .on_disabled_hover_text(tooltip)
                    .changed();
                if edited && data_units {
                    self.sigma_data = Some(data);
                }
                changed |= edited;
                if !self.uses_multiscale() {
                    egui::ComboBox::from_id_salt("sigma_units")
                        .selected_text(match units {
                            SigmaUnits::Data => "Data units",
                            SigmaUnits::Fraction => "Fraction",
                        })
                        .show_ui(ui, |ui| {
                            if ui
                                .selectable_value(&mut units, SigmaUnits::Data, "Data units")
                                .clicked()
                                && self.sigma_units == SigmaUnits::Data
                            {
                                self.sigma_data.get_or_insert(0.0);
                            }
                            ui.selectable_value(
                                &mut units,
                                SigmaUnits::Fraction,
                                "Fraction of slice range",
                            );
                        })
                        .response
                        .accessible_name("Sigma units")
                        .on_hover_text("Each unit keeps its own value.");
                }
            });
        });
        if self.auto_sigma {
            self.invalid_sigma = false;
        }
        let sigma = if self.uses_data_units() {
            self.sigma_data.unwrap_or(0.0)
        } else {
            self.sigma_random
        };
        let estimated =
            self.auto_sigma || sigma == 0.0 || (!self.uses_data_units() && sigma <= AUTO_SIGMA_MAX);
        if estimated && !self.auto_sigma {
            ui.weak(if sigma == 0.0 {
                "0 = estimated".to_owned()
            } else {
                format!("{AUTO_SIGMA_MAX:e} or less = estimated")
            });
        } else if !estimated && let Some(span) = volume_span {
            if self.uses_data_units() {
                ui.weak(format!("Volume range {}", volume_range(span)))
                    .on_hover_text("Volume maximum − minimum");
            } else {
                let value = sigma_in_data_units(self.sigma_random, span);
                ui.weak(format!("≤ {value} data units (volume range)"))
                    .on_hover_text("Sigma × (volume maximum − minimum). Filtering uses the range of each plane along the process axis.");
            }
        }
        if self.mode == RingRemovalMode::Generic && estimated {
            ui.label("Auto estimates streak noise. Set a positive sigma for white noise.");
        }
        if units != self.sigma_units {
            let next = Selection {
                units,
                ..self.selection()
            };
            if ui.ctx().text_edit_focused() {
                self.defer(ui, next);
            } else {
                self.select(next);
            }
            changed = true;
        }

        changed
    }

    /// Show processing axis selector
    fn show_processing_axis(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;

        ui.horizontal(|ui| {
            ui.label("Process Axis:").on_hover_text(
                "Filter planes perpendicular to the selected axis.\n\
                 For [Z, Y, X] volumes, axes 0, 1 and 2 filter XY, XZ and YZ planes, respectively.\n\
                 For [angle, Y, X] projection stacks, axis 1 (default) filters [angle, X] sinograms.",
            );

            egui::ComboBox::from_id_salt("processing_axis")
                .selected_text(format!(
                    "Axis {} (D{})",
                    self.processing_axis, self.processing_axis
                ))
                .show_ui(ui, |ui| {
                    for axis in 0..3 {
                        let label = match axis {
                            0 => "Axis 0 (D0)",
                            1 => "Axis 1 (D1) - Default",
                            2 => "Axis 2 (D2)",
                            _ => unreachable!(),
                        };
                        if ui
                            .selectable_value(&mut self.processing_axis, axis, label)
                            .changed()
                        {
                            changed = true;
                        }
                    }
                });
        });

        changed
    }

    /// Show advanced BM3D parameters section (collapsible)
    fn show_advanced_bm3d_section(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;

        ui.horizontal(|ui| {
            if ui
                .selectable_label(self.show_advanced, "⚙ Advanced")
                .on_hover_text("Show advanced BM3D block-matching parameters")
                .clicked()
            {
                self.show_advanced = !self.show_advanced;
            }
        });

        if self.show_advanced {
            ui.indent("advanced_params", |ui| {
                // Patch size
                ui.horizontal(|ui| {
                    ui.label("Patch Size:").on_hover_text(
                        "Size of patches for block matching.\n\
                         Larger = smoother but slower.\n\
                         Smaller = preserves fine details.\n\
                         Any size works; 7 or 8 recommended.\n\
                         The 8x8 fast mode only applies at patch size 8.",
                    );

                    if ui
                        .add(egui::Slider::new(&mut self.patch_size, 4..=16))
                        .changed()
                    {
                        changed = true;
                    }
                });

                // Search window
                ui.horizontal(|ui| {
                    ui.label("Search Window:").on_hover_text(
                        "Size of area to search for similar patches.\n\
                         Larger = better matches but slower.\n\
                         Range: 16-64",
                    );

                    if ui
                        .add(
                            egui::Slider::new(&mut self.search_window, 16..=64)
                                .step_by(4.0)
                                .update_while_editing(false)
                                .clamping(egui::SliderClamping::Edits),
                        )
                        .changed()
                    {
                        changed = true;
                    }
                });

                // Max matches
                ui.horizontal(|ui| {
                    ui.label("Max Matches:").on_hover_text(
                        "Maximum similar patches per group.\n\
                         More = better denoising but slower.\n\
                         Range: 8-64",
                    );

                    if ui
                        .add(
                            egui::Slider::new(&mut self.max_matches, 8..=64)
                                .step_by(4.0)
                                .update_while_editing(false)
                                .clamping(egui::SliderClamping::Edits),
                        )
                        .changed()
                    {
                        changed = true;
                    }
                });

                ui.horizontal(|ui| {
                    let response = ui
                        .checkbox(&mut self.use_hadamard_fast_mode, "Fast Mode (Hadamard 8x8)")
                        .on_hover_text(
                            "Speed-first transform for 8x8 patches.\n\
                         May introduce blocky/patchy artifacts near strong edges.\n\
                         Keep OFF for highest quality.",
                        );
                    if response.changed() {
                        changed = true;
                    }
                });

                // Processing axis
                changed |= self.show_processing_axis(ui);

                // Reset to defaults button
                if ui
                    .button("Reset to Defaults")
                    .on_hover_text("Reset advanced parameters to their default values")
                    .clicked()
                {
                    let bm3d_default = Bm3dConfig::<f32>::default();
                    self.patch_size = bm3d_default.patch_size;
                    self.search_window = bm3d_default.search_window;
                    self.max_matches = bm3d_default.max_matches;
                    self.use_hadamard_fast_mode = false;
                    self.processing_axis = 1;
                    changed = true;
                }
            });
        }

        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volume_defaults_are_independent_of_plane_parameters() {
        let params = Bm3dParameters {
            sigma_random: 0.123,
            auto_sigma: false,
            processing_axis: 2,
            ..Default::default()
        };
        assert!(!params.expert);
        assert_eq!(
            params.volume_options.resolve(),
            (
                bm3d_core::bm4d::Bm4dConfig::default(),
                bm3d_core::bm4d::Bm4dAdaptation::normal_defaults()
            )
        );
    }

    #[test]
    fn sigma_conversion_uses_volume_span() {
        assert_eq!(sigma_in_data_units(0.125, 4000.0), "500");
        assert_eq!(sigma_in_data_units(0.5, 0.0), "0");
        assert_eq!(sigma_in_data_units(0.5, 2e-3), "0.001");
        assert_eq!(sigma_in_data_units(0.5, 2e-5), "1.000e-5");
        assert_eq!(sigma_in_data_units(0.5, 2e6), "1.000e6");
    }

    /// Any patch size the slider offers must flow through to the core config
    /// unaltered, with the stride derived as half the patch size.
    #[test]
    fn arbitrary_patch_size_maps_to_config() {
        let params = Bm3dParameters {
            patch_size: 7,
            ..Default::default()
        };
        let config = params.to_config();
        assert_eq!(config.patch_size, 7);
        assert_eq!(config.step_size, 3); // patch_size / 2, integer division
    }

    /// The GUI has no search-stride control, so it leaves `search_step` to
    /// the per-mode default of bm3d_core.
    #[test]
    fn search_step_is_left_to_core_default() {
        let mut params = Bm3dParameters::default();
        for patch_size in [params.patch_size, 7] {
            params.patch_size = patch_size;
            assert_eq!(params.to_config().search_step, None);
            assert_eq!(params.to_multiscale_config().bm3d_config.search_step, None);
        }
    }

    #[test]
    fn default_patch_size_matches_core_default() {
        let params = Bm3dParameters::default();
        assert_eq!(params.patch_size, Bm3dConfig::<f32>::default().patch_size);
    }

    /// The input-domain toggle must reach the multiscale config, and its
    /// default must track the core default.
    #[test]
    fn log_domain_toggle_maps_to_multiscale_config() {
        let mut params = Bm3dParameters::default();
        assert_eq!(
            params.log_domain_input,
            MultiscaleConfig::<f32>::default().log_domain_input
        );
        params.log_domain_input = true;
        assert!(params.to_multiscale_config().log_domain_input);
        params.log_domain_input = false;
        assert!(!params.to_multiscale_config().log_domain_input);
    }

    #[test]
    fn only_generic_and_streak_take_data_units_whatever_the_input_domain() {
        let mut params = Bm3dParameters {
            auto_sigma: false,
            sigma_random: 0.02,
            sigma_data: Some(3000.0),
            ..Default::default()
        };
        assert_eq!(params.sigma_units, SigmaUnits::Data);
        for log_domain_input in [false, true] {
            params.log_domain_input = log_domain_input;
            for (mode, data) in [
                (RingRemovalMode::Generic, Some(3000.0)),
                (RingRemovalMode::Streak, Some(3000.0)),
                (RingRemovalMode::MultiscaleStreak, None),
                (RingRemovalMode::FourierSvd, None),
            ] {
                params.mode = mode;
                let filter = params.plane_filter();
                assert_eq!(filter.sigma_data, data, "{mode:?}");
                let fraction = if data.is_some() { 0.0 } else { 0.02 };
                assert_eq!(filter.config.bm3d_config.sigma_random, fraction);
            }
        }
        params.mode = RingRemovalMode::Generic;
        params.sigma_units = SigmaUnits::Fraction;
        let filter = params.plane_filter();
        assert_eq!(filter.sigma_data, None);
        assert_eq!(filter.config.bm3d_config.sigma_random, 0.02);
        params.sigma_units = SigmaUnits::Data;
        params.auto_sigma = true;
        assert_eq!(params.plane_filter().sigma_data, None);
    }
}
