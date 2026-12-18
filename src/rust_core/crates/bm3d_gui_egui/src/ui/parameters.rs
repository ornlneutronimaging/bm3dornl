mod bm4d;
use bm3d_core::bm4d::Bm4dOptions;
use bm3d_core::{Bm3dConfig, MultiscaleConfig, RingRemovalMode};

use super::method_info::show_method_info;
use eframe::egui;

/// BM3D processing parameters with method-specific UI panels.
pub struct Bm3dParameters {
    pub volumetric: bool,
    pub volume_options: Bm4dOptions<f32>,
    invalid_sigma: bool,
    expert: bool,
    finish_expert_edit: bool,
    pub mode: RingRemovalMode,

    // Common parameters
    /// Manual sigma in slice-range fractions or multiscale log-data units.
    pub sigma_random: f32,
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
fn sigma_tooltip(mode: RingRemovalMode) -> &'static str {
    match mode {
        RingRemovalMode::Generic => {
            "Noise standard deviation as a fraction of the processing slice range.\n\
             The 0.5 limit corresponds to half that range.\n\
             Set it by hand for this mode: Auto measures streak amplitude,\n\
             which is too low to remove white noise.\n\
             Too high a value removes sample detail.\n\
             Supports scientific notation (e.g., 5e-3)"
        }
        RingRemovalMode::MultiscaleStreak => {
            "Streak level in log-data units (GUI limit: 0.5 log units).\n\
             Auto, or a manual value of 0, estimates it from the data.\n\
             A manual value sets the streak-detection thresholds.\n\
             Supports scientific notation (e.g., 5e-3)"
        }
        RingRemovalMode::Streak | RingRemovalMode::FourierSvd => {
            "Noise standard deviation as a fraction of the processing slice range.\n\
             The 0.5 limit corresponds to half that range.\n\
             Auto, or a manual value of 0, estimates it from the data.\n\
             A manual value also denoises the image itself;\n\
             too high a value removes sample detail.\n\
             Supports scientific notation (e.g., 5e-3)"
        }
    }
}

/// A manual sigma at or below this value is estimated from the data.
const AUTO_SIGMA_MAX: f32 = 1e-6;

/// Format sigma in data units using the input volume span.
fn sigma_in_data_units(sigma: f32, intensity_span: f64) -> String {
    let units = f64::from(sigma) * intensity_span;
    if units == 0.0 || (1e-3..1e6).contains(&units) {
        egui::emath::format_with_decimals_in_range(units, 0..=4)
    } else {
        format!("{units:.3e}")
    }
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
            mode: RingRemovalMode::default(),
            sigma_random: bm3d_default.sigma_random,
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
            return None;
        }
        if self.invalid_sigma {
            return Some(
                "Sigma unchanged. In Expert mode, enter a finite, nonnegative float32 value or uncheck Sigma for automatic estimation.".into(),
            );
        }
        bm4d::validate(self.volume_options, volume?.original_shape()).err()
    }

    /// Convert to bm3d_core config.
    pub fn to_config(&self) -> Bm3dConfig<f32> {
        let default = Bm3dConfig::<f32>::default();
        let sigma = if self.auto_sigma {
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

        let had_expert_controls = self.volumetric && self.expert;
        let keep_editor = std::mem::take(&mut self.finish_expert_edit) || had_expert_controls;
        changed |= self.show_mode_selection(ui);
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

        changed
    }

    const METHODS: [(Option<RingRemovalMode>, &'static str, &'static str); 5] = [
        (
            Some(RingRemovalMode::MultiscaleStreak),
            "Multiscale Streak",
            "Wide ring artifacts",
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
        if self.volumetric != previous.0 {
            self.invalid_sigma = false;
        }
        if let Some(mode) = selected {
            self.mode = mode;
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
                 Higher values handle wider streaks but are slower.",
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

    /// Show sigma control with auto checkbox
    fn show_sigma_control(&mut self, ui: &mut egui::Ui, volume_span: Option<f64>) -> bool {
        let mut changed = false;

        let tooltip = sigma_tooltip(self.mode);
        let label = if self.uses_multiscale() {
            "Sigma (log-data units)"
        } else {
            "Sigma (fraction of slice range)"
        };
        ui.label(label).on_hover_text(tooltip);
        ui.horizontal_wrapped(|ui| {
            // Auto sigma checkbox
            if ui
                .checkbox(&mut self.auto_sigma, "Auto")
                .on_hover_text("Automatically estimate noise level from image data")
                .changed()
            {
                changed = true;
            }

            // Disable drag value if auto is selected
            ui.add_enabled_ui(!self.auto_sigma, |ui| {
                let sigma_response = ui.add(
                    egui::DragValue::new(&mut self.sigma_random)
                        .speed(0.0001)
                        .update_while_editing(false)
                        .range(0.0..=0.5)
                        .custom_formatter(|v, _| (v as f32).to_string()),
                );
                if sigma_response.on_hover_text(tooltip).on_disabled_hover_text(tooltip).changed() {
                    changed = true;
                }
            });
            if !self.auto_sigma && self.sigma_random <= AUTO_SIGMA_MAX {
                ui.weak("0 = estimated");
            } else if !self.auto_sigma && let Some(span) = volume_span {
                let value = sigma_in_data_units(self.sigma_random, span);
                ui.weak(format!("≤ {value} data units (volume range)"))
                    .on_hover_text("Sigma × (volume maximum − minimum). Filtering uses the range of each plane along the process axis.");
            }
        });
        if self.mode == RingRemovalMode::Generic
            && (self.auto_sigma || self.sigma_random <= AUTO_SIGMA_MAX)
        {
            ui.label("Auto estimates streak noise. Set a positive sigma for white noise.");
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
}
