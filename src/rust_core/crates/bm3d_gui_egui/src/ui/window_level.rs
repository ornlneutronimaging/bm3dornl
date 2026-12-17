use super::slice_view::ImageRoi;
use eframe::egui;
use ndarray::{Array2, s};

pub(super) const INTERVALS: [u8; 3] = [95, 98, 99];

fn quantile(values: &mut [f32], fraction: f64) -> f32 {
    let rank = (values.len() - 1) as f64 * fraction;
    let (_, lower, above) = values.select_nth_unstable_by(rank.floor() as usize, f32::total_cmp);
    if rank.fract() == 0.0 {
        return *lower;
    }
    let upper = above.iter().copied().fold(f32::INFINITY, f32::min);
    (f64::from(*lower) + rank.fract() * (f64::from(upper) - f64::from(*lower))) as f32
}

pub(super) fn difference_limit(diff: &Array2<f32>, percent: u8) -> f32 {
    let mut values: Vec<_> = diff
        .iter()
        .filter(|v| v.is_finite())
        .map(|v| v.abs())
        .collect();
    if values.is_empty() {
        return 0.0;
    }
    quantile(&mut values, f64::from(percent) / 100.0)
}

/// Window/Level (contrast/brightness) controls.
/// Controls the display range for image visualization.
#[derive(Clone)]
pub struct WindowLevel {
    /// Minimum display value (values below are clipped to black)
    pub min: f32,
    /// Maximum display value (values above are clipped to white)
    pub max: f32,
    /// Data range for slider bounds
    data_min: f32,
    data_max: f32,
    /// Whether auto mode is active
    auto_mode: bool,
}

impl Default for WindowLevel {
    fn default() -> Self {
        Self {
            min: 0.0,
            max: 1.0,
            data_min: 0.0,
            data_max: 1.0,
            auto_mode: true,
        }
    }
}

#[derive(Default)]
pub struct Windows {
    pub original: WindowLevel,
    pub separate: Option<WindowLevel>,
}

impl Windows {
    pub fn edit(&mut self, processed: bool) -> &mut WindowLevel {
        if processed && let Some(window) = &mut self.separate {
            window
        } else {
            &mut self.original
        }
    }

    pub fn pair(&self) -> [&WindowLevel; 2] {
        [
            &self.original,
            self.separate.as_ref().unwrap_or(&self.original),
        ]
    }

    pub fn limits(&self) -> [(f32, f32); 2] {
        self.pair().map(|w| (w.min, w.max))
    }

    pub fn set_linked(&mut self, linked: bool, processed: bool) {
        if linked {
            if let Some(window) = self.separate.take()
                && processed
            {
                self.original = window;
            }
        } else {
            self.separate = Some(self.original.clone());
        }
    }
}

impl WindowLevel {
    pub fn update(&mut self, volume: &crate::data::Volume3D, index: usize) {
        if let Some(slice) = volume.get_slice(index) {
            let (min, max) = slice
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(min, max), v| {
                    (min.min(v), max.max(v))
                });
            self.set_data_range(min, max);
        }
    }

    #[cfg(test)]
    pub fn new() -> Self {
        Self::default()
    }

    /// Update the data range (call when loading new data or changing slice).
    pub fn set_data_range(&mut self, min: f32, max: f32) {
        if !min.is_finite() || !max.is_finite() || min > max {
            return;
        }
        self.data_min = min;
        self.data_max = max;
        if self.auto_mode {
            self.min = min;
            self.max = max;
        }
    }

    /// Set the window to the central interval of finite pixels in the slice or ROI.
    pub fn apply_interval(&mut self, data: &Array2<f32>, roi: Option<&ImageRoi>, percent: u8) {
        let view = if let Some(r) = roi {
            let rows = r.min_y.min(data.nrows())..r.max_y.saturating_add(1).min(data.nrows());
            let cols = r.min_x.min(data.ncols())..r.max_x.saturating_add(1).min(data.ncols());
            data.slice(s![rows, cols])
        } else {
            data.view()
        };
        let mut values: Vec<_> = view.iter().copied().filter(|v| v.is_finite()).collect();
        if !values.is_empty() {
            let tail = f64::from(100 - percent) / 200.0;
            self.min = quantile(&mut values, tail);
            self.max = quantile(&mut values, 1.0 - tail);
            self.auto_mode = false;
        }
    }

    /// Apply auto mode - set display range to data range.
    pub fn auto(&mut self) {
        self.min = self.data_min;
        self.max = self.data_max;
        self.auto_mode = true;
    }

    /// Map a raw value to normalized [0, 1] using current window/level.
    pub fn normalize(&self, value: f32) -> f32 {
        if value < self.min {
            return 0.0;
        }
        if value > self.max {
            return 1.0;
        }
        if self.min == self.max {
            return 0.5;
        }
        ((f64::from(value) - f64::from(self.min)) / (f64::from(self.max) - f64::from(self.min)))
            as f32
    }

    /// Return the selected central intensity interval, in percent.
    pub fn show(&mut self, ui: &mut egui::Ui, name: &str) -> Option<u8> {
        let mut interval = None;

        ui.horizontal(|ui| {
            ui.label("Window/Level:")
                .on_hover_text("Adjust display intensity range (contrast/brightness)");

            let min_label = ui
                .label("Min:")
                .on_hover_text("Minimum display value. Values below this appear black");
            let min_response = ui
                .add(
                    egui::DragValue::new(&mut self.min)
                        .speed(0.01 * (self.data_max - self.data_min).abs().max(1.0))
                        .range(self.data_min.min(self.max)..=self.max)
                        .clamp_existing_to_range(false)
                        .max_decimals(2),
                )
                .labelled_by(min_label.id)
                .accessible_name(format!("{name} window minimum"));
            if min_response.changed() {
                self.auto_mode = false;
            }

            ui.separator();

            let max_label = ui
                .label("Max:")
                .on_hover_text("Maximum display value. Values above this appear white");
            let max_response = ui
                .add(
                    egui::DragValue::new(&mut self.max)
                        .speed(0.01 * (self.data_max - self.data_min).abs().max(1.0))
                        .range(self.min..=self.data_max.max(self.min))
                        .clamp_existing_to_range(false)
                        .max_decimals(2),
                )
                .labelled_by(max_label.id)
                .accessible_name(format!("{name} window maximum"));
            if max_response.changed() {
                self.auto_mode = false;
            }

            ui.separator();

            if ui
                .selectable_label(self.auto_mode, "Auto")
                .on_hover_text("Reset window/level to full data range")
                .clicked()
            {
                self.auto();
            }
        });

        ui.horizontal_wrapped(|ui| {
            for percent in INTERVALS {
                if ui
                    .small_button(format!("{percent}%"))
                    .on_hover_text("Central interval of the selected slice or ROI")
                    .clicked()
                {
                    interval = Some(percent);
                }
            }
        });
        ui.label(
            egui::RichText::new(format!(
                "Data range: [{:.2}, {:.2}]  |  Display: [{:.2}, {:.2}]",
                self.data_min, self.data_max, self.min, self.max
            ))
            .small()
            .weak(),
        );

        interval
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn central_intervals_use_finite_roi_values() {
        let mut window = WindowLevel::new();
        let data = array![[0.0, f32::NAN, 1000.0], [100.0, 50.0, -1000.0]];
        let roi = ImageRoi::from_corners(0, 0, 1, 1);
        for percent in INTERVALS {
            window.apply_interval(&data, Some(&roi), percent);
            let tail = f32::from(100 - percent) / 2.0;
            assert_eq!((window.min, window.max), (tail, 100.0 - tail));
        }
        window.apply_interval(&array![[f32::NAN]], None, 95);
        assert_eq!((window.min, window.max), (0.5, 99.5));
    }

    #[test]
    fn invalid_slice_bounds_keep_the_display_window() {
        let mut window = WindowLevel::new();
        window.set_data_range(2.0, 8.0);
        for (min, max) in [(f32::INFINITY, f32::NEG_INFINITY), (8.0, 2.0)] {
            window.set_data_range(min, max);
            assert_eq!((window.min, window.max), (2.0, 8.0));
        }
    }

    #[test]
    fn constant_roi_clips_outlying_pixels() {
        let mut window = WindowLevel::new();
        window.apply_interval(&array![[1.0, 1.0]], None, 95);
        assert_eq!(window.normalize(0.0), 0.0);
        assert_eq!(window.normalize(1.0), 0.5);
        assert_eq!(window.normalize(2.0), 1.0);
    }

    #[test]
    fn difference_limit_uses_absolute_finite_values() {
        let mut diff = Array2::from_elem((1, 101), -2.0);
        diff[[0, 0]] = f32::NAN;
        diff[[0, 1]] = 500.0;
        assert_eq!(difference_limit(&diff, 95), 2.0);
        assert_eq!(difference_limit(&array![[0.0]], 95), 0.0);
    }
}
