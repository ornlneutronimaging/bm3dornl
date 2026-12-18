use crate::ui::colors;
use crate::ui::slice_view::ImageRoi;
use eframe::egui;
use egui_plot::{Bar, BarChart, Corner, Legend, LineStyle, Plot, PlotUi, VLine};
use ndarray::Array2;

/// Statistics computed from image data.
#[derive(Debug, Clone, Copy, Default)]
pub struct ImageStats {
    pub min: f32,
    pub max: f32,
    pub mean: f32,
    pub std: f32,
    pub pixel_count: usize,
}

impl ImageStats {
    /// Compute statistics for the full image or an ROI subset.
    pub fn compute_with_roi(data: &Array2<f32>, roi: Option<&ImageRoi>) -> Self {
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        let mut sum = 0.0f64;
        let mut count = 0usize;

        // Iterate over ROI or full image
        let (row_range, col_range) = if let Some(r) = roi {
            let row_end = (r.max_y + 1).min(data.nrows());
            let col_end = (r.max_x + 1).min(data.ncols());
            (r.min_y..row_end, r.min_x..col_end)
        } else {
            (0..data.nrows(), 0..data.ncols())
        };

        for row in row_range.clone() {
            for col in col_range.clone() {
                let val = data[[row, col]];
                if val.is_finite() {
                    min = min.min(val);
                    max = max.max(val);
                    sum += val as f64;
                    count += 1;
                }
            }
        }

        let mean = if count > 0 {
            (sum / count as f64) as f32
        } else {
            0.0
        };

        // Compute standard deviation
        let mut variance_sum = 0.0f64;
        for row in row_range {
            for col in col_range.clone() {
                let val = data[[row, col]];
                if val.is_finite() {
                    let diff = val as f64 - mean as f64;
                    variance_sum += diff * diff;
                }
            }
        }
        let std = if count > 1 {
            ((variance_sum / (count - 1) as f64).sqrt()) as f32
        } else {
            0.0
        };

        Self {
            min,
            max,
            mean,
            std,
            pixel_count: count,
        }
    }
}

/// Histogram data with bin counts and range.
#[derive(Debug, Clone)]
pub struct HistogramData {
    /// Number of finite pixels in each intensity bin.
    pub counts: Vec<usize>,
    /// Value at start of first bin
    pub min_val: f32,
    /// Value at end of last bin
    pub max_val: f32,
    /// Image statistics
    pub stats: ImageStats,
}

impl HistogramData {
    /// Compute histogram from image data with specified number of bins, optionally limited to an ROI.
    pub fn compute_with_roi(data: &Array2<f32>, num_bins: usize, roi: Option<&ImageRoi>) -> Self {
        let stats = ImageStats::compute_with_roi(data, roi);

        let range = f64::from(stats.max) - f64::from(stats.min);
        if stats.pixel_count == 0 || num_bins == 0 {
            return Self {
                counts: Vec::new(),
                min_val: 0.0,
                max_val: 0.0,
                stats,
            };
        }
        if range == 0.0 {
            return Self {
                counts: vec![stats.pixel_count],
                min_val: stats.min,
                max_val: stats.max,
                stats,
            };
        }
        let mut counts = vec![0usize; num_bins];
        let bin_width = range / num_bins as f64;

        // Iterate over ROI or full image
        let (row_range, col_range) = if let Some(r) = roi {
            let row_end = (r.max_y + 1).min(data.nrows());
            let col_end = (r.max_x + 1).min(data.ncols());
            (r.min_y..row_end, r.min_x..col_end)
        } else {
            (0..data.nrows(), 0..data.ncols())
        };

        for row in row_range {
            for col in col_range.clone() {
                let val = data[[row, col]];
                if val.is_finite() {
                    let bin_idx = ((f64::from(val) - f64::from(stats.min)) / bin_width) as usize;
                    // Clamp to valid range (handle edge case where val == max)
                    let bin_idx = bin_idx.min(num_bins - 1);
                    counts[bin_idx] += 1;
                }
            }
        }

        Self {
            counts,
            min_val: stats.min,
            max_val: stats.max,
            stats,
        }
    }
}

/// Histogram height transforms applied to the raw bin counts.
#[derive(Debug, Clone, Copy, Default)]
struct HistogramScale {
    log: bool,
    normalized: bool,
}

impl HistogramScale {
    fn show(&mut self, ui: &mut egui::Ui) {
        ui.checkbox(&mut self.log, "Log")
            .on_hover_text("Plot log10(1 + count)");
        ui.checkbox(&mut self.normalized, "Normalized")
            .on_hover_text("Scale the tallest bar in each histogram to 1");
    }

    fn label(self) -> &'static str {
        match (self.log, self.normalized) {
            (false, false) => "Count",
            (false, true) => "Count / peak",
            (true, false) => "log10(1 + count)",
            (true, true) => "log10(1 + count) / log10(1 + peak)",
        }
    }

    fn bars(self, hist: &HistogramData, width: f64) -> Vec<Bar> {
        let height = |count: usize| {
            if self.log {
                (1.0 + count as f64).log10()
            } else {
                count as f64
            }
        };
        let divisor = if self.normalized {
            height(hist.counts.iter().copied().max().unwrap_or(1).max(1))
        } else {
            1.0
        };
        let bin_width =
            (f64::from(hist.max_val) - f64::from(hist.min_val)) / hist.counts.len().max(1) as f64;
        hist.counts
            .iter()
            .enumerate()
            .map(|(i, &count)| {
                let center = f64::from(hist.min_val) + (i as f64 + 0.5) * bin_width;
                Bar::new(center, height(count) / divisor).width(if bin_width > 0.0 {
                    bin_width * width
                } else {
                    1.0
                })
            })
            .collect()
    }
}

/// Mark the lower and upper display limits on the intensity axis.
fn window_lines(plot: &mut PlotUi<'_>, window: (f32, f32), color: egui::Color32, style: LineStyle) {
    for value in [window.0, window.1] {
        if value.is_finite() {
            plot.vline(VLine::new("", value).color(color).style(style));
        }
    }
}

/// State for histogram display in single view mode.
#[derive(Debug, Clone, Default)]
pub struct SingleViewHistogram {
    pub show: bool,
    scale: HistogramScale,
    cached_slice_index: Option<usize>,
    cached_roi: Option<ImageRoi>,
    cached_histogram: Option<HistogramData>,
}

impl SingleViewHistogram {
    pub fn new() -> Self {
        Self {
            show: false,
            scale: HistogramScale::default(),
            cached_slice_index: None,
            cached_roi: None,
            cached_histogram: None,
        }
    }

    #[cfg(test)]
    pub fn has_cached_histogram(&self) -> bool {
        self.cached_histogram.is_some()
    }

    /// Reset cached data (call when loading new volume).
    pub fn reset(&mut self) {
        self.cached_slice_index = None;
        self.cached_roi = None;
        self.cached_histogram = None;
    }

    /// Show histogram panel with optional ROI. Returns the height used.
    /// Also provides:
    /// - `clear_roi_clicked`: set to true when Clear ROI button is clicked
    /// - `roi_mode`: mutable reference to ROI drawing mode toggle
    /// - `cursor_in_roi`: whether cursor is currently inside the ROI (for UI feedback)
    pub fn show_with_roi(
        &mut self,
        ui: &mut egui::Ui,
        slice_data: Option<&Array2<f32>>,
        slice_index: usize,
        roi: Option<&ImageRoi>,
        clear_roi_clicked: &mut bool,
        roi_mode: &mut bool,
        cursor_in_roi: bool,
        window: (f32, f32),
    ) -> f32 {
        let mut height_used = 0.0;

        // Top row: histogram toggle, ROI mode button, and ROI info
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut self.show, "Show Histogram")
                .on_hover_text("Toggle histogram display for current slice");

            if self.show {
                self.scale.show(ui);
            }
            ui.separator();

            // ROI mode toggle button
            let roi_button_text = if *roi_mode {
                "📐 ROI Mode ✓"
            } else {
                "📐 ROI Mode"
            };
            let roi_button = ui.selectable_label(*roi_mode, roi_button_text);
            if roi_button.clicked() {
                *roi_mode = !*roi_mode;
            }
            roi_button.on_hover_text(
                "Click to toggle ROI selection mode.\n\
                 When ON: drag on image draws ROI.\n\
                 When OFF: drag pans image.\n\
                 Shortcut: Shift+drag always draws ROI.\n\
                 Drag inside existing ROI to move it.",
            );

            if let Some(r) = roi {
                ui.separator();
                // Show cursor-in-roi indicator with theme-aware colors
                let roi_text = if cursor_in_roi {
                    format!(
                        "ROI: ({},{})→({},{}) [drag to move]",
                        r.min_x, r.min_y, r.max_x, r.max_y
                    )
                } else {
                    format!("ROI: ({},{})→({},{})", r.min_x, r.min_y, r.max_x, r.max_y)
                };
                let roi_color = colors::roi_label(ui, cursor_in_roi);
                ui.label(egui::RichText::new(roi_text).small().color(roi_color));
                if ui
                    .small_button("Clear")
                    .on_hover_text("Remove ROI selection")
                    .clicked()
                {
                    *clear_roi_clicked = true;
                }
            }
        });
        height_used += 20.0;

        if !self.show {
            return height_used;
        }

        // Update cached histogram if slice changed or ROI changed
        let roi_changed = self.cached_roi != roi.copied();
        if let Some(data) = slice_data
            && (self.cached_slice_index != Some(slice_index)
                || roi_changed
                || self.cached_histogram.is_none())
        {
            self.cached_histogram = Some(HistogramData::compute_with_roi(data, 256, roi));
            self.cached_slice_index = Some(slice_index);
            self.cached_roi = roi.copied();
        }

        if let Some(histogram) = &self.cached_histogram {
            let plot_height = 100.0;
            height_used += plot_height + 25.0; // Plot + stats line

            // Get theme-aware bar color
            let bar_color = colors::histogram_bar(ui, 180);

            // Draw histogram plot
            let bars = self.scale.bars(histogram, 0.9);

            let chart_name = if roi.is_some() {
                "ROI Intensity"
            } else {
                "Intensity"
            };
            let chart = BarChart::new(chart_name, bars).color(bar_color);

            let line_color = ui.visuals().text_color();
            Plot::new("single_histogram")
                .height(plot_height)
                .show_axes([true, true])
                .show_grid(true)
                .allow_drag(false)
                .allow_zoom(false)
                .allow_scroll(false)
                .allow_boxed_zoom(false)
                .x_axis_label("Intensity")
                .y_axis_label(self.scale.label())
                .show(ui, |plot_ui| {
                    plot_ui.bar_chart(chart);
                    window_lines(plot_ui, window, line_color, LineStyle::Solid);
                });

            // Statistics line
            let stats = &histogram.stats;
            ui.horizontal(|ui| {
                let stats_text = if roi.is_some() {
                    format!(
                        "Pixels: {}  min: {:.3}  max: {:.3}  μ: {:.3}  σ: {:.3}",
                        stats.pixel_count, stats.min, stats.max, stats.mean, stats.std
                    )
                } else {
                    format!(
                        "min: {:.3}  max: {:.3}  μ: {:.3}  σ: {:.3}",
                        stats.min, stats.max, stats.mean, stats.std
                    )
                };
                ui.label(egui::RichText::new(stats_text).small().weak());
            });
        }

        height_used
    }
}

/// State for histogram display in comparison view mode.
#[derive(Debug, Clone, Default)]
pub struct CompareViewHistogram {
    pub show: bool,
    scale: HistogramScale,
    pub show_original: bool,
    pub show_processed: bool,
    pub show_difference: bool,
    cached_slice_index: Option<usize>,
    cached_roi: Option<ImageRoi>,
    cached_original: Option<HistogramData>,
    cached_processed: Option<HistogramData>,
    cached_difference: Option<HistogramData>,
}

impl CompareViewHistogram {
    pub fn new() -> Self {
        Self {
            show: false,
            scale: HistogramScale::default(),
            show_original: true,
            show_processed: true,
            show_difference: false,
            cached_slice_index: None,
            cached_roi: None,
            cached_original: None,
            cached_processed: None,
            cached_difference: None,
        }
    }

    /// Reset cached data.
    pub fn reset(&mut self) {
        self.cached_slice_index = None;
        self.cached_roi = None;
        self.cached_original = None;
        self.cached_processed = None;
        self.cached_difference = None;
    }

    /// Show histogram panel for comparison view with optional ROI.
    /// Also provides:
    /// - `clear_roi_clicked`: set to true when Clear ROI button is clicked
    /// - `roi_mode`: mutable reference to ROI drawing mode toggle
    /// - `cursor_in_roi`: whether cursor is currently inside the ROI (for UI feedback)
    pub fn show_with_roi(
        &mut self,
        ui: &mut egui::Ui,
        original_slice: Option<&Array2<f32>>,
        processed_slice: Option<&Array2<f32>>,
        slice_index: usize,
        roi: Option<&ImageRoi>,
        clear_roi_clicked: &mut bool,
        roi_mode: &mut bool,
        cursor_in_roi: bool,
        window: [(f32, f32); 2],
        diff_limit: f32,
    ) -> f32 {
        let mut height_used = 0.0;

        // Toggle controls
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut self.show, "Show Histogram")
                .on_hover_text("Toggle histogram display");

            if self.show {
                ui.separator();
                ui.checkbox(&mut self.show_original, "Original")
                    .on_hover_text("Show original image histogram");
                ui.checkbox(&mut self.show_processed, "Processed")
                    .on_hover_text("Show processed image histogram");
                ui.checkbox(&mut self.show_difference, "Diff")
                    .on_hover_text("Show difference histogram");
                self.scale.show(ui);
            }
            ui.separator();

            // ROI mode toggle button
            let roi_button_text = if *roi_mode {
                "📐 ROI Mode ✓"
            } else {
                "📐 ROI Mode"
            };
            let roi_button = ui.selectable_label(*roi_mode, roi_button_text);
            if roi_button.clicked() {
                *roi_mode = !*roi_mode;
            }
            roi_button.on_hover_text(
                "Click to toggle ROI selection mode.\n\
                 When ON: drag on image draws ROI.\n\
                 Shortcut: Shift+drag always draws ROI.\n\
                 Drag inside existing ROI to move it.",
            );

            if let Some(r) = roi {
                ui.separator();
                // Show cursor-in-roi indicator with theme-aware colors
                let roi_text = if cursor_in_roi {
                    format!(
                        "ROI: ({},{})→({},{}) [drag to move]",
                        r.min_x, r.min_y, r.max_x, r.max_y
                    )
                } else {
                    format!("ROI: ({},{})→({},{})", r.min_x, r.min_y, r.max_x, r.max_y)
                };
                let roi_color = colors::roi_label(ui, cursor_in_roi);
                ui.label(egui::RichText::new(roi_text).small().color(roi_color));
                if ui
                    .small_button("Clear")
                    .on_hover_text("Remove ROI selection")
                    .clicked()
                {
                    *clear_roi_clicked = true;
                }
            }
        });
        height_used += 20.0;

        if !self.show {
            return height_used;
        }

        // Update cached histograms if slice changed or ROI changed
        let roi_changed = self.cached_roi != roi.copied();
        let needs_update = self.cached_slice_index != Some(slice_index) || roi_changed;

        if needs_update {
            if let Some(orig) = original_slice {
                self.cached_original = Some(HistogramData::compute_with_roi(orig, 256, roi));
            }
            if let Some(proc) = processed_slice {
                self.cached_processed = Some(HistogramData::compute_with_roi(proc, 256, roi));
            }
            // Compute difference histogram
            if let (Some(orig), Some(proc)) = (original_slice, processed_slice) {
                let diff: Array2<f32> = orig - proc;
                self.cached_difference = Some(HistogramData::compute_with_roi(&diff, 256, roi));
            }
            self.cached_slice_index = Some(slice_index);
            self.cached_roi = roi.copied();
        }

        let plot_height = 120.0;
        height_used += plot_height + 45.0; // Plot + stats

        let show_main = self.show_original || self.show_processed;
        let show_diff = self.show_difference && self.cached_difference.is_some();

        if show_main && show_diff {
            // Stacked layout: main histogram on top, difference below
            ui.vertical(|ui| {
                ui.label(egui::RichText::new("Intensity Distribution").small());
                self.show_main_histogram(ui, plot_height * 0.8, window);

                ui.add_space(5.0);

                ui.label(egui::RichText::new("Difference Distribution").small());
                self.show_difference_histogram(ui, plot_height * 0.8, diff_limit);
            });
        } else if show_main {
            self.show_main_histogram(ui, plot_height, window);
        } else if show_diff {
            self.show_difference_histogram(ui, plot_height, diff_limit);
        }

        // Statistics
        self.show_statistics(ui);

        height_used
    }

    fn show_main_histogram(&self, ui: &mut egui::Ui, height: f32, window: [(f32, f32); 2]) {
        let mut charts = Vec::new();

        // Get theme-aware colors
        let original_color = colors::original_bar(ui, 150);
        let processed_color = colors::processed_bar(ui, 150);

        if self.show_original
            && let Some(hist) = &self.cached_original
        {
            let bars = self.scale.bars(hist, 0.8);

            charts.push(BarChart::new("Original", bars).color(original_color));
        }

        if self.show_processed
            && let Some(hist) = &self.cached_processed
        {
            let bars = self.scale.bars(hist, 0.8);

            charts.push(BarChart::new("Processed", bars).color(processed_color));
        }

        let line_color = ui.visuals().text_color();
        let orig_line = colors::original(ui);
        let proc_line = colors::processed(ui);
        Plot::new("compare_main_histogram")
            .y_axis_label(self.scale.label())
            .height(height)
            .show_axes([true, true])
            .show_grid(true)
            .allow_drag(false)
            .allow_zoom(false)
            .allow_scroll(false)
            .allow_boxed_zoom(false)
            .legend(Legend::default().position(Corner::LeftTop))
            .show(ui, |plot_ui| {
                for chart in charts {
                    plot_ui.bar_chart(chart);
                }
                if window[0] == window[1] {
                    window_lines(plot_ui, window[0], line_color, LineStyle::Solid);
                } else {
                    if self.show_original {
                        window_lines(plot_ui, window[0], orig_line, LineStyle::Solid);
                    }
                    if self.show_processed {
                        window_lines(plot_ui, window[1], proc_line, LineStyle::dashed_dense());
                    }
                }
            });
    }

    fn show_difference_histogram(&self, ui: &mut egui::Ui, height: f32, limit: f32) {
        if let Some(hist) = &self.cached_difference {
            // Get theme-aware color
            let diff_color = colors::difference_bar(ui, 150);

            let bars = self.scale.bars(hist, 0.8);

            let chart = BarChart::new("Difference", bars).color(diff_color);

            let line_color = ui.visuals().text_color();
            Plot::new("compare_diff_histogram")
                .y_axis_label(self.scale.label())
                .height(height)
                .show_axes([true, true])
                .show_grid(true)
                .allow_drag(false)
                .allow_zoom(false)
                .allow_scroll(false)
                .allow_boxed_zoom(false)
                .legend(Legend::default().position(Corner::LeftTop))
                .show(ui, |plot_ui| {
                    plot_ui.bar_chart(chart);
                    window_lines(plot_ui, (-limit, limit), line_color, LineStyle::Solid);
                });
        }
    }

    fn show_statistics(&self, ui: &mut egui::Ui) {
        // Get theme-aware colors
        let original_color = colors::original(ui);
        let processed_color = colors::processed(ui);
        let diff_color = colors::difference(ui);

        ui.horizontal(|ui| {
            if self.show_original
                && let Some(hist) = &self.cached_original
            {
                ui.label(
                    egui::RichText::new(format!(
                        "Orig: μ={:.3} σ={:.3}",
                        hist.stats.mean, hist.stats.std
                    ))
                    .small()
                    .color(original_color),
                );
            }

            if self.show_processed
                && let Some(hist) = &self.cached_processed
            {
                ui.label(
                    egui::RichText::new(format!(
                        "Proc: μ={:.3} σ={:.3}",
                        hist.stats.mean, hist.stats.std
                    ))
                    .small()
                    .color(processed_color),
                );
            }

            if self.show_difference
                && let Some(hist) = &self.cached_difference
            {
                ui.label(
                    egui::RichText::new(format!(
                        "Diff: μ={:.3} σ={:.3}",
                        hist.stats.mean, hist.stats.std
                    ))
                    .small()
                    .color(diff_color),
                );
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn raw_counts_and_scaled_heights() {
        let hist =
            HistogramData::compute_with_roi(&array![[1.0, 1.0, 1.0, 2.0, f32::NAN]], 2, None);
        assert_eq!(hist.counts, [3, 1]);
        for (normalized, log, expected) in [
            (false, false, 3.0),
            (true, false, 1.0),
            (false, true, 4_f64.log10()),
            (true, true, 1.0),
        ] {
            let bars = HistogramScale { normalized, log }.bars(&hist, 1.0);
            assert_eq!(bars[0].value, expected);
        }
        let sparse = HistogramData {
            counts: vec![100_000, 10, 0],
            ..hist
        };
        let bars = HistogramScale {
            normalized: true,
            log: true,
        }
        .bars(&sparse, 1.0);
        assert_eq!(bars[0].value, 1.0);
        assert!((bars[1].value - 0.20828).abs() < 0.00001);
        assert_eq!(bars[2].value, 0.0);

        let constant = HistogramData::compute_with_roi(&array![[0.0, 0.0]], 256, None);
        assert_eq!(constant.counts, [2]);
        let empty = HistogramData::compute_with_roi(&array![[f32::NAN]], 256, None);
        assert!(empty.counts.is_empty());
    }
}
