use bm3d_core::bm4d::{Bm4dOptions, Bm4dProfile};
use eframe::egui;

pub(super) fn show(
    ui: &mut egui::Ui,
    options: &mut Bm4dOptions<f32>,
    expert: &mut bool,
    depth: Option<usize>,
) {
    ui.add_space(6.0);
    ui.label("Denoise a reconstructed volume across all three axes.");
    ui.collapsing("When to use BM4D", |ui| {
        ui.label("Best for nearly cubic voxels and Gaussian noise. For independent slices use Generic. Check weak detail near noisy columns in Compare.");
        ui.label("Detecting noisy columns requires at least 88 slices along the first axis and enough active blocks. A positive sigma skips detection.");
        ui.label("CPU filtering can be slow. Temporary storage holds the input and result.");
    });
    if depth.is_some_and(|n| n < 88) && options.sigma.unwrap_or_default() == 0.0 {
        ui.label("This volume has fewer than 88 slices along its first axis, so BM4D runs without column-noise detection.");
    }
    ui.add_space(6.0);
    ui.checkbox(expert, "Expert mode");
    if !*expert {
        if *options != Bm4dOptions::default() {
            ui.label("Custom settings active");
        } else {
            ui.label("Normal profile · automatic noise estimate");
        }
        return;
    }
    ui.horizontal_wrapped(|ui| {
        ui.label("Profile");
        ui.selectable_value(&mut options.profile, Bm4dProfile::Normal, "Normal");
        ui.selectable_value(&mut options.profile, Bm4dProfile::Modified, "Modified")
            .on_hover_text("Wider matching thresholds and a 5-voxel Wiener cube");
    });
    ui.label("Unchecked values use profile defaults.");
    let (base, _) = Bm4dOptions {
        profile: options.profile,
        ..Default::default()
    }
    .resolve();
    field(
        ui,
        "Sigma",
        "Noise SD in input units. Zero estimates noise.",
        &mut options.sigma,
        base.sigma,
        0.0..=f32::MAX,
        0.001,
    );
    field(
        ui,
        "Signal range",
        "Positive span anchored at zero, in input units",
        &mut options.signal_range,
        1.0,
        f32::MIN_POSITIVE..=f32::MAX,
        0.01,
    );
    field(
        ui,
        "Threshold",
        "Hard threshold multiplier",
        &mut options.threshold,
        base.threshold,
        0.0..=f32::MAX,
        0.1,
    );
    field(
        ui,
        "Cube edge",
        "Power of two for both stages, in voxels",
        &mut options.cube_size,
        base.hard.cube_size,
        1..=8,
        1.0,
    );
    field(
        ui,
        "Step",
        "Reference spacing in voxels, at most the smaller cube edge",
        &mut options.step_size,
        base.hard.step_size,
        1..=8,
        1.0,
    );
    field(
        ui,
        "Search width",
        "Odd edge in voxels for both stages",
        &mut options.search_window,
        base.hard.search_window,
        1..=51,
        1.0,
    );
    field(
        ui,
        "Group limit",
        "Maximum matches in both stages",
        &mut options.max_matches,
        base.hard.max_matches,
        1..=128,
        1.0,
    );
    field(
        ui,
        "Slab depth",
        "Planes along axis 0. Smaller slabs trade speed for memory.",
        &mut options.slab_depth,
        base.slab_depth,
        1..=1024,
        1.0,
    );
    if ui.button("Reset BM4D defaults").clicked() {
        *options = Bm4dOptions::default();
    }
}

fn field<T: egui::emath::Numeric>(
    ui: &mut egui::Ui,
    name: &str,
    hint: &str,
    value: &mut Option<T>,
    default: T,
    range: std::ops::RangeInclusive<T>,
    speed: f64,
) {
    ui.horizontal(|ui| {
        let mut manual = value.is_some();
        let label = ui.checkbox(&mut manual, name).on_hover_text(hint);
        if label.changed() {
            *value = manual.then_some(default);
        }
        if let Some(number) = value {
            ui.add(egui::DragValue::new(number).range(range).speed(speed))
                .labelled_by(label.id)
                .on_hover_text(hint);
        }
    });
}
