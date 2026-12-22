use bm3d_core::bm4d::{Bm4dOptions, Bm4dProfile};
use eframe::egui;

pub(super) fn show(
    ui: &mut egui::Ui,
    options: &mut Bm4dOptions<f32>,
    expert: &mut bool,
    invalid_sigma: &mut bool,
    keep_editor: bool,
    shape: Option<[usize; 3]>,
) {
    ui.add_space(6.0);
    ui.label("Denoise a reconstructed volume across all three axes.");
    ui.collapsing("When to use BM4D", |ui| {
        ui.label("Best for nearly cubic voxels and Gaussian noise. For independent slices use Generic. Check weak detail near noisy columns in Compare.");
        ui.label("Detecting noisy columns requires at least 88 slices along the first axis and enough active blocks. A positive sigma skips detection.");
        ui.label("CPU filtering can be slow. Temporary storage holds the input and result.");
        crate::ui::method_info::show_bm4d_reference(ui);
    });
    if shape.is_some_and(|s| s[0] < 88) && options.sigma.unwrap_or_default() == 0.0 {
        ui.label("This volume has fewer than 88 slices along its first axis, so BM4D runs without column-noise detection.");
    }
    ui.add_space(6.0);
    ui.checkbox(expert, "Expert mode");
    if !*expert && !keep_editor {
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
    ui.horizontal_wrapped(|ui| {
        ui.label("Smoother");
        ui.add(
            egui::Slider::new(&mut options.detail, 0.0..=1.0)
                .step_by(0.01)
                .clamping(egui::SliderClamping::Edits)
                .custom_formatter(|v, _| v.to_string())
                .update_while_editing(false)
                .custom_parser(|text| text.trim().parse().ok().filter(|v| (0.0..=1.0).contains(v))),
        )
        .accessible_name("Detail");
        ui.label("More detail");
    });
    ui.small("Higher detail keeps finer features and more grain. Intermediate settings take about 2× as long as the default, and more with a typed Sigma.");
    ui.label("Unchecked values use profile defaults.");
    let (base, _) = Bm4dOptions {
        profile: options.profile,
        ..Default::default()
    }
    .resolve();
    sigma_field(ui, &mut options.sigma, base.sigma, invalid_sigma);
    let automatic = options.sigma.unwrap_or_default() == 0.0;
    if !automatic {
        ui.small("A value above the real noise fades small features. For fine detail, try the Detail slider. It runs slower with a typed Sigma.");
        options.strength = None;
    }
    ui.add_enabled_ui(automatic, |ui| {
        field(
            ui,
            "Strength",
            "Scale the estimated noise at every frequency. Default 1.",
            &mut options.strength,
            base.strength,
            f32::MIN_POSITIVE..=f32::MAX,
            0.01,
        );
        ui.small("Auto sigma only. Lower values usually smooth less. Check the result above 1.");
        ui.checkbox(&mut options.rounded_integers, "Rounded integer data")
            .on_hover_text("Smooth, noiseless data rounded to integers 0-255. Noise is taken as rounding error; noisy integers can read low or high without warning.");
    });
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
    let cubes = cube_choices(shape.unwrap_or([usize::MAX; 3]));
    choice(
        ui,
        &format!(
            "Cube edge ({})",
            cubes
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        &mut options.cube_size,
        base.hard.cube_size,
        &cubes,
    );
    let steps = step_choices(*options);
    choice(
        ui,
        &format!("Step (1–{})", steps.last().unwrap_or(&1)),
        &mut options.step_size,
        base.hard.step_size,
        &steps,
    );
    let searches = search_choices();
    choice(
        ui,
        &format!("Search width (odd, 1–{})", searches.last().unwrap_or(&1)),
        &mut options.search_window,
        base.hard.search_window,
        &searches,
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
        *invalid_sigma = false;
    }
}

fn parse_sigma(text: &str) -> Option<f64> {
    let text = text.replace(char::is_whitespace, "").replace('−', "-");
    let value = text.parse::<f32>().ok()?;
    if !value.is_finite() || value < 0.0 {
        return None;
    }
    // Underflow must not turn a nonzero entry into automatic estimation.
    if value == 0.0 {
        let mantissa = text.split(['e', 'E']).next()?;
        if mantissa.bytes().any(|b| matches!(b, b'1'..=b'9')) {
            return None;
        }
    }
    Some(f64::from(value))
}

fn sigma_field(ui: &mut egui::Ui, sigma: &mut Option<f32>, default: f32, invalid: &mut bool) {
    let hint = "Noise SD in input units. Zero estimates noise.";
    ui.horizontal(|ui| {
        let mut manual = sigma.is_some();
        let label = ui.checkbox(&mut manual, "Sigma").on_hover_text(hint);
        if label.changed() {
            *sigma = manual.then_some(default);
            *invalid = false;
        }
        if let Some(number) = sigma {
            let rejected = std::cell::Cell::new(None);
            let response = ui
                .add(
                    egui::DragValue::new(number)
                        .range(0.0..=f32::MAX)
                        .speed(0.001)
                        .update_while_editing(false)
                        .custom_formatter(|v, _| format!("{:?}", v as f32))
                        .custom_parser(|text| {
                            let parsed = parse_sigma(text);
                            rejected.set(Some(parsed.is_none()));
                            parsed
                        }),
                )
                .labelled_by(label.id)
                .on_hover_text(hint);
            if let Some(error) = rejected.get() {
                *invalid = error;
            } else if response.changed() || response.gained_focus() {
                *invalid = false;
            }
        }
    });
}

fn field<T: egui::emath::Numeric + std::fmt::Display>(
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
            ui.add(
                egui::DragValue::new(number)
                    .range(range)
                    .speed(speed)
                    .update_while_editing(false)
                    .custom_formatter(|v, _| T::from_f64(v).to_string()),
            )
            .labelled_by(label.id)
            .on_hover_text(hint);
        }
    });
}

pub(super) fn validate(options: Bm4dOptions<f32>, shape: [usize; 3]) -> Result<(), String> {
    let (config, _) = options.resolve();
    if let Err(error) = config.validate() {
        let steps = step_choices(options);
        let Some(max) = steps.last() else {
            return Err(error);
        };
        if steps.contains(&config.hard.step_size) {
            return Err(error);
        }
        return Err(format!(
            "In Expert mode, set Step from 1 to {max} for this cube edge."
        ));
    }
    for stage in [config.hard, config.wiener] {
        if stage.validate_shape(shape).is_err() {
            return Err(format!(
                "Each axis needs at least {} voxels. Choose a smaller cube edge in Expert mode.",
                stage.cube_size
            ));
        }
    }
    Ok(())
}

fn cube_choices(shape: [usize; 3]) -> Vec<usize> {
    (1..=8)
        .filter(|&size| {
            let (config, _) = Bm4dOptions::<f32> {
                cube_size: Some(size),
                step_size: Some(1),
                ..Default::default()
            }
            .resolve();
            config.validate().is_ok() && config.hard.validate_shape(shape).is_ok()
        })
        .collect()
}

fn step_choices(options: Bm4dOptions<f32>) -> Vec<usize> {
    (1..=8)
        .filter(|&step| {
            Bm4dOptions::<f32> {
                profile: options.profile,
                cube_size: options.cube_size,
                step_size: Some(step),
                ..Default::default()
            }
            .resolve()
            .0
            .validate()
            .is_ok()
        })
        .collect()
}

fn search_choices() -> Vec<usize> {
    (1..=51)
        .filter(|&width| {
            Bm4dOptions::<f32> {
                search_window: Some(width),
                ..Default::default()
            }
            .resolve()
            .0
            .validate()
            .is_ok()
        })
        .collect()
}

fn choice(
    ui: &mut egui::Ui,
    name: &str,
    value: &mut Option<usize>,
    default: usize,
    choices: &[usize],
) {
    ui.horizontal_wrapped(|ui| {
        let mut manual = value.is_some();
        let label = ui.checkbox(&mut manual, name);
        if label.changed() {
            *value = manual.then(|| {
                if choices.contains(&default) {
                    default
                } else {
                    choices.last().copied().unwrap_or(default)
                }
            });
        }
        if let Some(number) = value {
            egui::ComboBox::from_id_salt(name)
                .width(60.0)
                .selected_text(number.to_string())
                .show_ui(ui, |ui| {
                    for &item in choices {
                        ui.selectable_value(number, item, item.to_string());
                    }
                })
                .response
                .labelled_by(label.id);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use bm3d_core::bm4d::bm4d_denoise_with_adaptation;
    use eframe::App as _;
    use egui::{Event, Role, accesskit};
    use ndarray::Array3;

    #[derive(Debug)]
    enum Start {
        Enter,
        Shortcut,
        Button,
        HideExpert,
        HideOnLastKey,
        SwitchMethod,
        EnterThenClick(Role, &'static str),
    }

    #[test]
    fn processing_uses_the_last_valid_detail_edit() {
        for (text, expected) in [
            ("0.75", 0.75),
            ("nan", 0.4),
            ("inf", 0.4),
            ("-0.1", 0.4),
            ("1.2", 0.4),
        ] {
            check_detail_edit(text, expected, Start::Shortcut);
            check_detail_edit(text, expected, Start::Button);
        }
    }

    #[test]
    fn hiding_expert_controls_commits_only_valid_detail() {
        check_detail_edit("0.75", 0.75, Start::HideExpert);
        check_detail_edit("1.2", 0.4, Start::HideExpert);
        check_detail_edit("0.75", 0.75, Start::HideOnLastKey);
        check_detail_edit("1.2", 0.4, Start::HideOnLastKey);
        check_detail_edit("0.75", 0.75, Start::SwitchMethod);
        check_detail_edit("1.2", 0.4, Start::SwitchMethod);
    }

    #[test]
    fn typed_sigma_is_validated_before_processing() {
        check_edit("3.4028235e38", Edit::Sigma(Some(f32::MAX)), Start::Enter);
        check_edit("3.4028236e38", Edit::Sigma(None), Start::Enter);
        check_edit("1 000", Edit::Sigma(Some(1000.0)), Start::Enter);
        for (text, sigma) in [
            ("0", Some(0.0)),
            ("1e-3", Some(0.001)),
            ("-1", None),
            ("nan", None),
            ("inf", None),
            ("1e90", None),
            ("1e-90", None),
            ("1e-999", None),
        ] {
            for start in [Start::Enter, Start::Button, Start::Shortcut] {
                check_edit(text, Edit::Sigma(sigma), start);
            }
        }
        check_edit("-1", Edit::Sigma(None), Start::HideExpert);
        check_edit("0.05", Edit::Sigma(Some(0.05)), Start::HideExpert);
        check_edit("-1", Edit::Sigma(None), Start::SwitchMethod);
        check_edit("0.05", Edit::Sigma(Some(0.05)), Start::SwitchMethod);
    }

    #[test]
    fn automatic_sigma_and_reset_clear_rejected_edits() {
        for (role, name) in [
            (Role::CheckBox, "Sigma"),
            (Role::Button, "Reset BM4D defaults"),
        ] {
            let mut app = crate::App::default();
            app.setup_volume(crate::Volume3D::from_input(Array3::zeros((5, 5, 5))));
            app.bm3d_params.volumetric = true;
            app.bm3d_params.expert = true;
            app.bm3d_params.volume_options.sigma = Some(3.0);
            app.bm3d_params.volume_options.detail = 0.4;
            let mut expected = app.bm3d_params.volume_options;
            if name == "Sigma" {
                expected.sigma = None;
            } else {
                expected = Bm4dOptions::default();
            }
            let rejected = edit_parameter(
                &mut app,
                Role::CheckBox,
                "Sigma",
                "-1",
                &Start::EnterThenClick(role, name),
            );
            assert!(
                rejected
                    .nodes
                    .iter()
                    .any(|(_, n)| n.label() == Some("Process") && n.is_disabled())
            );
            assert_eq!(app.bm3d_params.volume_options, expected);
            assert!(
                app.bm3d_params
                    .validation_error(app.volume.as_ref())
                    .is_none()
            );
        }
    }

    #[test]
    fn rejected_sigma_blocks_settings_save_until_valid_settings_load() {
        let mut app = crate::App::default();
        app.setup_volume(crate::Volume3D::from_input(Array3::zeros((5, 5, 5))));
        app.bm3d_params.volumetric = true;
        app.bm3d_params.expert = true;
        app.bm3d_params.volume_options.sigma = Some(2.0);
        let settings = crate::settings::Settings::capture(&app.bm3d_params, app.detector, None);
        app.bm3d_params.volume_options.sigma = Some(3.0);
        edit_parameter(&mut app, Role::CheckBox, "Sigma", "-1", &Start::Enter);
        let message = app.bm3d_params.validation_error(None).unwrap();
        app.save_parameters();
        assert!(app.settings_job.is_none());
        assert_eq!(
            app.error,
            Some(crate::ErrorNotice::new("Cannot save settings.", message))
        );
        app.install_settings(settings).unwrap();
        assert_eq!(app.bm3d_params.volume_options.sigma, Some(2.0));
        assert!(
            app.bm3d_params
                .validation_error(app.volume.as_ref())
                .is_none()
        );
    }

    #[test]
    fn sigma_overflow_points_to_the_parameter() {
        let mut app = crate::App::default();
        let mut data = Array3::zeros((5, 5, 5));
        data[[0, 0, 0]] = 0.25;
        app.setup_volume(crate::Volume3D::from_input(data));
        app.bm3d_params.volumetric = true;
        app.bm3d_params.volume_options.sigma = Some(f32::MAX);
        app.start_processing(Some(u64::MAX), false);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while app.processing_manager.is_processing() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(1));
            app.poll_processing();
        }
        assert_eq!(
            app.error,
            Some(
                crate::ErrorNotice::new(
                    "Processing failed.",
                    "Sigma is too large for the signal range. Reduce Sigma in Expert mode."
                )
                .with_details("normalized sigma must be finite and nonnegative")
            )
        );
    }

    enum Edit {
        Detail(f64),
        Sigma(Option<f32>),
    }

    fn check_detail_edit(text: &str, expected: f64, start: Start) {
        check_edit(text, Edit::Detail(expected), start);
    }

    fn check_edit(text: &str, edit: Edit, start: Start) {
        let data = Array3::from_shape_fn((8, 6, 7), |(z, y, x)| {
            ((31 * z + 23 * y + 11 * x) % 37) as f32
        });
        let mut app = crate::App::default();
        app.setup_volume(crate::Volume3D::from_input(data.clone()));
        app.bm3d_params.volumetric = true;
        app.bm3d_params.expert = true;
        app.bm3d_params.volume_options.detail = 0.4;
        app.bm3d_params.volume_options.sigma = Some(3.0);
        let mut expected = app.bm3d_params.volume_options;
        let (role, name) = match edit {
            Edit::Detail(value) => {
                expected.detail = value;
                (Role::Slider, "Detail")
            }
            Edit::Sigma(value) => {
                expected.sigma = value.or(expected.sigma);
                (Role::CheckBox, "Sigma")
            }
        };
        edit_parameter(&mut app, role, name, text, &start);
        if expected.sigma == Some(f32::MAX) {
            edit_parameter(&mut app, role, name, "", &Start::Enter);
        }
        assert_eq!(app.bm3d_params.volume_options, expected, "{text} {start:?}");
        let error = app.bm3d_params.validation_error(app.volume.as_ref());
        if matches!(edit, Edit::Sigma(None)) && !matches!(start, Start::SwitchMethod) {
            assert!(error.unwrap().contains("Sigma"));
            assert_eq!(
                app.processing_manager.state(),
                &crate::ProcessingState::Idle
            );
            return;
        }
        assert!(error.is_none());
        if matches!(start, Start::Enter) {
            return;
        }
        let (config, adaptation) = expected.resolve();
        let reference =
            bm4d_denoise_with_adaptation(data.view(), &config, adaptation, None).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while app.processing_manager.is_processing() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(1));
            app.poll_processing();
        }
        let result = app.processed_volume.unwrap();
        assert!(
            result.raw_data() == reference,
            "edit {text}, start {start:?}"
        );
    }

    impl crate::App {
        pub(crate) fn test_region_after_sigma_edit(&mut self, text: &str) -> bool {
            self.bm3d_params.expert = true;
            let button = "Test region…";
            let tree = edit_parameter(
                self,
                Role::CheckBox,
                "Sigma",
                text,
                &Start::EnterThenClick(Role::Button, button),
            );
            !tree
                .nodes
                .iter()
                .find(|(_, n)| n.label() == Some(button))
                .unwrap()
                .1
                .is_disabled()
        }
    }

    fn edit_parameter(
        app: &mut crate::App,
        role: Role,
        name: &str,
        text: &str,
        start: &Start,
    ) -> accesskit::TreeUpdate {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut window = eframe::Frame::_new_kittest();
        let mut frame = |events| {
            let input = egui::RawInput {
                events,
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| app.ui(ui, &mut window));
            output.textures_delta.clear();
            output.platform_output.accesskit_update.unwrap()
        };
        let mut tree = frame(vec![]);
        let (label, _) = tree
            .nodes
            .iter()
            .find(|(_, n)| n.role() == role && n.label() == Some(name))
            .unwrap();
        let (editor, _) = tree
            .nodes
            .iter()
            .find(|(_, n)| n.role() == Role::SpinButton && n.labelled_by().contains(label))
            .unwrap();
        let action = move |target_node, action| {
            Event::AccessKitActionRequest(accesskit::ActionRequest {
                action,
                target_tree: tree.tree_id,
                target_node,
                data: None,
            })
        };
        frame(vec![action(*editor, accesskit::Action::Focus)]);
        let mut chars = text.chars();
        let last = matches!(start, Start::HideOnLastKey).then(|| chars.next_back().unwrap());
        for ch in chars {
            frame(vec![Event::Text(ch.to_string())]);
        }
        tree = frame(vec![]);
        let click = |tree: &accesskit::TreeUpdate, role, name: &str| {
            let (id, _) = tree
                .nodes
                .iter()
                .find(|(_, n)| {
                    n.role() == role && (n.label() == Some(name) || n.value() == Some(name))
                })
                .unwrap_or_else(|| panic!("Missing {role:?} {name}"));
            action(*id, accesskit::Action::Click)
        };
        if matches!(start, Start::HideExpert | Start::HideOnLastKey) {
            let mut events = Vec::new();
            if let Some(ch) = last {
                events.push(Event::Text(ch.to_string()));
            }
            events.push(click(&tree, Role::CheckBox, "Expert mode"));
            frame(events);
            tree = frame(vec![]);
            assert!(!tree.nodes.iter().any(|(_, n)| n.label() == Some("Detail")));
        } else if matches!(start, Start::SwitchMethod) {
            for (from, to) in [("BM4D", "Generic"), ("Generic", "BM4D")] {
                if !tree.nodes.iter().any(|(_, n)| n.role() == Role::ListBox) {
                    frame(vec![click(&tree, Role::ComboBox, from)]);
                    tree = frame(vec![]);
                }
                frame(vec![click(&tree, Role::Button, to)]);
                tree = frame(vec![]);
                assert!(
                    tree.nodes
                        .iter()
                        .any(|(_, n)| n.role() == Role::ComboBox && n.value() == Some(to))
                );
            }
        }
        let process = if matches!(
            start,
            Start::Shortcut | Start::Enter | Start::EnterThenClick(..)
        ) {
            Event::Key {
                key: egui::Key::Enter,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: if matches!(start, Start::Shortcut) {
                    egui::Modifiers::COMMAND
                } else {
                    egui::Modifiers::NONE
                },
            }
        } else {
            click(&tree, Role::Button, "Process")
        };
        frame(vec![process]);
        tree = frame(vec![]);
        if let Start::EnterThenClick(role, name) = start {
            frame(vec![click(&tree, *role, name)]);
            frame(vec![]);
        }
        tree
    }

    #[test]
    fn rounded_integer_checkbox_sets_the_option_and_survives_manual_sigma() {
        let mut app = crate::App::default();
        app.setup_volume(crate::Volume3D::from_input(Array3::zeros((5, 5, 5))));
        app.bm3d_params.volumetric = true;
        app.bm3d_params.expert = true;
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut window = eframe::Frame::_new_kittest();
        let mut frame = |app: &mut crate::App, events| {
            let input = egui::RawInput {
                events,
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| app.ui(ui, &mut window));
            output.textures_delta.clear();
            output.platform_output.accesskit_update.unwrap()
        };
        let tree = frame(&mut app, vec![]);
        let (id, _) = tree
            .nodes
            .iter()
            .find(|(_, n)| n.role() == Role::CheckBox && n.label() == Some("Rounded integer data"))
            .unwrap();
        let click = Event::AccessKitActionRequest(accesskit::ActionRequest {
            action: accesskit::Action::Click,
            target_tree: tree.tree_id,
            target_node: *id,
            data: None,
        });
        frame(&mut app, vec![click]);
        assert!(app.bm3d_params.volume_options.rounded_integers);
        app.bm3d_params.volume_options.sigma = Some(3.0);
        frame(&mut app, vec![]);
        assert!(app.bm3d_params.volume_options.rounded_integers);
    }

    #[test]
    fn menus_follow_stage_constraints() {
        assert_eq!(cube_choices([8; 3]), [1, 2, 4, 8]);
        assert_eq!(cube_choices([8, 5, 9]), [1, 2, 4]);
        assert_eq!(search_choices(), (1..=51).step_by(2).collect::<Vec<_>>());
        for profile in [Bm4dProfile::Normal, Bm4dProfile::Modified] {
            let mut options = Bm4dOptions {
                profile,
                ..Default::default()
            };
            assert!(validate(options, [8; 3]).is_ok());
            assert_eq!(step_choices(options), [1, 2, 3, 4]);
            options.cube_size = Some(2);
            assert_eq!(step_choices(options), [1, 2]);
            assert!(validate(options, [8; 3]).unwrap_err().contains("Step"));
            options.step_size = Some(2);
            assert!(validate(options, [8; 3]).is_ok());
            options.search_window = Some(10);
            assert!(validate(options, [8; 3]).is_err());
        }
    }
}
