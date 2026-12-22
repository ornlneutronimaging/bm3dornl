use eframe::egui;
use std::cell::Cell;
use std::ops::RangeInclusive;

/// Smallest positive float32.
pub(super) const SMALLEST: f32 = f32::from_bits(1);

/// Whether `text` is a nonzero decimal number that becomes 0 on the way through f64 to f32.
pub(crate) fn rounds_to_zero(text: &str) -> bool {
    let mantissa = text.split(['e', 'E']).next().unwrap_or_default();
    text.parse::<f64>().is_ok_and(|v| v as f32 == 0.0)
        && mantissa.bytes().any(|b| matches!(b, b'1'..=b'9'))
}

/// Narrow `value` if it is 0, which selects the estimate, or in `positive`.
fn accept(value: f64, positive: &RangeInclusive<f32>) -> Option<f32> {
    if value == 0.0 {
        return Some(0.0);
    }
    Some(value as f32).filter(|v| positive.contains(v))
}

fn parse(text: &str, positive: &RangeInclusive<f32>) -> Option<f32> {
    let text = text.replace(char::is_whitespace, "").replace('−', "-");
    if rounds_to_zero(&text) {
        return None;
    }
    accept(text.parse::<f32>().ok()?.into(), positive)
}

/// Edit `sigma`, which may be 0 or a value in `positive`.
///
/// A rejected entry keeps the value and sets `invalid`, unless it repeats the
/// value. The response is marked as changed after every accepted entry.
pub(super) fn editor(
    ui: &mut egui::Ui,
    sigma: &mut f32,
    positive: RangeInclusive<f32>,
    speed: f64,
    invalid: &mut bool,
) -> egui::Response {
    let rejected = Cell::new(None);
    let current = *sigma;
    let mut response = ui.add(
        egui::DragValue::from_get_set(|value| {
            if let Some(value) = value {
                let accepted = accept(value, &positive);
                rejected.set(Some(accepted.is_none()));
                *sigma = accepted.unwrap_or(*sigma);
            }
            f64::from(*sigma)
        })
        .range(0.0..=*positive.end())
        .clamp_existing_to_range(false)
        .speed(speed)
        .update_while_editing(false)
        .custom_formatter(|v, _| format!("{:?}", v as f32))
        .custom_parser(|text| {
            let parsed = parse(text, &positive);
            let unchanged = text.trim().parse() == Ok(current) && !rounds_to_zero(text.trim());
            if parsed.is_some() || !unchanged {
                rejected.set(Some(parsed.is_none()));
            }
            parsed.map(f64::from)
        }),
    );
    match rejected.get() {
        // A drag through values that round to the estimate is not an entry.
        Some(true) if response.dragged() => (),
        Some(error) => {
            *invalid = error;
            if !error {
                response.mark_changed();
            }
        }
        None if response.gained_focus() => *invalid = false,
        None => (),
    }
    response
}

#[cfg(test)]
mod tests {
    use crate::{App, Volume3D, ui::SigmaUnits};
    use bm3d_core::RingRemovalMode;
    use eframe::App as _;
    use eframe::egui::{self, Event, Role, accesskit};
    use ndarray::Array3;

    struct Screen {
        app: App,
        ctx: egui::Context,
        window: eframe::Frame,
    }

    fn volume(range: f32) -> Volume3D {
        Volume3D::from_input(Array3::from_shape_fn((12, 3, 12), |(z, _, x)| {
            range * ((31 * z + 11 * x) % 144) as f32 / 143.0
        }))
    }

    impl Screen {
        fn new(mode: RingRemovalMode, units: SigmaUnits) -> Self {
            let mut app = App::default();
            app.setup_volume(volume(60000.0));
            app.bm3d_params.mode = mode;
            app.bm3d_params.auto_sigma = false;
            app.bm3d_params.sigma_units = units;
            app.bm3d_params.sigma_data = Some(250.0);
            app.bm3d_params.sigma_random = 0.02;
            let ctx = egui::Context::default();
            ctx.enable_accesskit();
            Self {
                app,
                ctx,
                window: eframe::Frame::_new_kittest(),
            }
        }

        fn frame(&mut self, events: Vec<Event>) -> accesskit::TreeUpdate {
            let input = egui::RawInput {
                events,
                ..Default::default()
            };
            let mut output = self
                .ctx
                .run_ui(input, |ui| self.app.ui(ui, &mut self.window));
            output.textures_delta.clear();
            output.platform_output.accesskit_update.unwrap()
        }

        fn act(&mut self, target_node: accesskit::NodeId, action: accesskit::Action) {
            let target_tree = self.frame(vec![]).tree_id;
            self.frame(vec![Event::AccessKitActionRequest(
                accesskit::ActionRequest {
                    action,
                    target_tree,
                    target_node,
                    data: None,
                },
            )]);
        }

        fn click(&mut self, role: Role, name: &str) {
            let tree = self.frame(vec![]);
            let (id, _) = tree
                .nodes
                .iter()
                .find(|(_, n)| {
                    n.role() == role && (n.label() == Some(name) || n.value() == Some(name))
                })
                .unwrap_or_else(|| panic!("Missing {role:?} {name}"));
            self.act(*id, accesskit::Action::Click);
        }

        fn choose(&mut self, from: &str, to: &str) {
            // An accessibility click leaves the previous menu open.
            let tree = self.frame(vec![]);
            let open =
                |(_, n): &(_, accesskit::Node)| n.role() == Role::Button && n.label() == Some(to);
            if !tree.nodes.iter().any(open) {
                self.click(Role::ComboBox, from);
            }
            self.click(Role::Button, to);
            self.frame(vec![]);
            self.frame(vec![]);
        }

        fn sigma_editor(&mut self) -> accesskit::NodeId {
            let tree = self.frame(vec![]);
            let is_label = |n: &accesskit::Node| {
                [n.label(), n.value()]
                    .into_iter()
                    .flatten()
                    .any(|name| name.starts_with("Sigma ("))
            };
            let (label, _) = tree.nodes.iter().find(|(_, n)| is_label(n)).unwrap();
            let (editor, _) = tree
                .nodes
                .iter()
                .find(|(_, n)| n.role() == Role::SpinButton && n.labelled_by().contains(label))
                .unwrap();
            *editor
        }

        fn type_sigma(&mut self, text: &str) {
            let editor = self.sigma_editor();
            self.act(editor, accesskit::Action::Focus);
            for ch in text.chars() {
                self.frame(vec![Event::Text(ch.to_string())]);
            }
            assert!(self.ctx.text_edit_focused());
        }

        fn enter(&mut self, modifiers: egui::Modifiers) {
            self.frame(vec![Event::Key {
                key: egui::Key::Enter,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers,
            }]);
            self.frame(vec![]);
        }

        fn values(&self) -> (f32, f32) {
            let p = &self.app.bm3d_params;
            (p.sigma_data.unwrap_or(0.0), p.sigma_random)
        }

        fn error(&self) -> Option<String> {
            self.app
                .bm3d_params
                .validation_error(self.app.volume.as_ref())
        }
    }

    #[test]
    fn typed_sigma_is_kept_or_rejected_without_a_jump() {
        use RingRemovalMode::{Generic, MultiscaleStreak, Streak};
        let data_limit = "from 0 to 30000 (half the volume range";
        for (mode, units, text, expected) in [
            (Generic, SigmaUnits::Data, "3000", Ok(3000.0)),
            (Streak, SigmaUnits::Data, "3e3", Ok(3000.0)),
            (Generic, SigmaUnits::Data, "3 000", Ok(3000.0)),
            (Generic, SigmaUnits::Data, "30000", Ok(30000.0)),
            (Generic, SigmaUnits::Data, "0", Ok(0.0)),
            (Generic, SigmaUnits::Data, "30001", Err(data_limit)),
            (Generic, SigmaUnits::Data, "-1", Err(data_limit)),
            (Streak, SigmaUnits::Data, "nan", Err(data_limit)),
            (Generic, SigmaUnits::Data, "inf", Err(data_limit)),
            (Generic, SigmaUnits::Data, "1e90", Err(data_limit)),
            (Generic, SigmaUnits::Data, "1e-90", Err(data_limit)),
            (Generic, SigmaUnits::Data, "3,000", Err(data_limit)),
            (Generic, SigmaUnits::Fraction, "0.5", Ok(0.5)),
            (
                Generic,
                SigmaUnits::Fraction,
                "3000",
                Err("up to 0.5, or choose Data units"),
            ),
            (Streak, SigmaUnits::Fraction, "-0.1", Err("up to 0.5")),
            (MultiscaleStreak, SigmaUnits::Data, "0.1", Ok(0.1)),
            (
                MultiscaleStreak,
                SigmaUnits::Data,
                "0.6",
                Err("above 1e-6 up to 0.5."),
            ),
        ] {
            let mut screen = Screen::new(mode, units);
            screen.type_sigma(text);
            screen.enter(egui::Modifiers::NONE);
            let mut values = (250.0, 0.02);
            if let Ok(value) = expected {
                if units == SigmaUnits::Data && mode != MultiscaleStreak {
                    values.0 = value;
                } else {
                    values.1 = value;
                }
            }
            assert_eq!(screen.values(), values, "{mode:?} {units:?} {text}");
            let error = screen.error();
            let Err(step) = expected else {
                assert_eq!(error, None, "{text}");
                continue;
            };
            let error = error.unwrap();
            assert!(error.starts_with("Sigma unchanged."), "{error}");
            assert!(error.contains(step), "{error}");
            let tree = screen.frame(vec![]);
            for button in ["Process", "Test region…"] {
                assert!(
                    tree.nodes
                        .iter()
                        .any(|(_, n)| n.label() == Some(button) && n.is_disabled())
                );
            }
            screen.app.start_processing(None, true);
            assert!(!screen.app.processing_manager.is_processing());
            screen.app.open_region();
            assert!(screen.app.region.is_none());
            screen.app.save_parameters();
            assert!(screen.app.settings_job.is_none());
            assert!(screen.app.error.take().is_some());
            screen.click(Role::CheckBox, "Auto");
            assert_eq!(screen.error(), None);
        }
    }

    #[test]
    fn switching_units_or_method_commits_text_to_the_field_it_was_typed_in() {
        use RingRemovalMode::{Generic, MultiscaleStreak};
        let mut screen = Screen::new(Generic, SigmaUnits::Data);
        screen.type_sigma("0.3");
        screen.choose("Data units", "Fraction of slice range");
        assert_eq!(screen.values(), (0.3, 0.02));
        assert_eq!(screen.app.bm3d_params.sigma_units, SigmaUnits::Fraction);
        screen.type_sigma("0.1");
        screen.choose("Fraction", "Data units");
        assert_eq!(screen.values(), (0.3, 0.1));
        screen.type_sigma("0.4");
        screen.choose("Generic", "Multiscale Streak");
        assert_eq!(screen.values(), (0.4, 0.1));
        assert_eq!(screen.app.bm3d_params.mode, MultiscaleStreak);
        screen.type_sigma("0.2");
        screen.choose("Multiscale Streak", "BM4D");
        assert_eq!(screen.values(), (0.4, 0.2));
        assert!(screen.app.bm3d_params.volumetric);
        screen.choose("BM4D", "Generic");
        screen.type_sigma("-1");
        screen.choose("Data units", "Fraction of slice range");
        assert_eq!(screen.values(), (0.4, 0.2));
        assert_eq!(screen.error(), None);
        assert_eq!(screen.app.bm3d_params.data_sigma(), None);
    }

    #[test]
    fn process_uses_the_last_keystroke_in_data_units() {
        let mut screen = Screen::new(RingRemovalMode::Generic, SigmaUnits::Data);
        screen.type_sigma("3000");
        screen.enter(egui::Modifiers::COMMAND);
        let start = std::time::Instant::now();
        while screen.app.processed_volume.is_none() {
            assert!(start.elapsed().as_secs() < 10);
            screen.app.poll_processing();
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let input = screen.app.volume.as_ref().unwrap();
        let config = bm3d_core::Bm3dConfig {
            sigma_random: 0.05,
            ..screen.app.bm3d_params.to_config()
        };
        let slice = ndarray::s![.., 1, ..];
        let expected = bm3d_core::bm3d_ring_artifact_removal(
            input.raw_data().slice(slice).to_owned().view(),
            RingRemovalMode::Generic,
            &config,
        )
        .unwrap();
        let result = screen.app.processed_volume.as_ref().unwrap();
        assert_eq!(result.raw_data().slice(slice), expected);
    }

    #[test]
    fn a_new_dataset_keeps_the_value_and_blocks_an_impossible_one() {
        let mut screen = Screen::new(RingRemovalMode::Generic, SigmaUnits::Data);
        screen.app.bm3d_params.sigma_data = Some(3000.0);
        assert_eq!(screen.error(), None);
        screen.app.setup_volume(volume(1.0));
        screen.frame(vec![]);
        assert_eq!(screen.values().0, 3000.0);
        let error = screen.error().unwrap();
        assert!(error.contains("too large for this data"), "{error}");
        assert!(error.contains("from 0 to 0.5 (half"), "{error}");
        screen.app.start_processing(None, true);
        assert!(!screen.app.processing_manager.is_processing());
        screen.app.open_region();
        assert!(screen.app.region.is_none());
        screen.app.setup_volume(volume(0.0));
        assert_eq!(screen.error(), None);
        screen.app.setup_volume(volume(60000.0));
        screen.frame(vec![]);
        assert_eq!(screen.values().0, 3000.0);
        assert_eq!(screen.error(), None);
    }

    impl Screen {
        fn load(&mut self, text: &str) {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("settings.toml");
            std::fs::write(&path, text).unwrap();
            let settings = crate::settings::Settings::read(&path).unwrap();
            self.app.install_settings(settings).unwrap();
        }

        fn saved(&self) -> String {
            let p = &self.app.bm3d_params;
            crate::settings::Settings::capture(p, self.app.detector, None)
                .encode()
                .unwrap()
        }

        fn fresh(mode: RingRemovalMode) -> Self {
            let mut screen = Self::new(mode, SigmaUnits::Data);
            screen.app.bm3d_params = Default::default();
            screen.app.bm3d_params.mode = mode;
            screen
        }

        fn enter_sigma(&mut self, text: &str) {
            self.type_sigma(text);
            self.enter(egui::Modifiers::NONE);
        }
    }

    #[test]
    fn a_saved_zero_keeps_its_unit_for_the_next_edit() {
        use RingRemovalMode::{Generic, MultiscaleStreak};
        // Data units stay selected through a file saved with Auto on.
        for mode in [Generic, RingRemovalMode::Streak] {
            for sigma_random in [0.0, 0.05] {
                let mut screen = Screen::fresh(mode);
                screen.app.bm3d_params.sigma_random = sigma_random;
                let text = screen.saved();
                assert!(text.contains("sigma_data = 0.0"), "{text}");
                screen.load(&text);
                assert!(screen.app.bm3d_params.auto_sigma);
                screen.click(Role::CheckBox, "Auto");
                screen.enter_sigma("3000");
                assert_eq!(screen.app.bm3d_params.data_sigma(), Some(3000.0));
                assert_eq!(screen.values(), (3000.0, sigma_random));
            }
        }
        // So does the fraction.
        let mut screen = Screen::fresh(Generic);
        screen.click(Role::CheckBox, "Auto");
        screen.choose("Data units", "Fraction of slice range");
        screen.click(Role::CheckBox, "Auto");
        let text = screen.saved();
        assert!(!text.contains("sigma_data"), "{text}");
        screen.load(&text);
        assert!(screen.app.bm3d_params.auto_sigma);
        screen.click(Role::CheckBox, "Auto");
        screen.enter_sigma("0.05");
        let p = &screen.app.bm3d_params;
        assert_eq!((p.data_sigma(), p.to_config().sigma_random), (None, 0.05));
        // A BM4D session leaves the unused plane default out.
        let mut screen = Screen::fresh(Generic);
        screen.app.bm3d_params.volumetric = true;
        assert!(!screen.saved().contains("sigma_data"));

        // A typed data zero.
        let mut screen = Screen::fresh(Generic);
        screen.click(Role::CheckBox, "Auto");
        screen.enter_sigma("0");
        let text = screen.saved();
        screen.load(&text);
        assert_eq!(screen.app.bm3d_params.data_sigma(), None);
        screen.enter_sigma("250");
        assert_eq!(screen.app.bm3d_params.data_sigma(), Some(250.0));

        // A fraction zero.
        let mut screen = Screen::fresh(Generic);
        screen.click(Role::CheckBox, "Auto");
        screen.choose("Data units", "Fraction of slice range");
        let text = screen.saved();
        assert!(!text.contains("sigma_data"));
        screen.load(&text);
        screen.enter_sigma("0.05");
        let p = &screen.app.bm3d_params;
        assert_eq!((p.data_sigma(), p.to_config().sigma_random), (None, 0.05));

        // A log sigma leaves the untouched data value out of the file.
        let mut screen = Screen::fresh(MultiscaleStreak);
        screen.click(Role::CheckBox, "Auto");
        screen.enter_sigma("0.1");
        assert!(!screen.saved().contains("sigma_data"));
        // With Generic selected the data zero is active, and must survive.
        screen.choose("Multiscale Streak", "Generic");
        let before = screen.app.bm3d_params.to_config().sigma_random;
        let text = screen.saved();
        screen.load(&text);
        assert_eq!(before, 0.0);
        assert_eq!(screen.app.bm3d_params.to_config().sigma_random, before);
        assert_eq!(screen.app.bm3d_params.sigma_units, SigmaUnits::Data);
    }

    #[test]
    fn the_suggested_limit_is_accepted() {
        for range in [0.00392, 1.0, 0.7, 60000.0, 65535.0, 3e-7, 1.2345e9] {
            let mut screen = Screen::new(RingRemovalMode::Generic, SigmaUnits::Data);
            screen.app.bm3d_params.sigma_data = Some(0.0);
            screen.app.setup_volume(volume(range));
            screen.enter_sigma("1e30");
            let error = screen.error().unwrap();
            let limit = error.split("from 0 to ").nth(1).unwrap();
            let limit = limit.split(" (").next().unwrap().to_owned();
            screen.enter_sigma(&limit);
            assert_eq!(screen.error(), None, "{range}: {limit}");
            assert_eq!(screen.values().0, limit.parse::<f32>().unwrap());
            let span = screen.app.volume.as_ref().unwrap().intensity_span();
            assert_eq!(screen.values().0, (span.unwrap() / 2.0) as f32);
        }
    }

    #[test]
    fn a_nonzero_entry_never_selects_the_estimate() {
        use RingRemovalMode::{Generic, MultiscaleStreak, Streak};
        for (mode, units) in [
            (Generic, SigmaUnits::Fraction),
            (Streak, SigmaUnits::Fraction),
            (MultiscaleStreak, SigmaUnits::Data),
        ] {
            for text in ["1e-6", "1e-7", "1e-90"] {
                let mut screen = Screen::new(mode, units);
                screen.enter_sigma(text);
                assert_eq!(screen.values(), (250.0, 0.02), "{mode:?} {text}");
                assert!(screen.error().unwrap().contains("above 1e-6"));
            }
            for text in ["0", "1.1e-6"] {
                let mut screen = Screen::new(mode, units);
                screen.enter_sigma(text);
                assert_eq!(screen.values(), (250.0, text.parse().unwrap()));
                assert_eq!(screen.error(), None);
            }
        }
        for (units, value) in [
            (SigmaUnits::Data, 1e-90),
            (SigmaUnits::Data, f64::NAN),
            (SigmaUnits::Data, 30001.0),
            (SigmaUnits::Fraction, 1e-90),
            (SigmaUnits::Fraction, 1e-7),
            (SigmaUnits::Fraction, 3000.0),
        ] {
            let mut screen = Screen::new(Generic, units);
            let id = screen.sigma_editor();
            let target_tree = screen.frame(vec![]).tree_id;
            screen.frame(vec![Event::AccessKitActionRequest(
                accesskit::ActionRequest {
                    action: accesskit::Action::SetValue,
                    target_tree,
                    target_node: id,
                    data: Some(accesskit::ActionData::NumericValue(value)),
                },
            )]);
            assert_eq!(screen.values(), (250.0, 0.02), "{units:?} {value}");
            assert!(screen.error().is_some(), "{units:?} {value}");
            screen.act(id, accesskit::Action::Increment);
            let (data, fraction) = screen.values();
            assert!(data > 250.0 || fraction > 0.02);
            assert_eq!(screen.error(), None);
        }
    }

    #[test]
    fn leaving_an_unchanged_value_does_not_block() {
        let mut screen = Screen::new(RingRemovalMode::Generic, SigmaUnits::Fraction);
        screen.app.bm3d_params.sigma_random = 1e-7;
        for retype in [false, true] {
            let editor = screen.sigma_editor();
            screen.act(editor, accesskit::Action::Focus);
            assert!(screen.ctx.text_edit_focused());
            if retype {
                screen.enter_sigma("1e-7");
            } else {
                screen.enter(egui::Modifiers::NONE);
            }
            assert_eq!(screen.values().1, 1e-7);
            assert_eq!(screen.error(), None);
        }
        let tree = screen.frame(vec![]);
        for button in ["Process", "Save settings…"] {
            let (_, node) = tree
                .nodes
                .iter()
                .find(|(_, n)| n.label() == Some(button))
                .unwrap();
            assert!(!node.is_disabled(), "{button}");
        }
        screen.enter_sigma("2e-7");
        assert!(screen.error().is_some());
        // A value above the limit of a new dataset is kept, not clamped.
        let mut screen = Screen::new(RingRemovalMode::Generic, SigmaUnits::Data);
        screen.app.setup_volume(volume(1.0));
        screen.enter_sigma("250");
        assert_eq!(screen.values().0, 250.0);
        assert!(screen.error().unwrap().contains("too large for this data"));
    }

    #[test]
    fn a_vanishing_entry_over_a_stored_zero_blocks_until_corrected() {
        use RingRemovalMode::{Generic, MultiscaleStreak, Streak};
        for (mode, units) in [
            (Generic, SigmaUnits::Data),
            (Streak, SigmaUnits::Data),
            (Generic, SigmaUnits::Fraction),
            (MultiscaleStreak, SigmaUnits::Data),
        ] {
            for text in ["1e-90", "-1e-90", "1e-999"] {
                let mut screen = Screen::new(mode, units);
                screen.app.bm3d_params.sigma_data = Some(0.0);
                screen.app.bm3d_params.sigma_random = 0.0;
                screen.enter_sigma(text);
                assert_eq!(screen.values(), (0.0, 0.0));
                assert!(screen.error().is_some(), "{mode:?} {units:?} {text}");
                let blocked = |screen: &mut Screen, name| {
                    let tree = screen.frame(vec![]);
                    let (_, node) = tree
                        .nodes
                        .iter()
                        .find(|(_, n)| n.label() == Some(name))
                        .unwrap();
                    node.is_disabled()
                };
                assert!(blocked(&mut screen, "Process"));
                assert!(blocked(&mut screen, "Test region…"));
                screen.app.start_processing(None, true);
                assert!(!screen.app.processing_manager.is_processing());
                screen.app.open_region();
                assert!(screen.app.region.is_none());
                screen.app.save_parameters();
                assert!(screen.app.settings_job.is_none());
                assert!(screen.app.error.take().is_some());

                screen.enter_sigma("0");
                assert_eq!(screen.values(), (0.0, 0.0));
                assert_eq!(screen.error(), None);
                assert!(!blocked(&mut screen, "Process"));
                assert!(!blocked(&mut screen, "Test region…"));
            }
        }
    }

    #[test]
    fn a_range_beyond_float32_is_shown_as_a_number() {
        let mut screen = Screen::new(RingRemovalMode::Generic, SigmaUnits::Data);
        for (values, expected) in [
            ([-2e38, 2e38], "Volume range 4e38"),
            ([0.0, 0.00392], "Volume range 0.00392"),
            ([0.0, 65535.0], "Volume range 65535"),
        ] {
            let data = Array3::from_shape_fn((8, 2, 8), |(z, _, _)| values[z % 2]);
            screen.app.setup_volume(Volume3D::from_input(data));
            let tree = screen.frame(vec![]);
            let shown = tree.nodes.iter().any(|(_, n)| n.value() == Some(expected));
            assert!(shown, "{expected}");
        }
    }
}
