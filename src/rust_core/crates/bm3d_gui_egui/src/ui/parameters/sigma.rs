use eframe::egui;

/// Read a finite sigma from 0 to `limit`.
pub(super) fn parse(text: &str, limit: f32) -> Option<f64> {
    let text = text.replace(char::is_whitespace, "").replace('−', "-");
    let value = text.parse::<f32>().ok()?;
    if !(0.0..=limit).contains(&value) {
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

/// Edit `sigma`, keeping its value and setting `invalid` when an entry is rejected.
pub(super) fn editor(
    ui: &mut egui::Ui,
    sigma: &mut f32,
    limit: f32,
    speed: f64,
    invalid: &mut bool,
) -> egui::Response {
    let previous = *sigma;
    let rejected = std::cell::Cell::new(None);
    let response = ui.add(
        egui::DragValue::new(sigma)
            .range(0.0..=limit)
            .clamp_existing_to_range(false)
            .speed(speed)
            .update_while_editing(false)
            .custom_formatter(|v, _| format!("{:?}", v as f32))
            .custom_parser(|text| {
                let parsed = parse(text, limit);
                rejected.set(Some(parsed.is_none()));
                parsed
            }),
    );
    // Assistive tools can set a number without the parser.
    if *sigma != previous && !(0.0..=limit).contains(sigma) {
        *sigma = previous;
        rejected.set(Some(true));
    }
    if let Some(error) = rejected.get() {
        *invalid = error;
    } else if response.changed() || response.gained_focus() {
        *invalid = false;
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
            app.bm3d_params.sigma_data = 250.0;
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

        fn type_sigma(&mut self, text: &str) {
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
            self.act(*editor, accesskit::Action::Focus);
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
            (p.sigma_data, p.sigma_random)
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
                Err("0 to 0.5, or choose Data units"),
            ),
            (Streak, SigmaUnits::Fraction, "-0.1", Err("0 to 0.5")),
            (MultiscaleStreak, SigmaUnits::Data, "0.1", Ok(0.1)),
            (
                MultiscaleStreak,
                SigmaUnits::Data,
                "0.6",
                Err("0 to 0.5, or check Auto"),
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
        screen.app.bm3d_params.sigma_data = 3000.0;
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
}
