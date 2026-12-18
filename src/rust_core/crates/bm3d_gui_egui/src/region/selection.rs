use super::{Bounds, projections::AXES};
use eframe::egui::{self, Pos2, Rect, TextureHandle, Ui};

#[derive(Default)]
pub(super) struct Selection {
    anchor: Option<(usize, [usize; 2])>,
    stationary: Option<Pos2>,
    resize: [bool; 2],
    offset: egui::Vec2,
}

impl Selection {
    fn first(bounds: &mut Bounds, axis: usize, first: usize) {
        bounds.start[axis] = first - 1;
        bounds.end[axis] = bounds.end[axis].max(first);
    }

    fn drag(&mut self, bounds: &mut Bounds, axis: usize, start: [usize; 2], end: [usize; 2]) {
        for (i, a) in AXES[axis].into_iter().enumerate() {
            if self.resize.contains(&true) && !self.resize[i] {
                continue;
            }
            bounds.start[a] = start[i].min(end[i]);
            bounds.end[a] = start[i].max(end[i]) + 1;
        }
    }

    fn image(
        &mut self,
        ui: &mut Ui,
        axis: usize,
        texture: &TextureHandle,
        bounds: &mut Bounds,
        shape: [usize; 3],
        height: f32,
    ) -> Rect {
        let [x, y] = AXES[axis];
        ui.strong(format!("Along D{axis}"));
        ui.small(format!("Horizontal D{x} · Vertical D{y}"));
        let available = egui::vec2(ui.available_width(), height);
        let (outer, response) =
            ui.allocate_exact_size(available, egui::Sense::CLICK | egui::Sense::DRAG);
        let size = egui::vec2(shape[x] as f32, shape[y] as f32);
        let rect = Rect::from_center_size(
            outer.center(),
            size * (available.x / size.x).min(available.y / size.y),
        );
        let painter = ui.painter();
        painter.image(
            texture.id(),
            rect,
            Rect::from_min_max(Pos2::ZERO, egui::pos2(1., 1.)),
            egui::Color32::WHITE,
        );
        let to_index = |point: Pos2| {
            let f = (point - rect.min) / rect.size();
            [
                ((f.x * size.x) as usize).min(shape[x] - 1),
                ((f.y * size.y) as usize).min(shape[y] - 1),
            ]
        };
        let corner = |v: [usize; 3]| {
            rect.min + rect.size() * egui::vec2(v[x] as f32 / size.x, v[y] as f32 / size.y)
        };
        if response.drag_started()
            && let Some(p) = ui.input(|i| i.pointer.press_origin())
            && rect.contains(p)
        {
            let selected = Rect::from_min_max(corner(bounds.start), corner(bounds.end));
            let mut anchor = to_index(p);
            self.resize = [false; 2];
            self.offset = egui::Vec2::ZERO;
            if selected.expand(5.).contains(p) {
                for (i, a) in [x, y].into_iter().enumerate() {
                    let near = (selected.min[i] - p[i]).abs();
                    let far = (selected.max[i] - p[i]).abs();
                    if near.min(far) <= 5. {
                        self.resize[i] = true;
                        let edge = if near < far {
                            bounds.start[a]
                        } else {
                            bounds.end[a] - 1
                        };
                        self.offset[i] =
                            rect.min[i] + (edge as f32 + 0.5) * rect.size()[i] / size[i] - p[i];
                        anchor[i] = if near < far {
                            bounds.end[a] - 1
                        } else {
                            bounds.start[a]
                        };
                    }
                }
            }
            self.anchor = Some((axis, anchor));
            self.stationary = Some(p);
        }
        if (response.dragged() || response.drag_stopped())
            && let Some((id, start)) = self.anchor
            && id == axis
            && let Some(p) = response.interact_pointer_pos()
            && self.stationary != Some(p)
        {
            self.stationary = None;
            self.drag(bounds, axis, start, to_index(p + self.offset));
        }
        if response.drag_stopped() {
            self.anchor = None;
        }
        response
            .accessible_name(format!(
                "Mean projection along D{axis}, horizontal D{x}, vertical D{y}"
            ))
            .on_hover_cursor(egui::CursorIcon::Crosshair)
            .on_hover_text("Drag a rectangle or resize it by its edges");
        let selected = Rect::from_min_max(corner(bounds.start), corner(bounds.end));
        for (width, color) in [
            (4., egui::Color32::BLACK),
            (2., egui::Color32::from_rgb(113, 226, 255)),
        ] {
            painter.rect_stroke(selected, 0., (width, color), egui::StrokeKind::Middle);
        }
        rect
    }

    pub(super) fn show(
        &mut self,
        ui: &mut Ui,
        textures: &[TextureHandle; 3],
        bounds: &mut Bounds,
        shape: [usize; 3],
    ) {
        let height = (ui.ctx().content_rect().height() * 0.32).clamp(100., 330.);
        if ui.available_width() >= 580. {
            ui.columns(3, |columns| {
                for (a, col) in columns.iter_mut().enumerate() {
                    self.image(col, a, &textures[a], bounds, shape, height);
                }
            });
        } else {
            for (a, texture) in textures.iter().enumerate() {
                self.image(ui, a, texture, bounds, shape, height.min(160.));
            }
        }
        ui.add_space(8.);
        ui.separator();
        ui.add_space(5.);
        ui.horizontal_wrapped(|ui| {
            for (axis, length) in shape.into_iter().enumerate() {
                ui.push_id(axis, |ui| {
                    ui.horizontal(|ui| {
                        ui.strong(format!("D{axis}"));
                        ui.label("First");
                        let mut first = bounds.start[axis] + 1;
                        ui.add(egui::DragValue::new(&mut first).range(1..=length))
                            .accessible_name(format!("D{axis} first slice"));
                        Self::first(bounds, axis, first);
                        ui.label("Last");
                        ui.add(egui::DragValue::new(&mut bounds.end[axis]).range(first..=length))
                            .accessible_name(format!("D{axis} last slice"));
                    });
                });
            }
        });
        ui.add_space(5.);
        ui.horizontal_wrapped(|ui| {
            if ui.button("Reset").clicked() {
                *bounds = Bounds::center(shape);
            }
            if ui.button("Whole volume").clicked() {
                *bounds = Bounds {
                    start: [0; 3],
                    end: shape,
                };
            }
            let [a, b, c] = bounds.size();
            ui.strong(format!("{a} × {b} × {c} voxels"));
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn click_preserves_box_and_dragging_retains_edge_offset() {
        let ctx = egui::Context::default();
        let image = ctx.load_texture(
            "projection",
            egui::ColorImage::from_gray([1, 1], &[0]),
            Default::default(),
        );
        let mut selection = Selection::default();
        let mut b = Bounds {
            start: [20; 3],
            end: [80; 3],
        };
        let mut time = 0.;
        let mut render = |b: &mut Bounds, events: Vec<egui::Event>| {
            time += if events.is_empty() { 1. } else { 0.02 };
            let mut rect = Rect::NOTHING;
            let raw = egui::RawInput {
                time: Some(time),
                events,
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(300., 300.))),
                ..Default::default()
            };
            ctx.run_ui(raw, |ui| {
                rect = selection.image(ui, 0, &image, b, [100; 3], 200.);
            })
            .textures_delta
            .clear();
            rect
        };
        let rect = render(&mut b, vec![]);
        let press = |pos, pressed| egui::Event::PointerButton {
            pos,
            pressed,
            button: egui::PointerButton::Primary,
            modifiers: Default::default(),
        };
        let center = rect.center();
        render(
            &mut b,
            vec![egui::Event::PointerMoved(center), press(center, true)],
        );
        render(&mut b, vec![press(center, false)]);
        assert_eq!(b.start, [20; 3]);
        assert_eq!(b.end, [80; 3]);
        render(&mut b, vec![press(center, true)]);
        render(&mut b, vec![]);
        render(&mut b, vec![press(center, false)]);
        assert_eq!(b.start, [20; 3]);
        assert_eq!(b.end, [80; 3]);
        let edge = egui::pos2(rect.left() + 44., center.y);
        let target = edge + egui::vec2(20., 0.);
        render(
            &mut b,
            vec![egui::Event::PointerMoved(edge), press(edge, true)],
        );
        render(&mut b, vec![egui::Event::PointerMoved(target)]);
        render(&mut b, vec![press(target, false)]);
        assert_eq!(b.start, [20, 20, 30]);
        assert_eq!(b.end, [80; 3]);
        Selection::first(&mut b, 2, 95);
        assert_eq!((b.start[2], b.end[2]), (94, 95));
    }

    #[test]
    fn crossing_a_projection_updates_only_its_two_axes() {
        let mut b = Bounds {
            start: [0; 3],
            end: [9; 3],
        };
        let mut selection = Selection::default();
        selection.drag(&mut b, 0, [7, 1], [2, 3]);
        assert_eq!(
            b,
            Bounds {
                start: [0, 1, 2],
                end: [9, 4, 8]
            }
        );
        selection.drag(&mut b, 1, [0, 6], [4, 2]);
        assert_eq!(
            b,
            Bounds {
                start: [2, 1, 0],
                end: [7, 4, 5]
            }
        );
        selection.resize = [true, false];
        selection.drag(&mut b, 2, [3, 4], [3, 4]);
        assert_eq!(
            b,
            Bounds {
                start: [2, 3, 0],
                end: [7, 4, 5]
            }
        );
        selection.resize = [false; 2];
        selection.drag(&mut b, 2, [3, 4], [3, 4]);
        assert_eq!(
            b,
            Bounds {
                start: [4, 3, 0],
                end: [5, 4, 5]
            }
        );
    }
}
