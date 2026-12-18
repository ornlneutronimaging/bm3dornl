#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct Bounds {
    pub start: [usize; 3],
    pub end: [usize; 3],
}

impl Bounds {
    pub fn center(shape: [usize; 3]) -> Self {
        let size = shape.map(|n| n.div_ceil(2).min(96));
        let start = std::array::from_fn(|i| (shape[i] - size[i]) / 2);
        Self {
            start,
            end: std::array::from_fn(|i| start[i] + size[i]),
        }
    }

    pub fn fits(self, shape: [usize; 3]) -> bool {
        (0..3).all(|i| self.start[i] < self.end[i] && self.end[i] <= shape[i])
    }

    pub fn size(self) -> [usize; 3] {
        std::array::from_fn(|i| self.end[i] - self.start[i])
    }

    pub fn padded(self, margin: [usize; 3], shape: [usize; 3]) -> Self {
        Self {
            start: std::array::from_fn(|i| self.start[i].saturating_sub(margin[i])),
            end: std::array::from_fn(|i| self.end[i].saturating_add(margin[i]).min(shape[i])),
        }
    }

    pub fn relative_to(self, outer: Self) -> Self {
        Self {
            start: std::array::from_fn(|i| self.start[i] - outer.start[i]),
            end: std::array::from_fn(|i| self.end[i] - outer.start[i]),
        }
    }
}
