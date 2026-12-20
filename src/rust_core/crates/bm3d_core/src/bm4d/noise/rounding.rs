use ndarray::ArrayView3;

use crate::Bm3dFloat;

// A plateau level fills this many constant 4x4x4 cubes on the origin-aligned grid.
const MIN_ANCHOR_CUBES: u32 = 8;
const MIN_TRANSITION_LEVELS: usize = 16;
// Smallest plateau contrast of a crossing that measures width, in rounding steps.
const MIN_CONTRAST: i32 = 32;
const MIN_CROSSINGS: usize = 32;
// Supported transition width in voxels, as the SD of a Gaussian-blurred step.
const WIDTH_RANGE: (f64, f64) = (1.2, 1.8);
const MAX_ALTERNATING_SUM: i32 = 6;
// Bound on the variance per voxel of alternating sums; unit-step rounding gives 1/12.
const MAX_WINDOW_VARIANCE: f64 = 0.20;
const WINDOW: usize = 8;

struct Levels {
    dim: [usize; 3],
    data: Vec<u8>,
}

impl Levels {
    fn new<F: Bm3dFloat>(volume: ArrayView3<F>) -> Option<Self> {
        let level = |v: &F| {
            let v = v.to_f64()?;
            ((0.0..=255.0).contains(&v) && v.fract() == 0.0).then_some(v as u8)
        };
        if !volume.iter().all(|v| level(v).is_some()) {
            return None;
        }
        let (depth, rows, cols) = volume.dim();
        let mut data = Vec::with_capacity(volume.len());
        data.extend(volume.iter().filter_map(level));
        Some(Self {
            dim: [depth, rows, cols],
            data,
        })
    }

    fn at(&self, [z, y, x]: [usize; 3]) -> i32 {
        i32::from(self.data[(z * self.dim[1] + y) * self.dim[2] + x])
    }

    fn positions(&self) -> impl Iterator<Item = [usize; 3]> + '_ {
        let [depth, rows, cols] = self.dim;
        (0..depth).flat_map(move |z| (0..rows).flat_map(move |y| (0..cols).map(move |x| [z, y, x])))
    }

    /// In-bounds neighbors one step before and after `p` along `axis`.
    fn pair(&self, p: [usize; 3], axis: usize) -> Option<[i32; 2]> {
        if p[axis] == 0 || p[axis] + 1 == self.dim[axis] {
            return None;
        }
        let (mut before, mut after) = (p, p);
        before[axis] -= 1;
        after[axis] += 1;
        Some([self.at(before), self.at(after)])
    }

    /// Levels filling at least `MIN_ANCHOR_CUBES` constant cubes.
    fn anchors(&self) -> [bool; 256] {
        let mut cubes = [0_u32; 256];
        let [nz, ny, nx] = self.dim.map(|n| n / 4);
        for cz in 0..nz {
            for cy in 0..ny {
                for cx in 0..nx {
                    let first = self.at([4 * cz, 4 * cy, 4 * cx]);
                    let constant = (0..64).all(|i| {
                        self.at([4 * cz + i / 16, 4 * cy + i / 4 % 4, 4 * cx + i % 4]) == first
                    });
                    cubes[first as usize] += u32::from(constant);
                }
            }
        }
        cubes.map(|n| n >= MIN_ANCHOR_CUBES)
    }

    /// Smallest contrast over steepest step among monotone crossings between plateaus.
    fn sharpest_crossing(&self, anchor: &[bool; 256]) -> Option<f64> {
        let mut crossings = 0;
        let mut sharpest = f64::INFINITY;
        for axis in 0..3 {
            let [outer, inner] = [(axis + 1) % 3, (axis + 2) % 3];
            for a in 0..self.dim[outer] {
                for b in 0..self.dim[inner] {
                    let mut p = [0; 3];
                    p[outer] = a;
                    p[inner] = b;
                    // Plateau level behind the walk with the extreme steps since it.
                    let mut open: Option<(i32, i32, i32)> = None;
                    let mut last = 0;
                    for i in 0..self.dim[axis] {
                        p[axis] = i;
                        let level = self.at(p);
                        if let Some((_, fall, rise)) = &mut open {
                            *fall = (*fall).min(level - last);
                            *rise = (*rise).max(level - last);
                        }
                        if anchor[level as usize] {
                            if let Some((start, fall, rise)) = open {
                                let contrast = (level - start).abs();
                                if contrast >= MIN_CONTRAST && (fall >= 0 || rise <= 0) {
                                    crossings += 1;
                                    let step = rise.max(-fall);
                                    sharpest = sharpest.min(f64::from(contrast) / f64::from(step));
                                }
                            }
                            open = Some((level, i32::MAX, i32::MIN));
                        }
                        last = level;
                    }
                }
            }
        }
        (crossings >= MIN_CROSSINGS).then_some(sharpest)
    }

    /// Whether single voxels stand out from a plateau in both directions or from all neighbors.
    fn has_impulses(&self, anchor: &[bool; 256]) -> bool {
        let mut above = [false; 256];
        let mut below = [false; 256];
        for p in self.positions() {
            let level = self.at(p);
            let pairs = [0, 1, 2].map(|axis| self.pair(p, axis));
            let flat = pairs.map(|pair| pair.filter(|[a, b]| a == b).map(|[a, _]| a));
            if let [Some(a), Some(b), Some(c)] = flat
                && a == b
                && b == c
                && level != a
            {
                return true;
            }
            let base = match flat {
                [Some(a), Some(b), _] if a == b => a,
                [Some(a), _, Some(c)] if a == c => a,
                [_, Some(b), Some(c)] if b == c => b,
                _ => continue,
            };
            if anchor[base as usize] {
                above[base as usize] |= level > base;
                below[base as usize] |= level < base;
            }
        }
        above.iter().zip(&below).any(|(&a, &b)| a && b)
    }

    /// Third mixed difference over the 2x2x2 cube with its low corner at `p`.
    fn alternating_sum(&self, [z, y, x]: [usize; 3]) -> i32 {
        (0..8)
            .map(|i| {
                let level = self.at([z + (i >> 2), y + ((i >> 1) & 1), x + (i & 1)]);
                if i.count_ones() % 2 == 1 {
                    level
                } else {
                    -level
                }
            })
            .sum()
    }

    /// Whether alternating sums exceed rounding anywhere or on average in any window.
    fn has_fine_variation(&self) -> bool {
        let sums = self.dim.map(|n| n - 1);
        for z in 0..sums[0] {
            for y in 0..sums[1] {
                for x in 0..sums[2] {
                    if self.alternating_sum([z, y, x]).abs() > MAX_ALTERNATING_SUM {
                        return true;
                    }
                }
            }
        }
        // Stride-8 windows from the origin, then one flush with each far face.
        let starts = |n: usize| {
            (0..=n - WINDOW)
                .step_by(WINDOW)
                .chain((!n.is_multiple_of(WINDOW)).then_some(n - WINDOW))
        };
        let side = WINDOW - 1;
        for z0 in starts(self.dim[0]) {
            for y0 in starts(self.dim[1]) {
                for x0 in starts(self.dim[2]) {
                    let mut energy = 0_i64;
                    for z in z0..z0 + side {
                        for y in y0..y0 + side {
                            for x in x0..x0 + side {
                                energy += i64::from(self.alternating_sum([z, y, x]).pow(2));
                            }
                        }
                    }
                    // Each sum of eight independent errors has eight times their variance.
                    if energy as f64 / side.pow(3) as f64 / 8.0 > MAX_WINDOW_VARIANCE {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Voxels off the plateau levels together with their face neighbors.
    fn shell(&self, anchor: &[bool; 256]) -> usize {
        let off = |p| !anchor[self.at(p) as usize];
        self.positions()
            .filter(|&p| {
                off(p)
                    || (0..3).any(|axis| {
                        let (mut before, mut after) = (p, p);
                        before[axis] = p[axis].saturating_sub(1);
                        after[axis] = (p[axis] + 1).min(self.dim[axis] - 1);
                        off(before) || off(after)
                    })
            })
            .count()
    }
}

/// SD of unit-step rounding confined to blurred transitions between plateaus.
///
/// `None` unless the volume holds integers in [0, 255] with at least two plateau levels,
/// transitions 1.2 to 1.8 voxels wide and no fine variation beyond rounding.
pub(super) fn rounding_sigma<F: Bm3dFloat>(volume: ArrayView3<F>) -> Option<f64> {
    let (depth, rows, cols) = volume.dim();
    if depth.min(rows).min(cols) < WINDOW {
        return None;
    }
    let levels = Levels::new(volume)?;
    let anchor = levels.anchors();
    if anchor.iter().filter(|&&a| a).count() < 2 {
        return None;
    }
    let mut present = [false; 256];
    for &level in &levels.data {
        present[level as usize] = true;
    }
    let transition_levels = present.iter().zip(&anchor).filter(|&(&p, &a)| p && !a);
    if transition_levels.count() < MIN_TRANSITION_LEVELS {
        return None;
    }
    // A Gaussian step of contrast C and SD s has peak slope C / (sqrt(2 pi) s).
    let width = levels.sharpest_crossing(&anchor)? / std::f64::consts::TAU.sqrt();
    if !(WIDTH_RANGE.0..=WIDTH_RANGE.1).contains(&width)
        || levels.has_impulses(&anchor)
        || levels.has_fine_variation()
    {
        return None;
    }
    let shell = levels.shell(&anchor);
    Some((shell as f64 / levels.data.len() as f64 / 12.0).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bm4d::estimate_noise_sigma_3d;
    use ndarray::{Array3, s};
    use rand::{SeedableRng, rngs::StdRng};
    use rand_distr::{Distribution, StandardNormal};

    // Ball of level 200 in level 10 whose edge has the peak slope of a Gaussian step of SD `width`.
    fn ball(width: f64) -> Array3<f64> {
        let rate = 2.0 / (std::f64::consts::TAU.sqrt() * width);
        Array3::from_shape_fn((48, 48, 48), |(z, y, x)| {
            let r2: f64 = [z, y, x].iter().map(|&i| (i as f64 - 23.5).powi(2)).sum();
            10.0 + 95.0 * (1.0 + (rate * (16.0 - r2.sqrt())).tanh())
        })
    }

    fn rounded(width: f64) -> Array3<f64> {
        ball(width).mapv(f64::round)
    }

    // Gaussian noise of SD `sd` added before rounding in the 8-voxel cube at `origin`.
    fn with_noise(sd: f64, origin: [usize; 3]) -> Array3<f64> {
        let mut rng = StdRng::seed_from_u64(91);
        let mut volume = ball(1.75);
        let [z, y, x] = origin;
        for v in volume.slice_mut(s![z..z + 8, y..y + 8, x..x + 8]) {
            let sample: f64 = StandardNormal.sample(&mut rng);
            *v += sd * sample;
        }
        volume.mapv(f64::round)
    }

    fn rejects(volume: &Array3<f64>) -> bool {
        rounding_sigma(volume.view()).is_none()
    }

    #[test]
    fn rounded_transition_reports_the_rounding_sd() {
        let clean = ball(1.75);
        let volume = rounded(1.75);
        let sigma = rounding_sigma(volume.view()).unwrap();
        // 50632 of the 48^3 voxels lie off the two plateau levels or beside such a voxel.
        assert_eq!(sigma, (50632.0_f64 / 110592.0 / 12.0).sqrt());
        let truth = (&volume - &clean).std(0.0);
        assert!((sigma - truth).abs() < 0.1 * truth, "{sigma} vs {truth}");
        assert_eq!(estimate_noise_sigma_3d(volume.view()), sigma);
        let single = volume.mapv(|v| v as f32);
        assert_eq!(rounding_sigma(single.view()), Some(sigma));
        assert_eq!(estimate_noise_sigma_3d(single.view()), sigma as f32);
    }

    #[test]
    fn widths_outside_the_supported_range_are_rejected() {
        assert!(rejects(&rounded(1.0)));
        assert!(rejects(&rounded(2.0)));
    }

    #[test]
    fn values_off_the_integer_grid_or_range_are_rejected() {
        let volume = rounded(1.75);
        assert!(rejects(&(&volume / 255.0)));
        assert!(rejects(&(&volume + 0.5)));
        assert!(rejects(&(&volume + 100.0)));
        assert!(rejects(&(&volume - 11.0)));
        assert!(rejects(&volume.slice(s![.., .., ..7]).to_owned()));
        let mut nan = volume;
        nan[[0, 0, 0]] = f64::NAN;
        assert!(rejects(&nan));
    }

    #[test]
    fn single_voxel_deviations_in_a_plateau_are_rejected() {
        let mut spike = rounded(1.75);
        spike[[2, 2, 2]] += 1.0;
        assert!(rejects(&spike));
        // Two-voxel runs evade the six-neighbor check and differ from the plateau both ways.
        let mut runs = rounded(1.75);
        for x in 2..4 {
            runs[[2, 2, x]] += 1.0;
            runs[[2, 6, x]] -= 1.0;
        }
        assert!(rejects(&runs));
    }

    #[test]
    fn noise_inside_rounded_structure_is_rejected() {
        // Inside the outer plateau, then across the transition.
        assert!(rejects(&with_noise(0.35, [4, 4, 4])));
        assert!(rejects(&with_noise(2.0, [4, 4, 4])));
        assert!(rejects(&with_noise(2.0, [20, 20, 36])));
    }
}
