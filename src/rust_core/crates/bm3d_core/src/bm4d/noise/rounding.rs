use ndarray::ArrayView3;

use crate::Bm3dFloat;

// A plateau level fills this many constant 4x4x4 cubes on the origin-aligned grid.
const MIN_ANCHOR_CUBES: u32 = 8;
const MIN_TRANSITION_LEVELS: usize = 16;
// Smallest plateau contrast of a crossing that measures width, in rounding steps.
const MIN_CONTRAST: i32 = 32;
const MIN_CROSSINGS: usize = 32;
// Supported transition width in voxels, as the SD of a Gaussian-blurred step.
const WIDTH_RANGE: (f64, f64) = (1.1, 2.5);
// Largest second-difference energy, in percent of the rounding prediction.
const MAX_ENERGY_PERCENT: u128 = 121;
// Fewest independent rounding errors keeping two standard errors of the SD within 10%.
const MIN_PHASES: u128 = 80;
// Order of the difference across plane sums.
const AXIS_ORDER: usize = 16;
const MIN_DIM: usize = AXIS_ORDER + 1;
// Allowed white single-axis variance, in percent of the rounding variance.
const AXIS_TOLERANCE_PERCENT: u128 = 21;
const STEP_PHASES: usize = 64;
// 8-point Gauss-Legendre nodes and weights on [-1, 1].
const GAUSS_NODES: [f64; 8] = [
    -0.9602898564975362,
    -0.7966664774136267,
    -0.525532409916329,
    -0.1834346424956498,
    0.1834346424956498,
    0.525532409916329,
    0.7966664774136267,
    0.9602898564975362,
];
const GAUSS_WEIGHTS: [f64; 8] = [
    0.10122853629037637,
    0.22238103445337418,
    0.31370664587788744,
    0.36268378337836205,
    0.36268378337836205,
    0.31370664587788744,
    0.22238103445337418,
    0.10122853629037637,
];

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

    /// Smallest contrast over steepest step among monotone crossings between plateau runs.
    fn sharpest_crossing(&self, anchor: &[bool; 256]) -> Option<f64> {
        let mut crossings = 0;
        let mut sharpest = f64::INFINITY;
        for axis in 0..3 {
            let [outer, inner] = [(axis + 1) % 3, (axis + 2) % 3];
            let n = self.dim[axis];
            for a in 0..self.dim[outer] {
                for b in 0..self.dim[inner] {
                    let mut p = [0; 3];
                    p[outer] = a;
                    p[inner] = b;
                    let line: Vec<i32> = (0..n)
                        .map(|i| {
                            p[axis] = i;
                            self.at(p)
                        })
                        .collect();
                    // Last anchor sample, whether it repeats its predecessor, and the extreme steps since.
                    let mut open: Option<(i32, bool, i32, i32)> = None;
                    for (i, &level) in line.iter().enumerate() {
                        if let Some((_, _, fall, rise)) = &mut open {
                            let step = level - line[i - 1];
                            *fall = (*fall).min(step);
                            *rise = (*rise).max(step);
                        }
                        if !anchor[level as usize] {
                            continue;
                        }
                        if let Some((start, run, fall, rise)) = open {
                            let contrast = (level - start).abs();
                            let closes = line.get(i + 1) == Some(&level);
                            if run && closes && contrast >= MIN_CONTRAST && (fall >= 0 || rise <= 0)
                            {
                                crossings += 1;
                                let step = rise.max(-fall);
                                sharpest = sharpest.min(f64::from(contrast) / f64::from(step));
                            }
                        }
                        let run = i > 0 && line[i - 1] == level;
                        open = Some((level, run, i32::MAX, i32::MIN));
                    }
                }
            }
        }
        (crossings >= MIN_CROSSINGS).then_some(sharpest)
    }

    /// Whether an anchor has isolated deviations both above and below it.
    fn has_isolated_deviations(&self, anchor: &[bool; 256]) -> bool {
        let mut above = [false; 256];
        let mut below = [false; 256];
        for p in self.positions() {
            let level = self.at(p);
            let flat =
                [0, 1, 2].map(|axis| self.pair(p, axis).filter(|[a, b]| a == b).map(|[a, _]| a));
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

    /// Off-plateau voxels together with their in-bounds face neighbors.
    fn shell(&self, anchor: &[bool; 256]) -> Vec<bool> {
        let off = |p| !anchor[self.at(p) as usize];
        self.positions()
            .map(|p| {
                off(p)
                    || (0..3).any(|axis| {
                        let (mut before, mut after) = (p, p);
                        before[axis] = p[axis].saturating_sub(1);
                        after[axis] = (p[axis] + 1).min(self.dim[axis] - 1);
                        off(before) || off(after)
                    })
            })
            .collect()
    }

    /// Second difference along y then x of plane `z`, at voxels with in-bounds neighbors.
    fn plane_curvature(&self, z: usize) -> Vec<i32> {
        let [_, rows, cols] = self.dim;
        let mut out = Vec::with_capacity((rows - 2) * (cols - 2));
        for y in 1..rows - 1 {
            for x in 1..cols - 1 {
                let row =
                    |y| self.at([z, y, x - 1]) - 2 * self.at([z, y, x]) + self.at([z, y, x + 1]);
                out.push(row(y - 1) - 2 * row(y) + row(y + 1));
            }
        }
        out
    }

    /// Whether the 27-point second-difference energy exceeds the rounding prediction.
    fn has_excess_energy(&self, shell: &[bool]) -> bool {
        let [depth, rows, cols] = self.dim;
        let mut measured = 0_u128;
        let mut planes = [0, 1].map(|z| self.plane_curvature(z));
        for z in 1..depth - 1 {
            let next = self.plane_curvature(z + 1);
            for ((&a, &b), &c) in planes[0].iter().zip(&planes[1]).zip(&next) {
                measured += u128::from((a - 2 * b + c).unsigned_abs().pow(2));
            }
            planes = [std::mem::take(&mut planes[1]), next];
        }
        // Sum of squared weights (1, 4, 1) over the in-bounds stencils covering index `i`.
        let gain = |n: usize, i: usize| -> u128 {
            let center = |c: usize| (1..n - 1).contains(&c);
            u128::from(i >= 1 && center(i - 1))
                + 4 * u128::from(center(i))
                + u128::from(center(i + 1))
        };
        let predicted: u128 = self
            .positions()
            .zip(shell)
            .filter(|&(_, &s)| s)
            .map(|([z, y, x], _)| gain(depth, z) * gain(rows, y) * gain(cols, x))
            .sum();
        // Unit-step rounding has variance 1/12 per shell voxel.
        12 * 100 * measured > MAX_ENERGY_PERCENT * predicted
    }

    /// Level with the sorted face-neighbor levels, repeating the voxel past the volume edge.
    fn signature(&self, p: [usize; 3]) -> u64 {
        let mut around = [0_i32; 6];
        for axis in 0..3 {
            let (mut before, mut after) = (p, p);
            before[axis] = p[axis].saturating_sub(1);
            after[axis] = (p[axis] + 1).min(self.dim[axis] - 1);
            around[2 * axis] = self.at(before);
            around[2 * axis + 1] = self.at(after);
        }
        around.sort_unstable();
        around
            .iter()
            .fold(self.at(p) as u64, |code, &v| code << 8 | v as u64)
    }

    /// Whether the shell holds at least `MIN_PHASES` independent rounding errors.
    fn has_diverse_phases(&self, shell: &[bool]) -> bool {
        let mut signatures: Vec<u64> = self
            .positions()
            .zip(shell)
            .filter(|&(_, &s)| s)
            .map(|(p, _)| self.signature(p))
            .collect();
        signatures.sort_unstable();
        let (mut total, mut squares) = (0_u128, 0_u128);
        for run in signatures.chunk_by(|a, b| a == b) {
            let n = run.len() as u128;
            total += n;
            squares += n * n;
        }
        // Effective count (sum n)^2 / sum n^2 over voxels sharing a signature.
        total * total >= MIN_PHASES * squares
    }

    /// Whether plane sums along an axis vary beyond blurred structure and rounding.
    fn has_axis_variation(&self, shell: &[bool], width: f64) -> bool {
        let leak = step_leak(width);
        let mut binomial = [1_i64; AXIS_ORDER + 1];
        for m in 1..=AXIS_ORDER {
            binomial[m] = binomial[m - 1] * (AXIS_ORDER - m + 1) as i64 / m as i64;
        }
        for axis in 0..3 {
            let n = self.dim[axis];
            let mut sums = vec![0_i64; n];
            let mut counts = vec![0_u128; n];
            for (p, &s) in self.positions().zip(shell) {
                sums[p[axis]] += i64::from(self.at(p));
                counts[p[axis]] += u128::from(s);
            }
            let mut energy = 0_i128;
            for j in 0..n - AXIS_ORDER {
                let d: i64 = (0..=AXIS_ORDER)
                    .map(|m| if m % 2 == 0 { 1 } else { -1 } * binomial[m] * sums[j + m])
                    .sum();
                energy += i128::from(d).pow(2);
            }
            let variation: i128 = sums
                .windows(2)
                .map(|w| i128::from((w[1] - w[0]).abs()))
                .sum();
            let (mut noise, mut tolerance) = (0_u128, 0_u128);
            for (i, &count) in counts.iter().enumerate() {
                // Squared weights of the differences covering plane `i`.
                let gain: u128 = (0..=AXIS_ORDER)
                    .filter(|&m| i >= m && i - m + AXIS_ORDER < n)
                    .map(|m| (binomial[m] as u128).pow(2))
                    .sum();
                noise += gain * count;
                tolerance += gain * count * count;
            }
            let measured = 1200.0 * energy as f64;
            let allowed = 1200.0 * ((variation * variation) as f64 * leak)
                + (100 * noise + AXIS_TOLERANCE_PERCENT * tolerance) as f64;
            if measured > allowed {
                return true;
            }
        }
        false
    }
}

/// Largest energy of the `AXIS_ORDER`-th difference of a sampled unit Gaussian step of SD `sigma`.
fn step_leak(sigma: f64) -> f64 {
    let reach = (8.0 * sigma).ceil() as i64 + AXIS_ORDER as i64;
    let mut largest = 0.0_f64;
    for phase in 0..STEP_PHASES {
        let shift = phase as f64 / STEP_PHASES as f64;
        // Gaussian mass in each voxel, so differences start from the step's first difference.
        let mut d: Vec<f64> = (-reach..reach)
            .map(|i| {
                let start = i as f64 - shift;
                let mut total = 0.0;
                for (&t, &w) in GAUSS_NODES.iter().zip(&GAUSS_WEIGHTS) {
                    let u = (start + 0.5 + 0.5 * t) / sigma;
                    total += w * (-0.5 * u * u).exp();
                }
                total * 0.5 / (sigma * std::f64::consts::TAU.sqrt())
            })
            .collect();
        for _ in 1..AXIS_ORDER {
            d = d.windows(2).map(|w| w[1] - w[0]).collect();
        }
        let mut energy = 0.0;
        for v in &d {
            energy += v * v;
        }
        largest = largest.max(energy);
    }
    largest
}

/// SD of unit-step rounding confined to blurred transitions between plateaus.
///
/// `None` unless the volume holds integers in [0, 255] with at least two plateau levels,
/// transitions 1.1 to 2.5 voxels wide, diverse rounding phases and no fine-scale or
/// single-axis variation beyond rounding.
pub(super) fn rounding_sigma<F: Bm3dFloat>(volume: ArrayView3<F>) -> Option<f64> {
    let (depth, rows, cols) = volume.dim();
    if depth.min(rows).min(cols) < MIN_DIM {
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
    if !(WIDTH_RANGE.0..=WIDTH_RANGE.1).contains(&width) || levels.has_isolated_deviations(&anchor)
    {
        return None;
    }
    let shell = levels.shell(&anchor);
    if levels.has_excess_energy(&shell)
        || !levels.has_diverse_phases(&shell)
        || levels.has_axis_variation(&shell, width)
    {
        return None;
    }
    let size = shell.iter().filter(|&&s| s).count();
    Some((size as f64 / levels.data.len() as f64 / 12.0).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bm4d::estimate_noise_sigma_3d;
    use ndarray::{Array3, Axis, s};
    use rand::{SeedableRng, rngs::StdRng};
    use rand_distr::{Distribution, StandardNormal};

    // Separable Gaussian blur of SD `sigma`, truncated at four SD, edge values repeated.
    fn blur(volume: Array3<f64>, sigma: f64) -> Array3<f64> {
        let radius = (4.0 * sigma).ceil() as isize;
        let kernel: Vec<f64> = (-radius..=radius)
            .map(|i| (-0.5 * (i as f64 / sigma).powi(2)).exp())
            .collect();
        let total: f64 = kernel.iter().sum();
        let mut out = volume;
        for axis in 0..3 {
            let src = out.clone();
            for (mut dst, line) in out
                .lanes_mut(Axis(axis))
                .into_iter()
                .zip(src.lanes(Axis(axis)))
            {
                let n = line.len() as isize;
                for (i, v) in dst.iter_mut().enumerate() {
                    *v = (-radius..=radius)
                        .zip(&kernel)
                        .map(|(k, w)| w * line[(i as isize + k).clamp(0, n - 1) as usize])
                        .sum::<f64>()
                        / total;
                }
            }
        }
        out
    }

    // Balls of the given level, center and radius on level 10, blurred with SD `sigma`.
    fn balls(n: usize, sigma: f64, objects: &[(f64, [f64; 3], f64)]) -> Array3<f64> {
        let sharp = Array3::from_shape_fn((n, n, n), |(z, y, x)| {
            objects
                .iter()
                .find(|(_, c, r)| {
                    let d2: f64 = [z, y, x]
                        .iter()
                        .zip(c)
                        .map(|(&i, c)| (i as f64 - c).powi(2))
                        .sum();
                    d2.sqrt() < *r
                })
                .map_or(10.0, |o| o.0)
        });
        blur(sharp, sigma)
    }

    fn ball(sigma: f64) -> Array3<f64> {
        balls(48, sigma, &[(200.0, [23.3, 23.6, 23.4], 16.0)])
    }

    fn rounded(sigma: f64) -> Array3<f64> {
        ball(sigma).mapv(f64::round)
    }

    // Gaussian noise of SD `sd` added before rounding where `mask` holds.
    fn with_noise(
        clean: &Array3<f64>,
        sd: f64,
        mask: impl Fn([usize; 3], f64) -> bool,
    ) -> Array3<f64> {
        let mut rng = StdRng::seed_from_u64(91);
        Array3::from_shape_fn(clean.dim(), |(z, y, x)| {
            let sample: f64 = StandardNormal.sample(&mut rng);
            let v = clean[[z, y, x]];
            (v + if mask([z, y, x], v) { sd * sample } else { 0.0 }).round()
        })
    }

    fn in_cube(origin: [usize; 3]) -> impl Fn([usize; 3], f64) -> bool {
        move |p, _| p.iter().zip(origin).all(|(&i, o)| (o..o + 8).contains(&i))
    }

    fn rejects(volume: &Array3<f64>) -> bool {
        rounding_sigma(volume.view()).is_none()
    }

    fn truth(volume: &Array3<f64>, clean: &Array3<f64>) -> f64 {
        (volume - clean).std(0.0)
    }

    #[test]
    fn rounded_transition_reports_the_rounding_sd() {
        for sigma in [1.25, 1.75, 2.25] {
            let clean = ball(sigma);
            let volume = clean.mapv(f64::round);
            let estimate = rounding_sigma(volume.view()).unwrap();
            let truth = truth(&volume, &clean);
            assert!(
                (estimate - truth).abs() < 0.1 * truth,
                "{sigma}: {estimate} vs {truth}"
            );
            assert_eq!(estimate_noise_sigma_3d(volume.view()), estimate);
            let single = volume.mapv(|v| v as f32);
            assert_eq!(rounding_sigma(single.view()), Some(estimate));
            assert_eq!(estimate_noise_sigma_3d(single.view()), estimate as f32);
        }
    }

    #[test]
    fn plateau_level_met_inside_a_transition_does_not_narrow_the_width() {
        // Level 100 fills one ball and lies inside the transition of the other.
        let objects = [
            (250.0, [20.3, 20.6, 20.4], 14.0),
            (100.0, [44.4, 43.7, 44.2], 13.0),
        ];
        let clean = balls(64, 1.75, &objects);
        let volume = clean.mapv(f64::round);
        let estimate = rounding_sigma(volume.view()).unwrap();
        let truth = truth(&volume, &clean);
        assert!(
            (estimate - truth).abs() < 0.1 * truth,
            "{estimate} vs {truth}"
        );
    }

    #[test]
    fn widths_outside_the_supported_range_are_rejected() {
        assert!(rejects(&rounded(1.0)));
        assert!(rejects(&rounded(3.0)));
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
    fn deviations_on_both_sides_of_a_plateau_are_rejected() {
        let mut runs = rounded(1.75);
        for x in 2..4 {
            runs[[2, 2, x]] += 1.0;
            runs[[2, 6, x]] -= 1.0;
        }
        assert!(rejects(&runs));
    }

    #[test]
    fn noise_inside_rounded_structure_is_rejected() {
        let clean = ball(1.75);
        // Inside the outer plateau, then across the transition.
        assert!(rejects(&with_noise(&clean, 0.35, in_cube([4, 4, 4]))));
        assert!(rejects(&with_noise(&clean, 2.0, in_cube([4, 4, 4]))));
        assert!(rejects(&with_noise(&clean, 2.0, in_cube([20, 20, 36]))));
    }

    // Levels set by the x index alone, blurred with SD `sigma` and rounded.
    fn planar(n: usize, sigma: f64, level: impl Fn(usize) -> f64) -> Array3<f64> {
        blur(
            Array3::from_shape_fn((n, n, n), |(_, _, x)| level(x)),
            sigma,
        )
        .mapv(f64::round)
    }

    #[test]
    fn axis_aligned_planar_faces_are_rejected() {
        let volume = planar(96, 1.5, |x| match x {
            0..32 => 10.0,
            32..64 => 100.0,
            _ => 250.0,
        });
        assert!(rejects(&volume));
        let phases = |volume: &Array3<f64>| {
            let levels = Levels::new(volume.view()).unwrap();
            levels.has_diverse_phases(&levels.shell(&levels.anchors()))
        };
        assert!(!phases(&volume));
        assert!(phases(&rounded(1.5)));
    }

    #[test]
    fn stripes_along_one_axis_are_rejected() {
        let mut step = planar(64, 2.4, |x| if x < 32 { 10.0 } else { 250.0 });
        for ((_, _, x), v) in step.indexed_iter_mut() {
            if x < 16 {
                *v += if x % 2 == 0 { -5.0 } else { 5.0 };
            }
        }
        assert!(rejects(&step));
        let clean = ball(1.5);
        for amplitude in [0.1, 0.2, 0.3, 0.5, 5.0] {
            for axis in 0..3 {
                let striped = Array3::from_shape_fn(clean.dim(), |(z, y, x)| {
                    let sign = if [z, y, x][axis] % 2 == 0 { -1.0 } else { 1.0 };
                    (clean[[z, y, x]] + sign * amplitude).round()
                });
                assert!(rejects(&striped), "amplitude {amplitude} along axis {axis}");
            }
        }
    }

    #[test]
    fn noise_over_every_transition_is_rejected() {
        let clean = ball(1.5);
        let band = |_, v: f64| (v - 10.0).abs() > 1.0 && (v - 200.0).abs() > 1.0;
        assert!(rejects(&with_noise(&clean, 0.3, band)));
    }
}
