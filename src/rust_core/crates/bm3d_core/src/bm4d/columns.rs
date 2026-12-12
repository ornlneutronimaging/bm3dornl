use ndarray::{Array2, Array3, ArrayView3, Axis, concatenate, s};
use rayon::prelude::*;

use super::{MEDIUM_NOISE, noise::NoiseProfile, pyramid::bin2};
use crate::Bm3dFloat;

// Radii in four-voxel cells.
const Z_RADIUS: usize = 8;
const XY_RADIUS: usize = 3;
const SUPPORT: usize = 14;
const MIN_COLUMN_RATIO: f64 = 1.2;
const MIN_FLAGGED_BLOCKS: usize = 4;
const MAX_PATCH_SD: f64 = 0.0125;
const MIN_NEIGHBOR_RATIO: f64 = 1.1;
const NEIGHBOR_RAMP: f64 = 0.1;
// Zero first absolute moment preserves the integrated contrast of a step across the window.
const AXIAL: [f64; 6] = [0.15, 0.05, -1. / 72., -1. / 72., -1. / 72., -1. / 72.];

/// Local means and their weights on the four-voxel grid.
pub(super) struct ColumnMeans<F> {
    taper: Array2<F>,
    cells: Array3<(F, F)>,
    axial: Vec<AxialWeight<F>>,
    held: Option<Array3<F>>,
    sigma: F,
}

struct AxialWeight<F> {
    y: usize,
    x: usize,
    weight: F,
    carry: [F; AXIAL.len()],
}

impl<F: Bm3dFloat> ColumnMeans<F> {
    pub fn estimate(
        raw_half: ArrayView3<F>,
        half: ArrayView3<F>,
        noise: &NoiseProfile<F>,
        span: F,
        levels: u8,
    ) -> Option<Self> {
        if levels < 2 || !noise.colored || noise.sigma_global < F::from_f64_c(MEDIUM_NOISE) {
            return None;
        }
        let (depth, rows, cols) = half.dim();
        let (nz, ny, nx) = (depth / 2, rows / 2, cols / 2);
        if nz <= 2 * Z_RADIUS || ny <= 2 * XY_RADIUS || nx <= 2 * XY_RADIUS {
            return None;
        }
        let mut support = Array2::<f64>::zeros((ny, nx));
        let mut flagged = Vec::new();
        for y in 0..ny {
            for x in 0..nx {
                let hits = (0..16)
                    .filter(|&i| {
                        let origin = [0, 4 * y + i / 4, 4 * x + i % 4];
                        noise.spatial.column_excess(origin, 4) > MIN_COLUMN_RATIO
                    })
                    .count();
                if hits < MIN_FLAGGED_BLOCKS {
                    continue;
                }
                // Constant padding biases the neighborhood median of plane differences.
                if !interior(raw_half, y, x) {
                    continue;
                }
                flagged.push((y, x));
                for j in y.saturating_sub(SUPPORT)..(y + SUPPORT + 1).min(ny) {
                    for i in x.saturating_sub(SUPPORT)..(x + SUPPORT + 1).min(nx) {
                        let distance = (j.abs_diff(y) as f64).hypot(i.abs_diff(x) as f64);
                        let taper = ((SUPPORT as f64 - distance) / XY_RADIUS as f64).clamp(0., 1.);
                        support[[j, i]] = support[[j, i]].max(taper);
                    }
                }
            }
        }
        if flagged.is_empty() {
            return None;
        }
        // Coherent fluctuations can masquerade as detail throughout a column's neighborhood.
        let taper = support.mapv(|v| F::from_f64_c(1.0 - v));
        let sigma = noise.sigma_global.to_f64()? * span.to_f64()?;
        let local = neighbor_weights(raw_half, sigma);
        support *= &local;
        // Binning can cancel alternating plane offsets detected at full resolution.
        for cell in flagged {
            support[cell] = 1.;
        }
        let mut axial = Array2::zeros((ny, nx));
        for ((y, x), w) in support.indexed_iter_mut() {
            if *w == 0.
                || y < XY_RADIUS
                || x < XY_RADIUS
                || y + XY_RADIUS >= ny
                || x + XY_RADIUS >= nx
            {
                *w = 0.;
                continue;
            }
            let patch = local.slice(s![
                y - XY_RADIUS..=y + XY_RADIUS,
                x - XY_RADIUS..=x + XY_RADIUS
            ]);
            // A spatial mean can erase detail in a column narrower than its averaging patch.
            if patch.iter().filter(|&&v| v > 0.).count() * 2 < patch.len() {
                axial[[y, x]] = *w;
                *w = 0.;
            }
        }
        let guide = bin2(half);
        // SD of a 4³ mean in white noise, bounded on the normalized intensity scale.
        let limit = (noise.sigma_global.to_f64()? / 8.).min(MAX_PATCH_SD);
        let mut cells = vec![(F::zero(), F::zero()); nz * ny * nx];
        cells
            .par_chunks_mut(ny * nx)
            .enumerate()
            .for_each(|(z, plane)| {
                let zs = z.saturating_sub(Z_RADIUS)..(z + Z_RADIUS + 1).min(nz);
                for ((y, x), &w) in support.indexed_iter() {
                    if w == 0. {
                        continue;
                    }
                    let patch = guide.slice(s![
                        zs.clone(),
                        y - XY_RADIUS..=y + XY_RADIUS,
                        x - XY_RADIUS..=x + XY_RADIUS
                    ]);
                    // Centering keeps the variance insensitive to a large constant offset.
                    let center = guide[[z, y, x]].to_f64().unwrap();
                    let (mut sum, mut square) = (0., 0.);
                    for &v in patch {
                        let delta = (v.to_f64().unwrap() - center) / limit;
                        sum += delta;
                        square += delta * delta;
                    }
                    let mean = sum / patch.len() as f64;
                    let variance = square / patch.len() as f64 - mean * mean;
                    if variance < 2. {
                        let weight = F::from_f64_c(w * (2. - variance).min(1.));
                        plane[y * nx + x] = (weight, weight * F::from_f64_c(center + mean * limit));
                    }
                }
            });
        Some(Self {
            taper,
            cells: Array3::from_shape_vec((nz, ny, nx), cells).unwrap(),
            held: None,
            axial: axial_weights(&axial, 2 * rows, 2 * cols),
            sigma: noise.sigma_global,
        })
    }

    pub fn apply(
        &mut self,
        mut start: usize,
        mut slab: Array3<F>,
        last: bool,
    ) -> (usize, Array3<F>) {
        if !self.axial.is_empty() {
            if let Some(held) = self.held.take() {
                start -= held.dim().0;
                slab = concatenate(Axis(0), &[held.view(), slab.view()]).expect("same plane shape");
            }
            let end = slab.dim().0;
            let ready = if last {
                end
            } else {
                end.saturating_sub(AXIAL.len())
            };
            let kernel = AXIAL.map(F::from_f64_c);
            for AxialWeight {
                y,
                x,
                weight,
                carry,
            } in &mut self.axial
            {
                let mut line = slab.slice_mut(s![.., *y, *x]);
                for i in 0..ready {
                    let mut change = carry[0];
                    carry.rotate_left(1);
                    carry[AXIAL.len() - 1] = F::zero();
                    for (j, &factor) in kernel.iter().take(end - i - 1).enumerate() {
                        let diff = line[i + j + 1] - line[i];
                        let gain = (F::from_f64_c(3.) - diff.abs() / self.sigma)
                            .clamp(F::zero(), F::one());
                        // The opposite increment belongs to a plane still needed unmodified.
                        let step = *weight * factor * gain * diff;
                        change += step;
                        carry[j] -= step;
                    }
                    line[i] += change;
                }
            }
            if !last {
                self.held = Some(slab.slice(s![ready.., .., ..]).to_owned());
                slab = slab.slice_move(s![..ready, .., ..]);
            }
        }
        self.apply_spatial(start, &mut slab);
        (start, slab)
    }

    fn apply_spatial(&self, start: usize, slab: &mut Array3<F>) {
        let (nz, ny, nx) = self.cells.dim();
        let (_, rows, cols) = slab.dim();
        let data = slab.as_slice_mut().expect("contiguous recomposed planes");
        data.par_chunks_mut(rows * cols)
            .enumerate()
            .for_each(|(dz, plane)| {
                let zs = taps::<F>(start + dz, nz);
                for (y, row) in plane.chunks_exact_mut(cols).enumerate() {
                    let ys = taps::<F>(y, ny);
                    for (x, value) in row.iter_mut().enumerate() {
                        let xs = taps::<F>(x, nx);
                        let (mut weight, mut target) = (F::zero(), F::zero());
                        for (z, wz) in zs {
                            for (j, wy) in ys {
                                for (i, wx) in xs {
                                    let (w, m) = self.cells[[z, j, i]];
                                    let t = wz * wy * wx;
                                    weight += t * w;
                                    target += t * m;
                                }
                            }
                        }
                        if weight > F::zero() {
                            let change = target - weight * *value;
                            // Retain isolated high-contrast detail within a quiet patch.
                            let residual = change.abs() / (weight * self.sigma);
                            let gain = (F::from_f64_c(2.) * (F::one() - residual))
                                .clamp(F::zero(), F::one());
                            *value += gain * change;
                        }
                    }
                }
            });
    }
}

// Distance alone cannot distinguish a faint structure from a noisy column's surroundings.
fn neighbor_weights<F: Bm3dFloat>(raw: ArrayView3<F>, sigma: f64) -> Array2<f64> {
    let (ny, nx) = (raw.dim().1 / 2, raw.dim().2 / 2);
    let depth = raw.dim().0;
    let mut energy = vec![0.; ny * nx];
    energy.par_chunks_mut(nx).enumerate().for_each(|(y, row)| {
        for (x, power) in row.iter_mut().enumerate() {
            let sum = |z| {
                (0..4)
                    .map(|i| raw[[z, 2 * y + i / 2, 2 * x + i % 2]].to_f64().unwrap())
                    .sum::<f64>()
            };
            // A difference of adjacent 4×4×2 means has white-noise SD sigma/4.
            let mut previous = sum(0);
            for z in 1..depth {
                let current = sum(z);
                let difference = (current - previous) / sigma;
                // Limit the influence of a single sharp boundary along z to four SD.
                *power += (difference * difference).min(16.);
                previous = current;
            }
            *power /= (depth - 1) as f64;
        }
    });
    let energy = Array2::from_shape_vec((ny, nx), energy).unwrap();
    let local_sd =
        |y: usize, x: usize| (energy.slice(s![y - 1..=y + 1, x - 1..=x + 1]).sum() / 9.).sqrt();
    // The lower quartile estimates the background without counting constant padding.
    let mut active = Vec::new();
    for y in 1..ny - 1 {
        for x in 1..nx - 1 {
            if energy[[y, x]] > 0. {
                active.push(local_sd(y, x));
            }
        }
    }
    let quartile = active.len() / 4;
    let background = if active.is_empty() {
        1.
    } else {
        active
            .select_nth_unstable_by(quartile, f64::total_cmp)
            .1
            .max(1.)
    };
    Array2::from_shape_fn((ny, nx), |(y, x)| {
        if y > 0 && x > 0 && y + 1 < ny && x + 1 < nx {
            let ratio = local_sd(y, x) / background;
            ((ratio - MIN_NEIGHBOR_RATIO) / NEIGHBOR_RAMP).clamp(0., 1.)
        } else {
            0.
        }
    })
}

fn axial_weights<F: Bm3dFloat>(
    grid: &Array2<f64>,
    rows: usize,
    cols: usize,
) -> Vec<AxialWeight<F>> {
    let (ny, nx) = grid.dim();
    let mut weights = Vec::new();
    if !grid.iter().any(|&v| v > 0.) {
        return weights;
    }
    for y in 0..rows {
        let ys = taps::<f64>(y, ny);
        for x in 0..cols {
            let mut w = 0.;
            for (j, wy) in ys {
                for (i, wx) in taps::<f64>(x, nx) {
                    w += wy * wx * grid[[j, i]];
                }
            }
            if w > 0. {
                weights.push(AxialWeight {
                    y,
                    x,
                    weight: F::from_f64_c(w),
                    carry: [F::zero(); AXIAL.len()],
                });
            }
        }
    }
    weights
}

fn interior<F: Bm3dFloat>(raw: ArrayView3<F>, y: usize, x: usize) -> bool {
    let (depth, rows, cols) = raw.dim();
    let (y, x) = (2 * y, 2 * x);
    let radius = 16;
    if y < radius || x < radius || y + radius >= rows || x + radius >= cols {
        return false;
    }
    [y - radius, y, y + radius].into_iter().all(|j| {
        [x - radius, x, x + radius]
            .into_iter()
            .all(|i| (1..5).any(|z| raw[[z * (depth - 1) / 4, j, i]] != raw[[0, j, i]]))
    })
}

#[derive(Clone)]
pub(super) struct Detail<F> {
    gain: F,
    taper: Option<Array2<F>>,
}

impl<F: Bm3dFloat> Detail<F> {
    pub fn new(noise: &NoiseProfile<F>, columns: Option<&ColumnMeans<F>>) -> Self {
        Self {
            gain: axial_confidence(&noise.autocorr),
            taper: columns.map(|c| c.taper.clone()),
        }
    }

    pub fn at(map: Option<&Self>, y: usize, x: usize) -> F {
        let Some(detail) = map else {
            return F::one();
        };
        let Some(weights) = &detail.taper else {
            return detail.gain;
        };
        let (rows, cols) = weights.dim();
        let mut gain = F::zero();
        for (j, wy) in taps::<F>(y, rows) {
            for (i, wx) in taps::<F>(x, cols) {
                gain += weights[[j, i]] * wy * wx;
            }
        }
        gain * detail.gain
    }
}

// Covariance of a 4³ mean, split into same-plane and cross-plane pairs
// (Mäkinen, Azzari and Foi 2020, Eq. 7). The common normalization cancels.
fn axial_confidence<F: Bm3dFloat>(correlation: &[[[F; 5]; 5]; 5]) -> F {
    let pairs = [4., 6., 4., 2.];
    let mut same = 0.;
    let mut cross = 0.;
    for (z, wz) in pairs.into_iter().enumerate() {
        let sum = if z == 0 { &mut same } else { &mut cross };
        for (y, wy) in pairs.into_iter().enumerate() {
            for (x, wx) in pairs.into_iter().enumerate() {
                *sum += wz * wy * wx * correlation[z][y][x].to_f64().unwrap();
            }
        }
    }
    if same <= 0. {
        return F::zero();
    }
    // Wiener form (Eq. 26). Compare fractional variance inflation with
    // the relative white-noise SD of the 6³ fine voxels in a residual mean.
    F::from_f64_c(1. / (1. + 216. * (cross.max(0.) / same).powi(2)))
}

// Four-voxel cell centers fall at fine indices 1.5, 5.5, ...
fn taps<F: Bm3dFloat>(i: usize, n: usize) -> [(usize, F); 2] {
    let left = (i + 2) / 4;
    let right_weight = F::from_f64_c((((i + 2) % 4) as f64 + 0.5) / 4.);
    [
        (left.saturating_sub(1).min(n - 1), F::one() - right_weight),
        (left.min(n - 1), right_weight),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};
    use rand_distr::{Distribution, StandardNormal};

    #[test]
    fn detail_confidence_counts_cross_plane_pairs() {
        let mut r = NoiseProfile::<f64>::white(8, 1., 4, 4).autocorr;
        r[0][0][1] = 0.25;
        assert_eq!(axial_confidence(&r), 1.);
        r[1][0][0] = -0.1;
        assert_eq!(axial_confidence(&r), 1.);
        r[1][0][0] = 0.1;
        r[1][0][1] = 0.025;
        let expected = 1. / (1. + 216. * 0.15_f64.powi(2));
        assert!((axial_confidence(&r) - expected).abs() < 1e-12);
    }

    fn check_columns<F: Bm3dFloat>() {
        let mut rng = StdRng::seed_from_u64(31);
        let mut raw = Array3::from_shape_simple_fn((97, 81, 83), || {
            let sample: f64 = StandardNormal.sample(&mut rng);
            F::from_f64_c(0.2 * sample)
        });
        for z in 0..97 {
            let step = F::from_f64_c(if z % 2 == 0 { 0.12 } else { -0.12 });
            raw.slice_mut(s![z, 32..40, 40..48])
                .mapv_inplace(|v| v + step);
        }
        let mut profile = NoiseProfile::estimate_streaming(raw.dim(), 8, 4, 4, &mut |zs| {
            Ok(raw.slice(s![zs, .., ..]).to_owned())
        })
        .unwrap();
        profile.colored = true;
        let noisy = bin2(raw.view());
        let mut fine = Array3::from_shape_fn((97, 81, 83), |(z, _, x)| {
            let level = if x < 61 { 0.25 } else { 0.75 };
            F::from_f64_c(level + if (z / 4) % 2 == 0 { 0.01 } else { -0.01 })
        });
        fine[[48, 36, 44]] = F::one();
        let half = bin2(fine.view());
        let estimate = |p: &NoiseProfile<F>, levels| {
            ColumnMeans::estimate(noisy.view(), half.view(), p, F::one(), levels)
        };
        assert!(estimate(&profile, 1).is_none());
        let mut columns = estimate(&profile, 2).expect("excess in the offset column");
        let detail = Detail::new(&profile, Some(&columns));
        assert_eq!(Detail::at(Some(&detail), 36, 44), F::zero());
        let (_, out) = columns.apply(0, fine.clone(), true);
        assert_eq!(out[[48, 36, 44]], F::one());
        for contrast in [0.1, 0.2, 0.3, 0.5] {
            let mut boxes = fine.clone();
            let region = s![36..60, 28..44, 16..28];
            boxes
                .slice_mut(region)
                .mapv_inplace(|v| v + F::from_f64_c(0.2 * contrast));
            let coarse = bin2(boxes.view());
            let mut means =
                ColumnMeans::estimate(noisy.view(), coarse.view(), &profile, F::one(), 2)
                    .expect("noisy column");
            let before = boxes.slice(region).to_owned();
            let (_, boxes) = means.apply(0, boxes, true);
            assert_eq!(boxes.slice(region), before);
        }
        assert!(!columns.axial.is_empty());
        let mut alternating = fine.clone();
        for z in 0..97 {
            let sign = if z % 2 == 0 { 1. } else { -1. };
            alternating[[z, 36, 43]] += F::from_f64_c(0.02 * sign);
        }
        let (_, smoothed) = columns.apply(0, alternating, true);
        let mut total = 0.;
        for z in 0..97 {
            let delta = (smoothed[[z, 36, 43]] - out[[z, 36, 43]]).to_f64().unwrap();
            assert!(delta.abs() < 0.019);
            total += delta;
            for x in 59..63 {
                assert_eq!(out[[z, 36, x]], fine[[z, 36, x]]);
            }
        }
        assert!((total - 0.02).abs() < 1e-5);
        for chunk in [1, 7] {
            let mut next = 0;
            for first in (0..97).step_by(chunk) {
                let end = (first + chunk).min(97);
                let part = fine.slice(s![first..end, .., ..]).to_owned();
                let (start, part) = columns.apply(first, part, end == 97);
                assert_eq!(start, next);
                next += part.dim().0;
                assert_eq!(part, out.slice(s![start..next, .., ..]));
            }
            assert_eq!(next, 97);
        }
        for first in [24, 25] {
            for sign in [-1., 1.] {
                let mut feature = fine.clone();
                let region = s![first..first + 24, 36, 43];
                let contrast = F::from_f64_c(sign * 0.02);
                feature.slice_mut(region).mapv_inplace(|x| x + contrast);
                let (_, result) = columns.apply(0, feature, true);
                let recovered = (result.slice(region).sum() - out.slice(region).sum()) / contrast;
                assert!((recovered.to_f64().unwrap() - 24.).abs() < 1e-3);
            }
        }
        let mut diffuse = noisy.clone();
        for z in 0..diffuse.dim().0 {
            let step = F::from_f64_c(if z % 2 == 0 { 0.10 } else { -0.10 });
            diffuse
                .slice_mut(s![z, 10..26, 14..30])
                .mapv_inplace(|v| v + step);
        }
        let mut broad =
            ColumnMeans::estimate(diffuse.view(), half.view(), &profile, F::one(), 2).unwrap();
        let (_, smooth) = broad.apply(0, fine.clone(), true);
        for z in 0..97 {
            assert!((smooth[[z, 36, 43]].to_f64().unwrap() - 0.25).abs() < 0.003);
        }
        let padded = Array3::zeros(noisy.dim());
        assert!(ColumnMeans::estimate(padded.view(), half.view(), &profile, F::one(), 2).is_none());
        profile.sigma_global = F::from_f64_c(0.05);
        assert!(estimate(&profile, 2).is_none());
        profile.sigma_global = F::from_f64_c(0.20);
        profile.colored = false;
        assert!(estimate(&profile, 2).is_none());
    }

    #[test]
    fn column_means_preserve_edges_and_slab_parity_in_both_precisions() {
        check_columns::<f32>();
        check_columns::<f64>();
    }

    #[test]
    fn interpolation_reproduces_a_ramp_between_cell_centers() {
        for i in 0..23 {
            let value: f64 = taps::<f64>(i, 5)
                .into_iter()
                .map(|(j, w)| (4.0 * j as f64 + 1.5) * w)
                .sum();
            assert_eq!(value, (i as f64).clamp(1.5, 17.5));
        }
    }
}
