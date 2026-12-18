use super::{GAUSSIAN_MAD_SCALE, MIN_DCT_CUBES, mad_f64, median_f64};

#[derive(Default)]
pub(super) struct NoiseSamples {
    flat: Vec<Option<FlatCube>>,
    transition: Vec<bool>,
    excursion_norm: f64,
    labels: Vec<u8>,
    impulse_levels: Vec<f64>,
    levels: Vec<(f64, usize, usize)>,
    face_pairs: usize,
    face_norm: [f64; 2],
    differences: [Vec<[f64; 4]>; 3],
    paired: [Vec<[f64; 4]>; 3],
}

#[derive(Clone, Copy, Default)]
pub(super) struct WhiteEstimate {
    pub sigma: f64,
    pub background: Option<f64>,
    /// Below this scale the general estimator resolves the signal directly.
    pub resolution: f64,
}

struct FlatCube {
    level: f64,
    steps: Vec<(f64, usize)>,
}

impl FlatCube {
    // A shallow staircase can split a cube into two adjacent quantization levels.
    fn split(cube: &[f64], stride: usize) -> Option<[f64; 2]> {
        let half = |side| {
            let mut h = [0.0; 32];
            let rows = cube.chunks_exact(2 * stride).skip(side).step_by(2);
            for (dest, &v) in h.iter_mut().zip(rows.flatten()) {
                *dest = v;
            }
            let m = *h.select_nth_unstable_by(16, f64::total_cmp).1;
            (h.iter().filter(|&&v| v == m).count() >= 24).then_some(m)
        };
        let (a, b) = (half(0)?, half(1)?);
        // A jump beyond the two plateaus must corroborate their spacing.
        let gap = (a - b).abs();
        let adjacent = |&v: &f64| {
            let jump = (v - a).abs().min((v - b).abs());
            jump > 0.5 * gap && jump < 1.5 * gap
        };
        (a != b && cube.iter().any(adjacent)).then_some([a, b])
    }

    fn from_cube(cube: &[f64]) -> Option<Self> {
        let mut values = [0.; 64];
        values.copy_from_slice(cube);
        let level = *values.select_nth_unstable_by(32, f64::total_cmp).1;
        let count = cube.iter().filter(|&&v| v == level).count();
        let split = if (24..=40).contains(&count) {
            [1, 4, 16]
                .into_iter()
                .find_map(|stride| Self::split(cube, stride).map(|pair| (stride, pair)))
        } else {
            None
        };
        if count <= 32 && split.is_none() {
            return None;
        }
        let baseline = |i: usize| split.map_or(level, |(stride, pair)| pair[i / (2 * stride) % 2]);
        let mut steps = Vec::new();
        for (i, &v) in cube.iter().enumerate() {
            let level = baseline(i);
            if v != level {
                let brackets = [1, 4, 16]
                    .into_iter()
                    .filter(|&stride| {
                        matches!((i / stride) % 4, 1 | 2)
                            && cube[i - stride] == baseline(i - stride)
                            && cube[i + stride] == baseline(i + stride)
                    })
                    .count();
                steps.push((v - level, brackets));
            }
        }
        let level = split.map_or(level, |(_, [a, b])| 0.5 * a + 0.5 * b);
        Some(Self { level, steps })
    }
}

// Across a blurred surface the directional changes add coherently.
fn monotone(cube: &[f64]) -> bool {
    let mut total = 0.0;
    let mut net = 0.0;
    for stride in [1, 4, 16] {
        let mut signed = 0.0;
        for i in 0..64 {
            if i / stride % 4 != 0 {
                let d = cube[i] - cube[i - stride];
                signed += d;
                total += d.abs();
            }
        }
        net += signed.abs();
    }
    // At most a tenth of total variation can run against the dominant signs.
    net > 0.8 * total
}

// A coating can form peaks on several axes. Only compare neighbors within a material.
fn excursions(cube: &[f64], gap: f64) -> f64 {
    let mut norm = 0.0_f64;
    let mut variation = 0.0;
    let mut net = 0.0;
    let mut axes = 0;
    let mut counts = [0; 3];
    let mut previous = [0.0; 3];
    let mut distinct = false;
    for stride in [1, 4, 16] {
        let mut signed = 0.0;
        let mut varies = false;
        for i in (0..64).filter(|&i| i / stride % 4 != 0) {
            let d = cube[i] - cube[i - stride];
            if d != 0.0 && d.abs() < gap {
                varies = true;
                let k = i / stride % 4 - 1;
                distinct |= counts[k] > 0 && previous[k] != d;
                previous[k] = d;
                counts[k] += 1;
                signed += d;
                variation += d.abs();
                norm = norm.hypot(d);
            }
        }
        net += signed.abs();
        axes += usize::from(varies);
    }
    // A layer repeats each signed step on parallel lines. A lone step can be sparse noise.
    if (axes < 2 && !distinct && !counts.contains(&1)) || net >= 0.4 * variation {
        return 0.0;
    }
    // 144 adjacent pairs per cube, each with variance twice the voxel variance.
    norm / 288.0_f64.sqrt()
}

// Two plane waves span at most two directions in the three first-order DCT bands.
// A separable envelope instead has rank-one DCT slices, excluding the offset mode.
fn smooth_geometry(indices: &[usize], coeffs: &[f64], scale: f64) -> bool {
    let mut power = [0.0; 3];
    let mut dot = [0.0; 3];
    let mut error = 0.;
    let mut total = 0.;
    for &i in indices {
        let c = |k: usize| coeffs[64 * i + k] / scale;
        for (j, (x, y)) in [(1, 4), (4, 16), (16, 1)].into_iter().enumerate() {
            power[j] += c(x).powi(2);
            dot[j] += c(x) * c(y);
            let a = c(x) * c(2 * x + y);
            let b = c(2 * x) * c(x + y);
            error += (a - b).abs();
            total += a.abs() + b.abs();
        }
    }
    if error < 1e-4 * total {
        return true;
    }
    let [x, y, z] = power;
    let [a, b, c] = dot;
    // Compare the Gram determinant to the product of the squared norms.
    let volume = x * y * z;
    volume + 2.0 * a * b * c - z * a * a - x * b * b - y * c * c < 1e-8 * volume
}

// A surface crossing a window must extend beyond its interior in two directions.
fn enclosed_or_linear(at: impl Fn(usize) -> u8, level: u8, inner: usize) -> bool {
    let mut sites = (0..64).filter(|&i| at(i) != level);
    let (Some(first), Some(second)) = (sites.next(), sites.next()) else {
        return true;
    };
    let mut n = 2;
    let mut line = true;
    for i in sites {
        if n == inner + 2 {
            return false;
        }
        line &= [1, 4, 16].into_iter().all(|s| {
            let coord = |j: usize| j / s % 4;
            coord(i) + (n - 1) * coord(first) == n * coord(second)
        });
        n += 1;
    }
    n == inner || line
}

impl NoiseSamples {
    /// Bytes recorded per sampled 4x4x4 cube in vectors filled by pushes.
    pub(super) fn record_bytes() -> usize {
        size_of::<Option<FlatCube>>() + size_of::<bool>() + 64 + 6 * size_of::<[f64; 4]>()
    }

    /// Upper bound on bytes of the step offsets and jump analysis of one sampled cube.
    pub(super) fn analysis_bytes() -> usize {
        // A flat cube keeps fewer than 32 offsets. The analysis splits and copies them,
        // and vectors filled by pushes can hold twice their length.
        let steps = 32 * size_of::<(f64, usize)>();
        // Four per-cube lists of indices or references, and one flag.
        let lists = 4 * size_of::<usize>();
        steps + 4 * 32 * size_of::<f64>() + 2 * lists + 1
    }

    // A gap wider than the combined within-material spreads separates two intensity bands.
    pub(super) fn edge_axes(&mut self, cube: &[f64], lo: f64, hi: f64) -> [bool; 3] {
        let mid = 0.5 * lo + 0.5 * hi;
        let (mut lower, mut upper) = (lo, hi);
        let mut band = (hi, lo);
        for &v in cube {
            if lo < v && v < hi {
                band = (band.0.min(v), band.1.max(v));
            }
            if v < mid {
                lower = lower.max(v);
            } else {
                upper = upper.min(v);
            }
        }
        let spread = (lower - lo) + (hi - upper);
        let separated = upper - lower > spread;
        // Within a narrow band, neither endpoint jump belongs to the noise sample.
        let inner_gap = (band.0 - lo).min(hi - band.1);
        let gap = if band.1 > band.0 && inner_gap > 8.0 * (band.1 - band.0) {
            inner_gap
        } else if upper - lower > 8.0 * spread {
            upper - lower
        } else {
            0.0
        };
        if gap > 0.0 {
            self.excursion_norm = self.excursion_norm.hypot(excursions(cube, gap));
        }
        if !separated {
            return [false; 3];
        }
        // Opposite faces distinguish a boundary from interleaved texture.
        [(1, 4, 16), (4, 16, 1), (16, 1, 4)].map(|(stride, row, col)| {
            let count = |side| {
                (0..64)
                    .filter(|&i| i / stride % 4 == side && cube[i] < mid)
                    .count()
            };
            let delta = count(0).abs_diff(count(3));
            if delta == 16 {
                self.face_pairs += 1;
                for start in [0, 3 * stride] {
                    let norm = &mut self.face_norm[usize::from(cube[start] >= mid)];
                    for y in 0..3 {
                        for x in 0..3 {
                            let i = start + y * row + x * col;
                            // A unit-norm Haar HH contrast cancels any additive row and column trend.
                            let hh =
                                (cube[i] - cube[i + col]) - (cube[i + row] - cube[i + row + col]);
                            *norm = norm.hypot(0.5 * hh);
                        }
                    }
                }
            }
            delta >= 8
        })
    }

    pub(super) fn face_sigma(&self) -> Option<f64> {
        if self.face_pairs < MIN_DCT_CUBES {
            return None;
        }
        let sigma =
            self.face_norm[0].max(self.face_norm[1]) / (9.0 * self.face_pairs as f64).sqrt();
        (sigma > 0.0).then_some(sigma)
    }

    pub(super) fn has_flat_support(&self) -> bool {
        self.flat.iter().flatten().nth(MIN_DCT_CUBES - 1).is_some()
    }

    // With only two well-separated bands, neither plateau has two different neighbors.
    fn two_bands(&self) -> bool {
        let mut plateaus = self.levels.iter().filter(|&&(_, n, flat)| 8 * flat >= n);
        let (Some(&(a, ..)), Some(&(b, ..))) = (plateaus.next(), plateaus.next()) else {
            return false;
        };
        self.levels.len() <= 8
            && plateaus.next().is_none()
            && self
                .levels
                .iter()
                .all(|&(v, ..)| 8.0 * (v - a).abs().min((v - b).abs()) < (a - b).abs())
    }

    // A level needs an interior: at least one eighth of its voxels in constant octants.
    fn has_plateaus(&self) -> bool {
        self.levels.len() <= 8 && self.levels.iter().all(|&(_, n, flat)| 8 * flat >= n)
    }

    // Two transverse brackets remain observable on a face outside the window interiors.
    pub(super) fn two_sided_steps(&self) -> bool {
        self.flat.iter().flatten().any(|c| {
            c.steps.iter().all(|&(_, n)| n >= 2)
                && c.steps.iter().any(|&(d, _)| d > 0.)
                && c.steps.iter().any(|&(d, _)| d < 0.)
        })
    }

    // Overlap adjacent samples by two so their interiors cover cube seams.
    // Never join cubes across an unsampled gap.
    pub(super) fn impulse_sigma(
        &mut self,
        [nz, ny, nx]: [usize; 3],
        adjacent: [bool; 3],
    ) -> Option<f64> {
        if !self.has_plateaus() {
            return None;
        }
        let label = |z: usize, y: usize, x: usize| {
            let block = (z / 4 * ny + y / 4) * nx + x / 4;
            self.labels[64 * block + (z % 4 * 4 + y % 4) * 4 + x % 4]
        };
        let [dz, dy, dx] = adjacent.map(|touching| if touching { 2 } else { 4 });
        let mut norm = 0.0_f64;
        let mut hits = [0; 8];
        for z in (0..4 * nz - 3).step_by(dz) {
            for y in (0..4 * ny - 3).step_by(dy) {
                for x in (0..4 * nx - 3).step_by(dx) {
                    let at = |i: usize| label(z + i / 16, y + i / 4 % 4, x + i % 4);
                    // A line through the interior can meet the boundary only twice.
                    // Five corner votes identify the surrounding level despite both crossings.
                    let mut corners = [0, 3, 12, 48, 63].map(at);
                    corners.sort_unstable();
                    let level = corners[2];
                    let inner = [21, 22, 25, 26, 37, 38, 41, 42].map(at);
                    let changes = inner.iter().filter(|&&v| v != level).count();
                    if changes > 0 && enclosed_or_linear(at, level, changes) {
                        for v in inner.into_iter().filter(|&v| v != level) {
                            hits[v as usize] += 1;
                            hits[level as usize] += 1;
                            norm = norm
                                .hypot(self.levels[v as usize].0 - self.levels[level as usize].0);
                        }
                    }
                }
            }
        }
        // Either endpoint of a label flip can supply evidence for that material.
        self.impulse_levels = self
            .levels
            .iter()
            .zip(hits)
            .filter_map(|(&(v, ..), n)| (n >= 2).then_some(v))
            .collect();
        Some(norm / (self.labels.len() as f64).sqrt())
    }

    pub(super) fn record_levels(&mut self, cube: &[f64], lo: [f64; 8], hi: [f64; 8]) {
        // Stop tracking a palette once there are more levels than octants per cube.
        if self.levels.len() > lo.len() {
            return;
        }
        for &v in cube {
            let i = self
                .levels
                .iter()
                .position(|e| e.0 == v)
                .unwrap_or(self.levels.len());
            if i == self.levels.len() {
                self.levels.push((v, 0, 0));
                if self.levels.len() > lo.len() {
                    return;
                }
            }
            self.levels[i].1 += 1;
            self.labels.push(i as u8);
        }
        for (min, max) in lo.into_iter().zip(hi) {
            if min == max
                && let Some(entry) = self.levels.iter_mut().find(|e| e.0 == min)
            {
                entry.2 += lo.len();
            }
        }
    }

    pub(super) fn push(&mut self, cube: &[f64]) {
        let flat = FlatCube::from_cube(cube);
        self.transition.push(flat.is_none() && monotone(cube));
        self.flat.push(flat);

        // Czesla, Molle & Schmitt, A&A 609, A39 (2018), Eqs. 10–11, N = 2.
        let third = |[a, b, c, d]: [f64; 4]| ((d - a) - 3.0 * (c - b)) / 20.0_f64.sqrt();
        for (axis, (along, across, depth)) in
            [(1, 4, 16), (4, 16, 1), (16, 1, 4)].into_iter().enumerate()
        {
            let line = |start: usize| third(std::array::from_fn(|k| cube[start + k * along]));
            self.differences[axis].push(std::array::from_fn(|i| line((across + depth) * i)));
            self.paired[axis].push(std::array::from_fn(|i| {
                third(std::array::from_fn(|j| line(depth * i + across * j)))
            }));
        }
    }

    pub(super) fn detrended_sigma(
        &self,
        indices: &[usize],
        roundoff: f64,
        max_ac: f64,
        coeffs: &[f64],
    ) -> Result<(Option<f64>, Option<f64>), String> {
        let mut band = Vec::with_capacity(4 * indices.len());
        let mut scale = |samples: &[[f64; 4]]| -> Result<f64, String> {
            band.clear();
            band.extend(indices.iter().flat_map(|&i| samples[i]));
            // Czesla et al. (2018), Eq. 28, with an estimated median.
            Ok(mad_f64(&mut band)? / GAUSSIAN_MAD_SCALE)
        };
        let mut axial = [0.0; 3];
        for (s, samples) in axial.iter_mut().zip(&self.differences) {
            *s = scale(samples)?;
        }
        let largest = axial.into_iter().fold(0.0_f64, f64::max);
        let mut joint = [0.0; 3];
        for (s, samples) in joint.iter_mut().zip(&self.paired) {
            *s = scale(samples)?;
        }
        if largest <= roundoff {
            // Sparse counts can give zero MAD on four-voxel lines but vary across planes.
            return Ok((joint.iter().all(|&s| s <= roundoff).then_some(0.0), None));
        }
        let mut smooth = None;
        if largest < max_ac / 64.0 && joint.iter().all(|&s| s < largest / 16.0) {
            // For a sinusoid the third difference is proportional to the slope at the same midpoint.
            let axis = axial.iter().position(|&s| s == largest).unwrap();
            let mut cross = 0.0;
            let mut slopes = 0.0;
            let mut thirds = 0.0;
            let mut rising = false;
            let mut falling = false;
            for &i in indices {
                let slope = coeffs[64 * i + [1, 4, 16][axis]] / max_ac;
                rising |= slope > 0.0;
                falling |= slope < 0.0;
                let third = self.differences[axis][i].iter().sum::<f64>() / largest;
                cross += slope * third;
                slopes += slope * slope;
                thirds += third * third;
            }
            // A monotone edge can also have a rank-deficient gradient.
            if cross > 0.99 * slopes.sqrt() * thirds.sqrt()
                || rising && falling && smooth_geometry(indices, coeffs, max_ac)
            {
                let mut scales = joint;
                smooth = Some(median_f64(&mut scales)?);
            }
        }
        // For separable covariance, SD(D_i D_j) = SD(D_i) SD(D_j) / sigma.
        let mut estimates = Vec::with_capacity(3);
        for (i, pair) in joint.into_iter().enumerate() {
            let a = axial[i];
            let b = axial[(i + 1) % 3];
            if pair > roundoff && a.min(b) > roundoff {
                estimates.push(a.min(b) / pair * a.max(b));
            }
        }
        // Axial differences alone can attenuate noise correlated along all three axes.
        let ordinary = if estimates.len() < 2 {
            None
        } else {
            Some(largest.max(median_f64(&mut estimates)?))
        };
        Ok((ordinary, smooth))
    }

    fn exterior(&self, dims: [usize; 3]) -> Vec<bool> {
        let strides = [dims[1] * dims[2], dims[2], 1];
        let boundary = |i: usize| {
            strides.iter().zip(dims).any(|(s, n)| {
                let k = i / s % n;
                k == 0 || k + 1 == n
            })
        };
        let neighbors = |i: usize| {
            strides.into_iter().zip(dims).flat_map(move |(s, n)| {
                let k = i / s % n;
                [(k > 0).then(|| i - s), (k + 1 < n).then_some(i + s)]
                    .into_iter()
                    .flatten()
            })
        };
        let constant = |i: usize| {
            self.flat[i]
                .as_ref()
                .filter(|c| c.steps.is_empty())
                .map(|c| c.level)
        };
        let mut exterior = vec![false; self.flat.len()];
        let mut stack = Vec::new();
        for (i, outside) in exterior.iter_mut().enumerate() {
            if boundary(i) && constant(i).is_some() {
                *outside = true;
                stack.push(i);
            }
        }
        while let Some(i) = stack.pop() {
            for j in neighbors(i) {
                if !exterior[j] && constant(j) == constant(i) {
                    exterior[j] = true;
                    stack.push(j);
                }
            }
        }

        // Test connectivity with the measured cube treated as constant. Correlated jumps
        // within it cannot supply their own evidence of a noisy region.
        self.flat
            .iter()
            .enumerate()
            .map(|(i, entry)| {
                let Some(c) = entry else { return false };
                let connected = boundary(i)
                    || neighbors(i).any(|j| exterior[j] && constant(j) == Some(c.level));
                connected
                    && !neighbors(i).any(|j| {
                        self.flat[j]
                            .as_ref()
                            .is_some_and(|other| other.level == c.level && !other.steps.is_empty())
                    })
            })
            .collect()
    }

    pub(super) fn flat_estimate(
        &self,
        dims: [usize; 3],
        active: &[usize],
        contiguous: bool,
    ) -> Result<Option<WhiteEstimate>, String> {
        // Active cubes can concentrate at transitions between flat materials.
        let transitions = active.iter().filter(|&&i| self.transition[i]).count();
        let nonflat = active.iter().filter(|&&i| self.flat[i].is_none()).count();
        let active_mostly_nonflat = active.len() >= MIN_DCT_CUBES && 2 * nonflat > active.len();
        if active_mostly_nonflat && 2 * transitions <= active.len() {
            return Ok(None);
        }
        let mut levels = Vec::new();
        let mut interior = 0;
        let mut sparse = 0;
        // Unobserved cubes can contain a shell separating padding from the object.
        let exterior = if contiguous {
            self.exterior(dims)
        } else {
            vec![false; self.flat.len()]
        };
        for (entry, outside) in self.flat.iter().zip(exterior) {
            if outside {
                continue;
            }
            interior += 1;
            if let Some(c) = entry {
                // The cap screens for flat regions. Applying it to the jump rate censors noisy cubes.
                sparse += usize::from(c.steps.len() <= 8);
                levels.push(c);
            }
        }

        // Boundary cubes contribute neither plateau samples nor evidence of a noisy interior.
        if sparse < MIN_DCT_CUBES || 2 * sparse + transitions < interior {
            return Ok(None);
        }
        // A quiet background dilutes the object's jump rate if levels are pooled.
        levels.sort_unstable_by(|a, b| a.level.total_cmp(&b.level));
        let mut small = Vec::new();
        let mut groups = Vec::new();
        for group in levels.chunk_by(|a, b| a.level == b.level) {
            match group.iter().filter(|c| c.steps.len() <= 8).count() {
                0 => {}
                n if n < MIN_DCT_CUBES => {
                    let jumps = || group.iter().flat_map(|c| &c.steps);
                    if jumps().any(|&(d, _)| d > 0.0) && jumps().any(|&(d, _)| d < 0.0) {
                        small.extend_from_slice(group);
                    }
                }
                _ => groups.push(group),
            }
        }

        let materials = groups.len() >= 2;
        let transition_dominated = active_mostly_nonflat || 2 * sparse < interior;
        if !materials && transition_dominated {
            return Ok(None);
        }
        // Short plateaus can resolve a common rounding scale together.
        if small.iter().filter(|c| c.steps.len() <= 8).count() >= MIN_DCT_CUBES {
            groups.push(&small);
        }
        let guarded = Self::jump_estimate(&groups, 2)?;
        if !transition_dominated && self.has_plateaus() {
            // An isolated flip cannot establish a jump rate at unrelated boundaries.
            groups.retain(|group| group.iter().all(|c| self.impulse_levels.contains(&c.level)));
            return Ok(Self::jump_estimate(&groups, 0)?.or(guarded));
        }
        // Pool all jumps when the spatial screen confirms at least half their power.
        if !transition_dominated
            && let Some(all) = Self::jump_estimate(&groups, 0)?
            && (self.two_bands()
                || guarded
                    .as_ref()
                    .is_some_and(|g| all.sigma <= std::f64::consts::SQRT_2 * g.sigma))
        {
            return Ok(Some(all));
        }
        // One-sided runs can leave the jump sample empty while the spectrum resolves their power.
        let mut estimate =
            guarded.or_else(|| (materials && !self.has_plateaus()).then(WhiteEstimate::default));
        if transition_dominated && let Some(f) = &mut estimate {
            f.resolution = levels
                .iter()
                .flat_map(|c| &c.steps)
                .map(|(d, _)| d.abs())
                .reduce(f64::min)
                .unwrap_or(0.0);
        }
        Ok(estimate)
    }

    fn jump_estimate(
        groups: &[&[&FlatCube]],
        brackets: usize,
    ) -> Result<Option<WhiteEstimate>, String> {
        let mut best = None;
        for group in groups {
            let residuals = || group.iter().flat_map(|c| c.steps.iter().copied());
            // Bracketing on two axes admits adjacent pairs but excludes a monotone surface.
            let (mut up, mut down): (Vec<_>, Vec<_>) = residuals()
                .filter_map(|(d, n)| (n >= brackets).then_some(d))
                .partition(|&d| d > 0.0);
            let two_sided = !up.is_empty() && !down.is_empty();
            let step = if two_sided {
                median_f64(&mut up)?.min(-median_f64(&mut down)?)
            } else {
                // Six neighbors at the baseline distinguish isolated counts from a step.
                let mut isolated: Vec<_> = residuals()
                    .filter_map(|(d, n)| (n == 3).then_some(d.abs()))
                    .collect();
                if isolated.len() < 2 {
                    continue;
                }
                median_f64(&mut isolated)?
            };
            // For rare one-level jumps, p times the squared step approximates the variance.
            let jumps = residuals().filter(|(d, _)| d.abs() <= 1.5 * step).count();
            let local = step * (jumps as f64 / (64 * group.len()) as f64).sqrt();
            if best.is_none_or(|(sigma, _)| local > sigma) {
                // Only two-sided noise supports the quantization level as a prior mean.
                let background = (two_sided && group.iter().all(|c| c.level == group[0].level))
                    .then_some(group[0].level);
                best = Some((local, background));
            }
        }
        Ok(best.map(|(sigma, background)| WhiteEstimate {
            sigma,
            background,
            resolution: 0.0,
        }))
    }

    // Boundary residuals occupy only part of the sampled volume.
    pub(super) fn residual(&self) -> f64 {
        self.excursion_norm / (self.flat.len() as f64).sqrt()
    }
}
