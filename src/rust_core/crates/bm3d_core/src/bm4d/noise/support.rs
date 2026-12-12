use super::{GAUSSIAN_MAD_SCALE, MIN_DCT_CUBES, mad_f64, median_f64};

#[derive(Default)]
pub(super) struct NoiseSamples {
    flat: Vec<Option<FlatCube>>,
    differences: [Vec<[f64; 4]>; 3],
    paired: [Vec<[f64; 4]>; 3],
}

struct FlatCube {
    level: f64,
    steps: Vec<(f64, bool)>,
}

impl FlatCube {
    fn from_cube(cube: &[f64]) -> Option<Self> {
        let mut values = [0.; 64];
        values.copy_from_slice(cube);
        let level = *values.select_nth_unstable_by(32, f64::total_cmp).1;
        // A strict majority identifies a unique baseline even in a noisy cube.
        if cube.iter().filter(|&&v| v == level).count() <= 32 {
            return None;
        }
        let mut steps = Vec::new();
        for (i, &v) in cube.iter().enumerate() {
            if v != level {
                let isolated = [1, 4, 16].into_iter().all(|stride| {
                    matches!((i / stride) % 4, 1 | 2)
                        && cube[i - stride] == level
                        && cube[i + stride] == level
                });
                steps.push((v - level, isolated));
            }
        }
        Some(Self { level, steps })
    }
}

impl NoiseSamples {
    pub(super) fn push(&mut self, cube: &[f64]) {
        self.flat.push(FlatCube::from_cube(cube));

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
    ) -> Result<Option<f64>, String> {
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
            return Ok(joint.iter().all(|&s| s <= roundoff).then_some(0.0));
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
        if estimates.len() < 2 {
            return Ok(None);
        }
        Ok(Some(largest.max(median_f64(&mut estimates)?)))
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

    pub(super) fn flat_sigma(&self, dims: [usize; 3]) -> Result<Option<f64>, String> {
        if self.flat.iter().flatten().count() < MIN_DCT_CUBES {
            return Ok(None);
        }
        let mut count = 0;
        let mut residuals = Vec::new();
        let mut isolated_steps = Vec::new();
        let mut interior = 0;
        let mut sparse = 0;
        for (entry, outside) in self.flat.iter().zip(self.exterior(dims)) {
            if outside {
                continue;
            }
            interior += 1;
            if let Some(c) = entry {
                // The cap screens for flat regions. Applying it to the jump rate censors noisy cubes.
                sparse += usize::from(c.steps.len() <= 8);
                count += 1;
                for &(d, isolated) in &c.steps {
                    residuals.push((c.level, d));
                    if isolated {
                        isolated_steps.push(d.abs());
                    }
                }
            }
        }
        if sparse < MIN_DCT_CUBES || 2 * sparse < interior {
            return Ok(None);
        }
        // A step edge and sparse counts can both give one-sided residuals.
        residuals.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut steps = Vec::new();
        for group in residuals.chunk_by(|a, b| a.0 == b.0) {
            // An edge can dominate one sign at a given level. Use the smaller typical jump.
            let (mut up, mut down): (Vec<_>, Vec<_>) =
                group.iter().map(|&(_, d)| d).partition(|&d| d > 0.0);
            if !up.is_empty() && !down.is_empty() {
                steps.push(median_f64(&mut up)?.min(-median_f64(&mut down)?));
            }
        }
        if steps.is_empty() {
            // Isolated departures surrounded on all six faces support a one-sided noise level.
            if isolated_steps.len() < 2 {
                return Ok(Some(0.0));
            }
            steps = isolated_steps;
        }
        let step = median_f64(&mut steps)?;
        // For rare one-level jumps, p times the squared step approximates the variance.
        let jumps = residuals
            .iter()
            .filter(|&&(_, d)| d.abs() <= 1.5 * step)
            .count();
        Ok(Some(step * (jumps as f64 / (64 * count) as f64).sqrt()))
    }
}
