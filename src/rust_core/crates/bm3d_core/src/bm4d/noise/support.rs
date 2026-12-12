use super::{GAUSSIAN_MAD_SCALE, MIN_DCT_CUBES, mad_f64, median_f64};

#[derive(Default)]
pub(super) struct NoiseSamples {
    flat: Vec<Option<FlatCube>>,
    differences: [Vec<[f64; 4]>; 3],
}

struct FlatCube {
    level: f64,
    steps: [Vec<(f64, bool)>; 2],
}

impl FlatCube {
    fn from_cube(cube: &[f64]) -> Option<Self> {
        // Only sparse departures from a single quantization level qualify.
        let mut values = [0.; 64];
        values.copy_from_slice(cube);
        let level = *values.select_nth_unstable_by(32, f64::total_cmp).1;
        let mut steps = [Vec::new(), Vec::new()];
        for (i, &v) in cube.iter().enumerate() {
            if v != level {
                if steps[0].len() + steps[1].len() == 8 {
                    return None;
                }
                let parity = (i + i / 4 + i / 16) % 2;
                let isolated = [1, 4, 16].into_iter().all(|stride| {
                    matches!((i / stride) % 4, 1 | 2)
                        && cube[i - stride] == level
                        && cube[i + stride] == level
                });
                steps[parity].push((v - level, isolated));
            }
        }
        Some(Self { level, steps })
    }
}

impl NoiseSamples {
    pub(super) fn push(&mut self, cube: &[f64]) {
        self.flat.push(FlatCube::from_cube(cube));

        // Czesla et al. (2018), Eq. 11, N = 2. Each line removes a quadratic trend.
        for (axis, stride) in self.differences.iter_mut().zip([1, 4, 16]) {
            axis.push(std::array::from_fn(|i| {
                // Four parallel lines through the body diagonal.
                let start = (16 + 4 + 1 - stride) * i;
                let a = |j| cube[start + stride * j];
                (a(3) - a(0)) - 3.0 * (a(2) - a(1))
            }));
        }
    }

    pub(super) fn detrended_sigma(&self, indices: &[usize]) -> Result<f64, String> {
        let mut band = Vec::with_capacity(4 * indices.len());
        let mut sigma = 0.0_f64;
        for axis in &self.differences {
            band.clear();
            band.extend(indices.iter().flat_map(|&i| axis[i]));
            // The largest scale estimates noise SD if at least one axis has weak correlation.
            sigma = sigma.max(mad_f64(&mut band)? / (20.0_f64.sqrt() * GAUSSIAN_MAD_SCALE));
        }
        Ok(sigma)
    }

    fn exterior(&self, dims: [usize; 3], parity: usize) -> Vec<bool> {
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
                .filter(|c| c.steps[parity].is_empty())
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

        exterior
    }

    pub(super) fn flat_sigma(&self, dims: [usize; 3]) -> Result<Option<f64>, String> {
        if self.flat.iter().filter(|v| v.is_some()).count() < MIN_DCT_CUBES {
            return Ok(None);
        }
        let mut count = 0;
        let mut residuals = Vec::new();
        let mut isolated_steps = Vec::new();
        let mut interior = 0;
        // Measuring on the checkerboard used to detect padding would overcount jumps.
        for parity in 0..2 {
            let exterior = self.exterior(dims, parity);
            for (i, entry) in self.flat.iter().enumerate() {
                if exterior[i] {
                    continue;
                }
                interior += 1;
                if let Some(c) = entry {
                    count += 1;
                    for &(d, isolated) in &c.steps[1 - parity] {
                        residuals.push((c.level, d));
                        if isolated {
                            isolated_steps.push(d.abs());
                        }
                    }
                }
            }
        }
        if count < 2 * MIN_DCT_CUBES || 2 * count < interior {
            return Ok(None);
        }
        // A step edge and sparse counts can both give one-sided residuals.
        residuals.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut steps = Vec::new();
        for group in residuals.chunk_by(|a, b| a.0 == b.0) {
            if group.iter().any(|&(_, d)| d < 0.0) && group.iter().any(|&(_, d)| d > 0.0) {
                steps.extend(group.iter().map(|&(_, d)| d.abs()));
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
        Ok(Some(step * (jumps as f64 / (32 * count) as f64).sqrt()))
    }
}
