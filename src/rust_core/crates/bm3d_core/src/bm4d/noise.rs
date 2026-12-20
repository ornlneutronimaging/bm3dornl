use std::{ops::Range, sync::Arc};

use ndarray::{Array2, Array3, ArrayView2, ArrayView3, s};
use rayon::prelude::*;

use crate::Bm3dFloat;

use super::transforms::{dct, spatial_cube};

mod detail;
mod rounding;
mod support;
use support::NoiseSamples;

const GAUSSIAN_MAD_SCALE: f64 = 0.6745;
// Asymptotic variance 1 / (4 * 0.6745^2 * phi(0.6745)^2) ≈ 5.44, times 1.5 safety factor.
const MAD_VARIANCE_FLOOR: f64 = 8.16;
const MAX_BLOCKS_PER_SLAB: usize = 4096;
const MAX_SPECTRUM_BYTES: usize = 32 * 1024 * 1024;
pub(super) const MIN_PLANE_BLOCKS: usize = 256;
const MIN_DCT_CUBES: usize = 8;
// Quietest fraction of interior blocks ranked by orthogonal 4-neighbor DC gradient.
const QUIET_GRADIENT_QUANTILE: f64 = 0.30;
// Modes of the 4x4x4 DCT with kz + ky + kx >= 6: noise with almost no object structure.
const fn mode4(kz: usize, ky: usize, kx: usize) -> usize {
    (kz * 4 + ky) * 4 + kx
}
const HIGH_FREQ_MODES_4: [usize; 14] = [
    mode4(2, 2, 2),
    mode4(1, 2, 3),
    mode4(1, 3, 2),
    mode4(2, 1, 3),
    mode4(2, 3, 1),
    mode4(3, 1, 2),
    mode4(3, 2, 1),
    mode4(2, 2, 3),
    mode4(2, 3, 2),
    mode4(3, 2, 2),
    mode4(1, 3, 3),
    mode4(3, 1, 3),
    mode4(3, 3, 1),
    mode4(3, 3, 3),
];
// Noise-field cell: 4 cubes (16 voxels) along y and x, 8 slabs (32 planes) along z.
const FIELD_CELL_CUBES: usize = 4;
const FIELD_BIN_SLABS: usize = 8;
const MIN_FIELD_CELLS: usize = 4;
const MIN_CELL_CUBES: usize = 32;
const MIN_SLAB_CUBES: usize = 64;
const FIELD_RANGE: (f64, f64) = (0.5, 2.0);

type SpatialGrid = ([usize; 3], Vec<f64>);
// Noise SD field, local in-plane spectrum and column map of one volume.
type FieldEstimates = (
    Option<SpatialGrid>,
    Option<InplaneSpectrum>,
    Option<ColumnMap>,
);
// In-plane spectrum cell: 16 cubes (64 voxels) along y and x, over all planes.
const SPECTRUM_CELL_CUBES: usize = 16;
const MIN_SPECTRUM_CUBES: usize = 512;
const SPECTRUM_CLIP: f64 = 8.0;
const SPECTRUM_RANGE: (f64, f64) = (0.25, 4.0);

// Column map: 4x4 in-plane block means, differenced along z, compared with 16-origin cells.
const COLUMN_CELL: usize = 16;
const MIN_COLUMN_EDGE: usize = 32;
const MIN_COLUMN_SAMPLES: u32 = 64;
const COLUMN_RANGE: (f64, f64) = (1.0, 4.0);

/// Noise SD of single voxels and of 4x4 in-plane block means over that of their neighborhood.
///
/// Both hold 1 except where a column along z stands out, such as the rotation axis of a CT
/// volume, where the excess grows with the in-plane scale.
struct ColumnMap {
    dims: [usize; 2],
    // Summed-area table of the squared voxel ratio, (rows + 1) x (cols + 1).
    voxel_sq: Vec<f64>,
    // Ratio of the 4x4 block with origin (y, x), (rows - 3) x (cols - 3).
    block: Vec<f32>,
}

impl ColumnMap {
    fn new(dims: [usize; 2], voxel: Option<Vec<f32>>, block: Option<Vec<f32>>) -> Self {
        let [rows, cols] = dims;
        let mut voxel_sq = vec![0.0_f64; (rows + 1) * (cols + 1)];
        for y in 0..rows {
            let mut row_sum = 0.0_f64;
            for x in 0..cols {
                let ratio = voxel.as_ref().map_or(1.0, |v| f64::from(v[y * cols + x]));
                row_sum += ratio * ratio;
                voxel_sq[(y + 1) * (cols + 1) + x + 1] = voxel_sq[y * (cols + 1) + x + 1] + row_sum;
            }
        }
        Self {
            dims,
            voxel_sq,
            block: block.unwrap_or_else(|| vec![1.0; (rows - 3) * (cols - 3)]),
        }
    }

    // RMS voxel ratio over the in-plane footprint of a cube.
    #[inline]
    fn voxel_ratio(&self, y: usize, x: usize, size: usize) -> f64 {
        let [rows, cols] = self.dims;
        let (y1, x1) = ((y + size).min(rows), (x + size).min(cols));
        let at = |yy: usize, xx: usize| self.voxel_sq[yy * (cols + 1) + xx];
        let sum = at(y1, x1) - at(y, x1) - at(y1, x) + at(y, x);
        (sum / ((y1 - y) * (x1 - x)) as f64).sqrt()
    }

    // Largest block ratio among the 4x4 blocks inside the footprint of a cube.
    #[inline]
    fn block_ratio(&self, y: usize, x: usize, size: usize) -> f64 {
        let [rows, cols] = [self.dims[0] - 3, self.dims[1] - 3];
        let span = size.saturating_sub(4);
        let mut ratio = 1.0_f32;
        for oy in y.min(rows - 1)..=(y + span).min(rows - 1) {
            for ox in x.min(cols - 1)..=(x + span).min(cols - 1) {
                ratio = ratio.max(self.block[oy * cols + ox]);
            }
        }
        f64::from(ratio)
    }
}

/// Local over volume noise variance of the 16 in-plane 4x4 DCT modes, per cell.
struct InplaneSpectrum {
    dims: [usize; 2],
    ratio: Vec<f64>,
}

/// Relative noise SD field `m(z, y, x)` on a coarse grid, sampled trilinearly.
#[derive(Clone)]
pub(super) struct SpatialNoiseField<F: Bm3dFloat> {
    dims: [usize; 3],
    values: Arc<[F]>,
    spectrum: Option<Arc<InplaneSpectrum>>,
    column: Option<Arc<ColumnMap>>,
    z_offset: usize,
}

impl<F: Bm3dFloat> SpatialNoiseField<F> {
    /// Uniform field: every cube keeps its plane noise SD.
    pub fn unit() -> Self {
        Self {
            dims: [1, 1, 1],
            values: Arc::from([]),
            spectrum: None,
            column: None,
            z_offset: 0,
        }
    }

    fn from_grids(
        field: Option<SpatialGrid>,
        spectrum: Option<InplaneSpectrum>,
        column: Option<ColumnMap>,
    ) -> Self {
        let (dims, values) = field.unwrap_or(([1, 1, 1], Vec::new()));
        Self {
            dims,
            values: values.into_iter().map(F::from_f64_c).collect(),
            spectrum: spectrum.map(Arc::new),
            column: column.map(Arc::new),
            z_offset: 0,
        }
    }

    #[inline]
    pub fn has_spectrum(&self) -> bool {
        self.spectrum.is_some()
    }

    /// Noise SD of the in-plane mean of a cube over that of its voxels, at least 1.
    ///
    /// It exceeds 1 where the noise of a column along z is coherent across the cube footprint.
    #[inline]
    pub fn column_excess(&self, [_, y, x]: [usize; 3], size: usize) -> f64 {
        // The block ratio describes 4x4 means, which a smaller cube does not hold.
        if size < 4 {
            return 1.0;
        }
        self.column.as_deref().map_or(1.0, |column| {
            (column.block_ratio(y, x, size) / column.voxel_ratio(y, x, size)).max(1.0)
        })
    }

    /// Root-PSD of a cube with origin `[z, y, x]`: `base` times the local in-plane ratio.
    ///
    /// Without a local spectrum `out` is a copy of `base`.
    pub fn local_psd(&self, base: &[F], size: usize, [_, y, x]: [usize; 3], out: &mut Vec<F>) {
        out.clear();
        out.extend_from_slice(base);
        let Some(spectrum) = self.spectrum.as_deref() else {
            return;
        };
        let cell = (4 * SPECTRUM_CELL_CUBES) as f64;
        let half = 0.5 * size as f64;
        let [cy, cx] = spectrum.dims;
        let locate = |center: f64, n: usize| {
            let u = (center / cell - 0.5).clamp(0.0, (n - 1) as f64);
            let lo = u.floor() as usize;
            (lo, (lo + 1).min(n - 1), u - lo as f64)
        };
        let (y0, y1, fy) = locate(y as f64 + half, cy);
        let (x0, x1, fx) = locate(x as f64 + half, cx);
        let mut ratio = [0.0_f64; 16];
        for (mode, slot) in ratio.iter_mut().enumerate() {
            let at = |iy: usize, ix: usize| spectrum.ratio[(iy * cx + ix) * 16 + mode];
            *slot = (at(y0, x0) * (1.0 - fx) + at(y0, x1) * fx) * (1.0 - fy)
                + (at(y1, x0) * (1.0 - fx) + at(y1, x1) * fx) * fy;
        }
        // Mode k of a cube of edge `size` sits at frequency index 4k / size of the 4-voxel table.
        let tap = |k: usize| {
            let f = (4.0 * k as f64 / size as f64).min(3.0);
            let lo = f.floor() as usize;
            (lo, (lo + 1).min(3), f - lo as f64)
        };
        for ky in 0..size {
            let (a0, a1, fa) = tap(ky);
            for kx in 0..size {
                let (b0, b1, fb) = tap(kx);
                let variance = (ratio[a0 * 4 + b0] * (1.0 - fb) + ratio[a0 * 4 + b1] * fb)
                    * (1.0 - fa)
                    + (ratio[a1 * 4 + b0] * (1.0 - fb) + ratio[a1 * 4 + b1] * fb) * fa;
                let scale = F::from_f64_c(variance.sqrt());
                for kz in 0..size {
                    let index = (kz * size + ky) * size + kx;
                    out[index] *= scale;
                }
            }
        }
    }

    /// Same field for a slab whose first plane is `z_offset` in the volume.
    pub fn with_z_offset(&self, z_offset: usize) -> Self {
        let mut out = self.clone();
        out.z_offset = z_offset;
        out
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        !self.values.is_empty() || self.column.is_some()
    }

    /// Relative noise SD at the center of the cube with origin `[z, y, x]` and edge `size`.
    #[inline]
    pub fn at_cube(&self, [z, y, x]: [usize; 3], size: usize) -> F {
        if !self.is_enabled() {
            return F::one();
        }
        let half = 0.5 * size as f64;
        let field = self.sample_center([
            (self.z_offset + z) as f64 + half,
            y as f64 + half,
            x as f64 + half,
        ]);
        match self.column.as_deref() {
            Some(column) => field * F::from_f64_c(column.voxel_ratio(y, x, size)),
            None => field,
        }
    }

    #[inline]
    fn sample_center(&self, center: [f64; 3]) -> F {
        if self.values.is_empty() {
            return F::one();
        }
        let cell = [
            (4 * FIELD_BIN_SLABS) as f64,
            (4 * FIELD_CELL_CUBES) as f64,
            (4 * FIELD_CELL_CUBES) as f64,
        ];
        let mut lo = [0_usize; 3];
        let mut hi = [0_usize; 3];
        let mut frac = [0.0_f64; 3];
        for axis in 0..3 {
            let last = (self.dims[axis] - 1) as f64;
            let u = (center[axis] / cell[axis] - 0.5).clamp(0.0, last);
            lo[axis] = u.floor() as usize;
            hi[axis] = (lo[axis] + 1).min(self.dims[axis] - 1);
            frac[axis] = u - lo[axis] as f64;
        }
        let [_, ny, nx] = self.dims;
        let get = |iz: usize, iy: usize, ix: usize| -> f64 {
            self.values[(iz * ny + iy) * nx + ix]
                .to_f64()
                .unwrap_or(1.0)
        };
        let [fz, fy, fx] = frac;
        let along_x =
            |iz: usize, iy: usize| get(iz, iy, lo[2]) * (1.0 - fx) + get(iz, iy, hi[2]) * fx;
        let along_y = |iz: usize| along_x(iz, lo[1]) * (1.0 - fy) + along_x(iz, hi[1]) * fy;
        F::from_f64_c(along_y(lo[0]) * (1.0 - fz) + along_y(hi[0]) * fz)
    }
}

enum DctSpectrum {
    White {
        sigma: f64,
        background: Option<f64>,
    },
    Estimated {
        sigma: f64,
        background: f64,
        shrunk_var: Vec<f64>,
        alpha: f64,
        median_active: usize,
    },
    TooFewCubes,
}

/// Noise level, 3D transform root-PSDs, spatial multiplier, and short-lag autocorrelation.
pub(super) struct NoiseProfile<F: Bm3dFloat> {
    /// Level the group mean is shrunk toward in stage two; `None` keeps the plain Wiener gain.
    pub background: Option<F>,
    pub sigma_global: F,
    pub sigma_z: Vec<F>,
    pub spatial: SpatialNoiseField<F>,
    pub psd_hard: Vec<F>,
    pub psd_wiener: Vec<F>,
    pub autocorr: [[[F; 5]; 5]; 5],
    pub colored: bool,
}

/// Mean noise SD across the planes covered by each cube along axis 0.
pub(super) fn compute_cube_sigmas<F: Bm3dFloat>(sigma_z: &[F], size: usize) -> Vec<F> {
    if sigma_z.len() < size || size == 0 {
        return Vec::new();
    }
    let first = sigma_z[0];
    if sigma_z.iter().all(|&s| s == first) {
        return vec![first; sigma_z.len() - size + 1];
    }
    (0..=sigma_z.len() - size)
        .map(|z| {
            let window = &sigma_z[z..z + size];
            let max_abs = window
                .iter()
                .fold(0.0_f64, |acc, &s| acc.max(s.to_f64().unwrap_or(0.0).abs()));
            if max_abs == 0.0 {
                return F::zero();
            }
            if !max_abs.is_finite() {
                return F::infinity();
            }
            let mean_scaled_sq = window
                .iter()
                .map(|&s| (s.to_f64().unwrap_or(0.0) / max_abs).powi(2))
                .sum::<f64>()
                / size as f64;
            F::from_f64_c(max_abs * mean_scaled_sq.sqrt())
        })
        .collect()
}

impl<F: Bm3dFloat> NoiseProfile<F> {
    /// Upper bounds on bytes held while estimating a profile and on the profile kept after.
    ///
    /// # Arguments
    ///
    /// `sizes` holds every cube edge whose spectrum the run can estimate.
    pub(super) fn estimated_bytes(
        (depth, rows, cols): (usize, usize, usize),
        slab_depth: usize,
        sizes: &[usize],
        threads: usize,
    ) -> (u64, u64) {
        let shape = (depth, rows, cols);
        let float = size_of::<F>() as u64;
        let pixels = (rows as u64).saturating_mul(cols as u64);
        let planes = |count: usize| pixels.saturating_mul(count as u64).saturating_mul(float);
        let (cy, cx) = (rows / 4 / FIELD_CELL_CUBES, cols / 4 / FIELD_CELL_CUBES);
        let field = depth >= 4 && cy >= MIN_FIELD_CELLS && cx >= MIN_FIELD_CELLS;
        // The per-plane SDs, the 3D field on its cells and up to three per-plane SD copies.
        let mut kept = float.saturating_mul(depth as u64).saturating_mul(3);
        if field {
            let bins = (depth / 4 / FIELD_BIN_SLABS).max(1) as u64;
            kept = kept.saturating_add(bins * (cy * cx) as u64 * float);
            // Column map: a summed-area table of f64 and a block ratio of f32 per pixel.
            kept = kept.saturating_add(
                ((rows as u64 + 1) * (cols as u64 + 1))
                    .saturating_mul(8)
                    .saturating_add(pixels.saturating_mul(4)),
            );
        }
        let spectra = sizes
            .iter()
            .copied()
            .chain([4])
            .map(|size| spectrum_bytes::<F>(shape, size, 16))
            .chain([spectrum_bytes::<F>(shape, 8, 8)])
            .max()
            .unwrap_or(0);
        // Highest-band Haar samples of up to 16 plane pairs, with the pair and a converted copy.
        let haar = (16 * (rows / 2) as u64 * (cols / 2) as u64 * 8).saturating_add(planes(4));
        // Column counts, plane-pair differences and their exceedances, with a converted slab.
        let field_bytes = if field {
            pixels.saturating_mul(128).saturating_add(planes(8))
        } else {
            0
        };
        // Each plane keeps up to 4096 sampled blocks while its SD is estimated.
        let block = (size_of::<[f64; 15]>() + 2 * size_of::<usize>() + size_of::<f64>() + 1) as u64;
        let slab = slab_depth.min(depth);
        let blocks = MAX_BLOCKS_PER_SLAB.min((rows / 4).saturating_mul(cols / 4)) as u64;
        let sigmas = planes(2 * slab).saturating_add(threads.min(slab) as u64 * blocks * block);
        let transient = spectra.max(haar).max(field_bytes).max(sigmas);
        (transient.saturating_add(kept), kept)
    }

    pub fn white(depth: usize, sigma: F, hard_size: usize, wiener_size: usize) -> Self {
        let mut autocorr = [[[F::zero(); 5]; 5]; 5];
        autocorr[0][0][0] = F::one();
        Self {
            background: None,
            sigma_global: sigma,
            sigma_z: vec![sigma; depth],
            spatial: SpatialNoiseField::unit(),
            psd_hard: vec![F::one(); hard_size.pow(3)],
            psd_wiener: vec![F::one(); wiener_size.pow(3)],
            autocorr,
            colored: false,
        }
    }

    pub fn cube_sigmas(&self, size: usize) -> Vec<F> {
        compute_cube_sigmas(&self.sigma_z, size)
    }

    pub fn psd(&self, is_wiener: bool) -> &[F] {
        if is_wiener {
            &self.psd_wiener
        } else {
            &self.psd_hard
        }
    }

    /// Re-estimate the stage-two root-PSD for cubes of edge `size`; a white profile stays white.
    pub fn set_wiener_size(
        &mut self,
        shape: (usize, usize, usize),
        size: usize,
        read_normalized: &mut dyn FnMut(Range<usize>) -> Result<Array3<F>, String>,
    ) -> Result<(), String> {
        let len = size.pow(3);
        if self.psd_wiener.len() == len {
            return Ok(());
        }
        let white = self.psd_wiener.iter().all(|&p| p == F::one());
        self.psd_wiener = if len == self.psd_hard.len() {
            self.psd_hard.clone()
        } else if white {
            vec![F::one(); len]
        } else {
            match estimate_3d_dct_spectrum(shape, size, 16, read_normalized)? {
                DctSpectrum::Estimated { shrunk_var, .. } => shrunk_var
                    .iter()
                    .map(|&v| F::from_f64_c(v.sqrt()))
                    .collect(),
                DctSpectrum::TooFewCubes | DctSpectrum::White { .. } => vec![F::one(); len],
            }
        };
        Ok(())
    }

    /// Estimate per-plane noise SD, 3D spatial field, 3D PSD, and 3D autocorrelation.
    pub fn estimate_streaming(
        (depth, rows, cols): (usize, usize, usize),
        slab_depth: usize,
        hard_size: usize,
        wiener_size: usize,
        read_normalized: &mut impl FnMut(Range<usize>) -> Result<Array3<F>, String>,
    ) -> Result<Self, String> {
        if depth < 4 || rows < 4 || cols < 4 {
            let sigma = estimate_haar_streaming((depth, rows, cols), read_normalized)?;
            return Ok(Self::white(depth, sigma, hard_size, wiener_size));
        }

        let (sigma_4, background_4, var4, alpha4, median_active_4) =
            match estimate_3d_dct_spectrum((depth, rows, cols), 4, 16, read_normalized)? {
                DctSpectrum::Estimated {
                    sigma,
                    background,
                    shrunk_var,
                    alpha,
                    median_active,
                } => (sigma, background, shrunk_var, alpha, median_active),
                DctSpectrum::White { sigma, background } => {
                    let mut profile =
                        Self::white(depth, F::from_f64_c(sigma), hard_size, wiener_size);
                    profile.background = background.map(F::from_f64_c);
                    return Ok(profile);
                }
                DctSpectrum::TooFewCubes => {
                    let sigma = estimate_haar_streaming((depth, rows, cols), read_normalized)?;
                    return Ok(Self::white(depth, sigma, hard_size, wiener_size));
                }
            };
        if !sigma_4.is_finite() {
            return Err("normalized sigma must be finite and nonnegative".into());
        }
        if sigma_4 == 0.0 {
            return Ok(Self::white(depth, F::zero(), hard_size, wiener_size));
        }

        let psd_from_size = |size: usize,
                             read: &mut dyn FnMut(Range<usize>) -> Result<Array3<F>, String>|
         -> Result<Vec<F>, String> {
            if size == 4 {
                return Ok(var4.iter().map(|&v| F::from_f64_c(v.sqrt())).collect());
            }
            match estimate_3d_dct_spectrum((depth, rows, cols), size, 16, read)? {
                DctSpectrum::Estimated { shrunk_var, .. } => Ok(shrunk_var
                    .iter()
                    .map(|&v| F::from_f64_c(v.sqrt()))
                    .collect()),
                DctSpectrum::TooFewCubes | DctSpectrum::White { .. } => {
                    Ok(vec![F::one(); size.pow(3)])
                }
            }
        };
        let psd_hard = psd_from_size(hard_size, read_normalized)?;
        let psd_wiener = if wiener_size == hard_size {
            psd_hard.clone()
        } else {
            psd_from_size(wiener_size, read_normalized)?
        };

        let mut autocorr = [[[F::zero(); 5]; 5]; 5];
        autocorr[0][0][0] = F::one();
        let mut colored = alpha4 > 0.0;
        if colored && depth >= 8 && rows >= 8 && cols >= 8 {
            match estimate_3d_dct_spectrum((depth, rows, cols), 8, 8, read_normalized)? {
                DctSpectrum::Estimated {
                    shrunk_var: var8,
                    alpha: alpha8,
                    ..
                } if alpha8 > 0.0 => {
                    autocorr = autocorr_from_dct8(&var8);
                }
                // Too few 8-voxel cubes: the lag table stays the identity.
                DctSpectrum::TooFewCubes => {}
                DctSpectrum::Estimated { .. } | DctSpectrum::White { .. } => {
                    colored = false;
                }
            }
        }

        let spatial = if median_active_4 >= MIN_PLANE_BLOCKS {
            let (field, spectrum, column) =
                estimate_noise_field((depth, rows, cols), &var4, read_normalized)?;
            SpatialNoiseField::from_grids(field, spectrum, column)
        } else {
            SpatialNoiseField::unit()
        };

        // Parseval ratio between the 15 in-plane 4x4 AC modes and total 3D variance.
        let mut inplane_ac_sum = 0.0;
        for ky in 0..4 {
            for kx in 0..4 {
                if ky == 0 && kx == 0 {
                    continue;
                }
                let mean_kz = (0..4).map(|kz| var4[(kz * 4 + ky) * 4 + kx]).sum::<f64>() * 0.25;
                inplane_ac_sum += mean_kz;
            }
        }
        let c_ac = (inplane_ac_sum / 15.0).sqrt().max(1e-12);

        let mut sigma_global = F::from_f64_c(sigma_4);
        let mut sigma_z = vec![sigma_global; depth];
        if median_active_4 >= MIN_PLANE_BLOCKS {
            let basis4 = dct::<f64>(4);
            let mut plane_sigmas = Vec::with_capacity(depth);
            let step = slab_depth.max(1).min(depth);
            for start in (0..depth).step_by(step) {
                let end = (start + step).min(depth);
                let slab = read_normalized(start..end)?;
                let chunk: Result<Vec<f64>, String> = (0..slab.dim().0)
                    .into_par_iter()
                    .map(|dz| {
                        Ok(estimate_plane_sigma_2d(
                            slab.index_axis(ndarray::Axis(0), dz),
                            start + dz,
                            &spatial,
                            &basis4,
                        )? / c_ac)
                    })
                    .collect();
                plane_sigmas.extend(chunk?);
            }
            let max_s = plane_sigmas.iter().copied().fold(0.0_f64, f64::max);
            if max_s > 0.0 && max_s.is_finite() {
                let scaled_mean =
                    plane_sigmas.iter().map(|&s| s / max_s).sum::<f64>() / depth as f64;
                let scaled_var = plane_sigmas
                    .iter()
                    .map(|&s| (s / max_s - scaled_mean).powi(2))
                    .sum::<f64>()
                    / depth as f64;
                let cv = if scaled_mean > 0.0 {
                    scaled_var.sqrt() / scaled_mean
                } else {
                    0.0
                };
                let effective_blocks = (QUIET_GRADIENT_QUANTILE * median_active_4 as f64).max(32.0);
                let cv_floor = 3.0 * 1.36 / (15.0 * effective_blocks).sqrt();
                let rms = max_s
                    * (plane_sigmas
                        .iter()
                        .map(|&s| (s / max_s).powi(2))
                        .sum::<f64>()
                        / depth as f64)
                        .sqrt();
                if !rms.is_finite() {
                    return Err("normalized sigma must be finite and nonnegative".into());
                }
                sigma_global = F::from_f64_c(rms);
                if cv > cv_floor {
                    sigma_z = plane_sigmas
                        .into_iter()
                        .map(|s| F::from_f64_c(s.max(0.25 * rms)))
                        .collect();
                } else {
                    sigma_z.fill(sigma_global);
                }
            } else if !max_s.is_finite() {
                return Err("normalized sigma must be finite and nonnegative".into());
            }
        }

        Ok(Self {
            background: Some(F::from_f64_c(background_4)),
            sigma_global,
            sigma_z,
            spatial,
            psd_hard,
            psd_wiener,
            autocorr,
            colored,
        })
    }
}

/// Estimate noise sigma in input units using 3D DCT subband MAD with constant-padding exclusion.
///
/// Samples up to 16 evenly spaced slabs. Unsupported spectra use third differences.
/// Below eight cubes or four samples per axis, the finest Haar HHH band supplies the estimate.
/// The scale-only fallback drops the correlation model.
///
/// # Returns
///
/// For flat regions, sigma is the largest supported post-rounding standard deviation
/// across intensity levels, in input units.
/// Returns zero below two samples per axis and NaN for nonfinite coefficients.
///
/// Compact clusters of about five or more voxels at an existing intensity can
/// look like real inclusions. A zero estimate leaves them unfiltered. Supply
/// a positive sigma in input units when denoising such volumes.
///
/// Integer volumes in [0, 255] with plateaus joined by smooth transitions 1.1 to
/// 2.5 voxels wide, varied rounding phases and no fine-scale or single-axis
/// variation beyond rounding return the SD of rounding on those transitions
/// over all voxels.
///
/// Filtering measures its own noise profile. The sigma a run reports can differ
/// from this estimate.
pub fn estimate_noise_sigma_3d<F: Bm3dFloat>(volume: ArrayView3<F>) -> F {
    if let Some(sigma) = rounding::rounding_sigma(volume) {
        return F::from_f64_c(sigma);
    }
    let (depth, rows, cols) = volume.dim();
    if depth < 2 || rows < 2 || cols < 2 {
        return F::zero();
    }
    let mut read = |range: Range<usize>| Ok(volume.slice(s![range, .., ..]).to_owned());
    if depth < 4 || rows < 4 || cols < 4 {
        return estimate_haar_streaming((depth, rows, cols), &mut read)
            .unwrap_or_else(|_| F::nan());
    }
    match estimate_3d_dct_spectrum((depth, rows, cols), 4, 16, &mut read) {
        Ok(DctSpectrum::Estimated { sigma, .. } | DctSpectrum::White { sigma, .. }) => {
            let value = F::from_f64_c(sigma);
            if value.is_finite() { value } else { F::nan() }
        }
        Ok(DctSpectrum::TooFewCubes) => {
            estimate_haar_streaming((depth, rows, cols), &mut read).unwrap_or_else(|_| F::nan())
        }
        Err(_) => F::nan(),
    }
}

fn sample_slab_start(sample: usize, blocks: usize, samples: usize, size: usize) -> usize {
    size * (sample * (blocks - 1) / (samples - 1).max(1))
}

/// Select low-gradient interior indices using 4-neighbor DC differences on a 2D block grid.
fn quiet_grid_indices(dc: &[f64], active: &[bool], gh: usize, gw: usize) -> Vec<usize> {
    if gh < 3 || gw < 3 {
        return Vec::new();
    }
    let mut candidates: Vec<(f64, usize)> = Vec::new();
    for r in 1..gh - 1 {
        for c in 1..gw - 1 {
            let idx = r * gw + c;
            let up = (r - 1) * gw + c;
            let down = (r + 1) * gw + c;
            let left = r * gw + (c - 1);
            let right = r * gw + (c + 1);
            if active[idx] && active[up] && active[down] && active[left] && active[right] {
                let center = dc[idx];
                let grad = (dc[up] - center).abs()
                    + (dc[down] - center).abs()
                    + (dc[left] - center).abs()
                    + (dc[right] - center).abs();
                if grad.is_finite() {
                    candidates.push((grad, idx));
                }
            }
        }
    }
    if candidates.len() < 64 {
        return Vec::new();
    }
    let keep = ((candidates.len() as f64 * QUIET_GRADIENT_QUANTILE).round() as usize)
        .clamp(32, candidates.len());
    let cmp = |a: &(f64, usize), b: &(f64, usize)| {
        a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
    };
    let (_, &mut (cutoff, _), _) = candidates.select_nth_unstable_by(keep - 1, cmp);
    candidates
        .into_iter()
        .filter(|&(g, _)| g <= cutoff)
        .map(|(_, idx)| idx)
        .collect()
}

/// Sampled slabs and in-plane block strides of one DCT spectrum estimate.
struct SpectrumGrid {
    z_blocks: usize,
    samples: usize,
    ny: usize,
    nx: usize,
    stride_y: usize,
    stride_x: usize,
    gy: usize,
    gx: usize,
}

/// `None` where too few cubes fit or their coefficients would exceed `MAX_SPECTRUM_BYTES`.
fn spectrum_grid(
    (depth, rows, cols): (usize, usize, usize),
    size: usize,
    max_slabs: usize,
) -> Result<Option<SpectrumGrid>, String> {
    let z_blocks = depth / size;
    let samples = z_blocks.min(max_slabs);
    let ny = rows / size;
    let nx = cols / size;
    let len = size.checked_pow(3).ok_or("cube_size is too large")?;
    if samples == 0 || ny == 0 || nx == 0 {
        return Ok(None);
    }

    let total_xy = ny * nx;
    let bytes_per_cube = len.saturating_mul(std::mem::size_of::<f64>()).max(8);
    let max_blocks_per_slab =
        (MAX_SPECTRUM_BYTES / samples.max(1) / bytes_per_cube).min(MAX_BLOCKS_PER_SLAB);
    if max_blocks_per_slab == 0 {
        return Ok(None);
    }
    let common_stride =
        ((total_xy as f64 / max_blocks_per_slab as f64).sqrt().ceil() as usize).max(1);
    let mut stride_y = common_stride.min(ny);
    let max_gx = (max_blocks_per_slab / ny.div_ceil(stride_y).max(1)).max(1);
    let mut stride_x = common_stride.max(nx.div_ceil(max_gx)).min(nx);
    while ny.div_ceil(stride_y) * nx.div_ceil(stride_x) > max_blocks_per_slab {
        if ny.div_ceil(stride_y) >= nx.div_ceil(stride_x) && stride_y < ny {
            stride_y += 1;
        } else if stride_x < nx {
            stride_x += 1;
        } else {
            break;
        }
    }
    let gy = ny.div_ceil(stride_y);
    let gx = nx.div_ceil(stride_x);
    let Some(sampled_cubes) = samples.checked_mul(gy).and_then(|n| n.checked_mul(gx)) else {
        return Ok(None);
    };
    let Some(total_bytes) = sampled_cubes.checked_mul(bytes_per_cube) else {
        return Ok(None);
    };
    if sampled_cubes < MIN_DCT_CUBES || total_bytes > MAX_SPECTRUM_BYTES {
        return Ok(None);
    }
    Ok(Some(SpectrumGrid {
        z_blocks,
        samples,
        ny,
        nx,
        stride_y,
        stride_x,
        gy,
        gx,
    }))
}

/// Upper bound on bytes held by one spectrum estimate, including its read slab.
fn spectrum_bytes<F: Bm3dFloat>(
    shape: (usize, usize, usize),
    size: usize,
    max_slabs: usize,
) -> u64 {
    let Ok(Some(grid)) = spectrum_grid(shape, size, max_slabs) else {
        return 0;
    };
    let (_, rows, cols) = shape;
    let blocks = (grid.gy * grid.gx) as u64;
    let cubes = grid.samples as u64 * blocks;
    // Vectors filled by pushes grow to the next power of two.
    let pushed = cubes.next_power_of_two().max(8);
    // Coefficients, a selection and one band, plus three index lists filled by pushes.
    let mut bytes = cubes * (8 * size.pow(3) as u64 + 2 * 8) + pushed * 3 * 8;
    if size == 4 {
        bytes += pushed * NoiseSamples::record_bytes() as u64
            + cubes * NoiseSamples::analysis_bytes() as u64;
    }
    // A slab one cube deep, its converted copy, and the block grids of that slab.
    let slab = (2 * size * size_of::<F>()) as u64 * (rows as u64).saturating_mul(cols as u64);
    bytes.saturating_add(slab).saturating_add(blocks * 64)
}

fn estimate_3d_dct_spectrum<F: Bm3dFloat>(
    shape: (usize, usize, usize),
    size: usize,
    max_slabs: usize,
    read: &mut (impl FnMut(Range<usize>) -> Result<Array3<F>, String> + ?Sized),
) -> Result<DctSpectrum, String> {
    let Some(SpectrumGrid {
        z_blocks,
        samples,
        ny,
        nx,
        stride_y,
        stride_x,
        gy,
        gx,
    }) = spectrum_grid(shape, size, max_slabs)?
    else {
        return Ok(DctSpectrum::TooFewCubes);
    };
    let len = size.pow(3);
    let total_xy = ny * nx;
    let sampled_cubes = samples * gy * gx;
    let basis = dct::<f64>(size);

    // Store each sampled cube once in a flat buffer and select subsets by cube index.
    let mut coeffs_flat = Vec::with_capacity(sampled_cubes * len);
    let mut support = NoiseSamples::default();
    let mut interior = Vec::new();
    let mut edges = [0_usize; 3];
    let mut active_indices = Vec::new();
    let mut quiet_indices = Vec::new();
    let mut plane_active_counts = Vec::with_capacity(samples);
    let mut cube = vec![0.0_f64; len];
    let mut scratch = vec![0.0_f64; size];

    for sample in 0..samples {
        let z0 = sample_slab_start(sample, z_blocks, samples, size);
        let slab = read(z0..z0 + size)?;
        if slab.iter().any(|v| !v.is_finite()) {
            return Err("normalized sigma must be finite and nonnegative".into());
        }
        let slab_cube_base = coeffs_flat.len() / len;
        let mut slab_dc = Vec::with_capacity(gy * gx);
        let mut slab_act = Vec::with_capacity(gy * gx);
        let mut slab_active = 0_usize;

        for by in (0..ny).step_by(stride_y) {
            for bx in (0..nx).step_by(stride_x) {
                let y0 = by * size;
                let x0 = bx * size;
                let half = (size / 2).max(1);
                let mut octant_lo = [f64::INFINITY; 8];
                let mut octant_hi = [f64::NEG_INFINITY; 8];
                for dz in 0..size {
                    let oz = usize::from(dz >= half) * 4;
                    for dy in 0..size {
                        let oy = usize::from(dy >= half) * 2;
                        for dx in 0..size {
                            let oct = oz + oy + usize::from(dx >= half);
                            let v = slab[[dz, y0 + dy, x0 + dx]].to_f64().unwrap_or(f64::NAN);
                            octant_lo[oct] = octant_lo[oct].min(v);
                            octant_hi[oct] = octant_hi[oct].max(v);
                            cube[(dz * size + dy) * size + dx] = v;
                        }
                    }
                }
                let is_active = octant_lo.iter().zip(&octant_hi).all(|(lo, hi)| hi > lo);
                if size == 4 {
                    support.record_levels(&cube, octant_lo, octant_hi);
                    support.push(&cube);
                    let lo = octant_lo.into_iter().fold(f64::INFINITY, f64::min);
                    let hi = octant_hi.into_iter().fold(f64::NEG_INFINITY, f64::max);
                    let axes = support.edge_axes(&cube, lo, hi);
                    if is_active {
                        if !axes.contains(&true) {
                            interior.push(coeffs_flat.len() / len);
                        }
                        for (count, edge) in edges.iter_mut().zip(axes) {
                            *count += usize::from(edge);
                        }
                    }
                }
                spatial_cube(&mut cube, basis.view(), &mut scratch);
                if cube.iter().any(|v| !v.is_finite()) {
                    return Err("normalized sigma must be finite and nonnegative".into());
                }
                let cube_index = coeffs_flat.len() / len;
                coeffs_flat.extend_from_slice(&cube);
                slab_dc.push(cube[0]);
                slab_act.push(is_active);
                if is_active {
                    slab_active += 1;
                    active_indices.push(cube_index);
                }
            }
        }
        let slab_sampled = slab_dc.len();
        let scaled_active = (slab_active * total_xy)
            .checked_div(slab_sampled)
            .unwrap_or(0);
        plane_active_counts.push(scaled_active);

        if scaled_active >= MIN_PLANE_BLOCKS {
            for local_idx in quiet_grid_indices(&slab_dc, &slab_act, gy, gx) {
                quiet_indices.push(slab_cube_base + local_idx);
            }
        }
    }

    let total_cubes = coeffs_flat.len() / len;
    if total_cubes < MIN_DCT_CUBES {
        return Ok(DctSpectrum::TooFewCubes);
    }

    // A step in a quarter of the cubes along one axis can shift a subband quartile.
    let has_flat = support.has_flat_support();
    let contaminated = has_flat
        && active_indices.len() >= MIN_DCT_CUBES
        && edges.iter().any(|&n| 4 * n >= active_indices.len());
    let mut correction = None;
    let mut residual = 0.0;
    let mut local = 0.0;
    if has_flat {
        let adjacent = [samples == z_blocks, stride_y == 1, stride_x == 1];
        let impulses = support.impulse_sigma([samples, gy, gx], adjacent);
        if impulses == Some(0.0) && !support.two_sided_steps() {
            return Ok(DctSpectrum::White {
                sigma: 0.,
                background: None,
            });
        }
        let thin = interior.len() < MIN_DCT_CUBES;
        if contaminated && !thin {
            active_indices = interior;
            quiet_indices.clear();
        }
        let contiguous = adjacent.into_iter().all(|a| a);
        let flat = support.flat_estimate([samples, gy, gx], &active_indices, contiguous)?;
        // For thin objects prefer a sub-step face contrast, or one that reveals
        // at least twice the noise power measured on the plateaus.
        if thin
            && let Some(sigma) = support.face_sigma()
            && flat.as_ref().is_none_or(|f| {
                sigma <= f.resolution || sigma >= std::f64::consts::SQRT_2 * f.sigma
            })
        {
            return Ok(DctSpectrum::White {
                sigma,
                background: None,
            });
        }
        local = support.residual().max(impulses.unwrap_or_default());
        if let Some(f) = flat {
            // Within-band variation can disprove a noiseless fit. It samples boundary
            // cubes preferentially, so it cannot supersede a measured plateau variance.
            if f.sigma > 0.0 || local == 0.0 {
                if f.resolution == 0.0 {
                    return Ok(DctSpectrum::White {
                        sigma: f.sigma,
                        background: f.background,
                    });
                }
                // On a broad transition the spectrum can resolve noise below one quantization step.
                correction = Some(f);
            } else {
                residual = local;
            }
        }
    }
    let white = |sigma: f64, correction: Option<support::WhiteEstimate>| {
        if let Some(f) = correction
            && sigma > f.resolution
        {
            return DctSpectrum::White {
                sigma: f.sigma,
                background: f.background,
            };
        }
        DctSpectrum::White {
            sigma: if sigma == 0.0 {
                local
            } else {
                sigma.max(residual)
            },
            background: None,
        }
    };
    if active_indices.len() < MIN_DCT_CUBES && residual > 0.0 {
        return Ok(white(residual, correction));
    }
    let median_active = median_usize(&mut plane_active_counts);
    let all_indices: Vec<usize>;
    let selected: &[usize] = if median_active >= MIN_PLANE_BLOCKS && quiet_indices.len() >= 64 {
        &quiet_indices
    } else if active_indices.len() >= MIN_DCT_CUBES {
        &active_indices
    } else {
        all_indices = (0..total_cubes).collect();
        &all_indices
    };
    let count = selected.len();

    let mut sigmas = vec![0.0_f64; len];
    let mut band = Vec::with_capacity(count);
    band.extend(selected.iter().map(|&idx| coeffs_flat[idx * len]));
    let background = if count > 0 {
        median_f64(&mut band)? / (size as f64).powf(1.5)
    } else {
        0.0
    };
    for (k, slot) in sigmas.iter_mut().enumerate().skip(1) {
        band.clear();
        band.extend(selected.iter().map(|&idx| coeffs_flat[idx * len + k]));
        *slot = mad_f64(&mut band)? / GAUSSIAN_MAD_SCALE;
    }
    let max_ac = sigmas[1..].iter().copied().fold(0.0_f64, f64::max);
    if max_ac <= 0.0 {
        return Ok(if local > 0.0 {
            white(local, correction)
        } else {
            DctSpectrum::TooFewCubes
        });
    }

    // Separable low-frequency extrapolation for the 3D DC variance, scaled by max_ac.
    let idx = |kz: usize, ky: usize, kx: usize| (kz * size + ky) * size + kx;
    let v100 = (sigmas[idx(1, 0, 0)] / max_ac).powi(2);
    let v010 = (sigmas[idx(0, 1, 0)] / max_ac).powi(2);
    let v001 = (sigmas[idx(0, 0, 1)] / max_ac).powi(2);
    let v110 = (sigmas[idx(1, 1, 0)] / max_ac).powi(2);
    let v101 = (sigmas[idx(1, 0, 1)] / max_ac).powi(2);
    let v011 = (sigmas[idx(0, 1, 1)] / max_ac).powi(2);
    let s1 = (v100 + v010 + v001) / 3.0;
    let s2 = (v110 + v101 + v011) / 3.0;
    // Mixed-mode power must resolve the denominator above the MAD sampling floor.
    let unsupported = s2 <= s1 * (MAD_VARIANCE_FLOOR / count as f64).min(0.1);
    if size == 4 {
        // Centered DC spread keeps the roundoff threshold invariant to an intensity offset.
        band.clear();
        band.extend(
            selected
                .iter()
                .map(|&i| (coeffs_flat[i * len] / 8.0 - background).abs()),
        );
        let roundoff = 4.0 * F::epsilon().to_f64().unwrap() * median_f64(&mut band)?.max(max_ac);
        // Oblique structure and correlated noise both excite mixed modes. Quiet cubes miss steep slopes.
        let active = if active_indices.len() >= MIN_DCT_CUBES {
            &active_indices[..]
        } else {
            selected
        };
        let (ordinary, smooth) = support.detrended_sigma(active, roundoff, max_ac, &coeffs_flat)?;
        if ordinary.is_some() || smooth.is_some() {
            // A constant slope shifts the subband medians without increasing their MAD.
            let modes = [1, 4, 16, 2, 8, 32];
            let mut center = [0.0; 6];
            for (slot, k) in center.iter_mut().zip(modes) {
                band.clear();
                band.extend(active.iter().map(|&i| coeffs_flat[i * len + k]));
                *slot = median_f64(&mut band)?;
            }
            band.clear();
            for &i in active {
                let cube = &coeffs_flat[i * len..];
                let energy = modes
                    .into_iter()
                    .zip(center)
                    .fold(0.0_f64, |r, (k, m)| r.hypot(cube[k] - m));
                band.push(energy);
            }
            // Parseval gives a total noise RMS of sqrt(64) * sigma in a 4-cube.
            let contrast = median_f64(&mut band)?;
            let supported = |s| unsupported || s == 0.0 || contrast > 8.0 * s;
            if let Some(sigma) = smooth
                && supported(sigma)
                && correction.is_none()
            {
                // A 4³ transform sums 64 samples. DC coefficients are eight times the cube means.
                let means = active.iter().map(|&i| coeffs_flat[i * len] / 8.0);
                let lo = means.clone().fold(f64::INFINITY, f64::min);
                let hi = means.fold(f64::NEG_INFINITY, f64::max);
                correction = Some(support::WhiteEstimate {
                    sigma,
                    background: None,
                    resolution: 64.0 * F::epsilon().to_f64().unwrap() * (hi - lo),
                });
            }
            if let Some(scale) = ordinary
                && supported(scale)
            {
                return Ok(white(scale, correction));
            }
        }
    }
    if unsupported {
        // Larger cubes supply correlations only. Unresolved power gives no evidence for color.
        return Ok(white(median_f64(&mut sigmas[1..])?, correction));
    }
    let dc_var = (s1 * s1 / s2).max(v100).max(v010).max(v001);
    sigmas[0] = max_ac * dc_var.sqrt();
    if sigmas.iter().any(|s| !s.is_finite()) {
        return Err("normalized sigma must be finite and nonnegative".into());
    }

    let max_s = sigmas.iter().copied().fold(0.0_f64, f64::max);
    if max_s <= 0.0 {
        return Ok(DctSpectrum::Estimated {
            sigma: 0.0,
            background: 0.0,
            shrunk_var: vec![1.0; len],
            alpha: 0.0,
            median_active,
        });
    }
    let scaled_mean_var = sigmas.iter().map(|&s| (s / max_s).powi(2)).sum::<f64>() / len as f64;
    let sigma = max_s * scaled_mean_var.sqrt();
    if !sigma.is_finite() {
        return Err("normalized sigma must be finite and nonnegative".into());
    }
    if contaminated || sigma < residual || correction.is_some_and(|f| sigma > f.resolution) {
        // Boundary cubes bias the larger grids used to infer correlations.
        return Ok(white(sigma, correction));
    }
    let raw_psd_var: Vec<f64> = sigmas
        .iter()
        .map(|&s| (s / max_s).powi(2) / scaled_mean_var)
        .collect();

    // Empirical Bayes shrinkage toward white noise (1.0) under finite-sample MAD variance.
    let ac_len = (len - 1) as f64;
    let ac_mean = raw_psd_var[1..].iter().sum::<f64>() / ac_len;
    let psd_dispersion = raw_psd_var[1..]
        .iter()
        .map(|&v| (v - ac_mean).powi(2))
        .sum::<f64>()
        / ac_len;
    let noise_floor = MAD_VARIANCE_FLOOR / count as f64;
    let alpha = if psd_dispersion > noise_floor {
        (1.0 - noise_floor / psd_dispersion).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut shrunk_var: Vec<f64> = raw_psd_var
        .into_iter()
        .map(|v| (1.0 - alpha) + alpha * v)
        .collect();
    let norm = shrunk_var.iter().sum::<f64>() / len as f64;
    if norm > 0.0 {
        for v in &mut shrunk_var {
            *v /= norm;
        }
    }

    Ok(DctSpectrum::Estimated {
        sigma,
        background,
        shrunk_var,
        alpha,
        median_active,
    })
}

/// Estimate the relative noise SD field from high-order DCT energy of every 4x4x4 cube.
///
/// Each cell takes the median energy of its cubes over the slab median. The second result
/// is the local in-plane spectrum. Either is `None` when the volume is too small or the
/// cell values vary no more than their sampling error.
///
/// # References
///
/// Maggioni and Foi 2012, Proc. SPIE 8296, 82960O (spatially varying noise SD);
/// Donoho and Johnstone 1994, Biometrika 81(3), §3 (robust high-frequency estimate).
fn estimate_noise_field<F: Bm3dFloat>(
    (depth, rows, cols): (usize, usize, usize),
    psd_variance: &[f64],
    read: &mut dyn FnMut(Range<usize>) -> Result<Array3<F>, String>,
) -> Result<FieldEstimates, String> {
    let (gz, gy, gx) = (depth / 4, rows / 4, cols / 4);
    let (cy, cx) = (gy / FIELD_CELL_CUBES, gx / FIELD_CELL_CUBES);
    if gz == 0 || cy < MIN_FIELD_CELLS || cx < MIN_FIELD_CELLS {
        return Ok((None, None, None));
    }
    let mut spectrum = SpectrumSums::new(gy, gx);
    let mut columns = ColumnCounts::new(depth, rows, cols);
    let bins = (gz / FIELD_BIN_SLABS).max(1);
    let basis = dct::<f64>(4);
    let mut values = vec![1.0_f64; bins * cy * cx];
    let mut valid = vec![false; bins * cy * cx];
    let mut cells: Vec<Vec<f64>> = vec![Vec::new(); cy * cx];
    let mut halves = Vec::new();
    let mut split_sq = 0.0_f64;
    let mut valid_count = 0_usize;

    for bin in 0..bins {
        let first = bin * FIELD_BIN_SLABS;
        let last = if bin + 1 == bins {
            gz
        } else {
            first + FIELD_BIN_SLABS
        };
        cells.iter_mut().for_each(Vec::clear);
        for slab_index in first..last {
            let slab = read(4 * slab_index..4 * slab_index + 4)?;
            let (energies, inplane) = slab_high_frequency_energies(slab.view(), &basis, gy, gx)?;
            spectrum.add_slab(slab_index % 2, &energies, &inplane, gx)?;
            columns.add_slab(slab.view());
            let mut active: Vec<f64> = energies.iter().copied().filter(|&e| e >= 0.0).collect();
            if active.len() < MIN_SLAB_CUBES {
                continue;
            }
            let base = median_f64(&mut active)?;
            if base <= 0.0 {
                continue;
            }
            for by in 0..cy * FIELD_CELL_CUBES {
                for bx in 0..cx * FIELD_CELL_CUBES {
                    let energy = energies[by * gx + bx];
                    if energy >= 0.0 {
                        cells[(by / FIELD_CELL_CUBES) * cx + bx / FIELD_CELL_CUBES]
                            .push(energy / base);
                    }
                }
            }
        }
        for (cell, energies) in cells.iter_mut().enumerate() {
            if energies.len() < MIN_CELL_CUBES {
                continue;
            }
            // Interleaved halves give the sampling error of the cell median.
            let mut split = [0.0_f64; 2];
            for (parity, slot) in split.iter_mut().enumerate() {
                halves.clear();
                halves.extend(energies.iter().skip(parity).step_by(2));
                *slot = median_f64(&mut halves)?.sqrt();
            }
            split_sq += (split[0] - split[1]).powi(2);
            valid_count += 1;
            values[bin * cy * cx + cell] = median_f64(energies)?.sqrt();
            valid[bin * cy * cx + cell] = true;
        }
    }

    let spectrum = spectrum.finish(psd_variance);
    let column = columns.finish()?;
    if valid_count < MIN_FIELD_CELLS * MIN_FIELD_CELLS {
        return Ok((None, spectrum, column));
    }
    let n = valid_count as f64;
    let observed = || {
        values
            .iter()
            .zip(&valid)
            .filter_map(|(&v, &ok)| ok.then_some(v))
    };
    let mean = observed().sum::<f64>() / n;
    let spread = observed().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    let sampling = split_sq / n / 4.0;
    if !spread.is_finite() || spread <= 4.0 * sampling {
        return Ok((None, spectrum, column));
    }
    // Empirical Bayes shrinkage toward the uniform field (Efron and Morris 1973, JASA 68).
    let alpha = 1.0 - sampling / spread;

    for plane in 0..bins {
        let range = plane * cy * cx..(plane + 1) * cy * cx;
        smooth_valid_cells(&mut values[range.clone()], &mut valid[range], cy, cx);
    }
    for value in &mut values {
        *value = (1.0 + alpha * (*value - 1.0)).clamp(FIELD_RANGE.0, FIELD_RANGE.1);
    }
    Ok((Some(([bins, cy, cx], values)), spectrum, column))
}

/// How often a z-difference at an in-plane position exceeds the median of its cell.
struct CountGrid {
    dims: [usize; 2],
    above: Vec<u32>,
    samples: Vec<u32>,
}

impl CountGrid {
    fn new(dims: [usize; 2]) -> Self {
        Self {
            dims,
            above: vec![0; dims[0] * dims[1]],
            samples: vec![0; dims[0] * dims[1]],
        }
    }

    // `differences`: absolute differences of the adjacent plane pairs at every position.
    fn add(&mut self, differences: &[Vec<f64>; 3]) {
        let [oy, ox] = self.dims;
        let hits: Vec<Vec<(usize, u32)>> = (0..oy.div_ceil(COLUMN_CELL))
            .into_par_iter()
            .map(|cell_y| {
                let ys = cell_y * COLUMN_CELL..((cell_y + 1) * COLUMN_CELL).min(oy);
                let mut out = Vec::new();
                let mut band = Vec::new();
                for x0 in (0..ox).step_by(COLUMN_CELL) {
                    let xs = x0..(x0 + COLUMN_CELL).min(ox);
                    band.clear();
                    for y in ys.clone() {
                        for x in xs.clone() {
                            band.extend(differences.iter().map(|d| d[y * ox + x]));
                        }
                    }
                    let Ok(median) = median_f64(&mut band) else {
                        continue;
                    };
                    if median <= 0.0 || median.is_nan() {
                        continue;
                    }
                    for y in ys.clone() {
                        for x in xs.clone() {
                            let index = y * ox + x;
                            let count = differences
                                .iter()
                                .map(|d| u32::from(d[index] > median))
                                .sum();
                            out.push((index, count));
                        }
                    }
                }
                out
            })
            .collect();
        for (index, count) in hits.into_iter().flatten() {
            self.above[index] += count;
            self.samples[index] += 3;
        }
    }

    /// SD ratio where the 3x3 mean exceedance rate passes the universal threshold, else 1.
    ///
    /// The ratio of a flagged position comes from its own rate, so a narrow column keeps its peak.
    ///
    /// # References
    ///
    /// Donoho and Johnstone 1994, Biometrika 81(3), §2 (universal threshold).
    fn ratios(&self) -> Result<Option<Vec<f32>>, String> {
        let [oy, ox] = self.dims;
        let valid = |index: usize| self.samples[index] >= MIN_COLUMN_SAMPLES;
        let rate = |index: usize| f64::from(self.above[index]) / f64::from(self.samples[index]);
        let smooth: Vec<f64> = (0..oy * ox)
            .map(|index| {
                if !valid(index) {
                    return f64::NAN;
                }
                let (y, x) = (index / ox, index % ox);
                let (mut sum, mut count) = (0.0_f64, 0.0_f64);
                for ny in y.saturating_sub(1)..(y + 2).min(oy) {
                    for nx in x.saturating_sub(1)..(x + 2).min(ox) {
                        if valid(ny * ox + nx) {
                            sum += rate(ny * ox + nx);
                            count += 1.0;
                        }
                    }
                }
                sum / count
            })
            .collect();
        let mut rates: Vec<f64> = smooth.iter().copied().filter(|r| !r.is_nan()).collect();
        if rates.len() < 256 {
            return Ok(None);
        }
        let count = rates.len() as f64;
        let center = median_f64(&mut rates)?;
        let spread = 1.4826 * mad_f64(&mut rates)?;
        let cutoff = center + (2.0 * count.ln()).sqrt() * spread;
        let reference = inverse_erfc(center);
        let mut any = false;
        let ratios = smooth
            .iter()
            .enumerate()
            .map(|(index, &smoothed)| {
                if smoothed > cutoff {
                    any = true;
                    // P(|d| > t) = erfc(t / (sd sqrt 2)) for a Gaussian difference d.
                    let sd = reference / inverse_erfc(rate(index).min(0.999));
                    sd.clamp(COLUMN_RANGE.0, COLUMN_RANGE.1) as f32
                } else {
                    1.0
                }
            })
            .collect();
        Ok(any.then_some(ratios))
    }
}

/// Exceedance counts of z-differences of single voxels and of 4x4 in-plane block means.
struct ColumnCounts {
    dims: [usize; 2],
    voxel: CountGrid,
    block: CountGrid,
}

impl ColumnCounts {
    fn new(depth: usize, rows: usize, cols: usize) -> Self {
        // Three plane pairs per 4-plane slab.
        let samples = 3 * (depth / 4);
        let dims = if rows.min(cols) >= MIN_COLUMN_EDGE && samples >= MIN_COLUMN_SAMPLES as usize {
            [rows, cols]
        } else {
            [0, 0]
        };
        Self {
            dims,
            voxel: CountGrid::new(dims),
            block: CountGrid::new([dims[0].saturating_sub(3), dims[1].saturating_sub(3)]),
        }
    }

    fn add_slab<F: Bm3dFloat>(&mut self, slab: ArrayView3<F>) {
        let [rows, cols] = self.dims;
        if rows == 0 || slab.dim().0 < 4 {
            return;
        }
        let (oy, ox) = (rows - 3, cols - 3);
        // 4x4 box sums of each plane at every origin.
        let sums: Vec<Vec<f64>> = (0..4_usize)
            .into_par_iter()
            .map(|z| {
                let mut along_x = vec![0.0_f64; rows * ox];
                for y in 0..rows {
                    for x in 0..ox {
                        along_x[y * ox + x] = (0..4)
                            .map(|dx| slab[[z, y, x + dx]].to_f64().unwrap_or(f64::NAN))
                            .sum();
                    }
                }
                let mut boxes = vec![0.0_f64; oy * ox];
                for y in 0..oy {
                    for x in 0..ox {
                        boxes[y * ox + x] = (0..4).map(|dy| along_x[(y + dy) * ox + x]).sum();
                    }
                }
                boxes
            })
            .collect();
        // Differences of adjacent planes: structure coherent along z cancels.
        let pairs = [(0, 1), (1, 2), (2, 3)];
        self.block.add(&pairs.map(|(a, b)| {
            sums[a]
                .iter()
                .zip(&sums[b])
                .map(|(p, q)| (p - q).abs())
                .collect()
        }));
        self.voxel.add(&pairs.map(|(a, b)| {
            let (first, second) = (
                slab.index_axis(ndarray::Axis(0), a),
                slab.index_axis(ndarray::Axis(0), b),
            );
            first
                .iter()
                .zip(second.iter())
                .map(|(&p, &q)| (p - q).to_f64().unwrap_or(f64::NAN).abs())
                .collect()
        }));
    }

    fn finish(self) -> Result<Option<ColumnMap>, String> {
        if self.dims[0] == 0 {
            return Ok(None);
        }
        let (voxel, block) = (self.voxel.ratios()?, self.block.ratios()?);
        Ok((voxel.is_some() || block.is_some()).then(|| ColumnMap::new(self.dims, voxel, block)))
    }
}

/// Inverse complementary error function on (0, 1), by bisection of a rational approximation.
///
/// # References
///
/// Abramowitz and Stegun 1964, Handbook of Mathematical Functions, Eq. 7.1.26.
fn inverse_erfc(p: f64) -> f64 {
    let erfc = |x: f64| {
        let t = 1.0 / (1.0 + 0.327_591_1 * x);
        let poly = t
            * (0.254_829_592
                + t * (-0.284_496_736
                    + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
        poly * (-x * x).exp()
    };
    let (mut lo, mut hi) = (0.0_f64, 6.0_f64);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if erfc(mid) > p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Per-cell sums of in-plane mode energies over the slab medians, split by slab parity.
struct SpectrumSums {
    dims: [usize; 2],
    sums: Vec<[[f64; 16]; 2]>,
    counts: Vec<[usize; 2]>,
}

impl SpectrumSums {
    fn new(gy: usize, gx: usize) -> Self {
        let dims = [gy / SPECTRUM_CELL_CUBES, gx / SPECTRUM_CELL_CUBES];
        Self {
            dims,
            sums: vec![[[0.0; 16]; 2]; dims[0] * dims[1]],
            counts: vec![[0; 2]; dims[0] * dims[1]],
        }
    }

    fn add_slab(
        &mut self,
        parity: usize,
        energies: &[f64],
        inplane: &[[f64; 16]],
        gx: usize,
    ) -> Result<(), String> {
        let [cy, cx] = self.dims;
        if cy < 2 || cx < 2 {
            return Ok(());
        }
        let mut base = [0.0_f64; 16];
        let mut band = Vec::new();
        for (mode, slot) in base.iter_mut().enumerate() {
            band.clear();
            band.extend(
                energies
                    .iter()
                    .zip(inplane)
                    .filter_map(|(&e, modes)| (e >= 0.0).then_some(modes[mode])),
            );
            if band.len() < MIN_SLAB_CUBES {
                return Ok(());
            }
            *slot = median_f64(&mut band)?;
            if *slot <= 0.0 {
                return Ok(());
            }
        }
        for by in 0..cy * SPECTRUM_CELL_CUBES {
            for bx in 0..cx * SPECTRUM_CELL_CUBES {
                let cube = by * gx + bx;
                if energies[cube] < 0.0 {
                    continue;
                }
                let cell = (by / SPECTRUM_CELL_CUBES) * cx + bx / SPECTRUM_CELL_CUBES;
                self.counts[cell][parity] += 1;
                for mode in 0..16 {
                    // Clipping bounds the pull of the few cubes that hold an edge along z.
                    self.sums[cell][parity][mode] +=
                        (inplane[cube][mode] / base[mode]).min(SPECTRUM_CLIP);
                }
            }
        }
        Ok(())
    }

    /// Ratios with the high-order modes of `psd_variance` keeping their summed variance.
    fn finish(self, psd_variance: &[f64]) -> Option<InplaneSpectrum> {
        let [cy, cx] = self.dims;
        if cy < 2 || cx < 2 || psd_variance.len() != 64 {
            return None;
        }
        let mut weight = [0.0_f64; 16];
        for &mode in &HIGH_FREQ_MODES_4 {
            weight[mode % 16] += psd_variance[mode];
        }
        let total: f64 = weight.iter().sum();
        let mut ratio = vec![1.0_f64; cy * cx * 16];
        let mut valid = vec![false; cy * cx];
        let mut split_sq = [0.0_f64; 16];
        for cell in 0..cy * cx {
            if self.counts[cell].iter().any(|&n| n < MIN_SPECTRUM_CUBES) {
                continue;
            }
            let mut halves = [[0.0_f64; 16]; 2];
            for (parity, half) in halves.iter_mut().enumerate() {
                let n = self.counts[cell][parity] as f64;
                let level: f64 = (0..16)
                    .map(|mode| weight[mode] * self.sums[cell][parity][mode] / n)
                    .sum::<f64>()
                    / total;
                for (mode, slot) in half.iter_mut().enumerate() {
                    *slot = self.sums[cell][parity][mode] / n / level;
                }
            }
            for mode in 0..16 {
                ratio[cell * 16 + mode] = 0.5 * (halves[0][mode] + halves[1][mode]);
                split_sq[mode] += (halves[0][mode] - halves[1][mode]).powi(2);
            }
            valid[cell] = true;
        }
        let cells = valid.iter().filter(|&&ok| ok).count();
        if cells < 4 || !total.is_finite() || total <= 0.0 {
            return None;
        }
        // Each mode is referred to its mean over cells, so the volume spectrum is unchanged.
        let (mut spread, mut sampling) = (0.0_f64, 0.0_f64);
        for mode in 0..16 {
            let mean = (0..cy * cx)
                .filter(|&cell| valid[cell])
                .map(|cell| ratio[cell * 16 + mode])
                .sum::<f64>()
                / cells as f64;
            for cell in (0..cy * cx).filter(|&cell| valid[cell]) {
                ratio[cell * 16 + mode] /= mean;
                spread += (ratio[cell * 16 + mode] - 1.0).powi(2);
            }
            sampling += split_sq[mode] / (mean * mean);
        }
        let terms = (16 * cells) as f64;
        let (spread, sampling) = (spread / terms, sampling / terms / 4.0);
        if !spread.is_finite() || spread <= 4.0 * sampling {
            return None;
        }
        let alpha = 1.0 - sampling / spread;
        let mut plane = vec![1.0_f64; cy * cx];
        for mode in 0..16 {
            for cell in 0..cy * cx {
                plane[cell] = ratio[cell * 16 + mode];
            }
            fill_invalid_cells(&mut plane, &mut valid.clone(), cy, cx);
            for cell in 0..cy * cx {
                ratio[cell * 16 + mode] =
                    (1.0 + alpha * (plane[cell] - 1.0)).clamp(SPECTRUM_RANGE.0, SPECTRUM_RANGE.1);
            }
        }
        Some(InplaneSpectrum {
            dims: [cy, cx],
            ratio,
        })
    }
}

/// High-order DCT energy of each 4x4x4 cube in a 4-plane slab, or -1 for padding cubes,
/// and the energy of each in-plane mode summed over the two highest modes along z.
fn slab_high_frequency_energies<F: Bm3dFloat>(
    slab: ArrayView3<F>,
    basis: &Array2<f64>,
    gy: usize,
    gx: usize,
) -> Result<(Vec<f64>, Vec<[f64; 16]>), String> {
    let rows: Vec<Vec<(f64, [f64; 16])>> = (0..gy)
        .into_par_iter()
        .map(|by| {
            let mut cube = [0.0_f64; 64];
            let mut scratch = vec![0.0_f64; 4];
            (0..gx)
                .map(|bx| {
                    let mut lo = [f64::INFINITY; 8];
                    let mut hi = [f64::NEG_INFINITY; 8];
                    for dz in 0..4 {
                        for dy in 0..4 {
                            for dx in 0..4 {
                                let octant = (dz / 2) * 4 + (dy / 2) * 2 + dx / 2;
                                let v = slab[[dz, 4 * by + dy, 4 * bx + dx]]
                                    .to_f64()
                                    .unwrap_or(f64::NAN);
                                lo[octant] = lo[octant].min(v);
                                hi[octant] = hi[octant].max(v);
                                cube[(dz * 4 + dy) * 4 + dx] = v;
                            }
                        }
                    }
                    let mut inplane = [0.0_f64; 16];
                    if !lo.iter().zip(&hi).all(|(lo, hi)| hi > lo) {
                        return (-1.0, inplane);
                    }
                    spatial_cube(&mut cube, basis.view(), &mut scratch);
                    // Object structure is coherent along z; the two highest z modes hold noise.
                    for (mode, slot) in inplane.iter_mut().enumerate() {
                        *slot = cube[32 + mode].powi(2) + cube[48 + mode].powi(2);
                    }
                    let energy = HIGH_FREQ_MODES_4.iter().map(|&k| cube[k] * cube[k]).sum();
                    (energy, inplane)
                })
                .collect()
        })
        .collect();
    let (energies, inplane): (Vec<f64>, Vec<[f64; 16]>) = rows.into_iter().flatten().unzip();
    if energies.iter().any(|e| !e.is_finite()) {
        return Err("normalized sigma must be finite and nonnegative".into());
    }
    Ok((energies, inplane))
}

// Mean of the valid 3x3 neighbors of cell (y, x) with weights [1, 2, 1] per axis.
fn weighted_cell_mean(
    values: &[f64],
    valid: &[bool],
    cy: usize,
    cx: usize,
    y: usize,
    x: usize,
) -> Option<f64> {
    let (mut num, mut den) = (0.0_f64, 0.0_f64);
    for ny in y.saturating_sub(1)..(y + 2).min(cy) {
        for nx in x.saturating_sub(1)..(x + 2).min(cx) {
            if valid[ny * cx + nx] {
                let w = (2 - ny.abs_diff(y)) * (2 - nx.abs_diff(x));
                num += w as f64 * values[ny * cx + nx];
                den += w as f64;
            }
        }
    }
    (den > 0.0).then(|| num / den)
}

/// Smooth valid cells with a [1, 2, 1] kernel per axis and fill the rest from neighbors.
fn smooth_valid_cells(values: &mut [f64], valid: &mut [bool], cy: usize, cx: usize) {
    let source = values.to_vec();
    for y in 0..cy {
        for x in 0..cx {
            if valid[y * cx + x] {
                values[y * cx + x] =
                    weighted_cell_mean(&source, valid, cy, cx, y, x).unwrap_or(1.0);
            }
        }
    }
    fill_invalid_cells(values, valid, cy, cx);
}

/// Grow the valid region one ring at a time so padding cells copy the nearest estimate.
fn fill_invalid_cells(values: &mut [f64], valid: &mut [bool], cy: usize, cx: usize) {
    let neighbors = |cell: usize| {
        let (y, x) = (cell / cx, cell % cx);
        (y.saturating_sub(1)..(y + 2).min(cy))
            .flat_map(move |ny| (x.saturating_sub(1)..(x + 2).min(cx)).map(move |nx| ny * cx + nx))
    };
    let mut queued = vec![false; cy * cx];
    let mut ring: Vec<usize> = (0..cy * cx)
        .filter(|&cell| !valid[cell] && neighbors(cell).any(|n| valid[n]))
        .collect();
    while !ring.is_empty() {
        let filled: Vec<f64> = ring
            .iter()
            .map(|&cell| {
                weighted_cell_mean(values, valid, cy, cx, cell / cx, cell % cx).unwrap_or(1.0)
            })
            .collect();
        for (&cell, &value) in ring.iter().zip(&filled) {
            values[cell] = value;
            valid[cell] = true;
        }
        let mut next = Vec::new();
        for &cell in &ring {
            for n in neighbors(cell) {
                if !valid[n] && !queued[n] {
                    queued[n] = true;
                    next.push(n);
                }
            }
        }
        ring = next;
    }
}

fn estimate_plane_sigma_2d<F: Bm3dFloat>(
    plane: ArrayView2<F>,
    z_index: usize,
    spatial: &SpatialNoiseField<F>,
    basis4: &Array2<f64>,
) -> Result<f64, String> {
    let (rows, cols) = plane.dim();
    let ny = rows / 4;
    let nx = cols / 4;
    let total = ny * nx;
    if total == 0 {
        return Ok(0.0);
    }
    let stride = ((total as f64 / MAX_BLOCKS_PER_SLAB as f64).sqrt().ceil() as usize).max(1);
    let gy = ny.div_ceil(stride);
    let gx = nx.div_ceil(stride);
    let mut all_patches: Vec<[f64; 15]> = Vec::with_capacity(gy * gx);
    let mut active_indices = Vec::new();
    let mut dc_grid = Vec::with_capacity(gy * gx);
    let mut act_grid = Vec::with_capacity(gy * gx);
    let b = [0, 1, 2, 3].map(|r| [0, 1, 2, 3].map(|c| basis4[[r, c]]));
    let use_spatial = spatial.is_enabled();

    for by in (0..ny).step_by(stride) {
        for bx in (0..nx).step_by(stride) {
            let y0 = by * 4;
            let x0 = bx * 4;
            let mut patch = [[0.0_f64; 4]; 4];
            let mut quad_lo = [f64::INFINITY; 4];
            let mut quad_hi = [f64::NEG_INFINITY; 4];
            for dy in 0..4 {
                let qy = usize::from(dy >= 2) * 2;
                for dx in 0..4 {
                    let q = qy + usize::from(dx >= 2);
                    let v = plane[[y0 + dy, x0 + dx]].to_f64().unwrap_or(f64::NAN);
                    quad_lo[q] = quad_lo[q].min(v);
                    quad_hi[q] = quad_hi[q].max(v);
                    patch[dy][dx] = v;
                }
            }
            let mut temp = [[0.0_f64; 4]; 4];
            for (dy, row) in patch.iter().enumerate() {
                for (kx, bk) in b.iter().enumerate() {
                    temp[dy][kx] =
                        bk[0] * row[0] + bk[1] * row[1] + bk[2] * row[2] + bk[3] * row[3];
                }
            }
            let dc = b[0][0] * temp[0][0]
                + b[0][1] * temp[1][0]
                + b[0][2] * temp[2][0]
                + b[0][3] * temp[3][0];
            let inv_m = if use_spatial {
                1.0 / spatial
                    .sample_center([z_index as f64 + 0.5, y0 as f64 + 2.0, x0 as f64 + 2.0])
                    .to_f64()
                    .unwrap_or(1.0)
                    .max(0.5)
            } else {
                1.0
            };
            let mut ac = [0.0_f64; 15];
            let mut idx = 0;
            for (ky, bky) in b.iter().enumerate() {
                for kx in 0..4 {
                    if ky == 0 && kx == 0 {
                        continue;
                    }
                    ac[idx] = (bky[0] * temp[0][kx]
                        + bky[1] * temp[1][kx]
                        + bky[2] * temp[2][kx]
                        + bky[3] * temp[3][kx])
                        * inv_m;
                    idx += 1;
                }
            }
            if !dc.is_finite() || ac.iter().any(|v| !v.is_finite()) {
                return Err("normalized sigma must be finite and nonnegative".into());
            }
            let is_active = quad_lo.iter().zip(&quad_hi).all(|(lo, hi)| hi > lo);
            let patch_idx = all_patches.len();
            dc_grid.push(dc);
            act_grid.push(is_active);
            if is_active {
                active_indices.push(patch_idx);
            }
            all_patches.push(ac);
        }
    }

    let scaled_active = (active_indices.len() * total)
        .checked_div(all_patches.len())
        .unwrap_or(0);
    let quiet_indices = if scaled_active >= MIN_PLANE_BLOCKS {
        quiet_grid_indices(&dc_grid, &act_grid, gy, gx)
    } else {
        Vec::new()
    };

    let all_indices: Vec<usize>;
    let selected: &[usize] = if quiet_indices.len() >= 32 {
        &quiet_indices
    } else if active_indices.len() >= MIN_DCT_CUBES {
        &active_indices
    } else {
        all_indices = (0..all_patches.len()).collect();
        &all_indices
    };
    if selected.is_empty() {
        return Ok(0.0);
    }
    let mut band = Vec::with_capacity(selected.len());
    let mut sub_sigmas = [0.0_f64; 15];
    for (k, slot) in sub_sigmas.iter_mut().enumerate() {
        band.clear();
        band.extend(selected.iter().map(|&idx| all_patches[idx][k]));
        *slot = mad_f64(&mut band)? / GAUSSIAN_MAD_SCALE;
    }
    let max_s = sub_sigmas.iter().copied().fold(0.0_f64, f64::max);
    if max_s <= 0.0 {
        return Ok(0.0);
    }
    let rms = max_s * (sub_sigmas.iter().map(|&s| (s / max_s).powi(2)).sum::<f64>() / 15.0).sqrt();
    if !rms.is_finite() {
        return Err("normalized sigma must be finite and nonnegative".into());
    }
    Ok(rms)
}

fn autocorr_from_dct8<F: Bm3dFloat>(var8: &[f64]) -> [[[F; 5]; 5]; 5] {
    let b8 = dct::<f64>(8);
    let mut g = [[0.0_f64; 8]; 5];
    for d in 0..5 {
        let span = (8 - d) as f64;
        for k in 0..8 {
            let mut sum = 0.0;
            for u in 0..(8 - d) {
                sum += b8[[k, u]] * b8[[k, u + d]];
            }
            g[d][k] = sum / span;
        }
    }
    let mut t1 = [[[0.0_f64; 8]; 8]; 5];
    for dz in 0..5 {
        for kz in 0..8 {
            let gz = g[dz][kz];
            for ky in 0..8 {
                for kx in 0..8 {
                    t1[dz][ky][kx] += gz * var8[(kz * 8 + ky) * 8 + kx];
                }
            }
        }
    }
    let mut t2 = [[[0.0_f64; 8]; 5]; 5];
    for dz in 0..5 {
        for dy in 0..5 {
            for ky in 0..8 {
                let gy = g[dy][ky];
                for kx in 0..8 {
                    t2[dz][dy][kx] += gy * t1[dz][ky][kx];
                }
            }
        }
    }
    let mut out = [[[F::zero(); 5]; 5]; 5];
    let mut origin = 1.0_f64;
    for dz in 0..5 {
        for dy in 0..5 {
            for dx in 0..5 {
                let mut val = 0.0;
                for kx in 0..8 {
                    val += g[dx][kx] * t2[dz][dy][kx];
                }
                if dz == 0 && dy == 0 && dx == 0 {
                    origin = val.max(1e-12);
                    out[0][0][0] = F::one();
                } else {
                    out[dz][dy][dx] = F::from_f64_c((val / origin).clamp(-0.95, 0.95));
                }
            }
        }
    }
    out
}

fn estimate_haar_streaming<F: Bm3dFloat>(
    (depth, rows, cols): (usize, usize, usize),
    read: &mut impl FnMut(Range<usize>) -> Result<Array3<F>, String>,
) -> Result<F, String> {
    let pairs = depth / 2;
    let samples = pairs.min(16);
    if samples == 0 || rows < 2 || cols < 2 {
        return Ok(F::zero());
    }
    let scale = 1.0 / 8.0_f64.sqrt();
    let mut band = Vec::with_capacity(samples * (rows / 2) * (cols / 2));
    for sample in 0..samples {
        let z = sample_slab_start(sample, pairs, samples, 2);
        let planes = read(z..z + 2)?;
        for y in (0..rows - 1).step_by(2) {
            for x in (0..cols - 1).step_by(2) {
                let detail = |dz: usize, dy: usize| {
                    let a = planes[[dz, y + dy, x]].to_f64().unwrap_or(f64::NAN);
                    let b = planes[[dz, y + dy, x + 1]].to_f64().unwrap_or(f64::NAN);
                    scale * a - scale * b
                };
                let hhh = (detail(0, 0) - detail(0, 1)) - (detail(1, 0) - detail(1, 1));
                if !hhh.is_finite() {
                    return Err("normalized sigma must be finite and nonnegative".into());
                }
                band.push(hhh);
            }
        }
    }
    if band.is_empty() {
        return Ok(F::zero());
    }
    let sigma = F::from_f64_c(mad_f64(&mut band)? / GAUSSIAN_MAD_SCALE);
    if !sigma.is_finite() {
        return Err("normalized sigma must be finite and nonnegative".into());
    }
    Ok(sigma)
}

fn mad_f64(values: &mut [f64]) -> Result<f64, String> {
    if values.is_empty() {
        return Ok(0.0);
    }
    let center = median_f64(values)?;
    for v in values.iter_mut() {
        *v = (*v - center).abs();
    }
    median_f64(values)
}

fn median_f64(values: &mut [f64]) -> Result<f64, String> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err("normalized sigma must be finite and nonnegative".into());
    }
    let len = values.len();
    let mid = len / 2;
    let cmp = |a: &f64, b: &f64| a.partial_cmp(b).expect("finite noise coefficients");
    let (_, &mut upper, _) = values.select_nth_unstable_by(mid, cmp);
    let result = if len % 2 == 1 {
        upper
    } else {
        let lower = values[..mid]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        0.5 * lower + 0.5 * upper
    };
    if !result.is_finite() {
        return Err("normalized sigma must be finite and nonnegative".into());
    }
    Ok(result)
}

fn median_usize(values: &mut [usize]) -> usize {
    if values.is_empty() {
        return 0;
    }
    values.sort_unstable();
    values[values.len() / 2]
}
