use ndarray::{Array2, ArrayView3};

use crate::{Bm3dFloat, pipeline::Bm3dMode};

use super::{Bm4dStageParams, noise::SpatialNoiseField, transforms::spatial_cube};

pub(super) type Origin = [usize; 3];

const PRETHRESHOLD_LAMBDA: f64 = 2.0;
const MAX_TILE_CACHE_BYTES: usize = 8 * 1024 * 1024;

#[inline]
fn mean_distance<F: Bm3dFloat>(sum: F, size: usize, count: usize) -> F {
    if size == 4 {
        sum * F::from_f64_c(1.0 / 64.0)
    } else {
        sum / F::usize_as(count)
    }
}

pub(super) struct MatchContext<'a, F: Bm3dFloat> {
    pub spatial: &'a Array2<F>,
    pub cube_sigmas: &'a [F],
    pub spatial_noise: &'a SpatialNoiseField<F>,
    pub psd: &'a [F],
    pub autocorr: &'a [[[F; 5]; 5]; 5],
    pub colored: bool,
    pub adaptive_threshold: bool,
}

impl<'a, F: Bm3dFloat> MatchContext<'a, F> {
    #[inline]
    pub fn sigma_at(&self, origin: Origin, size: usize) -> F {
        self.cube_sigmas[origin[0]] * self.spatial_noise.at_cube(origin, size)
    }

    pub fn threshold_at(
        &self,
        params: &Bm4dStageParams<F>,
        mode: Bm3dMode,
        reference: Origin,
    ) -> F {
        if !self.adaptive_threshold {
            return params.match_threshold;
        }
        let s = self.sigma_at(reference, params.cube_size);
        let scale = match mode {
            Bm3dMode::HardThreshold => F::from_f64_c(4.0),
            Bm3dMode::Wiener => F::from_f64_c(0.5),
        };
        params.match_threshold.max(scale * s * s)
    }

    #[inline]
    pub fn bias_sum(
        &self,
        mode: Bm3dMode,
        ref_sigma: F,
        count: usize,
        [dz, dy, dx]: [usize; 3],
    ) -> F {
        if !self.colored || dz > 4 || dy > 4 || dx > 4 || (dz == 0 && dy == 0 && dx == 0) {
            return F::zero();
        }
        let rho = self.autocorr[dz][dy][dx];
        if rho <= F::zero() {
            return F::zero();
        }
        match mode {
            Bm3dMode::HardThreshold => {
                let s_dc = ref_sigma * self.psd[0];
                F::from_f64_c(2.0) * s_dc * s_dc * rho
            }
            Bm3dMode::Wiener => {
                F::usize_as(count) * F::from_f64_c(0.5) * ref_sigma * ref_sigma * rho
            }
        }
    }

    /// Stage 1 DC distance term with sub-noise deadzone to prevent order-statistic mean lock-in.
    #[inline]
    pub fn ht_dc_error(&self, ref_dc: F, cand_dc: F, ref_sigma: F, [dz, dy, dx]: [usize; 3]) -> F {
        let s_dc = ref_sigma * self.psd[0];
        let diff = ref_dc - cand_dc;
        if s_dc == F::zero() {
            return diff * diff;
        }
        let d0 = diff.abs();
        let excess = (d0 - F::from_f64_c(1.25) * s_dc).max(F::zero());
        let r2 = dz * dz + dy * dy + dx * dx;
        F::from_f64_c(0.10) * d0 * d0
            + F::from_f64_c(0.90) * excess * excess
            + F::from_f64_c(0.03) * s_dc * s_dc * F::usize_as(r2)
    }
}

pub(super) fn prethreshold_cube<F: Bm3dFloat>(
    volume: ArrayView3<F>,
    [z, y, x]: Origin,
    size: usize,
    ctx: &MatchContext<'_, F>,
    coeffs: &mut [F],
    scratch: &mut [F],
) {
    let mut idx = 0;
    for dz in 0..size {
        for dy in 0..size {
            for dx in 0..size {
                coeffs[idx] = volume[[z + dz, y + dy, x + dx]];
                idx += 1;
            }
        }
    }
    spatial_cube(coeffs, ctx.spatial.view(), scratch);
    let scale = F::from_f64_c(PRETHRESHOLD_LAMBDA) * ctx.sigma_at([z, y, x], size);
    if scale > F::zero() {
        for (coeff, &p) in coeffs.iter_mut().zip(ctx.psd).skip(1) {
            if coeff.abs() < scale * p {
                *coeff = F::zero();
            }
        }
    }
}

pub(super) fn group_origins<F: Bm3dFloat>(
    volume: ArrayView3<F>,
    reference: Origin,
    params: &Bm4dStageParams<F>,
    mode: Bm3dMode,
    ctx: &MatchContext<'_, F>,
) -> Vec<Origin> {
    if params.max_matches == 1 {
        return vec![reference];
    }
    let size = params.cube_size;
    let count = size.pow(3);
    let radius = params.search_window / 2;
    let bounds = [0, 1, 2].map(|axis| {
        reference[axis].saturating_sub(radius)
            ..=reference[axis]
                .saturating_add(radius)
                .min(volume.shape()[axis] - size)
    });

    // Eq. 2–4, Eq. 9 (Maggioni et al. 2013) and Eq. 28 (Mäkinen et al. 2020).
    let mut matches = Vec::new();
    let [rz, ry, rx] = reference;
    let ref_sigma = ctx.sigma_at(reference, size);
    let limit = ctx.threshold_at(params, mode, reference);
    let mut ref_coeffs = Vec::new();
    let mut cand_coeffs = Vec::new();
    let mut scratch = Vec::new();
    if mode == Bm3dMode::HardThreshold {
        ref_coeffs.resize(count, F::zero());
        cand_coeffs.resize(count, F::zero());
        scratch.resize(size, F::zero());
        prethreshold_cube(volume, reference, size, ctx, &mut ref_coeffs, &mut scratch);
    }

    for z in bounds[0].clone() {
        for y in bounds[1].clone() {
            for x in bounds[2].clone() {
                if [z, y, x] == reference {
                    continue;
                }
                let offset = [rz.abs_diff(z), ry.abs_diff(y), rx.abs_diff(x)];
                let mut squared_error = ctx.bias_sum(mode, ref_sigma, count, offset);
                if mode == Bm3dMode::HardThreshold {
                    prethreshold_cube(volume, [z, y, x], size, ctx, &mut cand_coeffs, &mut scratch);
                    squared_error +=
                        ctx.ht_dc_error(ref_coeffs[0], cand_coeffs[0], ref_sigma, offset);
                    for (&a, &b) in ref_coeffs.iter().zip(&cand_coeffs).skip(1) {
                        let delta = a - b;
                        squared_error += delta * delta;
                    }
                } else {
                    for dz in 0..size {
                        for dy in 0..size {
                            for dx in 0..size {
                                let delta = volume[[rz + dz, ry + dy, rx + dx]]
                                    - volume[[z + dz, y + dy, x + dx]];
                                squared_error += delta * delta;
                            }
                        }
                    }
                }
                let distance = mean_distance(squared_error, size, count);
                if distance < limit || (mode == Bm3dMode::HardThreshold && distance == limit) {
                    matches.push((distance, [z, y, x]));
                }
            }
        }
    }
    matches.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .expect("accepted distances are finite")
    });
    let cap = (matches.len() + 1).min(params.max_matches);
    let group_size = 1 << cap.ilog2();
    std::iter::once(reference)
        .chain(
            matches
                .into_iter()
                .take(group_size - 1)
                .map(|(_, origin)| origin),
        )
        .collect()
}

/// Byte-bounded tile-local lazy table of pre-thresholded 3D-DCT cubes for Stage 1 matching.
pub(super) struct TilePrethreshold<F> {
    start: Origin,
    dims: [usize; 3],
    enabled: bool,
    max_vals: usize,
    // 0 = unvisited, 1 = DC + AC cached, 2 = DC cached only (AC exceeded byte budget).
    ready: Vec<u8>,
    dc: Vec<F>,
    masks: Vec<u64>,
    offsets: Vec<usize>,
    vals: Vec<F>,
    work: Vec<F>,
    scratch: Vec<F>,
    size: usize,
    len: usize,
}

impl<F: Bm3dFloat> TilePrethreshold<F> {
    fn metadata_bytes(len: usize) -> usize {
        size_of::<u8>()
            + size_of::<F>().max(1)
            + size_of::<usize>()
            + if len <= 64 { size_of::<u64>() } else { 0 }
    }

    pub(super) fn estimated_bytes(
        tile: [usize; 3],
        shape: [usize; 3],
        radius: usize,
        size: usize,
    ) -> u64 {
        // Both the references reaching the tile and their candidates span a search radius.
        let overlap = radius
            .saturating_mul(4)
            .saturating_add(size.saturating_sub(1));
        let origins = tile
            .into_iter()
            .zip(shape)
            .fold(1_usize, |count, (span, extent)| {
                let available = extent.saturating_sub(size).saturating_add(1);
                count.saturating_mul(span.saturating_add(overlap).min(available))
            });
        let len = size.saturating_pow(3);
        // The table reserves at least one coefficient per origin, even for unit cubes.
        let ac = len.saturating_sub(1).max(1).saturating_mul(size_of::<F>());
        let table = origins.saturating_mul(Self::metadata_bytes(len).saturating_add(ac));
        let work = len.saturating_add(size).saturating_mul(size_of::<F>());
        table.min(MAX_TILE_CACHE_BYTES).saturating_add(work) as u64
    }

    pub fn new(
        volume_shape: &[usize],
        references: [&[usize]; 3],
        radius: usize,
        size: usize,
    ) -> Self {
        Self::with_byte_budget(volume_shape, references, radius, size, MAX_TILE_CACHE_BYTES)
    }

    fn with_byte_budget(
        volume_shape: &[usize],
        references: [&[usize]; 3],
        radius: usize,
        size: usize,
        byte_budget: usize,
    ) -> Self {
        let start = [0, 1, 2].map(|axis| {
            references[axis]
                .first()
                .copied()
                .unwrap_or(0)
                .saturating_sub(radius)
        });
        let last = [0, 1, 2].map(|axis| {
            references[axis]
                .last()
                .copied()
                .unwrap_or(0)
                .saturating_add(radius)
                .min(volume_shape[axis] - size)
        });
        let dims = [0, 1, 2].map(|axis| last[axis] - start[axis] + 1);
        let len = size.pow(3);
        let elem_bytes = std::mem::size_of::<F>().max(1);
        let meta_per_origin = Self::metadata_bytes(len);
        let total = dims[0]
            .checked_mul(dims[1])
            .and_then(|n| n.checked_mul(dims[2]));
        let meta_bytes = total.and_then(|n| n.checked_mul(meta_per_origin));

        if let (Some(total), Some(mbytes)) = (total, meta_bytes)
            && mbytes <= byte_budget / 2
        {
            let dense = total.saturating_mul(len.saturating_sub(1).max(1));
            let max_vals = dense.min((byte_budget - mbytes) / elem_bytes);
            let mask_len = if len <= 64 { total } else { 0 };
            let init_cap = total.min(max_vals);
            Self {
                start,
                dims,
                enabled: true,
                max_vals,
                ready: vec![0; total],
                dc: vec![F::zero(); total],
                masks: vec![0; mask_len],
                offsets: vec![0; total],
                vals: Vec::with_capacity(init_cap),
                work: vec![F::zero(); len],
                scratch: vec![F::zero(); size],
                size,
                len,
            }
        } else {
            Self {
                start,
                dims: [0, 0, 0],
                enabled: false,
                max_vals: 0,
                ready: Vec::new(),
                dc: Vec::new(),
                masks: Vec::new(),
                offsets: Vec::new(),
                vals: Vec::new(),
                work: vec![F::zero(); len],
                scratch: vec![F::zero(); size],
                size,
                len,
            }
        }
    }

    #[inline]
    fn flat_index(&self, [z, y, x]: Origin) -> usize {
        ((z - self.start[0]) * self.dims[1] + (y - self.start[1])) * self.dims[2]
            + (x - self.start[2])
    }

    fn reserve_ac(&mut self, count: usize) -> bool {
        let required = self.vals.len().saturating_add(count);
        if required > self.max_vals {
            return false;
        }
        let capacity = self.vals.capacity();
        if required > capacity {
            // Geometric growth must fit the table budget even when the last entry fits.
            let target = capacity.saturating_mul(2).clamp(required, self.max_vals);
            self.vals.reserve_exact(target - self.vals.len());
        }
        true
    }

    /// Populate `idx` on first visit; returns true if `self.work` holds the fresh coefficients.
    #[inline]
    fn ensure(
        &mut self,
        idx: usize,
        volume: ArrayView3<F>,
        origin: Origin,
        ctx: &MatchContext<'_, F>,
    ) -> bool {
        if self.ready[idx] != 0 {
            return false;
        }
        prethreshold_cube(
            volume,
            origin,
            self.size,
            ctx,
            &mut self.work,
            &mut self.scratch,
        );
        self.dc[idx] = self.work[0];
        if self.len <= 64 {
            let mut mask = 0_u64;
            for (k, &val) in self.work.iter().enumerate().skip(1) {
                if val != F::zero() {
                    mask |= 1_u64 << k;
                }
            }
            let needed = mask.count_ones() as usize;
            if self.reserve_ac(needed) {
                self.offsets[idx] = self.vals.len();
                self.masks[idx] = mask;
                for &val in self.work.iter().skip(1) {
                    if val != F::zero() {
                        self.vals.push(val);
                    }
                }
                self.ready[idx] = 1;
            } else {
                self.ready[idx] = 2;
            }
        } else {
            let needed = self.len.saturating_sub(1);
            if self.reserve_ac(needed) {
                self.offsets[idx] = self.vals.len();
                self.vals.extend_from_slice(&self.work[1..]);
                self.ready[idx] = 1;
            } else {
                self.ready[idx] = 2;
            }
        }
        true
    }
}

/// Cube sums from a summed-volume table. Build per tile to limit both prefix
/// cancellation and the amount of scratch memory per worker.
pub(super) struct CubeSums {
    sums: ndarray::Array3<f64>,
    start: Origin,
    error: f64,
}

impl CubeSums {
    pub fn new<F: Bm3dFloat>(
        volume: ArrayView3<F>,
        references: [&[usize]; 3],
        radius: usize,
        size: usize,
    ) -> Option<Self> {
        let [z, y, x] = references;
        let axes = [z, y, x];
        let start = [0, 1, 2].map(|axis| {
            axes[axis]
                .first()
                .copied()
                .unwrap_or(0)
                .saturating_sub(radius)
        });
        let end = [0, 1, 2].map(|axis| {
            (axes[axis]
                .last()
                .copied()
                .unwrap_or(0)
                .saturating_add(radius))
            .min(volume.shape()[axis] - size)
                + size
        });
        let [nz, ny, nx] = [0, 1, 2].map(|axis| end[axis] - start[axis]);
        let mut prefix = ndarray::Array3::<f64>::zeros((nz + 1, ny + 1, nx + 1));
        let mut max_abs = 0.0_f64;
        for z in 1..=nz {
            for y in 1..=ny {
                let mut row = 0.0;
                for x in 1..=nx {
                    let value = volume[[start[0] + z - 1, start[1] + y - 1, start[2] + x - 1]]
                        .to_f64()
                        .expect("BM4D scalar converts to f64");
                    max_abs = max_abs.max(value.abs());
                    row += value;
                    prefix[[z, y, x]] = row + prefix[[z, y - 1, x]];
                }
            }
        }
        for z in 1..=nz {
            for y in 1..=ny {
                for x in 1..=nx {
                    let previous = prefix[[z - 1, y, x]];
                    prefix[[z, y, x]] += previous;
                }
            }
        }
        // Bound roundoff in eight prefixes, their inclusion-exclusion, and the difference of two cube sums.
        let magnitude = max_abs * (nz * ny * nx) as f64;
        let error = 64.0 * f64::EPSILON * (nz + ny + nx + 8) as f64 * magnitude;
        if !error.is_finite() || magnitude >= f64::MAX / 32.0 {
            return None;
        }
        let sums = ndarray::Array3::from_shape_fn(
            (nz + 1 - size, ny + 1 - size, nx + 1 - size),
            |(z, y, x)| {
                let [a, b, c] = [z + size, y + size, x + size];
                ((prefix[[a, b, c]] - prefix[[a, b, x]]) - (prefix[[a, y, c]] - prefix[[a, y, x]]))
                    - ((prefix[[z, b, c]] - prefix[[z, b, x]])
                        - (prefix[[z, y, c]] - prefix[[z, y, x]]))
            },
        );
        Some(Self { sums, start, error })
    }

    fn row(&self, z: usize, y: usize, xs: std::ops::RangeInclusive<usize>) -> &[f64] {
        let shape = self.sums.shape();
        let offset = ((z - self.start[0]) * shape[1] + y - self.start[1]) * shape[2];
        &self.sums.as_slice().expect("contiguous cube sums")
            [offset + *xs.start() - self.start[2]..=offset + *xs.end() - self.start[2]]
    }
}

pub(super) fn group_origins_pruned<F: Bm3dFloat>(
    volume: ArrayView3<F>,
    reference: Origin,
    params: &Bm4dStageParams<F>,
    mode: Bm3dMode,
    ctx: &MatchContext<'_, F>,
    sums: Option<&CubeSums>,
    pre_table: Option<&mut TilePrethreshold<F>>,
    ref_buf: &mut Vec<F>,
    matches: &mut Vec<(F, Origin)>,
    origins: &mut Vec<Origin>,
) {
    if mode == Bm3dMode::HardThreshold
        && let Some(table) = pre_table
    {
        pruned_prethreshold_search(
            volume, reference, params, ctx, table, ref_buf, matches, origins,
        );
        return;
    }
    if params.cube_size == 4 {
        pruned_search::<F, 4>(volume, reference, params, mode, ctx, sums, matches, origins);
    } else if params.cube_size == 5 {
        pruned_search::<F, 5>(volume, reference, params, mode, ctx, sums, matches, origins);
    } else {
        pruned_search::<F, 0>(volume, reference, params, mode, ctx, sums, matches, origins);
    }
}

fn pruned_prethreshold_search<F: Bm3dFloat>(
    volume: ArrayView3<F>,
    reference: Origin,
    params: &Bm4dStageParams<F>,
    ctx: &MatchContext<'_, F>,
    table: &mut TilePrethreshold<F>,
    ref_buf: &mut Vec<F>,
    matches: &mut Vec<(F, Origin)>,
    origins: &mut Vec<Origin>,
) {
    matches.clear();
    origins.clear();
    origins.push(reference);
    let cap = (1 << params.max_matches.ilog2()) - 1;
    if cap == 0 {
        return;
    }
    let size = params.cube_size;
    let count = size.pow(3);
    let radius = params.search_window / 2;
    let bounds = [0, 1, 2].map(|axis| {
        reference[axis].saturating_sub(radius)
            ..=reference[axis]
                .saturating_add(radius)
                .min(volume.shape()[axis] - size)
    });
    let [rz, ry, rx] = reference;
    let ref_sigma = ctx.sigma_at(reference, size);
    let mut cutoff = ctx.threshold_at(params, Bm3dMode::HardThreshold, reference);

    if !table.enabled {
        ref_buf.resize(count, F::zero());
        prethreshold_cube(volume, reference, size, ctx, ref_buf, &mut table.scratch);
        let ref_dc = ref_buf[0];
        for z in bounds[0].clone() {
            let dz = rz.abs_diff(z);
            for y in bounds[1].clone() {
                let dy = ry.abs_diff(y);
                for x in bounds[2].clone() {
                    if [z, y, x] == reference {
                        continue;
                    }
                    let offset = [dz, dy, rx.abs_diff(x)];
                    prethreshold_cube(
                        volume,
                        [z, y, x],
                        size,
                        ctx,
                        &mut table.work,
                        &mut table.scratch,
                    );
                    let mut sq = ctx.bias_sum(Bm3dMode::HardThreshold, ref_sigma, count, offset)
                        + ctx.ht_dc_error(ref_dc, table.work[0], ref_sigma, offset);
                    if mean_distance(sq, size, count) > cutoff {
                        continue;
                    }
                    for (&a, &b) in ref_buf.iter().zip(&table.work).skip(1) {
                        let delta = a - b;
                        sq += delta * delta;
                        if mean_distance(sq, size, count) > cutoff {
                            break;
                        }
                    }
                    if mean_distance(sq, size, count) > cutoff {
                        continue;
                    }
                    let distance = mean_distance(sq, size, count);
                    insert_candidate(matches, cap, &mut cutoff, distance, [z, y, x]);
                }
            }
        }
        let group_size = 1 << (matches.len() + 1).ilog2();
        origins.extend(matches.iter().take(group_size - 1).map(|&(_, p)| p));
        return;
    }

    let ref_idx = table.flat_index(reference);
    let ref_fresh = table.ensure(ref_idx, volume, reference, ctx);
    let ref_dc = table.dc[ref_idx];
    let use_bitmask = count <= 64;
    let ref_cached = table.ready[ref_idx] == 1;
    let mut ref_mask = 0_u64;
    ref_buf.clear();
    if ref_cached {
        let ref_base = table.offsets[ref_idx];
        if use_bitmask {
            ref_mask = table.masks[ref_idx];
            let ref_nnz = ref_mask.count_ones() as usize;
            ref_buf.extend_from_slice(&table.vals[ref_base..ref_base + ref_nnz]);
        } else {
            let ac_len = count.saturating_sub(1);
            ref_buf.extend_from_slice(&table.vals[ref_base..ref_base + ac_len]);
        }
    } else {
        if !ref_fresh {
            prethreshold_cube(
                volume,
                reference,
                size,
                ctx,
                &mut table.work,
                &mut table.scratch,
            );
        }
        ref_buf.extend_from_slice(&table.work[1..]);
    }

    let ny = table.dims[1];
    let nx = table.dims[2];
    let x0 = *bounds[2].start();
    let x1 = *bounds[2].end();

    for z in bounds[0].clone() {
        let dz = rz.abs_diff(z);
        let z_off = (z - table.start[0]) * ny;
        for y in bounds[1].clone() {
            let dy = ry.abs_diff(y);
            let row_base = (z_off + (y - table.start[1])) * nx + (x0 - table.start[2]);
            for (step_x, x) in (x0..=x1).enumerate() {
                if [z, y, x] == reference {
                    continue;
                }
                let cand_idx = row_base + step_x;
                let cand_fresh = if table.ready[cand_idx] == 0 {
                    table.ensure(cand_idx, volume, [z, y, x], ctx)
                } else {
                    false
                };
                let dx = rx.abs_diff(x);
                let offset = [dz, dy, dx];
                let mut sq = ctx.bias_sum(Bm3dMode::HardThreshold, ref_sigma, count, offset)
                    + ctx.ht_dc_error(ref_dc, table.dc[cand_idx], ref_sigma, offset);
                if mean_distance(sq, size, count) > cutoff {
                    continue;
                }
                let cand_cached = table.ready[cand_idx] == 1;
                if use_bitmask && ref_cached && cand_cached {
                    let cand_mask = table.masks[cand_idx];
                    let mut m = ref_mask | cand_mask;
                    if m != 0 {
                        let mut ri = 0_usize;
                        let mut ci = table.offsets[cand_idx];
                        while m != 0 {
                            let k = m.trailing_zeros();
                            let bit = 1_u64 << k;
                            let a = if (ref_mask & bit) != 0 {
                                let v = ref_buf[ri];
                                ri += 1;
                                v
                            } else {
                                F::zero()
                            };
                            let b = if (cand_mask & bit) != 0 {
                                let v = table.vals[ci];
                                ci += 1;
                                v
                            } else {
                                F::zero()
                            };
                            let delta = a - b;
                            sq += delta * delta;
                            if mean_distance(sq, size, count) > cutoff {
                                break;
                            }
                            m &= m - 1;
                        }
                    }
                    if mean_distance(sq, size, count) > cutoff {
                        continue;
                    }
                } else if !use_bitmask && ref_cached && cand_cached {
                    let cbase = table.offsets[cand_idx];
                    let cand_ac = &table.vals[cbase..cbase + ref_buf.len()];
                    for (&a, &b) in ref_buf.iter().zip(cand_ac) {
                        let delta = a - b;
                        sq += delta * delta;
                        if mean_distance(sq, size, count) > cutoff {
                            break;
                        }
                    }
                    if mean_distance(sq, size, count) > cutoff {
                        continue;
                    }
                } else {
                    if !cand_cached && !cand_fresh {
                        prethreshold_cube(
                            volume,
                            [z, y, x],
                            size,
                            ctx,
                            &mut table.work,
                            &mut table.scratch,
                        );
                    }
                    let mut ri = 0_usize;
                    let cbase = table.offsets[cand_idx];
                    let cmask = if cand_cached && use_bitmask {
                        table.masks[cand_idx]
                    } else {
                        0
                    };
                    let mut ci = cbase;
                    for k in 1..count {
                        let a = if !ref_cached || !use_bitmask {
                            ref_buf[k - 1]
                        } else if (ref_mask & (1_u64 << k)) != 0 {
                            let v = ref_buf[ri];
                            ri += 1;
                            v
                        } else {
                            F::zero()
                        };
                        let b = if !cand_cached {
                            table.work[k]
                        } else if !use_bitmask {
                            table.vals[cbase + k - 1]
                        } else if (cmask & (1_u64 << k)) != 0 {
                            let v = table.vals[ci];
                            ci += 1;
                            v
                        } else {
                            F::zero()
                        };
                        let delta = a - b;
                        sq += delta * delta;
                        if mean_distance(sq, size, count) > cutoff {
                            break;
                        }
                    }
                    if mean_distance(sq, size, count) > cutoff {
                        continue;
                    }
                }
                let distance = mean_distance(sq, size, count);
                insert_candidate(matches, cap, &mut cutoff, distance, [z, y, x]);
            }
        }
    }
    let group_size = 1 << (matches.len() + 1).ilog2();
    origins.extend(matches.iter().take(group_size - 1).map(|&(_, p)| p));
}

#[inline]
fn insert_candidate<F: Bm3dFloat>(
    matches: &mut Vec<(F, Origin)>,
    cap: usize,
    cutoff: &mut F,
    distance: F,
    origin: Origin,
) {
    if distance > *cutoff || (distance == *cutoff && matches.len() == cap) || !distance.is_finite()
    {
        return;
    }
    let index = matches.partition_point(|&(d, _)| d <= distance);
    if matches.len() == cap {
        matches.pop();
    }
    matches.insert(index, (distance, origin));
    if matches.len() == cap && matches[cap - 1].0 < *cutoff {
        *cutoff = matches[cap - 1].0;
    }
}

fn pruned_search<F: Bm3dFloat, const SIZE: usize>(
    volume: ArrayView3<F>,
    reference: Origin,
    params: &Bm4dStageParams<F>,
    mode: Bm3dMode,
    ctx: &MatchContext<'_, F>,
    sums: Option<&CubeSums>,
    matches: &mut Vec<(F, Origin)>,
    origins: &mut Vec<Origin>,
) {
    matches.clear();
    origins.clear();
    origins.push(reference);
    let cap = (1 << params.max_matches.ilog2()) - 1;
    if cap == 0 {
        return;
    }
    let size = if SIZE == 0 { params.cube_size } else { SIZE };
    let count = size.pow(3);
    let distance_from_sum = |sum: F| mean_distance(sum, size, count);
    let radius = params.search_window / 2;
    let bounds = [0, 1, 2].map(|axis| {
        reference[axis].saturating_sub(radius)
            ..=reference[axis]
                .saturating_add(radius)
                .min(volume.shape()[axis] - size)
    });
    let [rz, ry, rx] = reference;
    let ref_sigma = ctx.sigma_at(reference, size);
    let mean_sum = sums.map_or(0.0, |s| s.row(rz, ry, rx..=rx)[0]);
    let rounding = 4.0 * (count as f64 + 4.0) * F::epsilon().to_f64().unwrap();
    let underflow = 4.0 * F::min_positive_value().to_f64().unwrap();
    let sum_limit = |limit: F| {
        if rounding >= 0.5 {
            return f64::INFINITY;
        }
        let distance = limit.to_f64().unwrap() + underflow;
        count as f64 * (distance / (1.0 - rounding)).sqrt() + sums.map_or(0.0, |s| s.error)
    };
    let mut cutoff = ctx.threshold_at(params, mode, reference);
    let mut sum_threshold = sum_limit(cutoff);
    let [_, rows, cols] = [0, 1, 2].map(|axis| volume.shape()[axis]);
    let voxels = volume.as_slice().expect("contiguous slab");
    for z in bounds[0].clone() {
        let dz = rz.abs_diff(z);
        for y in bounds[1].clone() {
            let dy = ry.abs_diff(y);
            let cube_sums = sums.map(|s| s.row(z, y, bounds[2].clone()));
            let xs = bounds[2].clone();
            let mut x = *xs.start();
            while x <= *xs.end() {
                let possible = |x| {
                    [z, y, x] != reference
                        && cube_sums.is_none_or(|row| {
                            (mean_sum - row[x - xs.start()]).abs() <= sum_threshold
                        })
                };
                if !possible(x) {
                    x += 1;
                    continue;
                }
                let four =
                    (SIZE == 4 || SIZE == 5) && *xs.end() - x >= 3 && (x + 1..x + 4).all(possible);
                let mut distances = [F::infinity(); 4];
                if four {
                    let biases = [0, 1, 2, 3].map(|lane| {
                        ctx.bias_sum(mode, ref_sigma, count, [dz, dy, rx.abs_diff(x + lane)])
                    });
                    distances = cube_distances::<F, SIZE, 4>(
                        voxels,
                        rows,
                        cols,
                        reference,
                        [z, y, x],
                        size,
                        cutoff,
                        biases,
                        distance_from_sum,
                    );
                } else {
                    let bias = ctx.bias_sum(mode, ref_sigma, count, [dz, dy, rx.abs_diff(x)]);
                    [distances[0]] = cube_distances::<F, SIZE, 1>(
                        voxels,
                        rows,
                        cols,
                        reference,
                        [z, y, x],
                        size,
                        cutoff,
                        [bias],
                        distance_from_sum,
                    );
                }
                let lanes = if four { 4 } else { 1 };
                for (offset, &distance) in distances[..lanes].iter().enumerate() {
                    if distance > cutoff
                        || (distance == cutoff
                            && (matches.len() == cap || mode == Bm3dMode::Wiener))
                        || !distance.is_finite()
                    {
                        continue;
                    }
                    let index = matches.partition_point(|&(d, _)| d <= distance);
                    if matches.len() == cap {
                        matches.pop();
                    }
                    matches.insert(index, (distance, [z, y, x + offset]));
                    if matches.len() == cap && matches[cap - 1].0 < cutoff {
                        cutoff = matches[cap - 1].0;
                        sum_threshold = sum_limit(cutoff);
                    }
                }
                x += lanes;
            }
        }
    }
    let group_size = 1 << (matches.len() + 1).ilog2();
    origins.extend(matches.iter().take(group_size - 1).map(|&(_, p)| p));
}

#[inline]
fn cube_distances<F: Bm3dFloat, const SIZE: usize, const LANES: usize>(
    voxels: &[F],
    rows: usize,
    cols: usize,
    [rz, ry, rx]: Origin,
    [z, y, x]: Origin,
    size: usize,
    cutoff: F,
    initial_sums: [F; LANES],
    distance_from_sum: impl Fn(F) -> F,
) -> [F; LANES] {
    let size = if SIZE == 0 { size } else { SIZE };
    let mut sums = initial_sums;
    for dz in 0..size {
        for dy in 0..size {
            let a = ((rz + dz) * rows + ry + dy) * cols + rx;
            let b = ((z + dz) * rows + y + dy) * cols + x;
            for (dx, &value) in voxels[a..a + size].iter().enumerate() {
                let candidates = &voxels[b + dx..][..LANES];
                for (sum, &candidate) in sums.iter_mut().zip(candidates) {
                    let delta = value - candidate;
                    *sum += delta * delta;
                }
            }
        }
        if sums.iter().all(|&sum| distance_from_sum(sum) > cutoff) {
            return [F::infinity(); LANES];
        }
    }
    sums.map(distance_from_sum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bm4d::transforms::dct;
    use ndarray::Array3;

    fn test_ctx<'a, F: Bm3dFloat>(
        spatial: &'a Array2<F>,
        sigmas: &'a [F],
        spatial_noise: &'a SpatialNoiseField<F>,
        psd: &'a [F],
        autocorr: &'a [[[F; 5]; 5]; 5],
    ) -> MatchContext<'a, F> {
        MatchContext {
            spatial,
            cube_sigmas: sigmas,
            spatial_noise,
            psd,
            autocorr,
            colored: false,
            adaptive_threshold: false,
        }
    }

    #[test]
    fn pruned_matches_keep_the_reference_order_and_threshold_rules() {
        fn check<F: Bm3dFloat>() {
            let volume = Array3::from_shape_fn((7, 8, 9), |(z, y, x)| {
                F::from_f64_c((z / 2 + y + x / 3) as f64 * 0.25 - 1.0)
            });
            let mut autocorr = [[[F::zero(); 5]; 5]; 5];
            autocorr[0][0][0] = F::one();
            let unit_field = SpatialNoiseField::unit();
            for size in [1, 2, 4] {
                let spatial = dct::<F>(size);
                let sigmas = vec![F::from_f64_c(0.05); volume.dim().0];
                let psd = vec![F::one(); size.pow(3)];
                let ctx = test_ctx(&spatial, &sigmas, &unit_field, &psd, &autocorr);
                let references = [&[0, 3][..]; 3];
                let sums = CubeSums::new(volume.view(), references, 2, size).unwrap();
                let mut matches = Vec::new();
                let mut origins = Vec::new();
                let mut ref_buf = Vec::new();
                for budget in [0, 512, MAX_TILE_CACHE_BYTES] {
                    for cap in [1, 3, 8, 128] {
                        for threshold in [0.0, 0.0625, 1.0] {
                            let params = Bm4dStageParams {
                                cube_size: size,
                                search_window: 5,
                                max_matches: cap,
                                match_threshold: F::from_f64_c(threshold),
                                ..Bm4dStageParams::default()
                            };
                            for mode in [Bm3dMode::HardThreshold, Bm3dMode::Wiener] {
                                let mut pre_table = TilePrethreshold::with_byte_budget(
                                    volume.shape(),
                                    references,
                                    2,
                                    size,
                                    budget,
                                );
                                for reference in [[0, 0, 0], [3, 3, 3]] {
                                    group_origins_pruned(
                                        volume.view(),
                                        reference,
                                        &params,
                                        mode,
                                        &ctx,
                                        Some(&sums),
                                        (mode == Bm3dMode::HardThreshold).then_some(&mut pre_table),
                                        &mut ref_buf,
                                        &mut matches,
                                        &mut origins,
                                    );
                                    assert_eq!(
                                        origins,
                                        group_origins(
                                            volume.view(),
                                            reference,
                                            &params,
                                            mode,
                                            &ctx
                                        )
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        check::<f32>();
        check::<f64>();
    }

    #[test]
    fn prethreshold_capacity_stays_within_the_table_budget() {
        let volume = Array3::<f32>::ones((8, 8, 11));
        let spatial = dct(8);
        let field = SpatialNoiseField::unit();
        let ctx = test_ctx(
            &spatial,
            &[1.0; 8],
            &field,
            &[1.0; 512],
            &[[[0.0; 5]; 5]; 5],
        );
        let references = [&[0][..], &[0][..], &[0, 3][..]];
        let mut table = TilePrethreshold::with_byte_budget(volume.shape(), references, 0, 8, 7000);
        for x in 0..4 {
            table.ensure(x, volume.view(), [0, 0, x], &ctx);
        }
        assert_eq!(table.ready, [1, 1, 1, 2]);
        assert_eq!(table.vals.len(), 3 * 511);
        assert!(table.vals.capacity() <= table.max_vals);
    }

    #[test]
    fn dc_only_cache_fallback_recomputes_ac_and_matches_oracle() {
        let volume = Array3::from_shape_fn((6, 6, 8), |(z, y, x)| {
            ((z * 19 + y * 37 + x * 11) as f64 * 0.7).sin()
        });
        let size = 4;
        let spatial = dct::<f64>(size);
        let sigmas = vec![0.01; volume.dim().0];
        let psd = vec![1.0; 64];
        let mut autocorr = [[[0.0; 5]; 5]; 5];
        autocorr[0][0][0] = 1.0;
        let unit_field = SpatialNoiseField::unit();
        let ctx = test_ctx(&spatial, &sigmas, &unit_field, &psd, &autocorr);
        let references = [&[0, 1][..], &[0, 1][..], &[0, 2][..]];
        let params = Bm4dStageParams {
            cube_size: size,
            search_window: 5,
            max_matches: 8,
            match_threshold: 2.0,
            ..Bm4dStageParams::default()
        };
        // Metadata for 3*3*5 = 45 origins is 45 * 25 = 1125 bytes; budget 2400 enables metadata
        // with room for only ~33 f64 AC coefficients, forcing later candidates into ready == 2.
        let mut table =
            TilePrethreshold::with_byte_budget(volume.shape(), references, 2, size, 2400);
        assert!(table.enabled);
        let mut matches = Vec::new();
        let mut origins = Vec::new();
        let mut ref_buf = Vec::new();
        for reference in [[0, 0, 0], [1, 1, 2]] {
            group_origins_pruned(
                volume.view(),
                reference,
                &params,
                Bm3dMode::HardThreshold,
                &ctx,
                None,
                Some(&mut table),
                &mut ref_buf,
                &mut matches,
                &mut origins,
            );
            assert!(table.ready.contains(&2));
            assert!(table.vals.capacity() <= table.max_vals);
            assert_eq!(
                origins,
                group_origins(
                    volume.view(),
                    reference,
                    &params,
                    Bm3dMode::HardThreshold,
                    &ctx,
                )
            );
        }
    }

    #[test]
    fn wiener_size_five_distance_conversion_matches_at_strict_cutoff() {
        let mut volume = Array3::<f64>::zeros((5, 5, 6));
        volume[[0, 0, 5]] = 3.0 / 1024.0;
        let sq = (3.0_f64 / 1024.0).powi(2);
        let mul_cutoff = sq * (1.0 / 125.0);
        let div_cutoff = sq / 125.0;
        assert!(div_cutoff < mul_cutoff);

        let spatial = dct(5);
        let sigmas = [0.0; 2];
        let psd = vec![1.0; 125];
        let mut autocorr = [[[0.0; 5]; 5]; 5];
        autocorr[0][0][0] = 1.0;
        let unit_field = SpatialNoiseField::unit();
        let ctx = test_ctx(&spatial, &sigmas, &unit_field, &psd, &autocorr);
        let references = [&[0][..]; 3];
        let sums = CubeSums::new(volume.view(), references, 1, 5).unwrap();

        for cutoff in [div_cutoff, mul_cutoff] {
            let params = Bm4dStageParams {
                cube_size: 5,
                step_size: 1,
                max_matches: 2,
                search_window: 3,
                match_threshold: cutoff,
            };
            let mut matches = Vec::new();
            let mut origins = Vec::new();
            let mut ref_buf = Vec::new();
            group_origins_pruned(
                volume.view(),
                [0, 0, 0],
                &params,
                Bm3dMode::Wiener,
                &ctx,
                Some(&sums),
                None,
                &mut ref_buf,
                &mut matches,
                &mut origins,
            );
            assert_eq!(
                origins,
                group_origins(volume.view(), [0, 0, 0], &params, Bm3dMode::Wiener, &ctx)
            );
        }
    }

    #[test]
    fn only_hard_thresholding_accepts_exact_distance_ties() {
        let volume = Array3::from_shape_vec((1, 1, 2), vec![0.0_f64, 0.5]).unwrap();
        let params = Bm4dStageParams {
            cube_size: 1,
            step_size: 1,
            max_matches: 2,
            search_window: 3,
            match_threshold: 0.25,
        };
        let spatial = dct(1);
        let sigmas = [0.0];
        let psd = [1.0];
        let mut autocorr = [[[0.0; 5]; 5]; 5];
        autocorr[0][0][0] = 1.0;
        let unit_field = SpatialNoiseField::unit();
        let ctx = test_ctx(&spatial, &sigmas, &unit_field, &psd, &autocorr);
        let reference = [0, 0, 0];
        assert_eq!(
            group_origins(
                volume.view(),
                reference,
                &params,
                Bm3dMode::HardThreshold,
                &ctx
            ),
            vec![reference, [0, 0, 1]],
        );
        assert_eq!(
            group_origins(volume.view(), reference, &params, Bm3dMode::Wiener, &ctx),
            vec![reference],
        );
    }

    #[test]
    fn group_cap_applies_with_loose_threshold_and_preserves_reference() {
        let volume = Array3::from_elem((16, 16, 16), 1.0);
        let params = Bm4dStageParams {
            search_window: 5,
            match_threshold: 1.0,
            max_matches: 12,
            ..Bm4dStageParams::default()
        };
        let spatial = dct(4);
        let sigmas = vec![0.1; 16];
        let psd = vec![1.0; 64];
        let mut autocorr = [[[0.0; 5]; 5]; 5];
        autocorr[0][0][0] = 1.0;
        let unit_field = SpatialNoiseField::unit();
        let ctx = test_ctx(&spatial, &sigmas, &unit_field, &psd, &autocorr);
        let reference = [6, 6, 6];
        let group = group_origins(
            volume.view(),
            reference,
            &params,
            Bm3dMode::HardThreshold,
            &ctx,
        );
        assert_eq!(group.len(), 8);
        assert_eq!(group[0], reference);
        assert!(!group[1..].contains(&reference));
    }
}
