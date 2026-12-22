use std::ops::Range;

use ndarray::{Array3, ArrayView3, s};

use crate::{
    Bm3dFloat,
    pipeline::{Bm3dMode, reference_positions},
};

use super::{
    Bm4dAdaptation, Bm4dConfig, Bm4dStageParams, ProgressCallback, check_nonnegative,
    noise::NoiseProfile,
    pyramid::{Recomposer, bin2, max_pass_depth},
    reference::{PairCorrelation, finite_estimate, multiscale_applies, report_progress},
    rounding::rounding_sigma,
    stage::Stage,
};

/// Denoise an in-memory volume using the current Rayon pool.
pub fn bm4d_denoise<F: Bm3dFloat>(
    volume: ArrayView3<F>,
    config: &Bm4dConfig<F>,
    progress: Option<&ProgressCallback<'_>>,
) -> Result<Array3<F>, String> {
    bm4d_denoise_with_adaptation(volume, config, Bm4dAdaptation::default(), progress)
}

/// Denoise an in-memory volume with explicit high-noise adaptation control.
pub fn bm4d_denoise_with_adaptation<F: Bm3dFloat>(
    volume: ArrayView3<F>,
    config: &Bm4dConfig<F>,
    adaptation: Bm4dAdaptation,
    progress: Option<&ProgressCallback<'_>>,
) -> Result<Array3<F>, String> {
    denoise_in_memory(volume, config, adaptation, progress).map(|(output, _)| output)
}

fn denoise_in_memory<F: Bm3dFloat>(
    volume: ArrayView3<F>,
    config: &Bm4dConfig<F>,
    adaptation: Bm4dAdaptation,
    progress: Option<&ProgressCallback<'_>>,
) -> Result<(Array3<F>, Bm4dRun<F>), String> {
    let mut output = Array3::zeros(volume.dim());
    let run = bm4d_denoise_streaming_with_info(
        volume.dim(),
        config,
        adaptation,
        progress,
        |range| {
            Ok(volume
                .slice(s![range, .., ..])
                .as_standard_layout()
                .into_owned())
        },
        |range, slab| {
            output.slice_mut(s![range, .., ..]).assign(&slab);
            Ok(())
        },
    )?;
    Ok((output, run))
}

/// Denoise with bounded slab storage using the current Rayon pool.
///
/// Progress counts reference cubes across both stages at full resolution and
/// every active coarse scale. Sigma is in input units.
///
/// # Arguments
///
/// The reader supplies unchanged axis-0 planes in input units, possibly
/// repeatedly. The writer receives disjoint ranges in order on the original
/// intensity scale.
///
/// # Errors
///
/// A callback error stops the run and leaves completed ranges in place.
pub fn bm4d_denoise_streaming<F: Bm3dFloat>(
    shape: (usize, usize, usize),
    config: &Bm4dConfig<F>,
    progress: Option<&ProgressCallback<'_>>,
    read: impl FnMut(Range<usize>) -> Result<Array3<F>, String>,
    write: impl FnMut(Range<usize>, Array3<F>) -> Result<(), String>,
) -> Result<(), String> {
    bm4d_denoise_streaming_with_adaptation(
        shape,
        config,
        Bm4dAdaptation::default(),
        progress,
        read,
        write,
    )
}

/// Denoise with bounded slab storage and explicit high-noise adaptation control.
pub fn bm4d_denoise_streaming_with_adaptation<F: Bm3dFloat>(
    shape: (usize, usize, usize),
    config: &Bm4dConfig<F>,
    adaptation: Bm4dAdaptation,
    progress: Option<&ProgressCallback<'_>>,
    read: impl FnMut(Range<usize>) -> Result<Array3<F>, String>,
    write: impl FnMut(Range<usize>, Array3<F>) -> Result<(), String>,
) -> Result<(), String> {
    bm4d_denoise_streaming_with_info(shape, config, adaptation, progress, read, write).map(|_| ())
}

/// Full-resolution noise and settings for a completed BM4D run.
pub struct Bm4dRun<F: Bm3dFloat> {
    /// Global noise SD in input units before strength or detail scaling.
    pub sigma: f64,
    /// Primary stage settings, absent when the input passed through unchanged.
    pub primary: Option<Bm4dConfig<F>>,
    /// Additional Wiener cube edge for a blend of both detail endpoints.
    pub fine_wiener_cube_size: Option<usize>,
    /// Search window edge of the finer filter for a blend of both detail endpoints.
    pub fine_search_window: Option<usize>,
    /// Filtered scales including full resolution, zero when the input passed through unchanged.
    pub scales: usize,
    /// Whether the global noise SD is the rounding estimate.
    pub rounding: bool,
    /// Why requested rounding gave way to the ordinary estimate.
    pub rounding_fallback: Option<String>,
}

/// Stream BM4D and return the noise level and adapted full-resolution parameters.
pub fn bm4d_denoise_streaming_with_info<F: Bm3dFloat>(
    shape: (usize, usize, usize),
    config: &Bm4dConfig<F>,
    adaptation: Bm4dAdaptation,
    progress: Option<&ProgressCallback<'_>>,
    read: impl FnMut(Range<usize>) -> Result<Array3<F>, String>,
    write: impl FnMut(Range<usize>, Array3<F>) -> Result<(), String>,
) -> Result<Bm4dRun<F>, String> {
    bm4d_denoise_streaming_in_range(shape, config, adaptation, None, progress, read, write)
}

/// Full-volume statistics for normalizing a subvolume.
#[derive(Clone, Copy)]
pub struct Bm4dIntensity<F>(F, F, F, F);

impl<F: Bm3dFloat> Bm4dIntensity<F> {
    /// Measure the full volume's finite extrema and robust intensity range.
    pub fn measure(
        shape: [usize; 3],
        slab_depth: usize,
        mut read: impl FnMut(Range<usize>) -> Result<Array3<F>, String>,
    ) -> Result<Self, String> {
        let [depth, rows, cols] = shape;
        let len = depth
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(cols))
            .filter(|&n| n > 0 && n <= isize::MAX as usize)
            .ok_or("Invalid volume shape")?;
        let (min, max, origin, span) =
            normalization(depth, len, slab_depth.clamp(1, depth), None, &mut |range| {
                let expected = (range.len(), rows, cols);
                let slab = read(range)?;
                if slab.dim() != expected {
                    return Err("Incorrect slab dimensions".into());
                }
                Ok(slab)
            })?;
        Ok(Self(min, max, origin, span))
    }
}

/// Stream BM4D with optional full-volume intensity statistics for a subvolume.
pub fn bm4d_denoise_streaming_in_range<F: Bm3dFloat>(
    shape: (usize, usize, usize),
    config: &Bm4dConfig<F>,
    adaptation: Bm4dAdaptation,
    intensity: Option<Bm4dIntensity<F>>,
    progress: Option<&ProgressCallback<'_>>,
    mut read: impl FnMut(Range<usize>) -> Result<Array3<F>, String>,
    mut write: impl FnMut(Range<usize>, Array3<F>) -> Result<(), String>,
) -> Result<Bm4dRun<F>, String> {
    config.validate()?;
    let (depth, rows, cols) = shape;
    let len = depth
        .checked_mul(rows)
        .and_then(|n| n.checked_mul(cols))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or("volume dimensions are too large")?;
    let hard = Geometry::new(shape, &config.hard)?;
    let wiener = Geometry::new(shape, &config.wiener)?;
    let total = hard.count + wiener.count;
    let slab_depth = config.slab_depth.min(depth);

    let mut read = |planes: Range<usize>| {
        let expected_shape = (planes.len(), rows, cols);
        let slab = read(planes)?;
        if slab.dim() != expected_shape {
            return Err("read callback returned incorrect slab dimensions".into());
        }
        if slab.is_standard_layout() {
            Ok(slab)
        } else {
            Ok(slab.as_standard_layout().into_owned())
        }
    };

    let (min, max, origin, span) = match (intensity, config.signal_range) {
        (Some(Bm4dIntensity(lo, hi, origin, span)), None) => (lo, hi, origin, span),
        _ => normalization(depth, len, slab_depth, config.signal_range, &mut read)?,
    };
    if !span.is_finite() {
        return Err("volume intensity range must be finite".into());
    }
    let normalize = |value: F| (value - origin) / span;
    if min != max && (!normalize(min).is_finite() || !normalize(max).is_finite()) {
        return Err("normalized volume intensities must be finite".into());
    }
    let (rounding, rounding_fallback) = if config.sigma == F::zero() && config.rounded_integers {
        match rounding_sigma(shape, &mut read)? {
            Ok(sigma) => (Some(F::from_f64_c(sigma)), None),
            Err(reason) => (None, Some(reason)),
        }
    } else {
        (None, None)
    };
    // An accepted rounding estimate filters at most one level.
    let adaptation = Bm4dAdaptation {
        binned_levels: if rounding.is_some() {
            0
        } else {
            adaptation.binned_levels
        },
        ..adaptation
    };
    let mut read_normalized = |planes| -> Result<Array3<F>, String> {
        let mut slab = read(planes)?;
        slab.mapv_inplace(normalize);
        if slab.iter().any(|value| !value.is_finite()) {
            return Err("stage inputs must contain only finite values".into());
        }
        Ok(slab)
    };
    let mut run = Bm4dRun {
        sigma: rounding.unwrap_or(config.sigma).to_f64().unwrap(),
        primary: None,
        fine_wiener_cube_size: None,
        fine_search_window: None,
        scales: 0,
        rounding: rounding.is_some(),
        rounding_fallback,
    };
    if min == max {
        for planes in slabs(depth, slab_depth) {
            let slab = read(planes.clone())?;
            write(planes, slab)?;
        }
        report_progress(progress, total, total)?;
        return Ok(run);
    }
    let mut noise =
        if let Some(sigma) = rounding.or((config.sigma > F::zero()).then_some(config.sigma)) {
            NoiseProfile::white(
                depth,
                sigma / span,
                config.hard.cube_size,
                config.wiener.cube_size,
            )
        } else {
            NoiseProfile::estimate_streaming(
                shape,
                slab_depth,
                config.hard.cube_size,
                config.wiener.cube_size,
                &mut read_normalized,
            )?
        };
    check_nonnegative(noise.sigma_global, "normalized sigma")?;
    if noise.sigma_global == F::zero() {
        for planes in slabs(depth, slab_depth) {
            let slab = read(planes.clone())?;
            write(planes, slab)?;
        }
        report_progress(progress, total, total)?;
        return Ok(run);
    }

    if config.sigma == F::zero() {
        run.sigma = noise.sigma_global.to_f64().unwrap() * span.to_f64().unwrap();
    }

    let mixed = config.detail > 0.0 && config.detail < 1.0;
    let endpoint = Bm4dConfig {
        detail: if mixed { 0.0 } else { config.detail },
        ..*config
    };
    let measured = noise.sigma_global;
    noise.apply_strength(config.strength)?;
    let adapt =
        |cfg: &Bm4dConfig<F>| cfg.adapted_for_noise(measured, shape, noise.colored, adaptation);
    let adapted = adapt(&endpoint);
    run.primary = Some(adapted);
    run.scales = 1;
    let mut extra = if mixed {
        let fine = adapt(&Bm4dConfig {
            detail: 1.0,
            ..*config
        });
        run.fine_wiener_cube_size = Some(fine.wiener.cube_size);
        run.fine_search_window = Some(fine.hard.search_window);
        let released = if multiscale_applies(config, adaptation, shape) {
            max_pass_depth(depth, slab_depth)
        } else {
            slab_depth
        };
        Some(FinePass::new(
            shape,
            fine,
            adaptation,
            noise.fine_profile(&fine),
            released,
        )?)
    } else {
        None
    };
    noise.set_wiener_size(shape, adapted.wiener.cube_size, &mut read_normalized)?;
    let total = Geometry::new(shape, &adapted.hard)?.count
        + Geometry::new(shape, &adapted.wiener)?.count
        + extra
            .as_ref()
            .map_or(0, |pass| pass.hard.count + pass.wiener.count);

    // The estimate of the 2x binned volume is held in memory: one eighth of the voxels.
    let coarse_count = std::cell::Cell::new(0);
    let mut columns = None;
    let mut fine_columns = None;
    let mut recomposer = if multiscale_applies(config, adaptation, shape) {
        let even = depth / 2 * 2;
        let chunk = (slab_depth / 2).max(1) * 2;
        let mut binned = Array3::zeros((depth / 2, rows / 2, cols / 2));
        for start in (0..even).step_by(chunk) {
            let end = (start + chunk).min(even);
            let slab = read_normalized(start..end)?;
            binned
                .slice_mut(s![start / 2..end / 2, .., ..])
                .assign(&bin2(slab.view()));
        }
        binned.mapv_inplace(|value| value * span + origin);
        let report_coarse = |done, count| {
            coarse_count.set(count);
            report_progress(progress, done, total + count)
        };
        let coarser = adaptation.for_binned_level();
        let guide = config.binned_guide();
        let (coarse, level) =
            denoise_in_memory(binned.view(), &guide, coarser, Some(&report_coarse))?;
        run.scales += level.scales;
        let coarse = coarse.mapv_into(normalize);
        let estimate = |fine| {
            super::columns::ColumnMeans::estimate(
                binned.view(),
                coarse.view(),
                &noise,
                span,
                adaptation.binned_levels,
                fine,
            )
        };
        columns = estimate(config.detail == 1.0);
        if mixed {
            fine_columns = estimate(true);
        }
        // Both detail endpoints need the same column guide even when detail=1 skips recomposition.
        (config.detail < 1.0).then(|| Recomposer::new(coarse, depth, adaptation.binned_levels >= 2))
    } else {
        None
    };

    if config.detail == 1.0 {
        noise = noise.fine_profile(&adapted);
    }
    let mut primary = FinePass::new(shape, adapted, adaptation, noise, slab_depth)?;
    let mut completed = coarse_count.get();
    let total = total + completed;
    if completed == 0 {
        report_progress(progress, 0, total)?;
    }
    for output in slabs(depth, slab_depth) {
        let slab = primary.run(
            &output,
            &mut read_normalized,
            &mut completed,
            total,
            progress,
        )?;
        let ready = match recomposer.as_mut() {
            Some(recomposer) => recomposer.push(slab),
            None => Some((output, slab)),
        };
        if let Some((planes, slab)) = ready {
            // The recomposer delays a few planes. Run the fine filter on exactly the ready range.
            let fine = if let Some(filter) = &mut extra {
                let other = filter.run(
                    &planes,
                    &mut read_normalized,
                    &mut completed,
                    total,
                    progress,
                )?;
                Some(match fine_columns.as_mut() {
                    Some(columns) => columns.apply(planes.start, other, planes.end == depth),
                    None => (planes.start, other),
                })
            } else {
                None
            };
            let (start, slab) = match columns.as_mut() {
                Some(columns) => columns.apply(planes.start, slab, planes.end == depth),
                None => (planes.start, slab),
            };
            if slab.is_empty() {
                continue;
            }
            let planes = start..start + slab.dim().0;
            let mut result = slab.mapv_into(|value| value * span + origin);
            if let Some((fine_start, other)) = fine {
                debug_assert_eq!(start, fine_start);
                let fine = other.mapv_into(|value| value * span + origin);
                super::reference::blend(&mut result, &fine, config.detail);
            }
            write(planes, finite_estimate(result)?)?;
        }
    }
    report_progress(progress, total, total)?;
    Ok(run)
}

fn slabs(depth: usize, slab_depth: usize) -> impl Iterator<Item = Range<usize>> {
    (0..depth)
        .step_by(slab_depth)
        .map(move |start| start..start.saturating_add(slab_depth).min(depth))
}

#[cfg(test)]
pub(super) type Pass = ((usize, usize, usize), [usize; 2], f64);
#[cfg(test)]
thread_local! {
    /// Shape, search windows and noise SD of each filter in order of creation.
    pub(super) static PASSES: std::cell::RefCell<Vec<Pass>> = const { std::cell::RefCell::new(Vec::new()) };
}

struct FinePass<F: Bm3dFloat> {
    adapted: Bm4dConfig<F>,
    adaptation: Bm4dAdaptation,
    noise: NoiseProfile<F>,
    hard: Geometry,
    wiener: Geometry,
    pilot: RollingPilot<F>,
    hard_pairs: Option<PairCorrelation<F>>,
    wiener_pairs: Option<PairCorrelation<F>>,
}

impl<F: Bm3dFloat> FinePass<F> {
    fn new(
        shape: (usize, usize, usize),
        adapted: Bm4dConfig<F>,
        adaptation: Bm4dAdaptation,
        noise: NoiseProfile<F>,
        output: usize,
    ) -> Result<Self, String> {
        #[cfg(test)]
        PASSES.with_borrow_mut(|passes| {
            let windows = [adapted.hard.search_window, adapted.wiener.search_window];
            passes.push((shape, windows, noise.sigma_global.to_f64().unwrap()));
        });
        let (depth, rows, cols) = shape;
        let hard = Geometry::new(shape, &adapted.hard)?;
        let wiener = Geometry::new(shape, &adapted.wiener)?;
        let slab_depth = adapted.slab_depth.min(depth);
        let planes = pilot_planes(depth, slab_depth, wiener.halo, output);
        let pilot = RollingPilot::new(rows, cols, planes);
        let hard_pairs = PairCorrelation::for_stage(noise.colored, &noise.autocorr, &adapted.hard);
        let wiener_pairs =
            PairCorrelation::for_stage(noise.colored, &noise.autocorr, &adapted.wiener);
        Ok(Self {
            adapted,
            adaptation,
            noise,
            hard,
            wiener,
            pilot,
            hard_pairs,
            wiener_pairs,
        })
    }

    fn run(
        &mut self,
        output: &Range<usize>,
        read_normalized: &mut impl FnMut(Range<usize>) -> Result<Array3<F>, String>,
        completed: &mut usize,
        total: usize,
        progress: Option<&ProgressCallback<'_>>,
    ) -> Result<Array3<F>, String> {
        let Self {
            adapted,
            adaptation,
            noise,
            hard,
            wiener,
            pilot,
            hard_pairs,
            wiener_pairs,
        } = self;
        let depth = hard.depth;
        let slab_depth = adapted.slab_depth.min(depth);
        let adapt_hard = adaptation.adapt_hard_match_threshold;
        let adapt_wiener = adaptation.adapt_wiener_match_threshold;
        let support = wiener.support(output);
        pilot.advance(&support, depth, slab_depth, |basic| {
            let input = hard.support(&basic);
            let noisy = read_normalized(input.clone())?;
            let stage = Stage::new(
                noisy.view(),
                noisy.view(),
                Bm3dMode::HardThreshold,
                noise.background,
                noise.sigma_global,
                &noise.sigma_z[input.clone()],
                noise.spatial.with_z_offset(input.start),
                &noise.psd_hard,
                &noise.autocorr,
                noise.colored,
                hard_pairs.as_ref(),
                adapt_hard,
                &adapted.hard,
                adapted.threshold,
            );
            hard.run(stage, &basic, input.start, completed, total, progress)
        })?;
        let noisy = read_normalized(support.clone())?;
        let stage = Stage::new(
            noisy.view(),
            pilot.view(&support),
            Bm3dMode::Wiener,
            noise.background,
            noise.sigma_global,
            &noise.sigma_z[support.clone()],
            noise.spatial.with_z_offset(support.start),
            &noise.psd_wiener,
            &noise.autocorr,
            noise.colored,
            wiener_pairs.as_ref(),
            adapt_wiener,
            &adapted.wiener,
            adapted.threshold,
        );
        wiener.run(stage, output, support.start, completed, total, progress)
    }
}

struct Geometry {
    depth: usize,
    last: usize,
    step: usize,
    xy: [Vec<usize>; 2],
    halo: usize,
    count: usize,
}

impl Geometry {
    fn new<F: Bm3dFloat>(
        (depth, rows, cols): (usize, usize, usize),
        params: &Bm4dStageParams<F>,
    ) -> Result<Self, String> {
        let size = params.cube_size;
        params.validate_shape([depth, rows, cols])?;
        let step = params.step_size;
        let last = depth - size;
        let xy = [rows, cols].map(|extent| reference_positions(extent, size, step));
        let count = (last.div_ceil(step) + 1) * xy[0].len() * xy[1].len();
        Ok(Self {
            depth,
            last,
            step,
            xy,
            count,
            // A reference can contribute via any cube in its search window.
            // Its own search window must fit in the loaded input as well.
            halo: params.halo(),
        })
    }

    fn support(&self, output: &Range<usize>) -> Range<usize> {
        output.start.saturating_sub(self.halo)..output.end.saturating_add(self.halo).min(self.depth)
    }

    fn run<F: Bm3dFloat>(
        &self,
        stage: Stage<'_, F>,
        output: &Range<usize>,
        input_start: usize,
        completed: &mut usize,
        total: usize,
        progress: Option<&ProgressCallback<'_>>,
    ) -> Result<Array3<F>, String> {
        let radius = stage.params.search_window / 2;
        let first = output
            .start
            .saturating_sub(radius.saturating_add(stage.params.cube_size - 1));
        let end = output.end.saturating_add(radius);
        let mut z: Vec<_> = (first.div_ceil(self.step)
            ..end.min(self.last.saturating_add(1)).div_ceil(self.step))
            .map(|index| index * self.step - input_start)
            .collect();
        if !self.last.is_multiple_of(self.step) && (first..end).contains(&self.last) {
            z.push(self.last - input_start);
        }
        let grid = [z, self.xy[0].clone(), self.xy[1].clone()];
        stage.slab(
            &grid,
            output.start - input_start..output.end - input_start,
            completed,
            total,
            progress,
        )
    }
}

/// Bound on the pilot planes of a filter that completes up to `output` planes at a time.
///
/// Its support reaches `halo` planes past both ends and is filled one slab at a time.
pub(super) fn pilot_planes(depth: usize, slab_depth: usize, halo: usize, output: usize) -> usize {
    output
        .saturating_add(halo.saturating_mul(2))
        .saturating_add(slab_depth)
        .min(depth)
}

struct RollingPilot<F> {
    voxels: Vec<F>,
    // Reserved on first use, so a pass created early holds no planes meanwhile.
    capacity: usize,
    rows: usize,
    cols: usize,
    start: usize,
    end: usize,
}

impl<F: Bm3dFloat> RollingPilot<F> {
    fn new(rows: usize, cols: usize, planes: usize) -> Self {
        Self {
            voxels: Vec::new(),
            capacity: planes * rows * cols,
            rows,
            cols,
            start: 0,
            end: 0,
        }
    }

    fn advance(
        &mut self,
        support: &Range<usize>,
        depth: usize,
        slab_depth: usize,
        mut filter: impl FnMut(Range<usize>) -> Result<Array3<F>, String>,
    ) -> Result<(), String> {
        self.discard_before(support.start);
        while self.end < support.end {
            let range = self.end..self.end.saturating_add(slab_depth).min(depth);
            self.append(&filter(range)?);
        }
        Ok(())
    }

    fn discard_before(&mut self, start: usize) {
        let drop = (start - self.start) * self.rows * self.cols;
        self.voxels.copy_within(drop.., 0);
        self.voxels.truncate(self.voxels.len() - drop);
        self.start = start;
    }

    fn append(&mut self, slab: &Array3<F>) {
        if self.voxels.capacity() == 0 {
            self.voxels.reserve_exact(self.capacity);
        }
        debug_assert!(self.voxels.len() + slab.len() <= self.capacity);
        self.voxels
            .extend_from_slice(slab.as_slice().expect("contiguous pilot slab"));
        self.end += slab.dim().0;
    }

    fn view(&self, range: &Range<usize>) -> ArrayView3<'_, F> {
        let plane_size = self.rows * self.cols;
        let start = (range.start - self.start) * plane_size;
        let end = (range.end - self.start) * plane_size;
        ArrayView3::from_shape(
            (range.len(), self.rows, self.cols),
            &self.voxels[start..end],
        )
        .expect("pilot spans the Wiener support")
    }
}

fn normalization<F: Bm3dFloat>(
    depth: usize,
    len: usize,
    slab_depth: usize,
    signal_range: Option<F>,
    read: &mut impl FnMut(Range<usize>) -> Result<Array3<F>, String>,
) -> Result<(F, F, F, F), String> {
    let trim = (len - 1) / 100;
    let find_ranks = signal_range.is_none() && trim > 0;
    let mut ranks = [trim, len - 1 - trim];
    let mut keys = [0; 2];
    let mut min = F::infinity();
    let mut max = F::neg_infinity();
    let bits = if F::epsilon() == F::from_f64_c(f64::EPSILON) {
        64
    } else {
        32
    };
    let msb = 1 << (bits - 1);
    let mask = (msb - 1) | msb;
    for shift in (0..bits).step_by(8).rev() {
        let mut counts = [[0_usize; 256]; 2];
        for planes in slabs(depth, slab_depth) {
            let slab = read(planes)?;
            for &value in &slab {
                if shift == bits - 8 {
                    if !value.is_finite() {
                        return Err("volume must contain only finite values".into());
                    }
                    min = min.min(value);
                    max = max.max(value);
                }
                if find_ranks {
                    let raw = if bits == 64 {
                        value.to_f64().unwrap().to_bits()
                    } else {
                        u64::from(value.to_f32().unwrap().to_bits())
                    };
                    let key = raw ^ if raw & msb == 0 { msb } else { mask };
                    let bucket = ((key >> shift) & 255) as usize;
                    for (prefix, histogram) in keys.iter().zip(&mut counts) {
                        if (key >> shift) & !255 == prefix >> shift {
                            histogram[bucket] += 1;
                        }
                    }
                }
            }
        }
        if !find_ranks || min == max {
            break;
        }
        // Select the next byte of each rank. Memory stays fixed across scans.
        for ((key, rank), histogram) in keys.iter_mut().zip(&mut ranks).zip(counts) {
            for (bucket, count) in histogram.into_iter().enumerate() {
                if *rank < count {
                    *key |= (bucket as u64) << shift;
                    break;
                }
                *rank -= count;
            }
        }
    }
    let (origin, span) = if let Some(span) = signal_range {
        (F::zero(), span)
    } else if !find_ranks || min == max {
        (min, max - min)
    } else {
        let [lo, hi] = keys.map(|key| {
            let raw = key ^ if key & msb == 0 { mask } else { msb };
            if bits == 64 {
                F::from_f64_c(f64::from_bits(raw))
            } else {
                F::from_f64_c(f64::from(f32::from_bits(raw as u32)))
            }
        });
        if lo == hi {
            (min, max - min)
        } else {
            (lo, hi - lo)
        }
    };
    Ok((min, max, origin, span))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocated_pilot_planes_do_not_increase_with_volume_depth() {
        let slab_depth = 7;
        let [rows, cols] = [2, 3];
        let plane_size = rows * cols;
        let params = Bm4dStageParams {
            cube_size: 2,
            step_size: 2,
            search_window: 5,
            ..Bm4dStageParams::<f32>::default()
        };
        let check = |depth| {
            let wiener = Geometry::new((depth, rows, cols), &params).unwrap();
            let planes = pilot_planes(depth, slab_depth, wiener.halo, slab_depth);
            let mut pilot = RollingPilot::new(rows, cols, planes);
            let mut peak = 0;
            for output in slabs(depth, slab_depth) {
                let support = wiener.support(&output);
                pilot
                    .advance(&support, depth, slab_depth, |planes| {
                        Ok(Array3::from_shape_fn(
                            (planes.len(), rows, cols),
                            |(z, _, _)| (planes.start + z) as f32,
                        ))
                    })
                    .unwrap();
                peak = peak.max(pilot.voxels.capacity() / plane_size);
                for (z, plane) in support.clone().zip(pilot.view(&support).outer_iter()) {
                    assert!(plane.iter().all(|&value| value == z as f32));
                }
            }
            assert!(peak <= 2 * (slab_depth + wiener.halo));
            peak
        };
        assert_eq!(check(35), check(10_000));
    }

    #[test]
    fn released_planes_stay_within_the_reserved_pilot() {
        for depth in [32, 33, 40, 63, 64, 65] {
            for slab_depth in [1, 2, 3, 5, 6, 32, 64] {
                for halo in [0, 1, 3, 13] {
                    let slab_depth = slab_depth.min(depth);
                    let planes =
                        pilot_planes(depth, slab_depth, halo, max_pass_depth(depth, slab_depth));
                    let mut pilot = RollingPilot::new(1, 1, planes);
                    let mut recomposer =
                        Recomposer::<f32>::new(Array3::zeros((depth / 2, 1, 1)), depth, false);
                    let mut next = 0;
                    for slab in slabs(depth, slab_depth) {
                        let Some((range, _)) = recomposer.push(Array3::zeros((slab.len(), 2, 2)))
                        else {
                            continue;
                        };
                        assert_eq!(range.start, next);
                        next = range.end;
                        let support =
                            range.start.saturating_sub(halo)..(range.end + halo).min(depth);
                        pilot
                            .advance(&support, depth, slab_depth, |planes| {
                                Ok(Array3::from_shape_fn((planes.len(), 1, 1), |(z, _, _)| {
                                    (planes.start + z) as f32
                                }))
                            })
                            .unwrap();
                        assert!(
                            pilot.voxels.capacity() <= planes,
                            "{depth} {slab_depth} {halo}"
                        );
                        let view = pilot.view(&support);
                        assert!(support.zip(view).all(|(z, &value)| value == z as f32));
                    }
                    assert_eq!(next, depth);
                }
            }
        }
    }
}
