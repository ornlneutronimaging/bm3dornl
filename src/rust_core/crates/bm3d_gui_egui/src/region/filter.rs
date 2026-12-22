use crate::{
    data::{Bounds, Detector, Volume3D},
    processing::{ProcessingManager, ProcessingState, SCALE_COUNT},
    ui::Bm3dParameters,
};
use bm3d_core::RingRemovalMode;
use serde_json::{Value, json};

pub struct Run {
    pub manager: ProcessingManager,
    pub context: Bounds,
    pub selected: Bounds,
    info: Value,
    full_scan: bool,
}

pub fn context(
    input: &Volume3D,
    selected: Bounds,
    params: &Bm3dParameters,
) -> Result<Bounds, String> {
    let shape = input.original_shape();
    if !selected.fits(shape) {
        return Err("Select at least one voxel on each axis within the input.".into());
    }
    if let Some(error) = params.validation_error(Some(input)) {
        return Err(error);
    }
    let padded = if params.volumetric {
        let (config, adaptation) = params.volume_options.resolve();
        let levels = config.binned_levels(adaptation, shape);
        let bin = 1usize << levels;
        let grid = config.hard.step_size * bin;
        let halo = config.hard.halo() + config.wiener.halo();
        // Each coarser level doubles the support and needs neighbors for interpolation.
        let mut margin = halo * (2 * bin - 1) + 2 * (bin - 1);
        loop {
            let mut b = selected.padded([margin; 3], shape);
            for (a, n) in shape.into_iter().enumerate() {
                b.start[a] = b.start[a] / grid * grid;
                b.end[a] = (b.end[a].div_ceil(grid) * grid).min(n);
            }
            if config.binned_levels(adaptation, b.size()) == levels || b.size() == shape {
                break b;
            }
            margin += grid;
        }
    } else {
        params.to_multiscale_config().validate()?;
        let axis = params.processing_axis;
        let mut b = Bounds {
            start: [0; 3],
            end: shape,
        };
        b.start[axis] = selected.start[axis];
        b.end[axis] = selected.end[axis];
        b
    };
    if params.volumetric {
        let (config, _) = params.volume_options.resolve();
        for stage in [config.hard, config.wiener] {
            stage.validate_shape(padded.size())?;
        }
    } else if params.mode != RingRemovalMode::FourierSvd
        && padded
            .size()
            .into_iter()
            .enumerate()
            .any(|(a, n)| a != params.processing_axis && n < params.patch_size)
    {
        return Err("Processing planes are smaller than the patch. Choose a smaller patch.".into());
    }
    Ok(padded)
}

fn disk_bounds(mut bounds: Bounds, shape: [usize; 3], detector: Detector) -> Bounds {
    let flip = |b: &mut Bounds, a: usize| {
        (b.start[a], b.end[a]) = (shape[a] - b.end[a], shape[a] - b.start[a]);
    };
    if matches!(detector, Detector::Qhy | Detector::Ccd) {
        flip(&mut bounds, 1);
    }
    if detector == Detector::Ccd {
        flip(&mut bounds, 2);
    }
    if matches!(detector, Detector::Qhy | Detector::Timepix) {
        bounds.start.swap(1, 2);
        bounds.end.swap(1, 2);
    }
    bounds
}

fn metadata(input: &Volume3D, selected: Bounds, padded: Bounds, p: &Bm3dParameters) -> Value {
    let disk = disk_bounds(selected, input.original_shape(), input.detector);
    let mut info = json!({"region_coordinates":"zero-based, end exclusive","detector":format!("{:?}",input.detector),"version":env!("CARGO_PKG_VERSION")});
    for a in 0..3 {
        info[format!("region_start_d{a}")] = selected.start[a].into();
        info[format!("region_end_d{a}")] = selected.end[a].into();
        info[format!("disk_offset_d{a}")] = disk.start[a].into();
        info[format!("disk_end_d{a}")] = disk.end[a].into();
        info[format!("context_start_d{a}")] = padded.start[a].into();
        info[format!("context_end_d{a}")] = padded.end[a].into();
    }
    if !p.volumetric {
        let c = p.to_config();
        info[SCALE_COUNT] = 1.into();
        info["method"] = p.method_label().into();
        info["processing_axis"] = p.processing_axis.into();
        if p.mode == RingRemovalMode::FourierSvd {
            info["fft_alpha"] = c.fft_alpha.into();
            info["notch_width"] = c.notch_width.into();
        } else {
            info["patch_size"] = c.patch_size.into();
            info["step_size"] = c.step_size.into();
            info["search_window"] = c.search_window.into();
            info["max_matches"] = c.max_matches.into();
            if let Some(sigma) = p.data_sigma() {
                info["sigma"] = sigma.into();
                info["sigma_units"] = "input intensity".into();
                info["sigma_source"] = "supplied".into();
            } else {
                info["sigma_random"] = c.sigma_random.into();
                info["sigma_source"] = if c.sigma_random <= 1e-6 {
                    "estimated"
                } else {
                    "supplied"
                }
                .into();
            }
            info["hadamard_fast_mode"] = u64::from(p.use_hadamard_fast_mode).into();
            if p.uses_multiscale() {
                let width = if p.processing_axis == 2 {
                    padded.size()[1]
                } else {
                    padded.size()[2]
                };
                let levels = p
                    .to_multiscale_config()
                    .num_scales
                    .unwrap_or_else(|| bm3d_core::multiscale::compute_num_scales(width));
                let scales = (0..=levels)
                    .take_while(|level| width.div_ceil(1 << level) >= c.patch_size)
                    .count();
                info[SCALE_COUNT] = scales.into();
                info["auto_scales"] = u64::from(p.num_scales == 0).into();
                info["log_domain_input"] = u64::from(p.log_domain_input).into();
            }
        }
    }
    info
}

impl Run {
    pub fn start(input: &Volume3D, selected: Bounds, p: &Bm3dParameters) -> Result<Self, String> {
        let context = context(input, selected, p)?;
        let mut manager = ProcessingManager::new();
        let padded = input.crop(context)?;
        let full_scan = p.volumetric
            && (context.size() == input.original_shape()
                || (p.volume_options.resolve().0.signal_range.is_none()
                    && input.intensity.get().is_none()));
        if p.volumetric {
            manager.start_bm4d(padded, p.volume_options);
        } else {
            manager.start_processing(padded, p.plane_filter());
        }
        Ok(Self {
            manager,
            selected,
            context,
            full_scan,
            info: metadata(input, selected, context, p),
        })
    }

    pub fn scan_label(&self, done: usize, depth: usize) -> String {
        if self.full_scan && done <= depth {
            format!("First scan of the full volume · {done} of {depth} planes")
        } else {
            crate::scan_label(done, self.context.size()[0])
        }
    }

    pub fn poll(&mut self, source: &Volume3D) -> Result<Option<(Volume3D, Volume3D)>, String> {
        self.manager.poll_progress();
        if let ProcessingState::Error(message) = self.manager.state() {
            if message.contains("only finite values")
                && let Some(pos) = source.first_nonfinite
            {
                let location = if (0..3)
                    .all(|a| (self.selected.start[a]..self.selected.end[a]).contains(&pos[a]))
                {
                    "inside"
                } else {
                    "outside"
                };
                let [z, y, x] = pos.map(|v| v + 1);
                return Err(format!(
                    "The input contains a nonfinite value {location} the selected box at D0 {z}, D1 {y}, D2 {x}. Check the input before retrying."
                ));
            }
            return Err(message.clone());
        }
        let Some(filtered) = self.manager.take_processed_result() else {
            return Ok(None);
        };
        let mut original = source.crop(self.selected)?;
        let mut result = filtered.crop(self.selected.relative_to(self.context))?;
        result.set_axis_mapping(original.axis_mapping());
        let mut info = result.run_info.take().unwrap_or_else(|| json!({}));
        if result.unchanged_slices > 0 {
            info["unchanged_slices"] = result.unchanged_slices.into();
        }
        for (k, v) in self.info.as_object().unwrap() {
            info[k] = v.clone();
        }
        original.run_info = Some(info.clone());
        result.run_info = Some(info);
        Ok(Some((original, result)))
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        self.manager.request_cancel();
    }
}
