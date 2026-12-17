use super::{make_progress_fn, map_stack_error, standard_layout};
use bm3d_core::{
    Bm3dConfig, Bm3dPlans, RingRemovalMode, pipeline::check_image_size, stack::StackFilter,
};
use ndarray::Axis;
use numpy::{IntoPyArray, PyArray3, PyReadonlyArray3};
use pyo3::prelude::*;

macro_rules! stack_binding {
    ($name:ident, $pixel:ty) => {
        /// Filter a batch of sinograms normalized by the complete stack range.
        #[pyfunction]
        #[pyo3(signature = (
            images, bounds, streak, *, sigma_random, patch_size, step_size, search_window,
            max_matches, threshold, streak_sigma_smooth, streak_iterations, sigma_map_smoothing,
            streak_sigma_scale, psd_width, search_step, sigma_map=None, progress_callback=None
        ))]
        pub fn $name<'py>(
            py: Python<'py>,
            images: PyReadonlyArray3<'py, $pixel>,
            bounds: (f64, f64),
            streak: bool,
            sigma_random: f64,
            patch_size: usize,
            step_size: usize,
            search_window: usize,
            max_matches: usize,
            threshold: Option<f64>,
            streak_sigma_smooth: f64,
            streak_iterations: usize,
            sigma_map_smoothing: f64,
            streak_sigma_scale: f64,
            psd_width: f64,
            search_step: usize,
            sigma_map: Option<PyReadonlyArray3<'py, $pixel>>,
            progress_callback: Option<Py<PyAny>>,
        ) -> PyResult<Bound<'py, PyArray3<$pixel>>> {
            let mut data = standard_layout(images.as_array()).into_owned();
            let maps = sigma_map.map(|m| standard_layout(m.as_array()).into_owned());
            let defaults = Bm3dConfig::default();
            let config = Bm3dConfig {
                sigma_random, patch_size, step_size, search_window, max_matches,
                threshold: threshold.unwrap_or(defaults.threshold),
                streak_sigma_smooth, streak_iterations, sigma_map_smoothing, streak_sigma_scale,
                psd_width: if streak { psd_width } else { defaults.psd_width },
                search_step: Some(search_step), ..defaults
            };
            let mode = if streak { RingRemovalMode::Streak } else { RingRemovalMode::Generic };
            let (count, rows, cols) = data.dim();
            map_stack_error(config.validate())?;
            map_stack_error(check_image_size(rows, cols, patch_size))?;
            if let Some(map) = &maps
                && ![data.dim(), (count, 1, cols), (1, 1, 1)].contains(&map.dim())
            {
                return Err(pyo3::exceptions::PyValueError::new_err("Invalid sigma_map shape"));
            }
            let progress = progress_callback.map(make_progress_fn);
            let plans = Bm3dPlans::new(patch_size, max_matches);
            let mut filter = StackFilter::new(&plans);
            for (i, mut plane) in data.outer_iter_mut().enumerate() {
                let map = maps.as_ref().map(|m| m.index_axis(Axis(0), if m.dim().0 == 1 { 0 } else { i }));
                let output = py.detach(|| {
                    filter.filter_plane(plane.to_owned(), bounds, mode, &config, map)
                });
                py.check_signals()?;
                let output = map_stack_error(output)?;
                plane.assign(&output);
                if let Some(callback) = &progress {
                    map_stack_error(callback(i + 1, count))?;
                }
            }
            Ok(data.into_pyarray(py))
        }
    };
}

stack_binding!(filter_stack, f32);
stack_binding!(filter_stack_f64, f64);
