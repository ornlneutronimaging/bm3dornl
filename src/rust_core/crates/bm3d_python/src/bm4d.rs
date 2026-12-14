use super::{make_progress_fn, map_stack_error};
use bm3d_core::bm4d::{
    Bm4dOptions, Bm4dProfile, bm4d_denoise_streaming_with_adaptation, bm4d_denoise_with_adaptation,
    estimate_noise_sigma_3d,
};
use numpy::{IntoPyArray, PyArray3, PyReadonlyArray3};
use pyo3::prelude::*;

macro_rules! bm4d_bindings {
    ($denoise:ident, $estimate:ident, $float:ty) => {
        /// Denoise a reconstructed volume using BM4D.
        #[pyfunction]
        #[pyo3(signature = (volume, sigma=None, profile="normal", cube_size=None, step_size=3, search_window=None, max_matches=None, threshold=None, signal_range=None, slab_depth=None, progress_callback=None, *, slab_io=None, detail=0.0))]
        fn $denoise<'py>(
            py: Python<'py>,
            volume: Bound<'py, PyAny>,
            sigma: Option<$float>,
            profile: &str,
            cube_size: Option<usize>,
            step_size: usize,
            search_window: Option<usize>,
            max_matches: Option<usize>,
            threshold: Option<$float>,
            signal_range: Option<$float>,
            slab_depth: Option<usize>,
            progress_callback: Option<Py<PyAny>>,
            slab_io: Option<(Py<PyAny>, Py<PyAny>)>,
            detail: f64,
        ) -> PyResult<Option<Bound<'py, PyArray3<$float>>>> {
            let profile = match profile {
                "normal" => Bm4dProfile::Normal,
                "modified" => Bm4dProfile::Modified,
                _ => return Err(pyo3::exceptions::PyValueError::new_err("profile must be 'normal' or 'modified'")),
            };
            let (config, adaptation) = Bm4dOptions {
                profile, detail, sigma, threshold, signal_range, slab_depth, cube_size,
                step_size: Some(step_size), search_window, max_matches,
            }.resolve();
            if let Some((reader, writer)) = slab_io {
                let shape = volume.extract::<(usize, usize, usize)>()?;
                py.detach(move || {
                    let callback_error = std::cell::RefCell::new(None);
                    let save_error = |error| {
                        *callback_error.borrow_mut() = Some(error);
                        "BM4D callback failed".to_string()
                    };
                    let progress = |done: usize, total: usize| Python::attach(|py| {
                        py.check_signals().map_err(save_error)?;
                        if let Some(callback) = &progress_callback {
                            callback.call1(py, (done, total)).map_err(save_error)?;
                        }
                        Ok(())
                    });
                    let result = bm4d_denoise_streaming_with_adaptation(
                        shape,
                        &config,
                        adaptation,
                        Some(&progress),
                        |range| Python::attach(|py| {
                            let slab = reader.call1(py, (range.start, range.end)).map_err(save_error)?;
                            let array = slab.extract::<PyReadonlyArray3<'_, $float>>(py).map_err(save_error)?;
                            Ok(array.as_array().as_standard_layout().into_owned())
                        }),
                        |range, slab| Python::attach(|py| {
                            writer.call1(py, (range.start, range.end, slab.into_pyarray(py)))
                                .map(|_| ())
                                .map_err(save_error)
                        }),
                    );
                    if let Some(error) = callback_error.into_inner() {
                        return Err(error);
                    }
                    map_stack_error(result)
                })?;
                return Ok(None);
            }
            let volume = volume.extract::<PyReadonlyArray3<'_, $float>>()?.as_array().to_owned();
            let output = py.detach(|| {
                let progress = progress_callback.map(make_progress_fn);
                bm4d_denoise_with_adaptation(volume.view(), &config, adaptation, progress.as_deref())
            });
            Ok(Some(map_stack_error(output)?.into_pyarray(py)))
        }

        /// Estimate noise sigma in the volume's intensity units.
        ///
        /// Compact clusters of about five or more voxels at an existing intensity can
        /// look like real inclusions. A zero estimate leaves them unfiltered. Supply
        /// a positive sigma in input units when denoising such volumes.
        #[pyfunction]
        fn $estimate(py: Python<'_>, volume: PyReadonlyArray3<'_, $float>) -> $float {
            let volume = volume.as_array().to_owned();
            py.detach(|| estimate_noise_sigma_3d(volume.view()))
        }
    };
}

bm4d_bindings!(bm4d_denoise_3d, estimate_noise_sigma_3d_rust, f32);
bm4d_bindings!(bm4d_denoise_3d_f64, estimate_noise_sigma_3d_rust_f64, f64);

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(bm4d_denoise_3d, m)?)?;
    m.add_function(wrap_pyfunction!(bm4d_denoise_3d_f64, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_noise_sigma_3d_rust, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_noise_sigma_3d_rust_f64, m)?)?;
    Ok(())
}
