use super::{make_progress_fn, map_stack_error};
use bm3d_core::bm4d::{
    Bm4dOptions, Bm4dProfile, bm4d_denoise_streaming_with_info, bm4d_denoise_with_adaptation,
    estimate_noise_sigma_3d, estimate_noise_sigma_3d_with,
};
use numpy::{IntoPyArray, PyReadonlyArray3};
use pyo3::prelude::*;

/// Warn that requested rounding gave way to the ordinary estimate.
fn warn_rounding_fallback(py: Python<'_>, reason: &str) -> PyResult<()> {
    let message =
        format!("rounded_integers ignored: {reason}; the ordinary noise estimate was used");
    let category = py.get_type::<pyo3::exceptions::PyRuntimeWarning>();
    PyErr::warn(py, &category, &std::ffi::CString::new(message)?, 2)
}

#[pyfunction]
fn available_memory() -> Option<u64> {
    bm3d_io::available_memory()
}

#[pyfunction]
#[pyo3(signature = (shape, precision, profile, detail, resident_output, step_size, sigma, available, slab_depth, search_window, cube_size, max_matches, rounded_integers=false))]
fn bm4d_memory_warning(
    shape: [usize; 3],
    precision: &str,
    profile: &str,
    detail: f64,
    resident_output: bool,
    step_size: usize,
    sigma: Option<f64>,
    available: Option<u64>,
    slab_depth: Option<usize>,
    search_window: Option<usize>,
    cube_size: Option<usize>,
    max_matches: Option<usize>,
    rounded_integers: bool,
) -> Option<String> {
    let profile = if profile == "modified" {
        Bm4dProfile::Modified
    } else {
        Bm4dProfile::Normal
    };
    macro_rules! estimate {
        ($ty:ty) => {
            Bm4dOptions::<$ty> {
                profile,
                detail,
                step_size: Some(step_size),
                sigma: sigma.map(|v| v as $ty),
                slab_depth,
                search_window,
                cube_size,
                max_matches,
                rounded_integers,
                ..Default::default()
            }
            .estimated_peak_bytes(shape, resident_output)
        };
    }
    let peak = if precision == "float64" {
        estimate!(f64)
    } else {
        estimate!(f32)
    };
    bm3d_io::bm4d_memory_warning(peak, available)
}

macro_rules! bm4d_bindings {
    ($denoise:ident, $estimate:ident, $float:ty) => {
        /// Denoise a reconstructed volume using BM4D.
        #[pyfunction]
        #[pyo3(signature = (volume, sigma=None, profile="normal", cube_size=None, step_size=3, search_window=None, max_matches=None, threshold=None, signal_range=None, slab_depth=None, progress_callback=None, *, slab_io=None, detail=0.0, strength=1.0, return_info=false, rounded_integers=false))]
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
            strength: $float,
            return_info: bool,
            rounded_integers: bool,
        ) -> PyResult<Option<Bound<'py, PyAny>>> {
            let profile = match profile {
                "normal" => Bm4dProfile::Normal,
                "modified" => Bm4dProfile::Modified,
                _ => return Err(pyo3::exceptions::PyValueError::new_err("profile must be 'normal' or 'modified'")),
            };
            let options = Bm4dOptions {
                profile, detail, sigma, threshold, signal_range, slab_depth, cube_size,
                step_size: Some(step_size), search_window, max_matches, strength: Some(strength),
                rounded_integers,
            };
            let (config, adaptation) = options.resolve();
            if let Some((reader, writer)) = slab_io {
                let shape = volume.extract::<(usize, usize, usize)>()?;
                let run = py.detach(move || {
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
                    let result = bm4d_denoise_streaming_with_info(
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
                if let Some(reason) = &run.rounding_fallback {
                    warn_rounding_fallback(py, reason)?;
                }
                return Ok(return_info.then(|| {
                    let info = bm3d_io::bm4d_metadata(options, run);
                    pyo3::types::PyString::new(py, &info.to_string()).into_any()
                }));
            }
            if return_info {
                return Err(pyo3::exceptions::PyValueError::new_err("return_info requires slab_io"));
            }
            let volume = volume.extract::<PyReadonlyArray3<'_, $float>>()?.as_array().to_owned();
            if rounded_integers {
                let mut output = ndarray::Array3::zeros(volume.dim());
                let run = py.detach(|| {
                    let progress = progress_callback.map(make_progress_fn);
                    bm4d_denoise_streaming_with_info(
                        volume.dim(),
                        &config,
                        adaptation,
                        progress.as_deref(),
                        |range| Ok(volume.slice(ndarray::s![range, .., ..]).to_owned()),
                        |range, slab| {
                            output.slice_mut(ndarray::s![range, .., ..]).assign(&slab);
                            Ok(())
                        },
                    )
                });
                if let Some(reason) = &map_stack_error(run)?.rounding_fallback {
                    warn_rounding_fallback(py, reason)?;
                }
                return Ok(Some(output.into_pyarray(py).into_any()));
            }
            let output = py.detach(|| {
                let progress = progress_callback.map(make_progress_fn);
                bm4d_denoise_with_adaptation(volume.view(), &config, adaptation, progress.as_deref())
            });
            Ok(Some(map_stack_error(output)?.into_pyarray(py).into_any()))
        }

        /// Estimate noise sigma in the volume's intensity units.
        ///
        /// Compact clusters of about five or more voxels at an existing intensity can
        /// look like real inclusions. A zero estimate leaves them unfiltered. Supply
        /// a positive sigma in input units when denoising such volumes.
        ///
        /// # Arguments
        ///
        /// * `rounded_integers` - For smooth, noiseless data rounded to integers 0 to 255,
        ///   return the rounding error. Noisy integers pass without warning and can read low
        ///   or high; finite values off that grid warn and get the ordinary estimate.
        #[pyfunction]
        #[pyo3(signature = (volume, *, rounded_integers=false))]
        fn $estimate(
            py: Python<'_>,
            volume: PyReadonlyArray3<'_, $float>,
            rounded_integers: bool,
        ) -> PyResult<$float> {
            let volume = volume.as_array().to_owned();
            if !rounded_integers {
                return Ok(py.detach(|| estimate_noise_sigma_3d(volume.view())));
            }
            let estimate = py.detach(|| estimate_noise_sigma_3d_with(volume.view(), true));
            if let Some(reason) = &estimate.rounding_fallback {
                warn_rounding_fallback(py, reason)?;
            }
            Ok(estimate.sigma)
        }
    };
}

bm4d_bindings!(bm4d_denoise_3d, estimate_noise_sigma_3d_rust, f32);
bm4d_bindings!(bm4d_denoise_3d_f64, estimate_noise_sigma_3d_rust_f64, f64);

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(available_memory, m)?)?;
    m.add_function(wrap_pyfunction!(bm4d_memory_warning, m)?)?;
    m.add_function(wrap_pyfunction!(bm4d_denoise_3d, m)?)?;
    m.add_function(wrap_pyfunction!(bm4d_denoise_3d_f64, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_noise_sigma_3d_rust, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_noise_sigma_3d_rust_f64, m)?)?;
    Ok(())
}
