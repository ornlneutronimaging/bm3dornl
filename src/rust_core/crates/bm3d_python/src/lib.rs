//! PyO3 Python bindings for BM3D denoising.
//!
//! This crate provides thin Python bindings for the bm3d_core library.
//! All algorithm logic is in bm3d_core; this crate only handles
//! Python/NumPy type conversions.
//!
//! Both f32 and f64 precision are supported. Functions with `_f64` suffix
//! accept and return float64 numpy arrays.

use ndarray::{Array2, Array3, ArrayView, ArrayView2, ArrayView3, CowArray, Dimension};
use numpy::{PyArray1, PyArray2, PyArray3, PyReadonlyArray2, PyReadonlyArray3, ToPyArray};
use pyo3::prelude::*;

mod bm4d;
mod stack;
use bm3d_core::pipeline::check_image_size;
use bm3d_core::{Bm3dConfig, RingRemovalMode, bm3d_ring_artifact_removal};
use bm3d_core::{Bm3dFloat, Bm3dKernelConfig, Bm3dPlans};
use bm3d_core::{Bm3dMode, run_bm3d_step, run_bm3d_step_stack};
use bm3d_core::{MultiscaleConfig, multiscale_bm3d_streak_removal};

/// Pair of 1D NumPy arrays returned across the Python boundary.
type PyArray1Pair<'py, T> = (Bound<'py, PyArray1<T>>, Bound<'py, PyArray1<T>>);

/// Boxed progress callback: `(current, total) -> Result<(), String>`.
type ProgressFn = Box<dyn Fn(usize, usize) -> Result<(), String>>;

/// Sentinel prefix for KeyboardInterrupt errors propagated from Python callbacks.
const KEYBOARD_INTERRUPT_SENTINEL: &str = "KeyboardInterrupt:";

/// Build a progress closure that bridges Python callbacks across the GIL boundary.
///
/// KeyboardInterrupt is tagged with a sentinel prefix so it can be re-raised
/// as `PyKeyboardInterrupt`.
fn make_progress_fn(cb: Py<PyAny>) -> ProgressFn {
    Box::new(move |current: usize, total: usize| -> Result<(), String> {
        Python::attach(|py| {
            cb.call(py, (current, total), None)
                .map(|_| ())
                .map_err(|e| {
                    if e.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py) {
                        format!("{KEYBOARD_INTERRUPT_SENTINEL} {e}")
                    } else {
                        format!("Progress callback error: {e}")
                    }
                })
        })
    })
}

/// Convert a `Result<Array, String>` from Rust into a `PyResult`, preserving
/// `KeyboardInterrupt` when the error originated from a progress callback.
fn map_stack_error<T>(result: Result<T, String>) -> PyResult<T> {
    result.map_err(|e| {
        if e.starts_with(KEYBOARD_INTERRUPT_SENTINEL) {
            pyo3::exceptions::PyKeyboardInterrupt::new_err(e)
        } else {
            pyo3::exceptions::PyValueError::new_err(e)
        }
    })
}

/// `array` in standard (row-major) layout: borrowed when it already is,
/// copied otherwise.
///
/// The bm3d_core fast paths read standard layout only.
fn standard_layout<A: Clone, D: Dimension>(array: ArrayView<'_, A, D>) -> CowArray<'_, A, D> {
    if array.is_standard_layout() {
        CowArray::from(array)
    } else {
        CowArray::from(array.as_standard_layout().into_owned())
    }
}

/// Candidate-search stride of a low-level kernel binding. `None` keeps the reference stride
/// `step_size`.
fn kernel_search_step(step_size: usize, search_step: Option<usize>) -> Result<usize, String> {
    match search_step {
        Some(0) => Err("search_step must be > 0 (or None for step_size)".to_string()),
        Some(step) => Ok(step),
        None => Ok(step_size),
    }
}

fn run_bm3d_step_compat<F: Bm3dFloat>(
    input_noisy: ArrayView2<F>,
    input_pilot: ArrayView2<F>,
    mode: Bm3dMode,
    sigma_psd: ArrayView2<F>,
    sigma_map: ArrayView2<F>,
    sigma_random: F,
    threshold: F,
    patch_size: usize,
    step_size: usize,
    search_window: usize,
    max_matches: usize,
    search_step: Option<usize>,
    plans: &Bm3dPlans<F>,
) -> Result<Array2<F>, String> {
    let config = Bm3dKernelConfig {
        sigma_random,
        threshold,
        patch_size,
        step_size,
        search_window,
        max_matches,
        search_step: kernel_search_step(step_size, search_step)?,
        use_hadamard_fast_path: None,
    };
    run_bm3d_step(
        input_noisy,
        input_pilot,
        mode,
        sigma_psd,
        sigma_map,
        &config,
        plans,
    )
}

fn run_bm3d_step_stack_compat<F: Bm3dFloat>(
    input_noisy: ArrayView3<F>,
    input_pilot: ArrayView3<F>,
    mode: Bm3dMode,
    sigma_psd: ArrayView2<F>,
    sigma_map: ArrayView3<F>,
    sigma_random: F,
    threshold: F,
    patch_size: usize,
    step_size: usize,
    search_window: usize,
    max_matches: usize,
    search_step: Option<usize>,
    plans: &Bm3dPlans<F>,
    progress_fn: Option<&dyn Fn(usize, usize) -> Result<(), String>>,
) -> Result<Array3<F>, String> {
    let config = Bm3dKernelConfig {
        sigma_random,
        threshold,
        patch_size,
        step_size,
        search_window,
        max_matches,
        search_step: kernel_search_step(step_size, search_step)?,
        use_hadamard_fast_path: None,
    };
    run_bm3d_step_stack(
        input_noisy,
        input_pilot,
        mode,
        sigma_psd,
        sigma_map,
        &config,
        plans,
        progress_fn,
    )
}

/// Hard thresholding step of BM3D for a single 2D image.
///
/// `search_step` is the candidate-search stride; `None` uses `step_size`.
#[pyfunction]
#[pyo3(signature = (input_noisy, input_pilot, sigma_psd, sigma_map, sigma_random, threshold, patch_size, step_size, search_window, max_matches, search_step=None))]
pub fn bm3d_hard_thresholding<'py>(
    py: Python<'py>,
    input_noisy: PyReadonlyArray2<'py, f32>,
    input_pilot: PyReadonlyArray2<'py, f32>,
    sigma_psd: PyReadonlyArray2<'py, f32>,
    sigma_map: PyReadonlyArray2<'py, f32>,
    sigma_random: f32,
    threshold: f32,
    patch_size: usize,
    step_size: usize,
    search_window: usize,
    max_matches: usize,
    search_step: Option<usize>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let plans = bm3d_core::pipeline::Bm3dPlans::new(patch_size, max_matches);
    let output = run_bm3d_step_compat(
        standard_layout(input_noisy.as_array()).view(),
        standard_layout(input_pilot.as_array()).view(),
        Bm3dMode::HardThreshold,
        standard_layout(sigma_psd.as_array()).view(),
        standard_layout(sigma_map.as_array()).view(),
        sigma_random,
        threshold,
        patch_size,
        step_size,
        search_window,
        max_matches,
        search_step,
        &plans,
    )
    .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(output.to_pyarray(py))
}

/// Wiener filtering step of BM3D for a single 2D image.
///
/// `search_step` is the candidate-search stride; `None` uses `step_size`.
#[pyfunction]
#[pyo3(signature = (input_noisy, input_pilot, sigma_psd, sigma_map, sigma_random, patch_size, step_size, search_window, max_matches, search_step=None))]
pub fn bm3d_wiener_filtering<'py>(
    py: Python<'py>,
    input_noisy: PyReadonlyArray2<'py, f32>,
    input_pilot: PyReadonlyArray2<'py, f32>,
    sigma_psd: PyReadonlyArray2<'py, f32>,
    sigma_map: PyReadonlyArray2<'py, f32>,
    sigma_random: f32,
    patch_size: usize,
    step_size: usize,
    search_window: usize,
    max_matches: usize,
    search_step: Option<usize>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let plans = bm3d_core::pipeline::Bm3dPlans::new(patch_size, max_matches);
    let output = run_bm3d_step_compat(
        standard_layout(input_noisy.as_array()).view(),
        standard_layout(input_pilot.as_array()).view(),
        Bm3dMode::Wiener,
        standard_layout(sigma_psd.as_array()).view(),
        standard_layout(sigma_map.as_array()).view(),
        sigma_random,
        0.0,
        patch_size,
        step_size,
        search_window,
        max_matches,
        search_step,
        &plans,
    )
    .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(output.to_pyarray(py))
}

/// Hard thresholding step of BM3D for a 3D stack of images.
///
/// `search_step` is the candidate-search stride; `None` uses `step_size`.
#[pyfunction]
#[pyo3(signature = (input_noisy, input_pilot, sigma_psd, sigma_map, sigma_random, threshold, patch_size, step_size, search_window, max_matches, progress_callback=None, search_step=None))]
pub fn bm3d_hard_thresholding_stack<'py>(
    py: Python<'py>,
    input_noisy: PyReadonlyArray3<'py, f32>,
    input_pilot: PyReadonlyArray3<'py, f32>,
    sigma_psd: PyReadonlyArray2<'py, f32>,
    sigma_map: PyReadonlyArray3<'py, f32>,
    sigma_random: f32,
    threshold: f32,
    patch_size: usize,
    step_size: usize,
    search_window: usize,
    max_matches: usize,
    progress_callback: Option<Py<PyAny>>,
    search_step: Option<usize>,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let noisy = standard_layout(input_noisy.as_array()).into_owned();
    let pilot = standard_layout(input_pilot.as_array()).into_owned();
    let psd = standard_layout(sigma_psd.as_array()).into_owned();
    let smap = standard_layout(sigma_map.as_array()).into_owned();
    let plans = bm3d_core::pipeline::Bm3dPlans::new(patch_size, max_matches);
    let output = py.detach(|| {
        let progress_fn: Option<ProgressFn> = progress_callback.map(make_progress_fn);
        run_bm3d_step_stack_compat(
            noisy.view(),
            pilot.view(),
            Bm3dMode::HardThreshold,
            psd.view(),
            smap.view(),
            sigma_random,
            threshold,
            patch_size,
            step_size,
            search_window,
            max_matches,
            search_step,
            &plans,
            progress_fn.as_deref(),
        )
    });
    let output = map_stack_error(output)?;
    Ok(output.to_pyarray(py))
}

/// Wiener filtering step of BM3D for a 3D stack of images.
///
/// `search_step` is the candidate-search stride; `None` uses `step_size`.
#[pyfunction]
#[pyo3(signature = (input_noisy, input_pilot, sigma_psd, sigma_map, sigma_random, patch_size, step_size, search_window, max_matches, progress_callback=None, search_step=None))]
pub fn bm3d_wiener_filtering_stack<'py>(
    py: Python<'py>,
    input_noisy: PyReadonlyArray3<'py, f32>,
    input_pilot: PyReadonlyArray3<'py, f32>,
    sigma_psd: PyReadonlyArray2<'py, f32>,
    sigma_map: PyReadonlyArray3<'py, f32>,
    sigma_random: f32,
    patch_size: usize,
    step_size: usize,
    search_window: usize,
    max_matches: usize,
    progress_callback: Option<Py<PyAny>>,
    search_step: Option<usize>,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let noisy = standard_layout(input_noisy.as_array()).into_owned();
    let pilot = standard_layout(input_pilot.as_array()).into_owned();
    let psd = standard_layout(sigma_psd.as_array()).into_owned();
    let smap = standard_layout(sigma_map.as_array()).into_owned();
    let plans = bm3d_core::pipeline::Bm3dPlans::new(patch_size, max_matches);
    let output = py.detach(|| {
        let progress_fn: Option<ProgressFn> = progress_callback.map(make_progress_fn);
        run_bm3d_step_stack_compat(
            noisy.view(),
            pilot.view(),
            Bm3dMode::Wiener,
            psd.view(),
            smap.view(),
            sigma_random,
            0.0,
            patch_size,
            step_size,
            search_window,
            max_matches,
            search_step,
            &plans,
            progress_fn.as_deref(),
        )
    });
    let output = map_stack_error(output)?;
    Ok(output.to_pyarray(py))
}

/// Test function for block matching (used for debugging/validation).
#[pyfunction]
pub fn test_block_matching_rust(
    input: PyReadonlyArray2<'_, f32>,
    ref_r: usize,
    ref_c: usize,
    patch_size: usize,
    search_win: usize,
    max_matches: usize,
) -> PyResult<Vec<(usize, usize, f32)>> {
    let (rows, cols) = input.as_array().dim();
    check_image_size(rows, cols, patch_size).map_err(pyo3::exceptions::PyValueError::new_err)?;
    let result = bm3d_core::pipeline::test_block_matching(
        standard_layout(input.as_array()).view(),
        ref_r,
        ref_c,
        patch_size,
        search_win,
        max_matches,
    );
    Ok(result)
}

/// Estimate the static vertical streak profile using an iterative robust approach.
#[pyfunction]
#[pyo3(
    name = "estimate_streak_profile_rust",
    signature = (sinogram, sigma_smooth, iterations, *, shrink_by_significance=true)
)]
pub fn estimate_streak_profile_py<'py>(
    py: Python<'py>,
    sinogram: PyReadonlyArray2<'py, f32>,
    sigma_smooth: f32,
    iterations: usize,
    shrink_by_significance: bool,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let sinogram_view = standard_layout(sinogram.as_array());
    let result = bm3d_core::streak::streak_profile(
        sinogram_view.view(),
        sigma_smooth,
        iterations,
        shrink_by_significance,
    );
    Ok(result.to_pyarray(py))
}

/// Pair of `(unrestricted_profile, weak_column_restoration)` for streak removal.
#[pyfunction]
#[pyo3(
    name = "estimate_streak_profile_and_restore_rust",
    signature = (sinogram, sigma_smooth, iterations)
)]
pub fn estimate_streak_profile_and_restore_py<'py>(
    py: Python<'py>,
    sinogram: PyReadonlyArray2<'py, f32>,
    sigma_smooth: f32,
    iterations: usize,
) -> PyResult<PyArray1Pair<'py, f32>> {
    let sinogram_view = standard_layout(sinogram.as_array());
    let (prof, rest) = bm3d_core::streak::streak_profile_and_restoration(
        sinogram_view.view(),
        sigma_smooth,
        iterations,
    );
    Ok((prof.to_pyarray(py), rest.to_pyarray(py)))
}

/// Compute the `(1, W)` spatially adaptive streak noise map from a `[0, 1]`-normalized sinogram.
///
/// Defaults to `shrink_by_significance=False` so callers obtain the unrestricted rough-profile
/// noise map used by the built-in BM3D streak pipeline; pass `True` to apply significance
/// shrinking to the rough profile.
#[pyfunction]
#[pyo3(
    name = "compute_streak_sigma_map_rust",
    signature = (normalized_image, sigma_map_smoothing, streak_sigma_scale, *, shrink_by_significance=false)
)]
pub fn compute_streak_sigma_map_py<'py>(
    py: Python<'py>,
    normalized_image: PyReadonlyArray2<'py, f32>,
    sigma_map_smoothing: f32,
    streak_sigma_scale: f32,
    shrink_by_significance: bool,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let img_view = standard_layout(normalized_image.as_array());
    let result = bm3d_core::streak::compute_streak_sigma_map(
        img_view.view(),
        sigma_map_smoothing,
        streak_sigma_scale,
        shrink_by_significance,
    );
    Ok(result.to_pyarray(py))
}

// ============================================================================
// f64 (double precision) variants
// ============================================================================

/// Hard thresholding step of BM3D for a single 2D image (f64 precision).
///
/// `search_step` is the candidate-search stride; `None` uses `step_size`.
#[pyfunction]
#[pyo3(signature = (input_noisy, input_pilot, sigma_psd, sigma_map, sigma_random, threshold, patch_size, step_size, search_window, max_matches, search_step=None))]
pub fn bm3d_hard_thresholding_f64<'py>(
    py: Python<'py>,
    input_noisy: PyReadonlyArray2<'py, f64>,
    input_pilot: PyReadonlyArray2<'py, f64>,
    sigma_psd: PyReadonlyArray2<'py, f64>,
    sigma_map: PyReadonlyArray2<'py, f64>,
    sigma_random: f64,
    threshold: f64,
    patch_size: usize,
    step_size: usize,
    search_window: usize,
    max_matches: usize,
    search_step: Option<usize>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let plans = bm3d_core::pipeline::Bm3dPlans::new(patch_size, max_matches);
    let output = run_bm3d_step_compat(
        standard_layout(input_noisy.as_array()).view(),
        standard_layout(input_pilot.as_array()).view(),
        Bm3dMode::HardThreshold,
        standard_layout(sigma_psd.as_array()).view(),
        standard_layout(sigma_map.as_array()).view(),
        sigma_random,
        threshold,
        patch_size,
        step_size,
        search_window,
        max_matches,
        search_step,
        &plans,
    )
    .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(output.to_pyarray(py))
}

/// Wiener filtering step of BM3D for a single 2D image (f64 precision).
///
/// `search_step` is the candidate-search stride; `None` uses `step_size`.
#[pyfunction]
#[pyo3(signature = (input_noisy, input_pilot, sigma_psd, sigma_map, sigma_random, patch_size, step_size, search_window, max_matches, search_step=None))]
pub fn bm3d_wiener_filtering_f64<'py>(
    py: Python<'py>,
    input_noisy: PyReadonlyArray2<'py, f64>,
    input_pilot: PyReadonlyArray2<'py, f64>,
    sigma_psd: PyReadonlyArray2<'py, f64>,
    sigma_map: PyReadonlyArray2<'py, f64>,
    sigma_random: f64,
    patch_size: usize,
    step_size: usize,
    search_window: usize,
    max_matches: usize,
    search_step: Option<usize>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let plans = bm3d_core::pipeline::Bm3dPlans::new(patch_size, max_matches);
    let output = run_bm3d_step_compat(
        standard_layout(input_noisy.as_array()).view(),
        standard_layout(input_pilot.as_array()).view(),
        Bm3dMode::Wiener,
        standard_layout(sigma_psd.as_array()).view(),
        standard_layout(sigma_map.as_array()).view(),
        sigma_random,
        0.0,
        patch_size,
        step_size,
        search_window,
        max_matches,
        search_step,
        &plans,
    )
    .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(output.to_pyarray(py))
}

/// Hard thresholding step of BM3D for a 3D stack of images (f64 precision).
///
/// `search_step` is the candidate-search stride; `None` uses `step_size`.
#[pyfunction]
#[pyo3(signature = (input_noisy, input_pilot, sigma_psd, sigma_map, sigma_random, threshold, patch_size, step_size, search_window, max_matches, progress_callback=None, search_step=None))]
pub fn bm3d_hard_thresholding_stack_f64<'py>(
    py: Python<'py>,
    input_noisy: PyReadonlyArray3<'py, f64>,
    input_pilot: PyReadonlyArray3<'py, f64>,
    sigma_psd: PyReadonlyArray2<'py, f64>,
    sigma_map: PyReadonlyArray3<'py, f64>,
    sigma_random: f64,
    threshold: f64,
    patch_size: usize,
    step_size: usize,
    search_window: usize,
    max_matches: usize,
    progress_callback: Option<Py<PyAny>>,
    search_step: Option<usize>,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let noisy = standard_layout(input_noisy.as_array()).into_owned();
    let pilot = standard_layout(input_pilot.as_array()).into_owned();
    let psd = standard_layout(sigma_psd.as_array()).into_owned();
    let smap = standard_layout(sigma_map.as_array()).into_owned();
    let plans = bm3d_core::pipeline::Bm3dPlans::new(patch_size, max_matches);
    let output = py.detach(|| {
        let progress_fn: Option<ProgressFn> = progress_callback.map(make_progress_fn);
        run_bm3d_step_stack_compat(
            noisy.view(),
            pilot.view(),
            Bm3dMode::HardThreshold,
            psd.view(),
            smap.view(),
            sigma_random,
            threshold,
            patch_size,
            step_size,
            search_window,
            max_matches,
            search_step,
            &plans,
            progress_fn.as_deref(),
        )
    });
    let output = map_stack_error(output)?;
    Ok(output.to_pyarray(py))
}

/// Wiener filtering step of BM3D for a 3D stack of images (f64 precision).
///
/// `search_step` is the candidate-search stride; `None` uses `step_size`.
#[pyfunction]
#[pyo3(signature = (input_noisy, input_pilot, sigma_psd, sigma_map, sigma_random, patch_size, step_size, search_window, max_matches, progress_callback=None, search_step=None))]
pub fn bm3d_wiener_filtering_stack_f64<'py>(
    py: Python<'py>,
    input_noisy: PyReadonlyArray3<'py, f64>,
    input_pilot: PyReadonlyArray3<'py, f64>,
    sigma_psd: PyReadonlyArray2<'py, f64>,
    sigma_map: PyReadonlyArray3<'py, f64>,
    sigma_random: f64,
    patch_size: usize,
    step_size: usize,
    search_window: usize,
    max_matches: usize,
    progress_callback: Option<Py<PyAny>>,
    search_step: Option<usize>,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let noisy = standard_layout(input_noisy.as_array()).into_owned();
    let pilot = standard_layout(input_pilot.as_array()).into_owned();
    let psd = standard_layout(sigma_psd.as_array()).into_owned();
    let smap = standard_layout(sigma_map.as_array()).into_owned();
    let plans = bm3d_core::pipeline::Bm3dPlans::new(patch_size, max_matches);
    let output = py.detach(|| {
        let progress_fn: Option<ProgressFn> = progress_callback.map(make_progress_fn);
        run_bm3d_step_stack_compat(
            noisy.view(),
            pilot.view(),
            Bm3dMode::Wiener,
            psd.view(),
            smap.view(),
            sigma_random,
            0.0,
            patch_size,
            step_size,
            search_window,
            max_matches,
            search_step,
            &plans,
            progress_fn.as_deref(),
        )
    });
    let output = map_stack_error(output)?;
    Ok(output.to_pyarray(py))
}

/// Test function for block matching (f64 precision).
#[pyfunction]
pub fn test_block_matching_rust_f64(
    input: PyReadonlyArray2<'_, f64>,
    ref_r: usize,
    ref_c: usize,
    patch_size: usize,
    search_win: usize,
    max_matches: usize,
) -> PyResult<Vec<(usize, usize, f64)>> {
    let (rows, cols) = input.as_array().dim();
    check_image_size(rows, cols, patch_size).map_err(pyo3::exceptions::PyValueError::new_err)?;
    let result = bm3d_core::pipeline::test_block_matching(
        standard_layout(input.as_array()).view(),
        ref_r,
        ref_c,
        patch_size,
        search_win,
        max_matches,
    );
    Ok(result)
}

/// Estimate the static vertical streak profile (f64 precision).
#[pyfunction]
#[pyo3(
    name = "estimate_streak_profile_rust_f64",
    signature = (sinogram, sigma_smooth, iterations, *, shrink_by_significance=true)
)]
pub fn estimate_streak_profile_py_f64<'py>(
    py: Python<'py>,
    sinogram: PyReadonlyArray2<'py, f64>,
    sigma_smooth: f64,
    iterations: usize,
    shrink_by_significance: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let sinogram_view = standard_layout(sinogram.as_array());
    let result = bm3d_core::streak::streak_profile(
        sinogram_view.view(),
        sigma_smooth,
        iterations,
        shrink_by_significance,
    );
    Ok(result.to_pyarray(py))
}

/// Pair of `(unrestricted_profile, weak_column_restoration)` for streak removal (f64 precision).
#[pyfunction]
#[pyo3(
    name = "estimate_streak_profile_and_restore_rust_f64",
    signature = (sinogram, sigma_smooth, iterations)
)]
pub fn estimate_streak_profile_and_restore_py_f64<'py>(
    py: Python<'py>,
    sinogram: PyReadonlyArray2<'py, f64>,
    sigma_smooth: f64,
    iterations: usize,
) -> PyResult<PyArray1Pair<'py, f64>> {
    let sinogram_view = standard_layout(sinogram.as_array());
    let (prof, rest) = bm3d_core::streak::streak_profile_and_restoration(
        sinogram_view.view(),
        sigma_smooth,
        iterations,
    );
    Ok((prof.to_pyarray(py), rest.to_pyarray(py)))
}

/// Compute the `(1, W)` spatially adaptive streak noise map (f64 precision).
///
/// Defaults to `shrink_by_significance=False` to match the built-in BM3D streak pipeline;
/// pass `True` to apply significance shrinking to the rough profile.
#[pyfunction]
#[pyo3(
    name = "compute_streak_sigma_map_rust_f64",
    signature = (normalized_image, sigma_map_smoothing, streak_sigma_scale, *, shrink_by_significance=false)
)]
pub fn compute_streak_sigma_map_py_f64<'py>(
    py: Python<'py>,
    normalized_image: PyReadonlyArray2<'py, f64>,
    sigma_map_smoothing: f64,
    streak_sigma_scale: f64,
    shrink_by_significance: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let img_view = standard_layout(normalized_image.as_array());
    let result = bm3d_core::streak::compute_streak_sigma_map(
        img_view.view(),
        sigma_map_smoothing,
        streak_sigma_scale,
        shrink_by_significance,
    );
    Ok(result.to_pyarray(py))
}

// ============================================================================
// Unified BM3D Ring Artifact Removal (complete pipeline)
// ============================================================================

/// Unified BM3D ring artifact removal for 2D sinograms (f32 precision).
///
/// This function performs the complete BM3D denoising pipeline:
/// 1. Normalizes input to [0, 1] range
/// 2. Computes spatially adaptive sigma map
/// 3. In streak modes, subtracts the unrestricted streak profile when there are more than two views
/// 4. Runs two-pass BM3D: Hard Threshold → Wiener
/// 5. Adds any weak-column restoration, then denormalizes the output
///
/// Parameters
/// ----------
/// sinogram : numpy.ndarray
///     Input 2D sinogram (H × W), dtype float32.
/// mode : str
///     Processing mode: "generic", "streak", "multiscale_streak", or "fourier_svd".
/// sigma_random : float, optional
///     Random noise std dev. Default: 0.0 (auto-estimate)
/// patch_size : int, optional
///     Block matching patch size. Default: 8
/// step_size : int, optional
///     Stride between reference patches, at most patch_size. Default: 4
/// search_window : int, optional
///     Search window size for block matching. Default: 24
/// max_matches : int, optional
///     Maximum similar patches per group. Default: 16
/// threshold : float, optional
///     Hard thresholding coefficient. Default: 2.7
/// streak_sigma_smooth : float, optional
///     Sigma for streak estimation smoothing (Streak Mode). Default: 3.0
/// streak_iterations : int, optional
///     Number of streak estimation iterations (Streak Mode). Default: 2
/// sigma_map_smoothing : float, optional
///     Sigma for sigma map profile smoothing. Default: 20.0
/// streak_sigma_scale : float, optional
///     Sigma map scaling factor. Default: 1.1
/// psd_width : float, optional
///     PSD Gaussian width for streak mode. Default: 0.6
/// fft_alpha : float, optional
///     FFT-Guided SVD Trust Factor. Default: 1.0 (Fourier-SVD mode only)
/// notch_width : float, optional
///     FFT-Guided SVD Notch Width. Default: 2.0 (Fourier-SVD mode only)
/// search_step : int, optional
///     Stride between candidate positions in the block-matching search.
///     Default: None (1 in generic mode, step_size in the other modes)
///
/// Returns
/// -------
/// numpy.ndarray
///     Denoised sinogram with same shape as input.
#[pyfunction]
#[pyo3(signature = (
    sinogram,
    mode,
    sigma_random = None,
    patch_size = None,
    step_size = None,
    search_window = None,
    max_matches = None,
    threshold = None,
    streak_sigma_smooth = None,
    streak_iterations = None,
    sigma_map_smoothing = None,
    streak_sigma_scale = None,
    psd_width = None,
    fft_alpha = None,
    notch_width = None,
    search_step = None
))]
pub fn bm3d_ring_artifact_removal_2d<'py>(
    py: Python<'py>,
    sinogram: PyReadonlyArray2<'py, f32>,
    mode: &str,
    sigma_random: Option<f32>,
    patch_size: Option<usize>,
    step_size: Option<usize>,
    search_window: Option<usize>,
    max_matches: Option<usize>,
    threshold: Option<f32>,
    streak_sigma_smooth: Option<f32>,
    streak_iterations: Option<usize>,
    sigma_map_smoothing: Option<f32>,
    streak_sigma_scale: Option<f32>,
    psd_width: Option<f32>,
    fft_alpha: Option<f32>,
    notch_width: Option<f32>,
    search_step: Option<usize>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    // Parse mode
    let ring_mode = match mode.to_lowercase().as_str() {
        "generic" => RingRemovalMode::Generic,
        "streak" => RingRemovalMode::Streak,
        "multiscale_streak" | "multiscalestreak" => RingRemovalMode::MultiscaleStreak,
        "fourier_svd" | "fouriersvd" => RingRemovalMode::FourierSvd,
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Invalid mode '{}'. Expected 'generic', 'streak', 'multiscale_streak', or 'fourier_svd'.",
                mode
            )));
        }
    };

    // Build config with defaults
    let mut config: Bm3dConfig<f32> = Bm3dConfig::default();

    if let Some(v) = sigma_random {
        config.sigma_random = v;
    }
    if let Some(v) = patch_size {
        config.patch_size = v;
    }
    if let Some(v) = step_size {
        config.step_size = v;
    }
    if let Some(v) = search_window {
        config.search_window = v;
    }
    if let Some(v) = max_matches {
        config.max_matches = v;
    }
    if let Some(v) = threshold {
        config.threshold = v;
    }
    if let Some(v) = streak_sigma_smooth {
        config.streak_sigma_smooth = v;
    }
    if let Some(v) = streak_iterations {
        config.streak_iterations = v;
    }
    if let Some(v) = sigma_map_smoothing {
        config.sigma_map_smoothing = v;
    }
    if let Some(v) = streak_sigma_scale {
        config.streak_sigma_scale = v;
    }
    if let Some(v) = psd_width {
        config.psd_width = v;
    }
    if let Some(v) = fft_alpha {
        config.fft_alpha = v;
    }
    if let Some(v) = notch_width {
        config.notch_width = v;
    }
    // None keeps the per-mode default of Bm3dConfig.
    config.search_step = search_step;

    // Call Rust implementation
    let output = bm3d_ring_artifact_removal(
        standard_layout(sinogram.as_array()).view(),
        ring_mode,
        &config,
    )
    .map_err(pyo3::exceptions::PyValueError::new_err)?;

    Ok(output.to_pyarray(py))
}

/// Unified BM3D ring artifact removal for 2D sinograms (f64 precision).
///
/// See `bm3d_ring_artifact_removal_2d` for full documentation.
#[pyfunction]
#[pyo3(signature = (
    sinogram,
    mode,
    sigma_random = None,
    patch_size = None,
    step_size = None,
    search_window = None,
    max_matches = None,
    threshold = None,
    streak_sigma_smooth = None,
    streak_iterations = None,
    sigma_map_smoothing = None,
    streak_sigma_scale = None,
    psd_width = None,
    fft_alpha = None,
    notch_width = None,
    search_step = None
))]
pub fn bm3d_ring_artifact_removal_2d_f64<'py>(
    py: Python<'py>,
    sinogram: PyReadonlyArray2<'py, f64>,
    mode: &str,
    sigma_random: Option<f64>,
    patch_size: Option<usize>,
    step_size: Option<usize>,
    search_window: Option<usize>,
    max_matches: Option<usize>,
    threshold: Option<f64>,
    streak_sigma_smooth: Option<f64>,
    streak_iterations: Option<usize>,
    sigma_map_smoothing: Option<f64>,
    streak_sigma_scale: Option<f64>,
    psd_width: Option<f64>,
    fft_alpha: Option<f64>,
    notch_width: Option<f64>,
    search_step: Option<usize>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    // Parse mode
    let ring_mode = match mode.to_lowercase().as_str() {
        "generic" => RingRemovalMode::Generic,
        "streak" => RingRemovalMode::Streak,
        "multiscale_streak" | "multiscalestreak" => RingRemovalMode::MultiscaleStreak,
        "fourier_svd" | "fouriersvd" => RingRemovalMode::FourierSvd,
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Invalid mode '{}'. Expected 'generic', 'streak', 'multiscale_streak', or 'fourier_svd'.",
                mode
            )));
        }
    };

    // Build config with defaults
    let mut config: Bm3dConfig<f64> = Bm3dConfig::default();

    if let Some(v) = sigma_random {
        config.sigma_random = v;
    }
    if let Some(v) = patch_size {
        config.patch_size = v;
    }
    if let Some(v) = step_size {
        config.step_size = v;
    }
    if let Some(v) = search_window {
        config.search_window = v;
    }
    if let Some(v) = max_matches {
        config.max_matches = v;
    }
    if let Some(v) = threshold {
        config.threshold = v;
    }
    if let Some(v) = streak_sigma_smooth {
        config.streak_sigma_smooth = v;
    }
    if let Some(v) = streak_iterations {
        config.streak_iterations = v;
    }
    if let Some(v) = sigma_map_smoothing {
        config.sigma_map_smoothing = v;
    }
    if let Some(v) = streak_sigma_scale {
        config.streak_sigma_scale = v;
    }
    if let Some(v) = psd_width {
        config.psd_width = v;
    }
    if let Some(v) = fft_alpha {
        config.fft_alpha = v;
    }
    if let Some(v) = notch_width {
        config.notch_width = v;
    }
    // None keeps the per-mode default of Bm3dConfig.
    config.search_step = search_step;

    // Call Rust implementation
    let output = bm3d_ring_artifact_removal(
        standard_layout(sinogram.as_array()).view(),
        ring_mode,
        &config,
    )
    .map_err(pyo3::exceptions::PyValueError::new_err)?;

    Ok(output.to_pyarray(py))
}

/// Fourier-SVD Streak Removal (Standalone) - f32
#[pyfunction]
#[pyo3(name = "fourier_svd_removal_rust")]
#[pyo3(signature = (sinogram, fft_alpha=1.0, notch_width=2.0))]
pub fn fourier_svd_removal_py<'py>(
    py: Python<'py>,
    sinogram: PyReadonlyArray2<'py, f32>,
    fft_alpha: f32,
    notch_width: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let output = bm3d_core::fourier_svd::fourier_svd_removal(
        standard_layout(sinogram.as_array()).view(),
        fft_alpha,
        notch_width,
    );
    Ok(output.to_pyarray(py))
}

/// Fourier-SVD Streak Removal (Standalone) - f64
#[pyfunction]
#[pyo3(name = "fourier_svd_removal_rust_f64")]
#[pyo3(signature = (sinogram, fft_alpha=1.0, notch_width=2.0))]
pub fn fourier_svd_removal_py_f64<'py>(
    py: Python<'py>,
    sinogram: PyReadonlyArray2<'py, f64>,
    fft_alpha: f64,
    notch_width: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let output = bm3d_core::fourier_svd::fourier_svd_removal(
        standard_layout(sinogram.as_array()).view(),
        fft_alpha,
        notch_width,
    );
    Ok(output.to_pyarray(py))
}

// ============================================================================
// Missing Pixels
// ============================================================================

/// Return a copy of a 2D sinogram (f32) with NaN filled from the valid views of each column.
#[pyfunction]
#[pyo3(name = "fill_nan_rust")]
pub fn fill_nan_py<'py>(
    py: Python<'py>,
    sinogram: PyReadonlyArray2<'py, f32>,
) -> Bound<'py, PyArray2<f32>> {
    let mut image = standard_layout(sinogram.as_array()).into_owned();
    bm3d_core::gaps::fill_nan(&mut image);
    image.to_pyarray(py)
}

/// Return a copy of a 2D sinogram (f64) with NaN filled from the valid views of each column.
#[pyfunction]
#[pyo3(name = "fill_nan_rust_f64")]
pub fn fill_nan_py_f64<'py>(
    py: Python<'py>,
    sinogram: PyReadonlyArray2<'py, f64>,
) -> Bound<'py, PyArray2<f64>> {
    let mut image = standard_layout(sinogram.as_array()).into_owned();
    bm3d_core::gaps::fill_nan(&mut image);
    image.to_pyarray(py)
}

// ============================================================================
// Noise Estimation
// ============================================================================

/// Estimate the standard deviation of vertical streak noise (f32).
///
/// This implements the sigma estimation from Mäkinen et al. (2021). The image
/// is smoothed with a tall vertical Gaussian (sigma = height / 12), which
/// passes column-wise (vertical streak) structure but suppresses pixel-level
/// random noise, then high-pass filtered horizontally (Daubechies-3); the
/// scaled MAD (1.4826) of the result is returned.
///
/// The returned value is the amplitude of vertical streaks — the sinogram
/// signature of ring artifacts. The BM3D pipeline uses
/// this estimator to fill in `sigma_random` when it is set to 0.0.
///
/// Parameters
/// ----------
/// sinogram : numpy.ndarray
///     Input 2D sinogram (H × W), dtype float32.
///
/// Returns
/// -------
/// float
///     Estimated standard deviation of the vertical streak noise.
#[pyfunction]
#[pyo3(name = "estimate_noise_sigma_rust")]
pub fn estimate_noise_sigma_py(sinogram: PyReadonlyArray2<'_, f32>) -> PyResult<f32> {
    Ok(bm3d_core::estimate_noise_sigma(
        standard_layout(sinogram.as_array()).view(),
    ))
}

/// Estimate noise standard deviation using MAD-based robust estimation (f64).
///
/// See `estimate_noise_sigma_rust` for full documentation.
#[pyfunction]
#[pyo3(name = "estimate_noise_sigma_rust_f64")]
pub fn estimate_noise_sigma_py_f64(sinogram: PyReadonlyArray2<'_, f64>) -> PyResult<f64> {
    Ok(bm3d_core::estimate_noise_sigma(
        standard_layout(sinogram.as_array()).view(),
    ))
}

// ============================================================================
// Multi-Scale BM3D Streak Removal
// ============================================================================

/// Multi-scale BM3D streak removal for 2D sinograms (f32 precision).
///
/// This function wraps single-scale BM3D in a coarse-to-fine pyramid. It
/// reduces narrow stripes, and wider ones in some scenes. Wide bands can
/// remain, for example where a column varies strongly over the views.
///
/// Parameters
/// ----------
/// sinogram : numpy.ndarray
///     Input 2D sinogram (H × W), dtype float32. Linear transmission data by default.
///     Log-transformed data needs `log_domain_input=True`.
/// num_scales : int, optional
///     Override automatic scale calculation. If None, uses floor(log2(width/40)).
/// filter_strength : float, optional
///     Multiplier for BM3D filtering intensity. Default: 1.0
/// threshold : float, optional
///     Hard threshold coefficient. Default: 3.5
/// debin_iterations : int, optional
///     Iterations for cubic spline debinning. Default: 30
/// patch_size : int, optional
///     Block matching patch size. Default: 8
/// step_size : int, optional
///     Stride between reference patches, at most patch_size. Default: 4
/// search_window : int, optional
///     Search window size for block matching. Default: 24
/// max_matches : int, optional
///     Maximum similar patches per group. Default: 16
/// search_step : int, optional
///     Stride between candidate positions in the block-matching search.
///     Default: None (step_size at every scale)
/// log_domain_input : bool, optional
///     Set to True for log-transformed input. This skips the internal logarithm and
///     exponential. Default: False
///
/// Returns
/// -------
/// numpy.ndarray
///     Denoised sinogram with same shape as input.
#[pyfunction]
#[pyo3(signature = (
    sinogram,
    num_scales = None,
    filter_strength = None,
    threshold = None,
    debin_iterations = None,
    patch_size = None,
    step_size = None,
    search_window = None,
    max_matches = None,
    sigma_random = None,
    streak_sigma_smooth = None,
    streak_iterations = None,
    sigma_map_smoothing = None,
    streak_sigma_scale = None,
    psd_width = None,
    log_domain_input = None,
    search_step = None
))]
pub fn multiscale_bm3d_streak_removal_2d<'py>(
    py: Python<'py>,
    sinogram: PyReadonlyArray2<'py, f32>,
    num_scales: Option<usize>,
    filter_strength: Option<f32>,
    threshold: Option<f32>,
    debin_iterations: Option<usize>,
    patch_size: Option<usize>,
    step_size: Option<usize>,
    search_window: Option<usize>,
    max_matches: Option<usize>,
    sigma_random: Option<f32>,
    streak_sigma_smooth: Option<f32>,
    streak_iterations: Option<usize>,
    sigma_map_smoothing: Option<f32>,
    streak_sigma_scale: Option<f32>,
    psd_width: Option<f32>,
    log_domain_input: Option<bool>,
    search_step: Option<usize>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    // Build config with defaults, using struct init syntax
    let default = MultiscaleConfig::<f32>::default();
    let mut config = MultiscaleConfig {
        num_scales,
        filter_strength: filter_strength.unwrap_or(default.filter_strength),
        threshold: threshold.unwrap_or(default.threshold),
        debin_iterations: debin_iterations.unwrap_or(default.debin_iterations),
        log_domain_input: log_domain_input.unwrap_or(default.log_domain_input),
        bm3d_config: default.bm3d_config,
    };

    // Also set inner BM3D threshold if provided
    if let Some(v) = threshold {
        config.bm3d_config.threshold = v;
    }

    // Propagate standard BM3D config
    if let Some(v) = patch_size {
        config.bm3d_config.patch_size = v;
    }
    if let Some(v) = step_size {
        config.bm3d_config.step_size = v;
    }
    if let Some(v) = search_window {
        config.bm3d_config.search_window = v;
    }
    if let Some(v) = max_matches {
        config.bm3d_config.max_matches = v;
    }
    if let Some(v) = sigma_random {
        config.bm3d_config.sigma_random = v;
    }
    if let Some(v) = streak_sigma_smooth {
        config.bm3d_config.streak_sigma_smooth = v;
    }
    if let Some(v) = streak_iterations {
        config.bm3d_config.streak_iterations = v;
    }
    if let Some(v) = sigma_map_smoothing {
        config.bm3d_config.sigma_map_smoothing = v;
    }
    if let Some(v) = streak_sigma_scale {
        config.bm3d_config.streak_sigma_scale = v;
    }
    if let Some(v) = psd_width {
        config.bm3d_config.psd_width = v;
    }
    // None keeps the per-mode default of Bm3dConfig.
    config.bm3d_config.search_step = search_step;

    // Call Rust implementation
    let output =
        multiscale_bm3d_streak_removal(standard_layout(sinogram.as_array()).view(), &config)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;

    Ok(output.to_pyarray(py))
}

/// Multi-scale BM3D streak removal for 2D sinograms (f64 precision).
///
/// The input is linear transmission data by default. Log-transformed data needs
/// `log_domain_input=True`. See `multiscale_bm3d_streak_removal_2d` for full documentation.
#[pyfunction]
#[pyo3(signature = (
    sinogram,
    num_scales = None,
    filter_strength = None,
    threshold = None,
    debin_iterations = None,
    patch_size = None,
    step_size = None,
    search_window = None,
    max_matches = None,
    sigma_random = None,
    streak_sigma_smooth = None,
    streak_iterations = None,
    sigma_map_smoothing = None,
    streak_sigma_scale = None,
    psd_width = None,
    log_domain_input = None,
    search_step = None
))]
pub fn multiscale_bm3d_streak_removal_2d_f64<'py>(
    py: Python<'py>,
    sinogram: PyReadonlyArray2<'py, f64>,
    num_scales: Option<usize>,
    filter_strength: Option<f64>,
    threshold: Option<f64>,
    debin_iterations: Option<usize>,
    patch_size: Option<usize>,
    step_size: Option<usize>,
    search_window: Option<usize>,
    max_matches: Option<usize>,
    sigma_random: Option<f64>,
    streak_sigma_smooth: Option<f64>,
    streak_iterations: Option<usize>,
    sigma_map_smoothing: Option<f64>,
    streak_sigma_scale: Option<f64>,
    psd_width: Option<f64>,
    log_domain_input: Option<bool>,
    search_step: Option<usize>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    // Build config with defaults, using struct init syntax
    let default = MultiscaleConfig::<f64>::default();
    let mut config = MultiscaleConfig {
        num_scales,
        filter_strength: filter_strength.unwrap_or(default.filter_strength),
        threshold: threshold.unwrap_or(default.threshold),
        debin_iterations: debin_iterations.unwrap_or(default.debin_iterations),
        log_domain_input: log_domain_input.unwrap_or(default.log_domain_input),
        bm3d_config: default.bm3d_config,
    };

    // Also set inner BM3D threshold if provided
    if let Some(v) = threshold {
        config.bm3d_config.threshold = v;
    }
    if let Some(v) = patch_size {
        config.bm3d_config.patch_size = v;
    }
    if let Some(v) = step_size {
        config.bm3d_config.step_size = v;
    }
    if let Some(v) = search_window {
        config.bm3d_config.search_window = v;
    }
    if let Some(v) = max_matches {
        config.bm3d_config.max_matches = v;
    }
    if let Some(v) = sigma_random {
        config.bm3d_config.sigma_random = v;
    }
    if let Some(v) = streak_sigma_smooth {
        config.bm3d_config.streak_sigma_smooth = v;
    }
    if let Some(v) = streak_iterations {
        config.bm3d_config.streak_iterations = v;
    }
    if let Some(v) = sigma_map_smoothing {
        config.bm3d_config.sigma_map_smoothing = v;
    }
    if let Some(v) = streak_sigma_scale {
        config.bm3d_config.streak_sigma_scale = v;
    }
    if let Some(v) = psd_width {
        config.bm3d_config.psd_width = v;
    }
    // None keeps the per-mode default of Bm3dConfig.
    config.bm3d_config.search_step = search_step;

    // Call Rust implementation
    let output =
        multiscale_bm3d_streak_removal(standard_layout(sinogram.as_array()).view(), &config)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;

    Ok(output.to_pyarray(py))
}

/// BM3D Rust module
#[pymodule]
fn bm3d_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    bm4d::register(m)?;

    // f32 (single precision) functions
    m.add_function(wrap_pyfunction!(bm3d_hard_thresholding, m)?)?;
    m.add_function(wrap_pyfunction!(bm3d_wiener_filtering, m)?)?;
    m.add_function(wrap_pyfunction!(stack::filter_stack, m)?)?;
    m.add_function(wrap_pyfunction!(stack::filter_stack_f64, m)?)?;
    m.add_function(wrap_pyfunction!(bm3d_hard_thresholding_stack, m)?)?;
    m.add_function(wrap_pyfunction!(bm3d_wiener_filtering_stack, m)?)?;
    m.add_function(wrap_pyfunction!(test_block_matching_rust, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_streak_profile_py, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_streak_profile_and_restore_py, m)?)?;
    m.add_function(wrap_pyfunction!(compute_streak_sigma_map_py, m)?)?;
    m.add_function(wrap_pyfunction!(bm3d_ring_artifact_removal_2d, m)?)?;
    m.add_function(wrap_pyfunction!(multiscale_bm3d_streak_removal_2d, m)?)?;
    m.add_function(wrap_pyfunction!(fourier_svd_removal_py, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_noise_sigma_py, m)?)?;
    m.add_function(wrap_pyfunction!(fill_nan_py, m)?)?;

    // f64 (double precision) functions
    m.add_function(wrap_pyfunction!(bm3d_hard_thresholding_f64, m)?)?;
    m.add_function(wrap_pyfunction!(bm3d_wiener_filtering_f64, m)?)?;
    m.add_function(wrap_pyfunction!(bm3d_hard_thresholding_stack_f64, m)?)?;
    m.add_function(wrap_pyfunction!(bm3d_wiener_filtering_stack_f64, m)?)?;
    m.add_function(wrap_pyfunction!(test_block_matching_rust_f64, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_streak_profile_py_f64, m)?)?;
    m.add_function(wrap_pyfunction!(
        estimate_streak_profile_and_restore_py_f64,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(compute_streak_sigma_map_py_f64, m)?)?;
    m.add_function(wrap_pyfunction!(bm3d_ring_artifact_removal_2d_f64, m)?)?;
    m.add_function(wrap_pyfunction!(multiscale_bm3d_streak_removal_2d_f64, m)?)?;
    m.add_function(wrap_pyfunction!(fourier_svd_removal_py_f64, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_noise_sigma_py_f64, m)?)?;
    m.add_function(wrap_pyfunction!(fill_nan_py_f64, m)?)?;

    Ok(())
}
