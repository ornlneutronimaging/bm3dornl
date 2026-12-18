use bm3d_core::stack::StackFilter;
use bm3d_core::{
    Bm3dConfig, Bm3dFloat, Bm3dPlans, MultiscaleConfig, RingRemovalMode,
    multiscale_bm3d_streak_removal_with_plans,
    orchestration::bm3d_ring_artifact_removal_with_plans,
};
use ndarray::Array2;
use std::ffi::{c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

const ABI_VERSION: u32 = 1;
const CONFIG_V1_SIZE: usize = std::mem::offset_of!(Config, filter_strength) + size_of::<f64>();
const STREAK: u32 = 0;
const MULTISCALE: u32 = 1;
const GENERIC: u32 = 2;
const OK: i32 = 0;
const POINTER: i32 = 1;
const LAYOUT: i32 = 2;
const OVERLAP: i32 = 3;
const CONFIG: i32 = 4;
const NONFINITE: i32 = 5;
const CANCELLED: i32 = 6;
const FILTER: i32 = 7;
const PANIC: i32 = 8;

type Progress = Option<extern "C" fn(usize, usize, *mut c_void) -> i32>;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Config {
    struct_size: usize,
    mode: u32,
    patch_size: u32,
    step_size: u32,
    search_window: u32,
    max_matches: u32,
    search_step: u32,
    num_scales: i32,
    log_domain_input: u32,
    debin_iterations: u32,
    sigma_random: f64,
    threshold: f64,
    filter_strength: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Layout {
    planes: usize,
    rows: usize,
    cols: usize,
    input_row_stride: usize,
    input_plane_stride: usize,
    output_row_stride: usize,
    output_plane_stride: usize,
}

#[unsafe(no_mangle)]
pub extern "C" fn bm3dornl_abi_version() -> u32 {
    ABI_VERSION
}

#[unsafe(no_mangle)]
pub extern "C" fn bm3dornl_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

#[unsafe(no_mangle)]
pub extern "C" fn bm3dornl_status_string(status: i32) -> *const c_char {
    match status {
        OK => c"Success",
        POINTER => c"Null or misaligned pointer",
        LAYOUT => c"Invalid dimensions, stride or address range",
        OVERLAP => c"Overlapping buffers require identical addresses and strides",
        CONFIG => c"Invalid configuration size, mode or filter parameter",
        NONFINITE => c"Non-finite input, intensity range or result",
        CANCELLED => c"Cancelled by progress callback",
        FILTER => c"Filtering failed; check image size and transmission values",
        PANIC => c"Internal processing panic",
        _ => c"Unknown status",
    }
    .as_ptr()
}

fn boundary(f: impl FnOnce() -> Result<(), i32>) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => OK,
        Ok(Err(status)) => status,
        Err(_) => PANIC,
    }
}

fn check_pointer<T>(p: *const T) -> Result<(), i32> {
    if p.is_null() || !p.is_aligned() {
        return Err(POINTER);
    }
    p.addr().checked_add(size_of::<T>()).ok_or(LAYOUT)?;
    Ok(())
}

/// Initialize a caller-owned configuration for a filter mode.
///
/// # Safety
/// The pointer must designate at least `size` writable bytes with configuration alignment.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bm3dornl_config_init(config: *mut Config, size: usize, mode: u32) -> i32 {
    boundary(|| {
        check_pointer(config)?;
        let defaults = Config::defaults(size, mode)?;
        unsafe { copy_config_prefix(&defaults, config, defaults.struct_size) };
        Ok(())
    })
}

// Negotiate only complete field groups, leaving missing extensions at their defaults.
fn config_size<T>(size: usize) -> Result<usize, i32> {
    if size < CONFIG_V1_SIZE {
        return Err(CONFIG);
    }
    Ok(if size >= size_of::<T>() {
        size_of::<T>()
    } else {
        CONFIG_V1_SIZE
    })
}

unsafe fn copy_config_prefix<T: Copy>(source: *const T, target: *mut T, size: usize) {
    unsafe { ptr::copy_nonoverlapping(source.cast::<u8>(), target.cast::<u8>(), size) };
}

impl Config {
    fn defaults(size: usize, mode: u32) -> Result<Self, i32> {
        if !matches!(mode, STREAK | MULTISCALE | GENERIC) {
            return Err(CONFIG);
        }
        let multi = MultiscaleConfig::<f64>::default();
        let base = if mode == MULTISCALE {
            multi.bm3d_config
        } else {
            Bm3dConfig::default()
        };
        Ok(Self {
            struct_size: config_size::<Self>(size)?,
            mode,
            patch_size: base.patch_size as u32,
            step_size: base.step_size as u32,
            search_window: base.search_window as u32,
            max_matches: base.max_matches as u32,
            search_step: base.search_step.unwrap_or(0) as u32,
            num_scales: multi.num_scales.map_or(-1, |s| s as i32),
            log_domain_input: multi.log_domain_input.into(),
            debin_iterations: multi.debin_iterations as u32,
            sigma_random: base.sigma_random,
            threshold: base.threshold,
            filter_strength: multi.filter_strength,
        })
    }

    unsafe fn from_caller(cfg: *const Self) -> Result<Self, i32> {
        check_pointer(cfg)?;
        let size = unsafe { cfg.cast::<usize>().read() };
        if size < CONFIG_V1_SIZE {
            return Err(CONFIG);
        }
        let mode = unsafe { ptr::addr_of!((*cfg).mode).read() };
        let mut config = Self::defaults(size, mode)?;
        let supported = config.struct_size;
        unsafe { copy_config_prefix(cfg, &mut config, supported) };
        config.struct_size = supported;
        Ok(config)
    }

    fn base<F: Bm3dFloat>(&self) -> Bm3dConfig<F> {
        Bm3dConfig {
            sigma_random: F::from_f64_c(self.sigma_random),
            patch_size: self.patch_size as usize,
            step_size: self.step_size as usize,
            search_window: self.search_window as usize,
            max_matches: self.max_matches as usize,
            search_step: (self.search_step != 0).then_some(self.search_step as usize),
            threshold: F::from_f64_c(self.threshold),
            ..Default::default()
        }
    }

    fn resolve<F: Bm3dFloat>(
        &self,
        layout: Layout,
    ) -> Result<(RingRemovalMode, MultiscaleConfig<F>), i32> {
        let mode = match self.mode {
            STREAK => RingRemovalMode::Streak,
            MULTISCALE => RingRemovalMode::MultiscaleStreak,
            GENERIC => RingRemovalMode::Generic,
            _ => return Err(CONFIG),
        };
        let patch = self.patch_size as usize;
        if patch > layout.rows.min(layout.cols)
            || patch > 64
            || self.max_matches > 256
            || self.log_domain_input > 1
            || !(-1..=3).contains(&self.num_scales)
            || [self.sigma_random, self.threshold, self.filter_strength]
                .iter()
                .any(|&x| !F::from_f64_c(x).is_finite() || x < 0.0)
        {
            return Err(CONFIG);
        }
        let threshold = F::from_f64_c(self.threshold);
        let config = MultiscaleConfig {
            num_scales: usize::try_from(self.num_scales).ok(),
            filter_strength: F::from_f64_c(self.filter_strength),
            threshold,
            debin_iterations: self.debin_iterations as usize,
            log_domain_input: self.log_domain_input == 1,
            bm3d_config: self.base(),
        };
        config.validate().map_err(|_| CONFIG)?;
        Ok((mode, config))
    }
}

impl Layout {
    fn end<F>(&self, base: *const F, row: usize, plane: usize) -> Result<usize, i32> {
        check_pointer(base)?;
        let last_row = (self.rows - 1).checked_mul(row).ok_or(LAYOUT)?;
        let last_plane = (self.planes - 1).checked_mul(plane).ok_or(LAYOUT)?;
        let plane_span = last_row.checked_add(self.cols).ok_or(LAYOUT)?;
        let row_span = last_plane.checked_add(self.cols).ok_or(LAYOUT)?;
        let sequential = row >= self.cols && (self.planes == 1 || plane >= plane_span);
        let interleaved = plane >= self.cols && row >= row_span;
        if !sequential && !interleaved {
            return Err(LAYOUT);
        }
        last_plane
            .checked_add(plane_span)
            .and_then(|n| n.checked_mul(size_of::<F>()))
            .filter(|&n| n <= isize::MAX as usize)
            .and_then(|n| base.addr().checked_add(n))
            .ok_or(LAYOUT)
    }

    fn validate<F>(&self, input: *const F, output: *mut F, stack: bool) -> Result<(), i32> {
        if self.planes == 0 || self.rows == 0 || self.cols == 0 || (!stack && self.planes != 1) {
            return Err(LAYOUT);
        }
        let input_end = self.end(input, self.input_row_stride, self.input_plane_stride)?;
        let output_end = self.end(output, self.output_row_stride, self.output_plane_stride)?;
        let identical = ptr::eq(input, output)
            && self.input_row_stride == self.output_row_stride
            && (self.planes == 1 || self.input_plane_stride == self.output_plane_stride);
        if !identical && input.addr() < output_end && output.addr() < input_end {
            return Err(OVERLAP);
        }
        Ok(())
    }
}

struct Buffers<F> {
    layout: Layout,
    input: *const F,
    output: *mut F,
}

impl<F: Bm3dFloat> Buffers<F> {
    unsafe fn process(
        &self,
        cfg: *const Config,
        stack: bool,
        progress: Progress,
        user: *mut c_void,
    ) -> Result<(), i32> {
        let l = self.layout;
        l.validate(self.input, self.output, stack)?;
        let config = unsafe { Config::from_caller(cfg)? };
        let (mode, settings) = config.resolve::<F>(l)?;
        let base = &settings.bm3d_config;
        let notify = |done| {
            if progress.is_some_and(|callback| callback(done, l.planes, user) != 0)
                && done < l.planes
            {
                return Err(CANCELLED);
            }
            Ok(())
        };
        notify(0)?;
        let row = |p: usize, r: usize| unsafe {
            std::slice::from_raw_parts(
                self.input
                    .add(p * l.input_plane_stride + r * l.input_row_stride),
                l.cols,
            )
        };
        let mut lo = F::infinity();
        let mut hi = F::neg_infinity();
        for p in 0..l.planes {
            for r in 0..l.rows {
                for &v in row(p, r) {
                    if !v.is_finite() {
                        return Err(NONFINITE);
                    }
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
        }
        let bounds = (lo.to_f64().unwrap(), hi.to_f64().unwrap());
        let stack_config = config.base::<f64>();
        let plans = Bm3dPlans::new(base.patch_size, base.max_matches);
        let mut filter = StackFilter::new(&plans);
        for p in 0..l.planes {
            // Copy the entire plane before any writes so exact in-place calls are safe.
            let mut image = Array2::zeros((l.rows, l.cols));
            for (r, dest) in image
                .as_slice_mut()
                .unwrap()
                .chunks_exact_mut(l.cols)
                .enumerate()
            {
                dest.copy_from_slice(row(p, r));
            }
            let result = if mode == RingRemovalMode::MultiscaleStreak {
                multiscale_bm3d_streak_removal_with_plans(image.view(), &settings, &plans)
            } else if stack {
                if !(hi - lo).is_finite() {
                    return Err(NONFINITE);
                }
                filter.filter_plane(image, bounds, mode, &stack_config, None)
            } else {
                bm3d_ring_artifact_removal_with_plans(image.view(), mode, base, &plans)
            }
            .map_err(|_| FILTER)?;
            if !result.iter().all(|v| v.is_finite()) {
                return Err(NONFINITE);
            }
            for (r, src) in result.outer_iter().enumerate() {
                unsafe {
                    let dst = self
                        .output
                        .add(p * l.output_plane_stride + r * l.output_row_stride);
                    ptr::copy_nonoverlapping(src.as_slice().unwrap().as_ptr(), dst, l.cols);
                }
            }
            notify(p + 1)?;
        }
        Ok(())
    }
}

macro_rules! entry {
    ($name:ident,$float:ty,$stack:expr) => {
        /// Filter an image or stack into caller-owned storage.
        ///
        /// # Safety
        /// Supply a live initialized configuration and aligned buffers covering the layout.
        /// Only identical layouts may alias. The callback must not unwind or access the buffers.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            config: *const Config,
            layout: Layout,
            input: *const $float,
            output: *mut $float,
            progress: Progress,
            user: *mut c_void,
        ) -> i32 {
            boundary(|| unsafe {
                Buffers {
                    layout,
                    input,
                    output,
                }
                .process(config, $stack, progress, user)
            })
        }
    };
}

entry!(bm3dornl_image_f32, f32, false);
entry!(bm3dornl_image_f64, f64, false);
entry!(bm3dornl_stack_f32, f32, true);
entry!(bm3dornl_stack_f64, f64, true);

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;

    #[test]
    fn header_layout() {
        let header = include_str!("../include/bm3dornl.h");
        macro_rules! record {
            ($structure:ident, $name:literal, $($field:ident : $type:ty => $c:literal),+) => {{
                let mut declaration = String::from("typedef struct {\n");
                let mut offset: usize = 0;
                $(
                    let _: fn(&$structure) -> &$type = |s| &s.$field;
                    offset = offset.next_multiple_of(align_of::<$type>());
                    assert_eq!(offset_of!($structure, $field), offset);
                    offset += size_of::<$type>();
                    declaration.push_str(concat!("    ", $c, " ", stringify!($field), ";\n"));
                )+
                declaration.push_str(concat!("} ", $name, ";"));
                assert_eq!(offset.next_multiple_of(align_of::<$structure>()), size_of::<$structure>());
                assert!(header.replace("\r\n", "\n").contains(&declaration));
            }}
        }
        record!(Config, "bm3dornl_config",
            struct_size: usize => "size_t",
            mode: u32 => "uint32_t",
            patch_size: u32 => "uint32_t",
            step_size: u32 => "uint32_t",
            search_window: u32 => "uint32_t",
            max_matches: u32 => "uint32_t",
            search_step: u32 => "uint32_t",
            num_scales: i32 => "int32_t",
            log_domain_input: u32 => "uint32_t",
            debin_iterations: u32 => "uint32_t",
            sigma_random: f64 => "double",
            threshold: f64 => "double",
            filter_strength: f64 => "double"
        );
        assert_eq!(size_of::<Layout>(), 7 * size_of::<usize>());
        record!(Layout, "bm3dornl_layout",
            planes: usize => "size_t",
            rows: usize => "size_t",
            cols: usize => "size_t",
            input_row_stride: usize => "size_t",
            input_plane_stride: usize => "size_t",
            output_row_stride: usize => "size_t",
            output_plane_stride: usize => "size_t"
        );
    }

    #[test]
    fn abi_one_preserves_future_defaults() {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Future {
            prefix: Config,
            extra: u64,
        }

        let size = config_size::<Future>(CONFIG_V1_SIZE).unwrap();
        assert_eq!(size, CONFIG_V1_SIZE);
        assert_eq!(
            config_size::<Future>(size_of::<Future>()),
            Ok(size_of::<Future>())
        );
        let mut caller = Future {
            prefix: Config::defaults(CONFIG_V1_SIZE, STREAK).unwrap(),
            extra: 99,
        };
        let mut future = Future {
            prefix: Config::defaults(CONFIG_V1_SIZE, GENERIC).unwrap(),
            extra: 42,
        };
        unsafe { copy_config_prefix(&future, &mut caller, size) };
        assert_eq!(caller.extra, 99);
        assert_eq!(caller.prefix.mode, GENERIC);
        caller.prefix.threshold = 1.5;
        unsafe { copy_config_prefix(&caller, &mut future, size) };
        assert_eq!(future.extra, 42);
        assert_eq!(future.prefix.threshold, 1.5);
    }

    #[test]
    fn catches_processing_panics() {
        assert_eq!(boundary(|| panic!("test")), PANIC);
    }

    #[test]
    fn header_constants() {
        let header = include_str!("../include/bm3dornl.h");
        macro_rules! check {
            ($($name:ident),*) => {
                $(
                    let value = format!("#define BM3DORNL_{} {}", stringify!($name), $name);
                    assert!(header.lines().any(|line| line == value), "{value}");
                )*
            }
        }
        check!(
            ABI_VERSION,
            STREAK,
            MULTISCALE,
            GENERIC,
            OK,
            POINTER,
            LAYOUT,
            OVERLAP,
            CONFIG,
            NONFINITE,
            CANCELLED,
            FILTER,
            PANIC
        );
    }
}
