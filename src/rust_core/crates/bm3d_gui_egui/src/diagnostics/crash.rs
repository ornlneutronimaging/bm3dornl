#[cfg(windows)]
pub(super) use native::{arm, disarm, set_main_thread};

#[cfg(all(windows, test))]
pub(super) use native::installed;

/// Capacity of one crash line in bytes.
#[cfg(any(windows, test))]
pub(super) const LINE: usize = 192;

#[cfg(any(windows, test))]
fn name(code: u32) -> &'static str {
    match code {
        0xC000_0005 => "access violation",
        0xC000_0006 => "in-page error",
        0xC000_001D => "illegal instruction",
        0xC000_0094 => "integer divide by zero",
        0xC000_0096 => "privileged instruction",
        0xC000_00FD => "stack overflow",
        _ => "unknown exception",
    }
}

#[cfg(any(windows, test))]
struct Line<'a> {
    bytes: &'a mut [u8],
    len: usize,
}

#[cfg(any(windows, test))]
impl std::fmt::Write for Line<'_> {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        let end = self.len + text.len();
        let target = self.bytes.get_mut(self.len..end).ok_or(std::fmt::Error)?;
        target.copy_from_slice(text.as_bytes());
        self.len = end;
        Ok(())
    }
}

/// Formats one newline-terminated crash line into `buf` without allocating.
///
/// # Arguments
///
/// * `module` - File name of the faulting module and the fault's offset into it.
///
/// # Returns
///
/// The number of bytes written.
#[cfg(any(windows, test))]
pub(super) fn format_line(
    buf: &mut [u8; LINE],
    time: u64,
    code: u32,
    module: Option<(&str, usize)>,
    main_thread: bool,
) -> usize {
    use std::fmt::Write;
    let mut line = Line {
        bytes: &mut buf[..LINE - 1],
        len: 0,
    };
    let _ = write!(line, "{time} CRASH 0x{code:08X} {}", name(code));
    let _ = match module {
        Some((file, offset)) if !file.is_empty() => write!(line, " in {file}+0x{offset:X}"),
        _ => write!(line, " in unknown module"),
    };
    let _ = write!(
        line,
        " thread={}",
        if main_thread { "main" } else { "worker" }
    );
    let len = line.len;
    buf[len] = b'\n';
    len + 1
}

/// Copies the file name of the first `len` units of a wide module path into `name` as ASCII.
///
/// Writes `?` when `len` is 0 or fills `path`, which Windows does when it truncates.
///
/// # Returns
///
/// The number of bytes written.
#[cfg(any(windows, test))]
pub(super) fn file_name(path: &[u16], len: usize, name: &mut [u8; 64]) -> usize {
    if len == 0 || len >= path.len() {
        name[0] = b'?';
        return 1;
    }
    let file = path[..len]
        .rsplit(|&c| c == u16::from(b'\\') || c == u16::from(b'/'))
        .next()
        .unwrap_or_default();
    let mut written = 0;
    for (target, &c) in name.iter_mut().zip(file) {
        *target = if (0x20..0x7f).contains(&c) {
            c as u8
        } else {
            b'?'
        };
        written += 1;
    }
    written
}

#[cfg(windows)]
mod native {
    use super::{LINE, format_line};
    use std::ffi::c_void;
    use std::fs::File;
    use std::io::{self, Read, Write};
    use std::mem::ManuallyDrop;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::{FromRawHandle, IntoRawHandle, RawHandle};
    use std::path::Path;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicUsize, Ordering};
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_GENERIC_READ, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
        OPEN_EXISTING,
    };
    use windows_sys::Win32::System::Diagnostics::Debug::{
        EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS, EXCEPTION_RECORD,
        LPTOP_LEVEL_EXCEPTION_FILTER, SetUnhandledExceptionFilter,
    };
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleFileNameW, GetModuleHandleExW,
    };
    use windows_sys::Win32::System::Threading::GetCurrentThreadId;

    static LOG: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
    static ARMED: AtomicPtr<Armed> = AtomicPtr::new(null_mut());
    static PREVIOUS: AtomicUsize = AtomicUsize::new(0);
    static INSTALLED: AtomicBool = AtomicBool::new(false);
    static MAIN_THREAD: AtomicU32 = AtomicU32::new(0);

    /// The opt-in marker path and the session token that authorizes recording.
    struct Armed {
        marker: Box<[u16]>,
        token: Box<[u8]>,
    }

    pub fn set_main_thread() {
        // SAFETY: No arguments.
        MAIN_THREAD.store(unsafe { GetCurrentThreadId() }, Ordering::Relaxed);
    }

    /// Installs the unhandled-exception filter that appends a crash line to `log`.
    ///
    /// The filter records nothing unless `marker` still holds `token`.
    ///
    /// # Errors
    ///
    /// Returns an error if the log handle cannot be duplicated.
    pub fn arm(log: &File, marker: &Path, token: &str) -> io::Result<()> {
        let handle = log.try_clone()?.into_raw_handle();
        let armed = Box::new(Armed {
            marker: marker.as_os_str().encode_wide().chain([0]).collect(),
            token: token.as_bytes().into(),
        });
        // Both are leaked because a running filter may still use the previous ones.
        ARMED.store(Box::leak(armed), Ordering::Release);
        LOG.store(handle, Ordering::Release);
        if !INSTALLED.swap(true, Ordering::AcqRel) {
            // SAFETY: `filter` matches the required signature and touches only static state.
            let previous = unsafe { SetUnhandledExceptionFilter(Some(filter)) };
            PREVIOUS.store(previous.map_or(0, |f| f as usize), Ordering::Release);
        }
        Ok(())
    }

    /// Restores the previous filter and stops recording.
    pub fn disarm() {
        if INSTALLED.swap(false, Ordering::AcqRel) {
            // SAFETY: Restores the value `SetUnhandledExceptionFilter` returned in `arm`.
            unsafe { SetUnhandledExceptionFilter(previous()) };
        }
        LOG.store(null_mut(), Ordering::Release);
    }

    #[cfg(test)]
    pub fn installed() -> bool {
        INSTALLED.load(Ordering::Acquire)
    }

    fn previous() -> LPTOP_LEVEL_EXCEPTION_FILTER {
        // SAFETY: `PREVIOUS` holds 0 or a filter function pointer, and `None` is 0.
        unsafe {
            std::mem::transmute::<usize, LPTOP_LEVEL_EXCEPTION_FILTER>(
                PREVIOUS.load(Ordering::Acquire),
            )
        }
    }

    // Runs on the faulting thread, so it neither allocates nor locks.
    unsafe extern "system" fn filter(info: *const EXCEPTION_POINTERS) -> i32 {
        let log = LOG.load(Ordering::Acquire);
        let armed = ARMED.load(Ordering::Acquire);
        // SAFETY: Windows passes valid exception pointers; `armed` is leaked and never freed.
        unsafe {
            if !log.is_null() && !armed.is_null() && !info.is_null() && authorized(&*armed) {
                record(log, &*(*info).ExceptionRecord);
            }
            match previous() {
                Some(previous) => previous(info),
                None => EXCEPTION_CONTINUE_SEARCH,
            }
        }
    }

    fn authorized(armed: &Armed) -> bool {
        // SAFETY: `marker` is NUL-terminated and the other arguments are constants.
        let handle = unsafe {
            CreateFileW(
                armed.marker.as_ptr(),
                FILE_GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                null(),
                OPEN_EXISTING,
                0,
                null_mut(),
            )
        };
        if handle == INVALID_HANDLE_VALUE {
            return false;
        }
        // SAFETY: `handle` is a new handle owned here.
        let mut marker = unsafe { File::from_raw_handle(handle) };
        let mut token = [0u8; 64];
        let mut len = 0;
        while let Ok(n @ 1..) = marker.read(&mut token[len..]) {
            len += n;
        }
        token[..len] == *armed.token
    }

    unsafe fn record(log: RawHandle, exception: &EXCEPTION_RECORD) {
        let address = exception.ExceptionAddress as usize;
        let mut base = null_mut();
        let mut path = [0u16; 1024];
        let mut name = [0u8; 64];
        let mut name_len = 0;
        // SAFETY: The flags make the address argument a code address and leave the reference count alone.
        let found = unsafe {
            GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                    | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                exception.ExceptionAddress as *const u16,
                &mut base,
            )
        } != 0;
        if found {
            // SAFETY: The buffer size is passed with the buffer.
            let len = unsafe { GetModuleFileNameW(base, path.as_mut_ptr(), path.len() as u32) };
            name_len = super::file_name(&path, len as usize, &mut name);
        }
        let module = found.then(|| {
            (
                std::str::from_utf8(&name[..name_len]).unwrap_or_default(),
                address.wrapping_sub(base as usize),
            )
        });
        let mut line = [0u8; LINE];
        // SAFETY: No arguments.
        let main = unsafe { GetCurrentThreadId() } == MAIN_THREAD.load(Ordering::Relaxed);
        let len = format_line(
            &mut line,
            super::super::timestamp(),
            exception.ExceptionCode as u32,
            module,
            main,
        );
        // SAFETY: Handles stored in `LOG` are never closed.
        let file = ManuallyDrop::new(unsafe { File::from_raw_handle(log) });
        let _ = (&*file).write_all(&line[..len]);
    }
}

#[cfg(not(windows))]
pub(super) fn arm(
    _log: &std::fs::File,
    _marker: &std::path::Path,
    _token: &str,
) -> std::io::Result<()> {
    Ok(())
}

#[cfg(not(windows))]
pub(super) fn disarm() {}

#[cfg(not(windows))]
pub(super) fn set_main_thread() {}
