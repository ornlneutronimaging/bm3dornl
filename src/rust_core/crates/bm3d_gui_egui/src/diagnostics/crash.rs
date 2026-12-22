#[cfg(windows)]
pub(super) use native::{arm, armed_for, disarm, set_main_thread};

#[cfg(all(windows, test))]
pub(super) use native::{AFTER_CONSENT, BEFORE_LOCK, BEFORE_WRITE, installed};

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
    use std::io::{self, Read};
    use std::mem::ManuallyDrop;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::fs::FileExt;
    use std::os::windows::io::{FromRawHandle, IntoRawHandle};
    use std::path::Path;
    use std::ptr::{null, null_mut};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicUsize, Ordering};
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, CreateFileW, FILE_ATTRIBUTE_DIRECTORY,
        FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_OPEN_REPARSE_POINT, FILE_GENERIC_READ,
        FILE_READ_ATTRIBUTES, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
        GetFileInformationByHandle, OPEN_EXISTING,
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

    /// The log handle, opt-in marker path and session token published together.
    struct Armed {
        log: *mut c_void,
        marker: Box<[u16]>,
        token: Box<[u8]>,
    }

    /// Serializes publishing and revoking; the filter never takes it.
    static REGISTRY: Mutex<()> = Mutex::new(());
    static ARMED: AtomicPtr<Armed> = AtomicPtr::new(null_mut());
    static PREVIOUS: AtomicUsize = AtomicUsize::new(0);
    static INSTALLED: AtomicBool = AtomicBool::new(false);
    static IN_FILTER: AtomicBool = AtomicBool::new(false);
    static MAIN_THREAD: AtomicU32 = AtomicU32::new(0);

    pub fn set_main_thread() {
        // SAFETY: No arguments.
        MAIN_THREAD.store(unsafe { GetCurrentThreadId() }, Ordering::Relaxed);
    }

    /// Installs the unhandled-exception filter that appends a crash line to `log`.
    ///
    /// Publishes nothing unless `current` holds under the registry lock. The filter
    /// records only while `marker` is a regular file holding `token`.
    ///
    /// # Errors
    ///
    /// Returns an error if the log handle cannot be duplicated.
    pub fn arm(
        log: &File,
        marker: &Path,
        token: &str,
        current: impl FnOnce() -> bool,
    ) -> io::Result<()> {
        let _registry = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        if !current() {
            return Ok(());
        }
        let armed = Box::new(Armed {
            log: log.try_clone()?.into_raw_handle(),
            marker: marker.as_os_str().encode_wide().chain([0]).collect(),
            token: token.as_bytes().into(),
        });
        // Leaked with its handle because a running filter may still read the previous record.
        ARMED.store(Box::leak(armed), Ordering::Release);
        if !INSTALLED.swap(true, Ordering::AcqRel) {
            // SAFETY: `filter` has the signature Windows requires.
            let previous = unsafe { SetUnhandledExceptionFilter(Some(filter)) };
            PREVIOUS.store(previous.map_or(0, |f| f as usize), Ordering::Release);
        }
        Ok(())
    }

    /// Whether the published record carries `token`.
    pub fn armed_for(token: &str) -> bool {
        let armed = ARMED.load(Ordering::Acquire);
        // SAFETY: Published records are leaked and never freed.
        !armed.is_null() && *unsafe { &*armed }.token == *token.as_bytes()
    }

    /// Restores the previous filter and stops recording.
    pub fn disarm() {
        let _registry = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        ARMED.store(null_mut(), Ordering::Release);
        if INSTALLED.swap(false, Ordering::AcqRel) {
            // SAFETY: Restores the value `SetUnhandledExceptionFilter` returned in `arm`.
            unsafe { SetUnhandledExceptionFilter(previous()) };
        }
    }

    /// Test hooks run by the filter before it locks the marker, after it validates consent and
    /// immediately before it writes.
    #[cfg(test)]
    pub static BEFORE_LOCK: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();
    #[cfg(test)]
    pub static AFTER_CONSENT: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();
    #[cfg(test)]
    pub static BEFORE_WRITE: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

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

    /// Appends a crash line when consent is current, then returns the previous filter's result.
    ///
    /// Without a previous filter it returns `EXCEPTION_CONTINUE_SEARCH`. This code neither
    /// allocates nor takes Rust locks, but the Win32 calls it makes are not proven lock-free.
    unsafe extern "system" fn filter(info: *const EXCEPTION_POINTERS) -> i32 {
        let armed = ARMED.load(Ordering::Acquire);
        if !armed.is_null() && !info.is_null() && !IN_FILTER.swap(true, Ordering::AcqRel) {
            // SAFETY: Published records are never freed; Windows passes valid exception pointers.
            unsafe {
                let record_ptr = armed;
                let armed = &*armed;
                // While this shared marker lock is held, an opt-out fails on contention.
                // A local Off unpublishes the record, which the second check sees.
                if let Some(_marker) = authorized(armed)
                    && ARMED.load(Ordering::Acquire) == record_ptr
                {
                    #[cfg(test)]
                    if let Some(hook) = BEFORE_WRITE.get() {
                        hook();
                    }
                    record(armed.log, &*(*info).ExceptionRecord);
                }
            }
            IN_FILTER.store(false, Ordering::Release);
        }
        match previous() {
            // SAFETY: Windows filters accept the pointers Windows passed to this one.
            Some(previous) => unsafe { previous(info) },
            None => EXCEPTION_CONTINUE_SEARCH,
        }
    }

    /// Opens `path` without following a reparse point in its final component and reads its identity.
    fn open(path: &[u16], access: u32) -> Option<(File, BY_HANDLE_FILE_INFORMATION)> {
        // SAFETY: `path` is NUL-terminated and the other pointer arguments are null.
        let handle = unsafe {
            CreateFileW(
                path.as_ptr(),
                access,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                null(),
                OPEN_EXISTING,
                FILE_FLAG_OPEN_REPARSE_POINT,
                null_mut(),
            )
        };
        if handle == INVALID_HANDLE_VALUE {
            return None;
        }
        // SAFETY: `handle` is a new handle owned here.
        let file = unsafe { File::from_raw_handle(handle) };
        let mut info = BY_HANDLE_FILE_INFORMATION::default();
        // SAFETY: `info` is a writable structure of the required type.
        (unsafe { GetFileInformationByHandle(handle, &mut info) } != 0).then_some((file, info))
    }

    /// Locks the marker for shared use if it is a regular file whose whole content is the armed token.
    ///
    /// The path must still name the locked file, so a marker replaced before the lock is refused.
    /// The reparse check covers only the final path component.
    fn authorized(armed: &Armed) -> Option<File> {
        let (mut marker, info) = open(&armed.marker, FILE_GENERIC_READ)?;
        if info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT) != 0
            || {
                #[cfg(test)]
                if let Some(hook) = BEFORE_LOCK.get() {
                    hook();
                }
                marker.try_lock_shared().is_err()
            }
        {
            return None;
        }
        let (_, now) = open(&armed.marker, FILE_READ_ATTRIBUTES)?;
        if (
            now.dwVolumeSerialNumber,
            now.nFileIndexHigh,
            now.nFileIndexLow,
        ) != (
            info.dwVolumeSerialNumber,
            info.nFileIndexHigh,
            info.nFileIndexLow,
        ) {
            return None;
        }
        let mut token = [0u8; 64];
        let mut len = 0;
        loop {
            match marker.read(&mut token[len..]) {
                Ok(0) => break,
                Ok(n) => len += n,
                Err(_) => return None,
            }
        }
        if token[..len] != *armed.token {
            return None;
        }
        #[cfg(test)]
        if let Some(hook) = AFTER_CONSENT.get() {
            hook();
        }
        Some(marker)
    }

    unsafe fn record(log: *mut c_void, exception: &EXCEPTION_RECORD) {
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
        // SAFETY: Published log handles are never closed.
        let file = ManuallyDrop::new(unsafe { File::from_raw_handle(log) });
        // Offset u64::MAX appends at the end of the file.
        let _ = file.seek_write(&line[..len], u64::MAX);
    }
}

#[cfg(not(windows))]
pub(super) fn arm(
    _log: &std::fs::File,
    _marker: &std::path::Path,
    _token: &str,
    _current: impl FnOnce() -> bool,
) -> std::io::Result<()> {
    Ok(())
}

#[cfg(not(windows))]
pub(super) fn armed_for(_token: &str) -> bool {
    true
}

#[cfg(not(windows))]
pub(super) fn disarm() {}

#[cfg(not(windows))]
pub(super) fn set_main_thread() {}
