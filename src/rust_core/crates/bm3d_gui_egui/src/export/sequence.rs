use super::{ExportStatus, Outcome, Planes, Progress, Volume3D, encode_tiff, should_use_bigtiff};
use ndarray::Axis;
#[cfg(not(unix))]
use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::atomic::Ordering;

/// Advice ending the error for a slice name that an HDF5 input reserves.
pub(crate) const SLICE_ADVICE: &str = "Save a single TIFF or HDF5 file instead.";

/// Start of the error when the drive has no exclusive folder move.
pub(crate) const UNSAFE_DRIVE: &str = "This drive cannot publish the folder safely.";

pub(super) fn save(path: &Path, original: &Volume3D, planes: &Planes<'_>) -> Outcome {
    let (count, height, width) = planes.data.dim();
    let names = if original.sequence {
        Some(
            original
                .sequence_paths()
                .ok_or("Missing source slice names.")?,
        )
    } else {
        None
    };
    if count == 0 {
        return Err("Check the source slice count before saving.".into());
    }
    let parent = path.parent().ok_or("Missing output directory.")?;
    let mut builder = tempfile::Builder::new();
    #[cfg(unix)]
    builder.permissions(std::os::unix::fs::PermissionsExt::from_mode(0o700));
    let staging = builder
        .prefix("bm3dornl-")
        .tempdir_in(parent)
        .map_err(|e| format!("Cannot create the sequence folder. {e}"))?;
    // Slices are created through this handle. Later path operations check that the name still
    // refers to it.
    #[cfg(unix)]
    let (dir, mode) = stage::open(staging.path())
        .map_err(|e| format!("Cannot prepare the sequence folder. {e}"))?;
    let digits = (count - 1).to_string().len().max(6);
    let big = should_use_bigtiff((1, height, width));
    planes.write(|index, page| {
        let target = if let Some(names) = names {
            staging
                .path()
                .join(names[index].file_name().ok_or("Missing slice name.")?)
        } else {
            staging.path().join(format!("slice_{index:0digits$}.tif"))
        };
        original.targets.check(&target).map_err(|_| {
            format!(
                "The input refers to a file named {}, which this sequence needs for a slice. {SLICE_ADVICE}",
                target.file_name().unwrap_or_default().to_string_lossy()
            )
        })?;
        #[cfg(unix)]
        let file = stage::create(&dir, target.file_name().unwrap_or_default());
        #[cfg(not(unix))]
        let file = File::create_new(&target);
        let file = file.map_err(|e| format!("Cannot create slice {index}. {e}"))?;
        let single = Planes {
            data: page.insert_axis(Axis(0)),
            info: planes.info,
            subtract: None,
            progress: &Progress::default(),
        };
        encode_tiff(&single, file, big).map_err(|e| format!("Cannot save slice {index}. {e}"))
    })?;
    if planes.progress.cancel.load(Ordering::Relaxed) {
        return Ok(ExportStatus::Cancelled);
    }
    let saved = staging.keep();
    #[cfg(test)]
    hooks::swap_stage(path, &saved);
    #[cfg(unix)]
    stage::same(&dir, &saved).map_err(|e| format!("{e} Nothing was published."))?;
    // After a failed move, report retained slices only if the directory exists and, on Unix,
    // its identity matches.
    #[cfg(unix)]
    let held = |saved: &Path| stage::same(&dir, saved).is_ok();
    #[cfg(not(unix))]
    let held = |saved: &Path| saved.symlink_metadata().is_ok_and(|meta| meta.is_dir());
    match publish(&saved, path) {
        Ok(()) => {
            #[cfg(unix)]
            {
                stage::same(&dir, path)
                    .map_err(|e| format!("{e} Its permissions were not changed."))?;
                #[cfg(test)]
                let widened = if hooks::chmod_fails(path) {
                    Err(io::ErrorKind::PermissionDenied.into())
                } else {
                    stage::widen(&dir, mode)
                };
                #[cfg(not(test))]
                let widened = stage::widen(&dir, mode);
                if let Err(error) = widened {
                    return Ok(ExportStatus::PermissionsNotSet {
                        path: path.to_owned(),
                        error: error.to_string(),
                    });
                }
            }
            Ok(ExportStatus::Saved(path.to_owned()))
        }
        Err(error) if !held(&saved) => Err(format!(
            "Cannot publish the sequence or find its staging folder. {error}\nRequested path: {}\nStaging folder: {}",
            path.display(),
            saved.display()
        )),
        Err(error) if unsupported(&error) => Ok(ExportStatus::Retained {
            saved: saved.clone(),
            error: format!(
                "{UNSAFE_DRIVE} The slices are saved in {}. Rename it yourself.\nRequested path: {}\n{error}",
                saved.display(),
                path.display()
            ),
        }),
        Err(error) => Ok(ExportStatus::Retained {
            saved: saved.clone(),
            error: format!(
                "{error}\nRequested path: {}\nSaved export: {}",
                path.display(),
                saved.display()
            ),
        }),
    }
}

/// Handle-based steps on the staging folder.
#[cfg(unix)]
mod stage {
    use std::ffi::{CString, OsStr};
    use std::fs::{File, OpenOptions, Permissions};
    use std::io;
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
    use std::path::Path;

    /// Open the new stage without following links, make it owner-only and measure the final mode.
    ///
    /// # Returns
    ///
    /// The directory handle and the mode a new folder in the same parent would get.
    pub(super) fn open(path: &Path) -> io::Result<(File, u32)> {
        // A umask can remove owner read, which opening the folder needs.
        let created = path.symlink_metadata()?;
        if !created.is_dir() {
            return Err(io::Error::other("The staging folder is not a directory."));
        }
        let private = Permissions::from_mode(0o700 | (created.mode() & 0o2000));
        std::fs::set_permissions(path, private)?;
        let dir = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(path)?;
        same(&dir, path)?;
        let meta = dir.metadata()?;
        // SAFETY: geteuid has no preconditions.
        if meta.uid() != unsafe { libc::geteuid() } {
            return Err(io::Error::other(
                "The staging folder belongs to another user.",
            ));
        }
        let setgid = meta.mode() & 0o2000;
        // Preserve setgid so slices inherit the shared directory's group.
        dir.set_permissions(Permissions::from_mode(0o700 | setgid))?;
        // The kernel clears setgid on chmod by a user outside the folder's group.
        if dir.metadata()?.mode() & 0o2000 != setgid {
            return Err(io::Error::other(
                "The folder's group cannot be kept. Save in a folder whose group you belong to.",
            ));
        }
        let mode = creation_mode(&dir)?;
        Ok((dir, mode))
    }

    /// Fail unless `path` names the directory held by `dir`.
    pub(super) fn same(dir: &File, path: &Path) -> io::Result<()> {
        let (held, named) = (dir.metadata()?, path.symlink_metadata()?);
        if (held.dev(), held.ino()) == (named.dev(), named.ino()) {
            Ok(())
        } else {
            Err(io::Error::other(format!(
                "{} is no longer the folder this export created.",
                path.display()
            )))
        }
    }

    /// Create `name` in `dir` exclusively without following links.
    pub(super) fn create(dir: &File, name: &OsStr) -> io::Result<File> {
        let name = CString::new(name.as_bytes()).map_err(|_| io::ErrorKind::InvalidInput)?;
        let flags =
            libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC;
        // SAFETY: `name` is NUL-terminated and `dir` is an open descriptor.
        let fd =
            unsafe { libc::openat(dir.as_raw_fd(), name.as_ptr(), flags, 0o666 as libc::c_uint) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `fd` is a new descriptor that nothing else owns.
        Ok(unsafe { File::from_raw_fd(fd) })
    }

    /// Apply `mode` to the folder held by `dir`.
    pub(super) fn widen(dir: &File, mode: u32) -> io::Result<()> {
        dir.set_permissions(Permissions::from_mode(mode))
    }

    // A probe inside the private stage sees the same umask and setgid rules as the parent.
    fn creation_mode(dir: &File) -> io::Result<u32> {
        let name = c".mode";
        // SAFETY: `name` is NUL-terminated and `dir` is an open descriptor.
        if unsafe { libc::mkdirat(dir.as_raw_fd(), name.as_ptr(), 0o777) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
        // fstatat needs no read permission on the probe, which the umask may remove.
        // SAFETY: `stat` is writable and `name` is NUL-terminated.
        let status = unsafe {
            libc::fstatat(
                dir.as_raw_fd(),
                name.as_ptr(),
                stat.as_mut_ptr(),
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        let error = io::Error::last_os_error();
        // SAFETY: `name` is NUL-terminated and `dir` is an open descriptor.
        unsafe { libc::unlinkat(dir.as_raw_fd(), name.as_ptr(), libc::AT_REMOVEDIR) };
        if status != 0 {
            return Err(error);
        }
        // SAFETY: fstatat succeeded and filled `stat`.
        let mode = unsafe { stat.assume_init() }.st_mode;
        #[cfg(not(target_os = "linux"))]
        let mode = u32::from(mode);
        Ok(mode & 0o7777)
    }
}

/// Move the staged folder to `to`, failing if any entry exists there.
fn publish(from: &Path, to: &Path) -> io::Result<()> {
    #[cfg(test)]
    if hooks::apply(to) {
        return Err(io::ErrorKind::Unsupported.into());
    }
    let result = rename_exclusive(from, to);
    #[cfg(test)]
    if result.is_err() {
        hooks::swap_failed_stage(to, from);
    }
    result
}

/// True when the file system or kernel lacks an exclusive rename.
fn unsupported(error: &io::Error) -> bool {
    #[cfg(unix)]
    let codes = [libc::EINVAL, libc::ENOSYS, libc::ENOTSUP, libc::EOPNOTSUPP];
    #[cfg(windows)]
    let codes = {
        use windows_sys::Win32::Foundation::{
            ERROR_INVALID_FUNCTION, ERROR_INVALID_PARAMETER, ERROR_NOT_SUPPORTED,
        };
        [
            ERROR_INVALID_FUNCTION,
            ERROR_INVALID_PARAMETER,
            ERROR_NOT_SUPPORTED,
        ]
        .map(|c| c as i32)
    };
    #[cfg(not(any(unix, windows)))]
    let codes: [i32; 0] = [];
    error.kind() == io::ErrorKind::Unsupported
        || error
            .raw_os_error()
            .is_some_and(|code| codes.contains(&code))
}

#[cfg(any(target_os = "linux", target_vendor = "apple"))]
fn c_path(path: &Path) -> io::Result<std::ffi::CString> {
    use std::os::unix::ffi::OsStrExt;
    std::ffi::CString::new(path.as_os_str().as_bytes())
        .map_err(|_| io::ErrorKind::InvalidInput.into())
}

#[cfg(target_os = "linux")]
fn rename_exclusive(from: &Path, to: &Path) -> io::Result<()> {
    let (from, to) = (c_path(from)?, c_path(to)?);
    // SAFETY: Both paths are NUL-terminated and outlive the call.
    let status = unsafe {
        libc::renameat2(
            libc::AT_FDCWD,
            from.as_ptr(),
            libc::AT_FDCWD,
            to.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    };
    if status == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(target_vendor = "apple")]
fn rename_exclusive(from: &Path, to: &Path) -> io::Result<()> {
    let (from, to) = (c_path(from)?, c_path(to)?);
    // SAFETY: Both paths are NUL-terminated and outlive the call.
    let status = unsafe { libc::renamex_np(from.as_ptr(), to.as_ptr(), libc::RENAME_EXCL) };
    if status == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(windows)]
fn rename_exclusive(from: &Path, to: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::MoveFileExW;
    let wide = |path: &Path| -> Vec<u16> {
        path.as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    };
    let (from, to) = (wide(from), wide(to));
    // Flags 0 omit MOVEFILE_REPLACE_EXISTING, so an existing destination fails.
    // SAFETY: Both buffers are NUL-terminated UTF-16 and outlive the call.
    if unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), 0) } != 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(not(any(target_os = "linux", target_vendor = "apple", windows)))]
fn rename_exclusive(_from: &Path, _to: &Path) -> io::Result<()> {
    Err(io::ErrorKind::Unsupported.into())
}

#[cfg(test)]
pub(crate) mod hooks {
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    /// An event simulated at the publication step of one destination.
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(crate) enum Hook {
        /// Another process creates an empty folder at the destination.
        Occupy,
        /// The exclusive rename reports that it is not supported.
        Unsupported,
        /// Another process replaces the staging folder before the move.
        SwapStage,
        /// Restoring the published folder's permissions fails.
        ChmodFails,
        /// Another process replaces the staging folder after a failed move.
        SwapAfterFailure,
    }

    static HOOKS: Mutex<Vec<(PathBuf, Hook)>> = Mutex::new(Vec::new());

    /// Register `hook` for the destination `path`.
    pub(crate) fn add(path: &Path, hook: Hook) {
        HOOKS.lock().unwrap().push((path.to_owned(), hook));
    }

    fn registered(path: &Path) -> Vec<Hook> {
        let parent = |p: &Path| p.parent().and_then(|d| d.canonicalize().ok());
        HOOKS
            .lock()
            .unwrap()
            .iter()
            .filter(|(p, _)| p.file_name() == path.file_name() && parent(p) == parent(path))
            .map(|(_, hook)| *hook)
            .collect()
    }

    /// Apply the hooks for `path`; true when the exclusive rename should be unsupported.
    pub(super) fn apply(path: &Path) -> bool {
        let hooks = registered(path);
        if hooks.contains(&Hook::Occupy) {
            std::fs::create_dir(path).unwrap();
        }
        hooks.contains(&Hook::Unsupported)
    }

    /// Move the stage aside and put a different folder at its name.
    pub(super) fn swap_stage(path: &Path, stage: &Path) {
        if registered(path).contains(&Hook::SwapStage) {
            std::fs::rename(stage, stage.with_extension("moved")).unwrap();
            std::fs::create_dir(stage).unwrap();
        }
    }

    /// Replace the stage after a failed move when `SwapAfterFailure` is registered.
    pub(super) fn swap_failed_stage(path: &Path, stage: &Path) {
        if registered(path).contains(&Hook::SwapAfterFailure) {
            std::fs::rename(stage, stage.with_extension("moved")).unwrap();
            std::fs::create_dir(stage).unwrap();
        }
    }

    /// True when restoring the published folder's permissions should fail.
    #[cfg(unix)]
    pub(super) fn chmod_fails(path: &Path) -> bool {
        registered(path).contains(&Hook::ChmodFails)
    }
}
