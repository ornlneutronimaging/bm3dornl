use super::{ExportStatus, Outcome, Planes, Progress, Volume3D, encode_tiff, should_use_bigtiff};
use crate::data::FileId;
use ndarray::Axis;
use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::atomic::Ordering;

/// Advice ending the error for a slice name that an HDF5 input reserves.
pub(crate) const SLICE_ADVICE: &str = "Save a single TIFF or HDF5 file instead.";

pub(super) fn save(path: &Path, original: &Volume3D, planes: &Planes<'_>) -> Outcome {
    let (count, height, width) = planes.data.dim();
    if count == 0 || (original.sequence && original.inputs.len() != count) {
        return Err("Check the source slice count before saving.".into());
    }
    let parent = path.parent().ok_or("Missing output directory.")?;
    let mut builder = tempfile::Builder::new();
    #[cfg(unix)]
    builder.permissions(std::os::unix::fs::PermissionsExt::from_mode(0o777));
    let staging = builder
        .prefix("bm3dornl-")
        .tempdir_in(parent)
        .map_err(|e| format!("Cannot create the sequence folder. {e}"))?;
    #[cfg(unix)]
    let permissions = private_mode(staging.path())
        .map_err(|e| format!("Cannot prepare the sequence folder. {e}"))?;
    let digits = (count - 1).to_string().len().max(6);
    let big = should_use_bigtiff((1, height, width));
    planes.write(|index, page| {
        let target = if original.sequence {
            staging.path().join(
                original.inputs[index]
                    .file_name()
                    .ok_or("Missing slice name.")?,
            )
        } else {
            staging.path().join(format!("slice_{index:0digits$}.tif"))
        };
        original.targets.check(&target).map_err(|_| {
            format!(
                "The input refers to a file named {}, which this sequence needs for a slice. {SLICE_ADVICE}",
                target.file_name().unwrap_or_default().to_string_lossy()
            )
        })?;
        let file =
            File::create_new(&target).map_err(|e| format!("Cannot create slice {index}. {e}"))?;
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
    let publish = || -> std::io::Result<()> {
        #[cfg(unix)]
        std::fs::set_permissions(&saved, permissions)?;
        publish(&saved, path)
    };
    match publish() {
        Ok(()) => Ok(ExportStatus::Saved(path.to_owned())),
        Err(error) if !saved.symlink_metadata().is_ok_and(|meta| meta.is_dir()) => Err(format!(
            "Cannot publish the sequence or find its staging folder. {error}\nRequested path: {}\nStaging folder: {}",
            path.display(),
            saved.display()
        )),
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

#[cfg(unix)]
fn private_mode(path: &Path) -> std::io::Result<std::fs::Permissions> {
    use std::os::unix::fs::PermissionsExt;
    let permissions = path.metadata()?.permissions();
    let setgid = permissions.mode() & 0o2000;
    // Preserve setgid so slices inherit the shared directory's group.
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700 | setgid))?;
    // The kernel clears setgid on chmod by a user outside the folder's group.
    if path.metadata()?.permissions().mode() & 0o2000 != setgid {
        return Err(std::io::Error::other(
            "The folder's group cannot be kept. Save in a folder whose group you belong to.",
        ));
    }
    Ok(permissions)
}

/// Move the staged folder to `to`, failing if any entry exists there.
fn publish(from: &Path, to: &Path) -> io::Result<()> {
    #[cfg(test)]
    let simulated = hooks::apply(to);
    #[cfg(not(test))]
    let simulated = false;
    let result = if simulated {
        Err(io::ErrorKind::Unsupported.into())
    } else {
        rename_exclusive(from, to)
    };
    match result {
        Err(error) if unsupported(&error) => {
            // Owner write lets the stage be removed after the copy.
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = from.metadata()?.permissions().mode() & 0o7777;
                std::fs::set_permissions(from, std::fs::Permissions::from_mode(mode | 0o700))?;
            }
            copy_exclusive(from, to)
        }
        result => result,
    }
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

/// Create `to` and copy each slice with exclusive creation, then remove `from`.
///
/// On failure nothing at `to` is removed, and `from` keeps the complete export.
fn copy_exclusive(from: &Path, to: &Path) -> io::Result<()> {
    std::fs::create_dir(to)?;
    let copy = || -> io::Result<()> {
        #[cfg(unix)]
        let mode = private_mode(to)?;
        let mut written = Vec::new();
        for entry in std::fs::read_dir(from)? {
            let entry = entry?;
            let target = to.join(entry.file_name());
            let mut output = File::create_new(&target)?;
            io::copy(&mut File::open(entry.path())?, &mut output)?;
            output.sync_all()?;
            written.push((target, FileId::read(&output)?));
            #[cfg(test)]
            hooks::interfere(from, to, &written);
        }
        // Another program can replace a slice after it is written.
        for (target, id) in &written {
            if FileId::read(&File::open(target)?)? != *id {
                return Err(io::Error::other(format!(
                    "{} changed during publication.",
                    target.display()
                )));
            }
        }
        #[cfg(unix)]
        std::fs::set_permissions(to, mode)?;
        Ok(())
    };
    copy().map_err(|error| {
        io::Error::new(
            error.kind(),
            format!("{error}\n{} may hold a partial copy.", to.display()),
        )
    })?;
    // The export is complete at `to`; a leftover staging folder holds only copies.
    let _ = std::fs::remove_dir_all(from);
    Ok(())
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
        /// Another program replaces the first copied slice.
        Replace,
        /// Another program replaces the first copied slice and takes the other names.
        Collide,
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

    /// Apply `Replace` or `Collide` once the first slice is copied to `to`.
    pub(super) fn interfere(from: &Path, to: &Path, written: &[(PathBuf, super::FileId)]) {
        let hooks = registered(to);
        let [(first, _)] = written else { return };
        if hooks.contains(&Hook::Replace) || hooks.contains(&Hook::Collide) {
            std::fs::remove_file(first).unwrap();
            std::fs::write(first, b"foreign").unwrap();
        }
        if hooks.contains(&Hook::Collide) {
            for entry in std::fs::read_dir(from).unwrap() {
                let target = to.join(entry.unwrap().file_name());
                if &target != first {
                    std::fs::write(target, b"foreign").unwrap();
                }
            }
        }
    }
}
