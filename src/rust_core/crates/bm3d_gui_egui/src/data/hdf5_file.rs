use hdf5_metno::{File, Result};
use std::path::Path;

/// Open an HDF5 file for reading without passing it to child processes.
pub(crate) fn open_hdf5(path: &Path) -> Result<File> {
    let file = File::open(path)?;
    #[cfg(unix)]
    close_on_exec(&file);
    Ok(file)
}

/// Create or truncate an HDF5 file without passing it to child processes.
pub(crate) fn create_hdf5(path: &Path) -> Result<File> {
    let file = File::create(path)?;
    #[cfg(unix)]
    close_on_exec(&file);
    Ok(file)
}

// A child that inherits the descriptor holds the HDF5 file lock until it exits.
#[cfg(unix)]
fn close_on_exec(file: &File) {
    use hdf5_metno_sys::{h5f::H5Fget_vfd_handle, h5fd::H5FD_SEC2, h5p};
    let Ok(access) = file.access_plist() else {
        return;
    };
    let mut handle = std::ptr::null_mut();
    // SAFETY: Both identifiers are open, and the sec2 driver returns a pointer to its descriptor.
    hdf5_metno::sync::sync(|| unsafe {
        if h5p::H5Pget_driver(access.id()) == *H5FD_SEC2
            && H5Fget_vfd_handle(file.id(), h5p::H5P_DEFAULT, &mut handle) >= 0
            && !handle.is_null()
        {
            libc::fcntl(
                *handle.cast::<libc::c_int>(),
                libc::F_SETFD,
                libc::FD_CLOEXEC,
            );
        }
    });
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn a_running_child_does_not_lock_a_closed_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("scan.h5");
        for open in [create_hdf5, open_hdf5] {
            let file = open(&path).unwrap();
            let mut child = Command::new("sleep").arg("60").spawn().unwrap();
            drop(file);
            let reopened = File::open_rw(&path);
            let running = child.try_wait();
            let _ = child.kill();
            let _ = child.wait();
            assert!(matches!(running, Ok(None)), "{running:?}");
            reopened.unwrap();
        }
    }
}
