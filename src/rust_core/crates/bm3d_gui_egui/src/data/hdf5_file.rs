use hdf5_metno::{File, Result};
use std::path::Path;

/// Open an HDF5 file for reading.
///
/// On Unix with the sec2 driver, it tries to keep child processes from inheriting the file.
pub(crate) fn open_hdf5(path: &Path) -> Result<File> {
    let file = File::open(path)?;
    #[cfg(unix)]
    close_on_exec(&file);
    Ok(file)
}

/// Create or truncate an HDF5 file.
///
/// On Unix with the sec2 driver, it tries to keep child processes from inheriting the file.
pub(crate) fn create_hdf5(path: &Path) -> Result<File> {
    let file = File::create(path)?;
    #[cfg(unix)]
    close_on_exec(&file);
    Ok(file)
}

// An inherited descriptor can keep the file locked after the parent closes its copy.
#[cfg(unix)]
fn close_on_exec(file: &File) {
    use hdf5_metno_sys::{h5f::H5Fget_vfd_handle, h5p};
    let sec2 = hdf5_metno::plist::FileAccess::build().sec2().finish();
    let (Ok(access), Ok(sec2)) = (file.access_plist(), sec2) else {
        return;
    };
    let mut handle = std::ptr::null_mut();
    // SAFETY: All identifiers are open, and the sec2 driver returns a pointer to its descriptor.
    hdf5_metno::sync::sync(|| unsafe {
        let driver = h5p::H5Pget_driver(access.id());
        if driver < 0
            || driver != h5p::H5Pget_driver(sec2.id())
            || H5Fget_vfd_handle(file.id(), h5p::H5P_DEFAULT, &mut handle) < 0
            || handle.is_null()
        {
            return;
        }
        let descriptor = *handle.cast::<libc::c_int>();
        let flags = libc::fcntl(descriptor, libc::F_GETFD);
        if flags >= 0 {
            libc::fcntl(descriptor, libc::F_SETFD, flags | libc::FD_CLOEXEC);
        }
    });
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::process::{Child, Command};

    struct Running(Child);

    impl Drop for Running {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    #[test]
    fn a_running_child_does_not_lock_a_closed_file() {
        let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("scan.h5");
        for open in [create_hdf5, open_hdf5] {
            let file = open(&path).unwrap();
            let mut child = Running(Command::new("sleep").arg("60").spawn().unwrap());
            drop(file);
            File::open_rw(&path).unwrap();
            assert!(child.0.try_wait().unwrap().is_none());
        }
    }
}
