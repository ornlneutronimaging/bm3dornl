use std::{fs::File, io};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FileId(u64, u64, Option<std::time::SystemTime>);

impl FileId {
    #[cfg(unix)]
    pub fn read(file: &File) -> io::Result<Self> {
        use std::os::unix::fs::MetadataExt;
        let meta = file.metadata()?;
        Ok(Self(meta.dev(), meta.ino(), meta.created().ok()))
    }

    #[cfg(windows)]
    pub fn read(file: &File) -> io::Result<Self> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Storage::FileSystem::{
            BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle,
        };
        let mut info = BY_HANDLE_FILE_INFORMATION::default();
        // SAFETY: The borrowed file remains open and the output buffer is writable.
        if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) } == 0 {
            return Err(io::Error::last_os_error());
        }
        let index = (u64::from(info.nFileIndexHigh) << 32) | u64::from(info.nFileIndexLow);
        Ok(Self(
            u64::from(info.dwVolumeSerialNumber),
            index,
            file.metadata()?.created().ok(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn newer_birth_time_distinguishes_reused_file_numbers() {
        let time = std::time::SystemTime::UNIX_EPOCH;
        let old = FileId(1, 42, Some(time));
        let new = FileId(1, 42, Some(time + std::time::Duration::from_secs(1)));
        assert_ne!(new, old);
    }
}
