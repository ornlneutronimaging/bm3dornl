use super::{ExportStatus, Outcome, Planes, SaveDataType, SaveFormat};
use std::fs::Permissions;
use std::io::ErrorKind;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use tempfile::{Builder, TempPath};

/// Request to save a volume at the selected destination.
pub struct SaveRequest {
    path: PathBuf,
    replace: Option<Permissions>,
    pub(super) data_type: SaveDataType,
    pub(super) format: SaveFormat,
    pub(super) hdf5_dataset_path: String,
}

impl SaveRequest {
    pub fn new(
        path: PathBuf,
        data_type: SaveDataType,
        format: SaveFormat,
        hdf5_dataset_path: String,
    ) -> Self {
        // Only a file already present at selection can have overwrite consent.
        let replace = path
            .symlink_metadata()
            .ok()
            .filter(|m| m.is_file())
            .map(|m| m.permissions());
        Self {
            path,
            replace,
            data_type,
            format,
            hdf5_dataset_path,
        }
    }

    pub(super) fn stage(&self) -> Result<TempPath, String> {
        let dir = self.path.parent().ok_or("Missing output directory.")?;
        let mut builder = Builder::new();
        #[cfg(unix)]
        if self.replace.is_none() {
            use std::os::unix::fs::PermissionsExt;
            builder.permissions(Permissions::from_mode(0o666));
        }
        builder
            .prefix("bm3dornl-")
            .suffix(&format!(".{}", self.format.extension()))
            .tempfile_in(dir)
            .map(|file| file.into_temp_path())
            .map_err(|e| e.to_string())
    }

    pub(super) fn publish(self, staging: TempPath, planes: &Planes<'_>) -> Outcome {
        if planes.progress.done.load(Ordering::Relaxed) != planes.data.dim().0 {
            return Ok(ExportStatus::Cancelled);
        }
        if let Some(permissions) = self.replace {
            std::fs::set_permissions(&staging, permissions).map_err(|e| e.to_string())?;
            staging.persist(&self.path).map_err(|e| e.to_string())?;
        } else if let Err(error) = staging.persist_noclobber(&self.path) {
            if error.error.kind() != ErrorKind::AlreadyExists {
                return Err(error.to_string());
            }
            let saved = error.path.keep().map_err(|e| e.to_string())?;
            return Ok(ExportStatus::Conflict {
                requested: self.path,
                saved,
            });
        }
        Ok(ExportStatus::Saved(self.path))
    }
}
