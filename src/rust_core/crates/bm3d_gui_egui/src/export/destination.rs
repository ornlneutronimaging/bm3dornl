use super::{ExportStatus, Outcome, Planes, SaveDataType, SaveFormat};
use same_file::Handle;
use std::fs::{self, Permissions};
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use tempfile::{Builder, NamedTempFile, TempPath};

/// Request to save a volume at the selected destination.
pub struct SaveRequest {
    pub(super) path: PathBuf,
    replace: Option<Handle>,
    pub(super) data_type: SaveDataType,
    pub(super) format: SaveFormat,
    pub(super) hdf5_dataset_path: String,
}

pub(super) struct Staging {
    file: NamedTempFile,
    permissions: Permissions,
}

impl Staging {
    fn new(path: &Path, extension: &str) -> Result<Self, String> {
        let dir = path.parent().ok_or("Missing output directory.")?;
        let mut builder = Builder::new();
        #[cfg(unix)]
        builder.permissions(std::os::unix::fs::PermissionsExt::from_mode(0o666));
        let file = builder
            .prefix("bm3dornl-")
            .suffix(&format!(".{extension}"))
            .tempfile_in(dir)
            .map_err(|e| e.to_string())?;
        let permissions = file
            .as_file()
            .metadata()
            .map_err(|e| e.to_string())?
            .permissions();
        // Encoders reopen the file, even if the umask removed owner write access.
        #[cfg(unix)]
        file.as_file()
            .set_permissions(std::os::unix::fs::PermissionsExt::from_mode(0o600))
            .map_err(|e| e.to_string())?;
        Ok(Staging { file, permissions })
    }

    pub(super) fn path(&self) -> &Path {
        self.file.path()
    }

    fn finish(self, selected: Option<&Handle>) -> io::Result<TempPath> {
        let permissions = if let Some(selected) = selected {
            let metadata = selected.as_file().metadata()?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::{MetadataExt, fchown};
                if self.file.as_file().metadata()?.gid() != metadata.gid() {
                    fchown(self.file.as_file(), None, Some(metadata.gid()))?;
                }
            }
            metadata.permissions()
        } else {
            self.permissions
        };
        self.file.as_file().set_permissions(permissions)?;
        Ok(self.file.into_temp_path())
    }
}

impl SaveRequest {
    pub fn new(
        path: PathBuf,
        data_type: SaveDataType,
        format: SaveFormat,
        hdf5_dataset_path: String,
    ) -> Result<Self, String> {
        let replace = match path.symlink_metadata() {
            Ok(_) if format == SaveFormat::Sequence => {
                return Err("Choose a new folder name. TIFF sequences cannot replace existing folders or files.".into());
            }
            Err(error) if error.kind() == ErrorKind::NotFound => None,
            Err(error) => return Err(format!("Cannot inspect the export destination. {error}")),
            Ok(meta) if meta.is_symlink() => {
                return Err("The export destination is a symbolic link.".into());
            }
            Ok(meta) if !meta.is_file() => {
                return Err("The export destination is not a regular file.".into());
            }
            Ok(_) => Some(
                file_identity(&path)
                    .map_err(|e| format!("Cannot verify the selected file. {e}"))?,
            ),
        };
        Ok(Self {
            path,
            replace,
            data_type,
            format,
            hdf5_dataset_path,
        })
    }

    pub fn create_new(
        path: PathBuf,
        data_type: SaveDataType,
        format: SaveFormat,
        dataset: String,
    ) -> Result<Self, String> {
        let request = Self::new(path, data_type, format, dataset)?;
        if request.replace.is_some() {
            return Err(format!("Output {} already exists.", request.path.display()));
        }
        Ok(request)
    }

    pub(super) fn protect_inputs(&self, original: &crate::data::Volume3D) -> Result<(), String> {
        protect_destination(&self.path, self.replace.as_ref(), original)
    }

    pub(super) fn stage(&self) -> Result<Staging, String> {
        Staging::new(&self.path, self.format.extension())
    }

    pub(super) fn publish(self, staging: Staging, planes: &Planes<'_>) -> Outcome {
        if planes.progress.done.load(Ordering::Relaxed) != planes.data.dim().0 {
            return Ok(ExportStatus::Cancelled);
        }
        let mut staging = staging;
        let saved = staging.path().to_owned();
        // Permission restoration can fail before the first rename.
        staging.file.disable_cleanup(true);
        Ok(self
            .publish_complete(staging)
            .unwrap_or_else(|error| ExportStatus::Retained { saved, error }))
    }

    fn publish_complete(self, staging: Staging) -> Outcome {
        let staging = staging
            .finish(self.replace.as_ref())
            .map_err(|e| format!("Could not preserve file permissions or group. {e}"))?;
        if let Some(selected) = &self.replace {
            if !matches_file(&self.path, selected) {
                return conflict(self.path, staging);
            }
            return replace(self.path, selected, staging);
        }
        publish_new(self.path, staging)
    }
}

fn protect_destination(
    path: &Path,
    selected: Option<&Handle>,
    original: &crate::data::Volume3D,
) -> Result<(), String> {
    if original.source_access == crate::data::SourceAccess::NoSave {
        return Err(crate::data::UNKNOWN_SOURCES.into());
    }
    original.targets.check(path)?;
    if let Some(selected) = selected {
        if original.source_access == crate::data::SourceAccess::NewOnly {
            return Err("Cannot identify every HDF5 source. Choose a new output file.".into());
        }
        let id = crate::data::FileId::read(selected.as_file())
            .map_err(|e| format!("Cannot verify destination. {e}"))?;
        if original.input_ids.contains(&id) {
            return Err("Cannot overwrite an input. Choose a new destination.".into());
        }
    }
    for input in original.inputs.iter() {
        if input == path || (original.sequence && input.parent() == Some(path)) {
            return Err("Choose a destination separate from the input.".into());
        }
        if let Some(selected) = selected {
            match file_identity(input) {
                Ok(current) if current == *selected => {
                    return Err(
                        "Cannot overwrite a current input. Choose a new destination.".into(),
                    );
                }
                Err(e) if e.kind() != ErrorKind::NotFound => {
                    return Err(format!("Cannot verify input {}. {e}", input.display()));
                }
                _ => (),
            }
        }
    }
    Ok(())
}

pub(crate) struct SettingsTarget<'a> {
    path: &'a Path,
    selected: Option<Handle>,
}
impl<'a> SettingsTarget<'a> {
    pub fn select(
        path: &'a Path,
        original: Option<&crate::data::Volume3D>,
    ) -> Result<Self, String> {
        let selected = match path.symlink_metadata() {
            Ok(m) if !m.is_file() => return Err("Select a regular settings file.".into()),
            Ok(_) => Some(file_identity(path).map_err(|e| e.to_string())?),
            Err(e) if e.kind() == ErrorKind::NotFound => None,
            Err(e) => return Err(e.to_string()),
        };
        if let Some(input) = original {
            protect_destination(path, selected.as_ref(), input)?;
        }
        Ok(Self { path, selected })
    }

    pub fn write(self, text: &str) -> Result<(), String> {
        use std::io::Write;
        let Self { path, selected } = self;
        let mut staging = Staging::new(path, "toml")?;
        staging
            .file
            .write_all(text.as_bytes())
            .map_err(|e| e.to_string())?;
        let staging = staging
            .finish(selected.as_ref())
            .map_err(|e| format!("Cannot set settings permissions or group. {e}"))?;
        let status = if let Some(handle) = selected {
            if matches_file(path, &handle) {
                replace(path.to_owned(), &handle, staging)
            } else {
                conflict(path.to_owned(), staging)
            }
        } else {
            publish_new(path.to_owned(), staging)
        }?;
        match status {
            ExportStatus::Saved(_) => Ok(()),
            ExportStatus::Conflict { saved, .. } => Err(format!(
                "Settings destination changed. Settings kept at {}.",
                saved.display()
            )),
            _ => unreachable!(),
        }
    }
}

fn file_identity(path: &Path) -> io::Result<Handle> {
    match Handle::from_path(path) {
        Err(error) if error.kind() == ErrorKind::PermissionDenied => {
            let file = fs::OpenOptions::new()
                .write(true)
                .truncate(false)
                .open(path)?;
            Handle::from_file(file)
        }
        result => result,
    }
}

fn matches_file(path: &Path, selected: &Handle) -> bool {
    path.symlink_metadata().is_ok_and(|m| m.is_file())
        && file_identity(path).is_ok_and(|file| file == *selected)
}

fn conflict(requested: PathBuf, staging: TempPath) -> Outcome {
    let saved = staging.keep().map_err(|e| e.to_string())?;
    Ok(ExportStatus::Conflict { requested, saved })
}

fn publish_new(path: PathBuf, staging: TempPath) -> Outcome {
    match staging.persist_noclobber(&path) {
        Ok(()) => Ok(ExportStatus::Saved(path)),
        Err(error) if error.error.kind() == ErrorKind::AlreadyExists => conflict(path, error.path),
        Err(error) => Err(error.to_string()),
    }
}

// Verify the displaced file itself. A path check alone cannot authorize a later rename.
fn replace(path: PathBuf, selected: &Handle, staging: TempPath) -> Outcome {
    let dir = path.parent().ok_or("Missing output directory.")?;
    let mut builder = Builder::new();
    #[cfg(unix)]
    builder.permissions(std::os::unix::fs::PermissionsExt::from_mode(0o700));
    let mut backup = builder
        .prefix("bm3dornl-backup-")
        .tempdir_in(dir)
        .map_err(|e| e.to_string())?;
    #[cfg(unix)]
    fs::set_permissions(
        backup.path(),
        std::os::unix::fs::PermissionsExt::from_mode(0o700),
    )
    .map_err(|e| e.to_string())?;
    let old = backup.path().join("original");
    if let Err(error) = fs::rename(&path, &old) {
        if error.kind() == ErrorKind::NotFound {
            return conflict(path, staging);
        }
        return Err(error.to_string());
    }
    // A failed restore must leave the displaced file recoverable.
    backup.disable_cleanup(true);
    let status = if matches_file(&old, selected) {
        publish_new(path.clone(), staging)
    } else {
        conflict(path.clone(), staging)
    };
    if !matches!(status, Ok(ExportStatus::Saved(_))) {
        let mut displaced = TempPath::from_path(old.clone());
        displaced.disable_cleanup(true);
        if let Err(error) = displaced.persist_noclobber(&path) {
            let export = match status {
                Ok(ExportStatus::Conflict { saved, .. }) => {
                    format!("Export saved at {}", saved.display())
                }
                Err(message) => message,
                _ => unreachable!(),
            };
            return Err(format!(
                "Could not restore {}. Original kept at {}. {export}. {error}",
                path.display(),
                old.display()
            ));
        }
    }
    backup.disable_cleanup(false);
    status
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restores_a_file_swapped_between_identity_check_and_rename() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("volume.tiff");
        fs::write(&path, b"selected").unwrap();
        let selected = Handle::from_path(&path).unwrap();
        let staging = NamedTempFile::new_in(dir.path()).unwrap().into_temp_path();
        fs::write(&staging, b"export").unwrap();
        assert!(matches_file(&path, &selected));
        fs::rename(&path, dir.path().join("moved")).unwrap();
        fs::write(&path, b"replacement").unwrap();
        let ExportStatus::Conflict { saved, .. } =
            replace(path.clone(), &selected, staging).unwrap()
        else {
            panic!("Expected a destination conflict");
        };
        assert_eq!(fs::read(path).unwrap(), b"replacement");
        assert_eq!(fs::read(saved).unwrap(), b"export");
        assert_eq!(dir.path().read_dir().unwrap().count(), 3);
    }
}
