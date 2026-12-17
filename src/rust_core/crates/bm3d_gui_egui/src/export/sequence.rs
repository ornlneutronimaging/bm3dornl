use super::{ExportStatus, Outcome, Planes, Progress, Volume3D, encode_tiff, should_use_bigtiff};
use ndarray::Axis;
use std::fs::File;
use std::path::Path;
use std::sync::atomic::Ordering;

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
        original.targets.check(&target)?;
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
        match path.symlink_metadata() {
            Ok(_) => return Err(std::io::ErrorKind::AlreadyExists.into()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Err(e) => return Err(e),
        }
        std::fs::rename(&saved, path)
    };
    match publish() {
        Ok(()) => Ok(ExportStatus::Saved(path.to_owned())),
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
    // Preserve setgid so slices inherit the shared directory's group.
    std::fs::set_permissions(
        path,
        std::fs::Permissions::from_mode(0o700 | (permissions.mode() & 0o2000)),
    )?;
    Ok(permissions)
}
