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
    builder.permissions(std::os::unix::fs::PermissionsExt::from_mode(0o700));
    let staging = builder
        .prefix(".bm3dornl-")
        .tempdir_in(parent)
        .map_err(|e| format!("Cannot create the sequence folder. {e}"))?;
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
    publish(staging.path(), path)
        .map_err(|e| format!("Cannot publish the sequence. Choose a new folder name. {e}"))?;
    let _ = staging.keep();
    Ok(ExportStatus::Saved(path.to_owned()))
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn publish(from: &Path, to: &Path) -> std::io::Result<()> {
    use rustix::fs::{CWD, RenameFlags, renameat_with};
    Ok(renameat_with(CWD, from, CWD, to, RenameFlags::NOREPLACE)?)
}

#[cfg(windows)]
fn publish(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::rename(from, to)
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn publish(_: &Path, _: &Path) -> std::io::Result<()> {
    Err(std::io::ErrorKind::Unsupported.into())
}
