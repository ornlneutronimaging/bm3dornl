use std::{ffi::OsString, path::PathBuf};

#[derive(Debug)]
pub(super) struct Args {
    pub settings: PathBuf,
    pub output: PathBuf,
    pub inputs: Vec<PathBuf>,
    pub dataset: Option<String>,
    pub use_region: bool,
    pub dry_run: bool,
}

impl Args {
    pub fn parse(mut args: impl Iterator<Item = OsString>) -> Result<Self, String> {
        let mut inputs = vec![];
        let mut settings = None;
        let mut output = None;
        let mut dataset = None;
        let mut use_region = false;
        let mut dry_run = false;
        while let Some(arg) = args.next() {
            let mut value = || {
                args.next()
                    .filter(|s| !s.is_empty() && !s.to_string_lossy().starts_with('-'))
                    .ok_or_else(|| format!("{} needs a value", arg.to_string_lossy()))
            };
            match arg.to_str() {
                Some("--batch") if settings.is_none() => settings = Some(PathBuf::from(value()?)),
                Some("--output") if output.is_none() => output = Some(PathBuf::from(value()?)),
                Some("-d" | "--dataset") if dataset.is_none() => {
                    dataset = Some(
                        value()?
                            .into_string()
                            .map_err(|_| "--dataset needs a UTF-8 dataset name")?,
                    )
                }
                Some("--use-region") => use_region = true,
                Some("--dry-run") => dry_run = true,
                Some("--") => {
                    inputs.extend(args.map(PathBuf::from));
                    break;
                }
                Some(s) if s.starts_with('-') => {
                    return Err(format!("Unknown or repeated batch option {s}"));
                }
                _ => inputs.push(PathBuf::from(arg)),
            }
        }
        if inputs.is_empty() {
            return Err("Batch needs at least one input.".into());
        }
        Ok(Self {
            settings: settings.ok_or("Missing --batch settings.toml")?,
            output: output.ok_or("Missing --output DIR")?,
            inputs,
            dataset,
            use_region,
            dry_run,
        })
    }
}

#[cfg(windows)]
pub(super) fn attach() {
    use windows_sys::Win32::{
        Foundation::INVALID_HANDLE_VALUE,
        System::Console::{
            ATTACH_PARENT_PROCESS, AttachConsole, GetStdHandle, STD_ERROR_HANDLE,
            STD_OUTPUT_HANDLE, SetStdHandle,
        },
    };
    // Attaching can replace a pipe or file supplied by the parent.
    // SAFETY: The standard handles are borrowed for the duration of startup.
    unsafe {
        let streams = [STD_OUTPUT_HANDLE, STD_ERROR_HANDLE].map(|id| (id, GetStdHandle(id)));
        if AttachConsole(ATTACH_PARENT_PROCESS) != 0 {
            for (id, handle) in streams {
                if !handle.is_null() && handle != INVALID_HANDLE_VALUE {
                    SetStdHandle(id, handle);
                }
            }
        }
    }
}
