macro_rules! progress {
    ($($arg:tt)*) => {{
        use std::io::Write;
        let _ = writeln!(std::io::stdout(), $($arg)*);
    }};
}

macro_rules! diagnostic {
    ($($arg:tt)*) => {{
        use std::io::Write;
        let _ = writeln!(std::io::stderr(), $($arg)*);
    }};
}

mod args;
mod plan;

use crate::{
    data::Volume3D,
    export::{ExportJob, ExportStatus},
    processing::ProcessingState,
    region::filter::Run,
    settings::Settings,
    ui::Bm3dParameters,
};
use args::Args;
use plan::Plan;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

fn pause() {
    std::thread::sleep(std::time::Duration::from_millis(15));
}
fn stop(cancel: &AtomicBool) -> Result<(), String> {
    if cancel.load(Ordering::Relaxed) {
        Err("Interrupted".into())
    } else {
        Ok(())
    }
}

pub fn main(args: impl Iterator<Item = std::ffi::OsString>) -> i32 {
    #[cfg(windows)]
    args::attach();
    let args = Args::parse(args).unwrap_or_else(|e| crate::usage_error(&e));
    let cancel = Arc::new(AtomicBool::new(false));
    let signal = cancel.clone();
    if let Err(error) = ctrlc::set_handler(move || signal.store(true, Ordering::Relaxed)) {
        diagnostic!("Cannot install Ctrl-C handler: {error}");
        return 1;
    }
    execute(&args, &cancel)
}

fn execute(args: &Args, cancel: &AtomicBool) -> i32 {
    let result = run(args, cancel);
    if let Err(e) = &result {
        diagnostic!("{e}");
    }
    if cancel.load(Ordering::Relaxed) {
        130
    } else if matches!(result, Ok(0)) {
        0
    } else {
        1
    }
}

fn run(args: &Args, cancel: &AtomicBool) -> Result<usize, String> {
    let settings = Settings::read(&args.settings)?;
    let params = settings.parameters();
    let plans = plan::preflight(args, &settings, cancel)?;
    if args.dry_run {
        progress!(
            "Dry run: {} inputs checked. No files written. Output write access was not checked.",
            plans.len()
        );
        return Ok(0);
    }
    stop(cancel)?;
    std::fs::create_dir_all(&args.output)
        .map_err(|e| format!("Cannot create {}: {e}", args.output.display()))?;
    tempfile::Builder::new()
        .prefix("bm3dornl-")
        .tempfile_in(&args.output)
        .and_then(|mut file| {
            use std::io::Write;
            file.write_all(&[0])?;
            file.close()
        })
        .map_err(|e| format!("Cannot write in {}. {e}", args.output.display()))?;
    let mut saved = 0;
    let mut failed = 0;
    for (i, plan) in plans.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        progress!(
            "[{}/{}] {} {}",
            i + 1,
            plans.len(),
            params.method_label(),
            plan.input.display()
        );
        match process(plan, &settings, &params, args.use_region, cancel) {
            Ok(()) => {
                saved += 1;
                progress!("Saved {}", plan.output.display());
            }
            Err(e) => {
                diagnostic!("{}: {e}", plan.input.display());
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                failed += 1;
            }
        }
    }
    progress!(
        "Summary: {saved} saved, {failed} failed, {} unfinished.",
        plans.len() - saved - failed
    );
    Ok(failed)
}

fn process(
    plan: &Plan,
    s: &Settings,
    p: &Bm3dParameters,
    use_region: bool,
    cancel: &AtomicBool,
) -> Result<(), String> {
    let request = plan.request()?;
    let source = plan.load(s, use_region, cancel)?;
    let selected = if use_region { s.region } else { None };
    let (original, result) = filter(&source, p, selected, cancel)?;
    if let Some(reason) = result
        .run_info
        .as_ref()
        .and_then(|i| i["rounding_fallback"].as_str())
    {
        progress!("Rounded integer data not applied: {reason}");
    }
    if let Some(note) = crate::unchanged_slices_note(&result) {
        progress!("{note}");
    }
    stop(cancel)?;
    progress!("Writing {}", plan.output.display());
    let export = ExportJob::start(request, original, Some(result));
    loop {
        if cancel.load(Ordering::Relaxed) {
            export.cancel();
        }
        if let Some(outcome) = export.poll() {
            return match outcome? {
                ExportStatus::Saved(_) => Ok(()),
                ExportStatus::Cancelled => Err("Export cancelled.".into()),
                ExportStatus::Conflict { requested, saved } => Err(format!(
                    "Destination {} changed. Export kept at {}.",
                    requested.display(),
                    saved.display()
                )),
                ExportStatus::Retained { saved, error } => Err(format!(
                    "Publication failed: {error}. Export kept at {}.",
                    saved.display()
                )),
                ExportStatus::PermissionsNotSet { path, error } => Err(format!(
                    "Saved to {}, but its permissions could not be set, so only you can open it. {error}",
                    path.display()
                )),
            };
        }
        pause();
    }
}

fn filter(
    input: &Volume3D,
    p: &Bm3dParameters,
    region: Option<crate::data::Bounds>,
    cancel: &AtomicBool,
) -> Result<(Volume3D, Volume3D), String> {
    stop(cancel)?;
    let mut job = Run::start(
        input,
        region.unwrap_or(crate::data::Bounds {
            start: [0; 3],
            end: input.original_shape(),
        }),
        p,
    )?;
    let mut last = std::time::Instant::now();
    loop {
        if cancel.load(Ordering::Relaxed) {
            job.manager.request_cancel();
        }
        if let Some((original, filtered)) = job.poll(input)? {
            return Ok((original, filtered));
        }
        if *job.manager.state() == ProcessingState::Cancelled {
            return Err("Filtering cancelled.".into());
        }
        if last.elapsed().as_secs() >= 1 {
            match *job.manager.state() {
                ProcessingState::Processing {
                    current_slice,
                    total_slices,
                } => progress!("Filtered {current_slice} of {total_slices} slices"),
                ProcessingState::Volume { done, total: 0 } => {
                    progress!("{}", job.scan_label(done, input.original_shape()[0]))
                }
                ProcessingState::Volume { done, total } => {
                    progress!("Filtered {done} of {total} reference cubes")
                }
                _ => (),
            }
            last = std::time::Instant::now();
        }
        pause();
    }
}

#[cfg(test)]
mod tests;
