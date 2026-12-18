use super::{Args, Settings, stop};
use crate::{
    data::{
        FileId, LoadingJob, SourceAccess, TargetNames, Volume3D, build_hdf5_tree, find_3d_datasets,
    },
    export::{SaveDataType, SaveFormat, SaveRequest},
};
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
};

pub(super) struct Plan {
    pub input: PathBuf,
    pub output: PathBuf,
    pub shape: [usize; 3],
    sources: Arc<[PathBuf]>,
    identities: Arc<[FileId]>,
    targets: Arc<TargetNames>,
    source_access: SourceAccess,
    dataset: Option<String>,
    format: SaveFormat,
}

impl Plan {
    fn new(path: &Path, args: &Args) -> Result<Self, String> {
        let mut dataset = None;
        let (format, stem, suffix) = if path.is_dir() {
            if args.output.exists()
                && same_file::is_same_file(path, &args.output).map_err(|e| e.to_string())?
            {
                return Err("Output must be separate from the input sequence folder.".into());
            }
            (SaveFormat::Sequence, path.file_name(), "_processed")
        } else if crate::is_tiff(path) {
            (SaveFormat::Tiff, path.file_stem(), "_processed.tiff")
        } else if path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
            ["h5", "hdf5", "nxs"]
                .iter()
                .any(|s| e.eq_ignore_ascii_case(s))
        }) {
            dataset = Some(if let Some(name) = &args.dataset {
                name.clone()
            } else {
                let entries = build_hdf5_tree(path).map_err(|e| e.to_string())?;
                let mut names = find_3d_datasets(&entries);
                if names.len() != 1 {
                    return Err(format!(
                        "Found {} 3D datasets. Specify --dataset /name.",
                        names.len()
                    ));
                }
                names.remove(0)
            });
            (SaveFormat::Hdf5, path.file_stem(), "_processed.h5")
        } else {
            return Err("Expected a TIFF stack, sequence folder or HDF5 file.".into());
        };
        let mut name = stem.ok_or("Missing input name.")?.to_owned();
        name.push(suffix);
        Ok(Self {
            input: path.to_owned(),
            output: args.output.join(name),
            shape: [0; 3],
            sources: Arc::default(),
            identities: Arc::default(),
            targets: Arc::default(),
            source_access: SourceAccess::Known,
            format,
            dataset,
        })
    }

    pub fn request(&self) -> Result<SaveRequest, String> {
        SaveRequest::create_new(
            self.output.clone(),
            SaveDataType::Processed,
            self.format,
            "/data".into(),
        )
    }

    pub fn load(
        &self,
        settings: &Settings,
        use_region: bool,
        cancel: &AtomicBool,
    ) -> Result<Volume3D, String> {
        let mut job = if let Some(dataset) = &self.dataset {
            LoadingJob::start_hdf5(self.input.clone(), dataset.clone())
        } else if self.format == SaveFormat::Sequence {
            LoadingJob::start_tiff_sequence(self.input.clone(), settings.detector)
        } else {
            LoadingJob::start_tiff_stack(self.input.clone(), settings.detector)
        };
        loop {
            if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                job.cancel();
            }
            if let Some(result) = job.poll() {
                stop(cancel)?;
                let input = result.map_err(|e| e.to_string())?;
                let context = settings.check_input(&input, use_region)?;
                if self.sources.is_empty() {
                    let p = settings.parameters();
                    if p.volumetric
                        && let Some(warning) =
                            memory_warning(&p, context.size(), bm3d_io::available_memory())
                    {
                        diagnostic!("{}: {warning}", self.input.display());
                    }
                } else if self.shape != input.original_shape()
                    || self.sources != input.inputs
                    || self.identities != input.input_ids
                    || self.targets != input.targets
                    || input.source_access != SourceAccess::Known
                {
                    return Err("Input shape or source files changed after preflight.".into());
                }
                return Ok(input);
            }
            super::pause();
        }
    }
}

pub(super) fn memory_warning(
    p: &super::Bm3dParameters,
    shape: [usize; 3],
    available: Option<u64>,
) -> Option<String> {
    let peak = p.volume_options.estimated_peak_bytes(shape, false);
    bm3d_io::bm4d_memory_warning(peak, available)
}

pub(super) fn preflight(
    args: &Args,
    settings: &Settings,
    cancel: &AtomicBool,
) -> Result<Vec<Plan>, String> {
    if args.use_region && settings.region.is_none() {
        return Err("No region in settings. Save a test box or omit --use-region.".into());
    }
    for parent in args.output.ancestors() {
        if parent.as_os_str().is_empty() {
            break;
        }
        match parent.symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(format!("Cannot inspect {}: {e}", parent.display())),
            Ok(_) if !parent.is_dir() => {
                return Err(format!("{} is not an output directory.", parent.display()));
            }
            Ok(_) => break,
        }
    }
    let mut plans = vec![];
    let mut names = HashSet::new();
    let mut reserved = TargetNames::default();
    let mut failures = 0;
    for path in &args.inputs {
        stop(cancel)?;
        progress!("Checking {}", path.display());
        let result = Plan::new(path, args).and_then(|mut plan| {
            if !names.insert(
                std::path::absolute(&plan.output)
                    .map_err(|e| e.to_string())?
                    .to_string_lossy()
                    .to_lowercase(),
            ) {
                return Err(format!("Duplicate output name {}", plan.output.display()));
            }
            plan.request()?;
            let input = plan.load(settings, args.use_region, cancel)?;
            plan.shape = input.original_shape();
            plan.sources = input.inputs;
            plan.identities = input.input_ids;
            reserved.extend(&input.targets);
            plan.targets = input.targets;
            plan.source_access = input.source_access;
            Ok(plan)
        });
        stop(cancel)?;
        match result {
            Ok(plan) => {
                progress!(
                    "{}{} {:?} -> {}",
                    path.display(),
                    plan.dataset
                        .as_ref()
                        .map(|s| format!(" [{s}]"))
                        .unwrap_or_default(),
                    settings
                        .region
                        .filter(|_| args.use_region)
                        .map_or(plan.shape, |b| b.size()),
                    plan.output.display()
                );
                plans.push(plan);
            }
            Err(e) => {
                failures += 1;
                diagnostic!("{}: {e}", path.display());
            }
        }
    }
    if failures > 0 {
        return Err(format!(
            "Preflight failed for {failures} of {} inputs. No files written.",
            args.inputs.len()
        ));
    }
    if plans
        .iter()
        .any(|plan| plan.source_access == SourceAccess::NoSave)
    {
        return Err(crate::data::UNKNOWN_SOURCES.into());
    }
    for plan in &plans {
        reserved.check(&plan.output)?;
        if plan.format == SaveFormat::Sequence {
            let slices = settings
                .region
                .filter(|_| args.use_region)
                .map_or(&*plan.sources, |b| &plan.sources[b.start[0]..b.end[0]]);
            for slice in slices {
                stop(cancel)?;
                reserved.check(slice)?;
            }
        }
    }
    for plan in &plans {
        for source in plan.sources.iter() {
            stop(cancel)?;
            let source = std::path::absolute(source).map_err(|e| e.to_string())?;
            if source
                .ancestors()
                .any(|p| names.contains(&p.to_string_lossy().to_lowercase()))
            {
                return Err(format!(
                    "A planned output overlaps an input source of {}: {}.",
                    plan.input.display(),
                    source.display()
                ));
            }
        }
        if plan.source_access == SourceAccess::NewOnly {
            return Err(format!(
                "Cannot identify every HDF5 source for {}. Check missing files, link chains and search prefixes.",
                plan.input.display()
            ));
        }
    }
    Ok(plans)
}
