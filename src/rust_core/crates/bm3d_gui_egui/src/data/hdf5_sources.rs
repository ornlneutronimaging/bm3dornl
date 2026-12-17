use super::{FileId, Volume3D};
use hdf5_metno::{Dataset, File, dataset::Layout};
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
};

pub(super) struct Sources {
    paths: Vec<PathBuf>,
    ids: Vec<FileId>,
    visited: HashSet<(PathBuf, String)>,
    unresolved: bool,
}

// The dataset owner identifies only the last file reached by a chain.
fn direct(file: &File, name: &str) -> Option<bool> {
    use hdf5_metno_sys::{h5o::H5Oexists_by_name, h5p::H5Pset_nlinks};
    let name = std::ffi::CString::new(name).ok()?;
    let access = hdf5_metno::plist::DatasetAccess::try_new().ok()?;
    // SAFETY: Both handles and the terminated name live through the synchronized calls.
    Some(hdf5_metno::sync::sync(|| unsafe {
        H5Pset_nlinks(access.id(), 1) >= 0
            && H5Oexists_by_name(file.id(), name.as_ptr(), access.id()) > 0
    }))
}

impl Sources {
    pub fn collect(path: &Path, id: FileId, file: &File, name: &str, dataset: &Dataset) -> Self {
        let mut sources = Self {
            paths: vec![path.to_owned()],
            ids: vec![id],
            visited: HashSet::new(),
            unresolved: false,
        };
        if sources.visit(file, name, dataset, 0).is_none() {
            sources.unresolved = true;
        }
        sources
    }

    fn remember(&mut self, path: &Path) -> Option<()> {
        if !self.paths.iter().any(|p| p == path) {
            self.paths.push(path.to_owned());
            let file = std::fs::File::open(path).ok()?;
            self.ids.push(FileId::read(&file).ok()?);
        }
        Some(())
    }

    fn visit(&mut self, file: &File, name: &str, dataset: &Dataset, depth: usize) -> Option<()> {
        let owner = PathBuf::from(dataset.filename());
        self.remember(&owner)?;
        if !direct(file, name)?
            || (owner != Path::new(&file.filename())
                && std::env::var_os("HDF5_EXT_PREFIX").is_some())
        {
            self.unresolved = true;
        }
        if !self.visited.insert((owner.clone(), dataset.name())) {
            return Some(());
        }
        let properties = dataset.create_plist().ok()?;
        for file in properties.get_external().ok()? {
            let path = Path::new(&file.name);
            if file.name.len() >= 1024
                || (!path.is_absolute() && std::env::var_os("HDF5_EXTFILE_PREFIX").is_some())
            {
                return None;
            }
            self.remember(path)?;
        }
        if properties.get_layout().ok()? != Layout::Virtual {
            return Some(());
        }
        let mappings = properties.get_virtual_map().ok()?;
        if depth >= 32 || mappings.is_empty() {
            return None;
        }
        for mapping in mappings {
            let filename = mapping.src_filename;
            // Pattern expansion and search prefixes can select a different file at read time.
            if filename.contains('%')
                || mapping.src_dataset.contains('%')
                || std::env::var_os("HDF5_VDS_PREFIX").is_some()
            {
                return None;
            }
            let path = if filename == "." {
                owner.clone()
            } else {
                owner.parent()?.join(filename)
            };
            if self.remember(&path).is_none() {
                self.unresolved = true;
                continue;
            }
            let file = File::open(path).ok()?;
            let source = file.dataset(&mapping.src_dataset).ok()?;
            self.visit(&file, &mapping.src_dataset, &source, depth + 1)?;
        }
        Some(())
    }

    pub fn attach(self, volume: &mut Volume3D) {
        volume.unresolved_sources = self.unresolved;
        volume.inputs = self.paths.into();
        volume.input_ids = self.ids.into();
    }
}
