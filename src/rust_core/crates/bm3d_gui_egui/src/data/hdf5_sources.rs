use super::{FileId, SourceAccess, Volume3D, open_hdf5};
use hdf5_metno::{Dataset, File, dataset::Layout};
use std::{
    collections::HashSet,
    ffi::{CStr, CString, c_char, c_uint, c_void},
    path::{Path, PathBuf},
};

#[derive(Default, PartialEq, Eq)]
pub(crate) struct TargetNames(HashSet<String>);

impl TargetNames {
    pub fn extend(&mut self, other: &Self) {
        self.0.extend(other.0.iter().cloned());
    }

    fn add(&mut self, target: &str) {
        if let Some(name) = Path::new(target).file_name() {
            self.0.insert(name.to_string_lossy().to_lowercase());
        }
    }

    pub fn check(&self, path: &Path) -> Result<(), String> {
        if !self.0.is_empty()
            && path
                .file_name()
                .is_some_and(|name| self.0.contains(&name.to_string_lossy().to_lowercase()))
        {
            return Err(super::TARGET_CONFLICT.into());
        }
        Ok(())
    }
}

pub(super) struct Sources {
    targets: TargetNames,
    paths: Vec<PathBuf>,
    ids: Vec<FileId>,
    visited: HashSet<(PathBuf, String)>,
    access: SourceAccess,
}

// Traversal reports the declared names, including links on intermediate groups.
extern "C" fn record_link(
    _: *const c_char,
    _: *const c_char,
    target: *const c_char,
    _: *const c_char,
    _: *mut c_uint,
    _: hdf5_metno_sys::h5i::hid_t,
    data: *mut c_void,
) -> hdf5_metno_sys::h5::herr_t {
    // SAFETY: HDF5 supplies a terminated filename during the synchronous lookup.
    unsafe {
        let names = &mut *data.cast::<TargetNames>();
        names.add(&CStr::from_ptr(target).to_string_lossy());
    }
    0
}

fn trace_links(file: &File, name: &str, targets: &mut TargetNames) -> Option<bool> {
    use hdf5_metno_sys::{
        h5o::H5Oexists_by_name,
        h5p::{H5Pset_elink_cb, H5Pset_nlinks},
    };
    let name = CString::new(name).ok()?;
    let access = hdf5_metno::plist::DatasetAccess::try_new().ok()?;
    // SAFETY: The private access list and its callback data outlive both lookups.
    hdf5_metno::sync::sync(|| unsafe {
        let data = std::ptr::from_mut(targets).cast();
        if H5Pset_elink_cb(access.id(), Some(record_link), data) < 0
            || H5Oexists_by_name(file.id(), name.as_ptr(), access.id()) <= 0
        {
            return None;
        }
        // Only the first and last file identities are available for an external chain.
        Some(
            H5Pset_nlinks(access.id(), 1) >= 0
                && H5Oexists_by_name(file.id(), name.as_ptr(), access.id()) > 0,
        )
    })
}

// Mapping names remain readable even when the selection cannot be represented as slices.
fn virtual_name(read: impl Fn(*mut c_char, usize) -> isize) -> Option<String> {
    let size = usize::try_from(read(std::ptr::null_mut(), 0)).ok()?;
    let mut buffer = vec![0u8; size + 1];
    if read(buffer.as_mut_ptr().cast(), buffer.len()) != size as isize {
        return None;
    }
    buffer.truncate(size);
    Some(String::from_utf8_lossy(&buffer).into_owned())
}

fn external_name(properties: &hdf5_metno::plist::DatasetCreate, index: u32) -> Option<String> {
    use std::ptr::null_mut;
    let mut buffer = vec![0u8; 256];
    loop {
        // SAFETY: Only the name buffer is requested, with its full writable length.
        let status = hdf5_metno::sync::sync(|| unsafe {
            hdf5_metno_sys::h5p::H5Pget_external(
                properties.id(),
                index,
                buffer.len(),
                buffer.as_mut_ptr().cast(),
                null_mut(),
                null_mut(),
            )
        });
        if status < 0 {
            return None;
        }
        if let Ok(name) = CStr::from_bytes_until_nul(&buffer) {
            return Some(name.to_string_lossy().into_owned());
        }
        buffer.try_reserve(buffer.len()).ok()?;
        buffer.resize(buffer.len() * 2, 0);
    }
}

impl Sources {
    pub fn collect(path: &Path, id: FileId, file: &File, name: &str, dataset: &Dataset) -> Self {
        let mut sources = Self {
            targets: TargetNames::default(),
            paths: vec![path.to_owned()],
            ids: vec![id],
            visited: HashSet::new(),
            access: SourceAccess::Known,
        };
        if sources.visit(file, name, dataset, 0).is_none() {
            sources.access = SourceAccess::NoSave;
        }
        sources
    }

    fn require_new_destination(&mut self) {
        if self.access == SourceAccess::Known {
            self.access = SourceAccess::NewOnly;
        }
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
        let resolved = self.remember(&owner).is_some();
        if !trace_links(file, name, &mut self.targets)?
            || !resolved
            || (owner != Path::new(&file.filename())
                && std::env::var_os("HDF5_EXT_PREFIX").is_some())
        {
            self.require_new_destination();
        }
        if !self.visited.insert((owner.clone(), dataset.name())) {
            return Some(());
        }
        let properties = dataset.create_plist().ok()?;
        // SAFETY: The dataset creation properties stay open throughout the call.
        let external = hdf5_metno::sync::sync(|| unsafe {
            hdf5_metno_sys::h5p::H5Pget_external_count(properties.id())
        });
        if external < 0 {
            self.access = SourceAccess::NoSave;
        }
        for index in 0..external {
            let Some(name) = external_name(&properties, index as u32) else {
                self.access = SourceAccess::NoSave;
                continue;
            };
            self.targets.add(&name);
            let path = Path::new(&name);
            if !path.is_absolute() && std::env::var_os("HDF5_EXTFILE_PREFIX").is_some() {
                self.require_new_destination();
                continue;
            }
            if self.remember(path).is_none() {
                self.require_new_destination();
            }
        }
        if properties.get_layout().ok()? != Layout::Virtual {
            return Some(());
        }
        use hdf5_metno_sys::h5p::{
            H5Pget_virtual_count, H5Pget_virtual_dsetname, H5Pget_virtual_filename,
        };
        let mut count = 0;
        // SAFETY: The property list remains open and count is writable.
        if hdf5_metno::sync::sync(|| unsafe { H5Pget_virtual_count(properties.id(), &mut count) })
            < 0
            || count == 0
        {
            return None;
        }
        for index in 0..count {
            // SAFETY: Each query uses a null pointer at size zero or a buffer of the requested size.
            let (filename, dataset_name) = hdf5_metno::sync::sync(|| unsafe {
                (
                    virtual_name(|p, n| H5Pget_virtual_filename(properties.id(), index, p, n)),
                    virtual_name(|p, n| H5Pget_virtual_dsetname(properties.id(), index, p, n)),
                )
            });
            let Some(filename) = filename else {
                self.access = SourceAccess::NoSave;
                continue;
            };
            self.targets.add(&filename);
            let Some(dataset_name) = dataset_name else {
                self.access = SourceAccess::NoSave;
                continue;
            };
            // A redirected mapping may contain further targets we cannot trace.
            if std::env::var_os("HDF5_VDS_PREFIX").is_some() {
                if filename != "." && !Path::new(&filename).is_absolute() {
                    self.access = SourceAccess::NoSave;
                    continue;
                }
                self.require_new_destination();
            }
            if depth >= 32 || filename.contains('%') || dataset_name.contains('%') {
                self.access = SourceAccess::NoSave;
                continue;
            }
            let path = if filename == "." {
                owner.clone()
            } else {
                owner.parent()?.join(filename)
            };
            if self.remember(&path).is_none() {
                self.access = SourceAccess::NoSave;
                continue;
            }
            let nested = open_hdf5(&path).ok().and_then(|file| {
                let Ok(source) = file.dataset(&dataset_name) else {
                    trace_links(&file, &dataset_name, &mut self.targets);
                    return None;
                };
                self.visit(&file, &dataset_name, &source, depth + 1)
            });
            if nested.is_none() {
                self.access = SourceAccess::NoSave;
            }
        }
        Some(())
    }

    pub fn attach(self, volume: &mut Volume3D) {
        volume.targets = self.targets.into();
        volume.source_access = self.access;
        volume.inputs = self.paths.into();
        volume.input_ids = self.ids.into();
    }
}
