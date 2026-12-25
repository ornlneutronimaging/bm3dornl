mod bounds;
pub use bounds::Bounds;
mod detector;
mod hdf5_file;
pub(crate) use hdf5_file::{create_hdf5, open_hdf5};
mod hdf5_sources;
pub(crate) use hdf5_sources::TargetNames;
mod identity;
pub(crate) use identity::FileId;
mod loader;
mod volume;

pub use detector::Detector;
pub use loader::{Hdf5Entry, LoadingJob, build_hdf5_tree, find_3d_datasets};
#[cfg(test)]
pub use loader::{load_hdf5_dataset, load_tiff_stack};
pub use volume::{AxisMapping, Volume3D};

pub(crate) const TARGET_CONFLICT: &str =
    "The input refers to a file with this name. Choose another name.";

pub(crate) const UNKNOWN_SOURCES: &str = "Cannot tell which files this input reads. Open the file that holds the data directly, then save.";

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SourceAccess {
    Known,
    NewOnly,
    NoSave,
}
