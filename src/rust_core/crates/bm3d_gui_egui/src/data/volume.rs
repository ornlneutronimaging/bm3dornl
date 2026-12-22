use bm3d_io::MappedVolume;
use ndarray::{Array2, Array3, ArrayView3, Axis};
use std::sync::Arc;

pub enum Storage {
    Memory(Array3<f32>),
    Mapped(MappedVolume),
}

impl Storage {
    fn view(&self) -> ArrayView3<'_, f32> {
        match self {
            Self::Memory(data) => data.view(),
            Self::Mapped(data) => data.view(),
        }
    }
}

impl From<Array3<f32>> for Storage {
    fn from(data: Array3<f32>) -> Self {
        Self::Memory(data)
    }
}

impl From<MappedVolume> for Storage {
    fn from(data: MappedVolume) -> Self {
        Self::Mapped(data)
    }
}

/// Axis mapping configuration for 3D volume display.
/// Maps volume dimensions to display axes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxisMapping {
    /// Dimension index for horizontal (X) axis
    pub x_axis: usize,
    /// Dimension index for vertical (Y) axis
    pub y_axis: usize,
    /// Dimension index for slice navigation
    pub slice_axis: usize,
}

impl Default for AxisMapping {
    /// Default: X=D2, Y=D0, Slice=D1 (ORNL sinogram standard)
    fn default() -> Self {
        Self {
            x_axis: 2,
            y_axis: 0,
            slice_axis: 1,
        }
    }
}

impl AxisMapping {
    /// Check if the mapping is valid (all axes different).
    pub fn is_valid(&self) -> bool {
        self.x_axis != self.y_axis
            && self.y_axis != self.slice_axis
            && self.x_axis != self.slice_axis
            && self.x_axis < 3
            && self.y_axis < 3
            && self.slice_axis < 3
    }

    /// Get dimension labels for UI display.
    pub fn dimension_labels() -> [&'static str; 3] {
        ["D0", "D1", "D2"]
    }
}

/// 3D volume data with axis mapping support.
#[derive(Clone)]
pub struct Volume3D {
    /// Raw data stored as f32, shape is [D0, D1, D2]
    data: Arc<Storage>,
    pub(crate) intensity: Arc<std::sync::OnceLock<bm3d_core::bm4d::Bm4dIntensity<f32>>>,
    offset: [usize; 3],
    pub detector: super::Detector,
    pub sequence: bool,
    pub(crate) targets: Arc<super::hdf5_sources::TargetNames>,
    pub(crate) source_access: super::SourceAccess,
    pub(crate) input_ids: Arc<[super::FileId]>,
    pub inputs: Arc<[std::path::PathBuf]>,
    pub(crate) run_info: Option<serde_json::Value>,
    /// Slices of a result that kept their input values because sigma did not suit their range.
    pub(crate) unchanged_slices: usize,
    intensity_span: Option<f64>,
    pub(crate) first_nonfinite: Option<[usize; 3]>,
    /// Current axis mapping
    axis_mapping: AxisMapping,
    /// Original shape before any permutation
    original_shape: [usize; 3],
}

impl Volume3D {
    /// Create a new Volume3D from raw data.
    pub fn new(data: impl Into<Storage>) -> Self {
        let data = Arc::new(data.into());
        let view = data.view();
        let shape = view.shape();
        let original_shape = [shape[0], shape[1], shape[2]];
        Self {
            data,
            intensity: Arc::default(),
            offset: [0; 3],
            detector: super::Detector::default(),
            sequence: false,
            targets: Arc::default(),
            source_access: super::SourceAccess::Known,
            input_ids: Arc::default(),
            inputs: Arc::default(),
            run_info: None,
            unchanged_slices: 0,
            intensity_span: None,
            first_nonfinite: None,
            axis_mapping: AxisMapping::default(),
            original_shape,
        }
    }

    /// Measure the intensity span of a loaded volume.
    pub fn from_input(data: impl Into<Storage>) -> Self {
        let mut volume = Self::new(data);
        let (mut min, mut max) = (f32::INFINITY, f32::NEG_INFINITY);
        let mut first_nonfinite = None;
        for (i, &v) in volume.raw_data().iter().enumerate() {
            if v.is_finite() {
                min = min.min(v);
                max = max.max(v);
            } else if first_nonfinite.is_none() {
                let [_, rows, cols] = volume.original_shape;
                first_nonfinite = Some([i / cols / rows, i / cols % rows, i % cols]);
            }
        }
        volume.first_nonfinite = first_nonfinite;
        volume.intensity_span = (min <= max).then(|| f64::from(max) - f64::from(min));
        volume
    }

    /// Maximum minus minimum over finite input voxels, when available.
    pub fn intensity_span(&self) -> Option<f64> {
        self.intensity_span
    }

    /// Position of this crop along `axis` in the volume it was cut from.
    pub fn first_slice(&self, axis: usize) -> usize {
        self.offset[axis]
    }

    /// Index along `axis` of the first nonfinite input voxel, when it lies in this crop.
    pub fn first_nonfinite_slice(&self, axis: usize) -> Option<usize> {
        let position = self.first_nonfinite?;
        (0..3)
            .all(|a| {
                (self.offset[a]..self.offset[a] + self.original_shape[a]).contains(&position[a])
            })
            .then(|| position[axis] - self.offset[axis])
    }

    /// Get the original shape [D0, D1, D2].
    pub fn original_shape(&self) -> [usize; 3] {
        self.original_shape
    }

    /// Get current axis mapping.
    pub fn axis_mapping(&self) -> AxisMapping {
        self.axis_mapping
    }

    pub fn full_data(&self) -> ArrayView3<'_, f32> {
        self.data.view()
    }

    /// Get reference to raw data array.
    pub fn raw_data(&self) -> ArrayView3<'_, f32> {
        let [z, y, x] = self.offset;
        let [d, h, w] = self.original_shape;
        self.data
            .view()
            .slice_move(ndarray::s![z..z + d, y..y + h, x..x + w])
    }

    pub fn crop(&self, bounds: super::Bounds) -> Result<Self, String> {
        if !bounds.fits(self.original_shape) {
            return Err("Region lies outside the volume.".into());
        }
        let mut cropped = self.clone();
        cropped.intensity_span = None;
        cropped.original_shape = bounds.size();
        cropped.offset = std::array::from_fn(|a| self.offset[a] + bounds.start[a]);
        Ok(cropped)
    }

    pub fn sequence_paths(&self) -> Option<&[std::path::PathBuf]> {
        let first = self.offset[0];
        self.inputs.get(first..first + self.original_shape[0])
    }

    /// Set new axis mapping.
    pub fn set_axis_mapping(&mut self, mapping: AxisMapping) {
        if mapping.is_valid() {
            self.axis_mapping = mapping;
        }
    }

    /// Get the number of slices along the current slice axis.
    pub fn num_slices(&self) -> usize {
        self.original_shape[self.axis_mapping.slice_axis]
    }

    /// Get the display dimensions (width, height) for current mapping.
    pub fn display_dimensions(&self) -> (usize, usize) {
        let width = self.original_shape[self.axis_mapping.x_axis];
        let height = self.original_shape[self.axis_mapping.y_axis];
        (width, height)
    }

    /// Extract a 2D slice at the given index along the slice axis.
    /// Returns data ready for display with shape (height, width).
    pub fn get_slice(&self, slice_index: usize) -> Option<Array2<f32>> {
        let num_slices = self.num_slices();
        if slice_index >= num_slices {
            return None;
        }

        let slice_axis = self.axis_mapping.slice_axis;
        let x_axis = self.axis_mapping.x_axis;
        let y_axis = self.axis_mapping.y_axis;

        // Take slice along slice_axis
        let slice_2d = self
            .raw_data()
            .index_axis_move(Axis(slice_axis), slice_index);

        // Determine the remaining axes after removing slice_axis
        // Map original axes to the 2D slice axes
        let remaining_axes: Vec<usize> = (0..3).filter(|&a| a != slice_axis).collect();

        // Find where x_axis and y_axis are in the remaining axes
        let x_pos = remaining_axes.iter().position(|&a| a == x_axis).unwrap();
        let y_pos = remaining_axes.iter().position(|&a| a == y_axis).unwrap();

        // slice_2d has shape corresponding to remaining_axes order
        // Output with shape (height=y_axis_size, width=x_axis_size)
        let slice_owned = slice_2d.to_owned();

        // If y_pos < x_pos, shape is already (y, x) - good
        // If y_pos > x_pos, shape is (x, y) - need to transpose
        if y_pos > x_pos {
            Some(slice_owned.reversed_axes())
        } else {
            Some(slice_owned)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intensity_span_uses_finite_voxels_across_slices() {
        let volume =
            Volume3D::from_input(ndarray::array![[[-5.0, f32::NAN]], [[f32::INFINITY, 15.0]]]);
        assert_eq!(volume.intensity_span, Some(20.0));
        assert_eq!(
            Volume3D::from_input(ndarray::array![[[2.0]]]).intensity_span,
            Some(0.0)
        );
        assert_eq!(
            Volume3D::from_input(ndarray::array![[[f32::NAN]]]).intensity_span,
            None
        );
    }
}
