use super::loader::DataLoadError;
use bm3d_io::VolumeWriter;
use ndarray::{ArrayView2, ArrayView3, Axis};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Detector {
    #[default]
    AsIs,
    Timepix,
    Ccd,
    Qhy,
}

impl Detector {
    pub fn parse(name: &str) -> Result<Self, &'static str> {
        match name.to_ascii_lowercase().as_str() {
            "as-is" => Ok(Self::AsIs),
            "timepix" => Ok(Self::Timepix),
            "ccd" => Ok(Self::Ccd),
            "qhy" => Ok(Self::Qhy),
            _ => Err("Expected --detector timepix, ccd, qhy or as-is"),
        }
    }

    pub(super) fn shape(self, n: usize, h: usize, w: usize) -> (usize, usize, usize) {
        match self {
            Self::Timepix | Self::Qhy => (n, w, h),
            _ => (n, h, w),
        }
    }

    pub(super) fn append(
        self,
        writer: &mut VolumeWriter,
        pixels: &[f32],
        h: usize,
        w: usize,
    ) -> Result<(), DataLoadError> {
        let mut page = ArrayView2::from_shape((h, w), pixels)
            .map_err(|e| DataLoadError::InvalidDimensions(e.to_string()))?;
        match self {
            Self::AsIs => {}
            Self::Timepix => page.swap_axes(0, 1),
            Self::Ccd => {
                page.invert_axis(Axis(0));
                page.invert_axis(Axis(1));
            }
            Self::Qhy => {
                page.swap_axes(0, 1);
                page.invert_axis(Axis(0));
            }
        }
        let contiguous = page.as_standard_layout();
        writer.append(contiguous.as_slice().expect("standard layout"))?;
        Ok(())
    }

    pub fn disk_order(self, mut volume: ArrayView3<'_, f32>) -> ArrayView3<'_, f32> {
        match self {
            Self::AsIs => {}
            Self::Timepix => volume.swap_axes(1, 2),
            Self::Ccd => {
                volume.invert_axis(Axis(1));
                volume.invert_axis(Axis(2));
            }
            Self::Qhy => {
                volume.invert_axis(Axis(1));
                volume.swap_axes(1, 2);
            }
        }
        volume
    }
}
