use std::fs::File;
use std::io::{self, Write};

use memmap2::Mmap;
use ndarray::ArrayView3;

/// Private, sequential float32 storage in axis-0 order.
pub struct VolumeWriter {
    file: File,
}

impl VolumeWriter {
    pub fn new() -> io::Result<Self> {
        Ok(Self {
            file: tempfile::tempfile()?,
        })
    }

    pub fn append(&mut self, values: &[f32]) -> io::Result<()> {
        self.file.write_all(bytemuck::cast_slice(values))
    }

    pub fn finish(self, shape: (usize, usize, usize)) -> io::Result<MappedVolume> {
        self.file.sync_data()?;
        // SAFETY: the unnamed file has a single writer, consumed here.
        let map = unsafe { Mmap::map(&self.file)? };
        let data = bytemuck::try_cast_slice::<u8, f32>(&map)
            .map_err(|_| io::Error::other("Invalid float32 storage"))?;
        ArrayView3::from_shape(shape, data).map_err(io::Error::other)?;
        if shape.0 * shape.1 * shape.2 != data.len() {
            return Err(io::Error::other("Unexpected volume length"));
        }
        Ok(MappedVolume { map, shape })
    }
}

/// Immutable, contiguous volume backed by a temporary file.
pub struct MappedVolume {
    map: Mmap,
    shape: (usize, usize, usize),
}

impl MappedVolume {
    pub fn view(&self) -> ArrayView3<'_, f32> {
        ArrayView3::from_shape(self.shape, bytemuck::cast_slice(&self.map))
            .expect("validated immutable mapping")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_incomplete_output() {
        let mut writer = VolumeWriter::new().unwrap();
        writer.append(&[1., 2.]).unwrap();
        assert!(writer.finish((2, 1, 2)).is_err());
    }
}
