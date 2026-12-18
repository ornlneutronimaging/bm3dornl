use ndarray::{Array2, Array4, ArrayView3};

use crate::Bm3dFloat;

use super::{matching::Origin, transforms::spatial_cube};

#[derive(Default)]
struct Key {
    origins: Vec<Origin>,
    dc: bool,
}

/// Cache spatial cube transforms after the group Haar step. Haar rows have
/// compact support, so different groups can share a transformed cube.
pub(super) struct CubeCache<F> {
    keys: Vec<Key>,
    coefficients: Vec<F>,
    scratch: Vec<F>,
    size: usize,
}

impl<F: Bm3dFloat> CubeCache<F> {
    fn slots(size: usize) -> usize {
        let slots = ((1_usize << 19) / size.saturating_pow(3).max(1)).clamp(1, 4096);
        1 << slots.ilog2()
    }

    /// Upper bound on bytes of a cache whose groups hold at most `group` cubes.
    pub(super) fn retained_bytes(size: usize, group: usize) -> u64 {
        let coefficients = (size as u64)
            .saturating_pow(3)
            .saturating_mul(size_of::<F>() as u64);
        // Each key keeps the origins of the widest support stored in its slot.
        let origins = (group.max(4) as u64).saturating_mul(size_of::<Origin>() as u64);
        (Self::slots(size) as u64)
            .saturating_mul(
                coefficients
                    .saturating_add(size_of::<Key>() as u64)
                    .saturating_add(origins),
            )
            .saturating_add((size as u64).saturating_mul(size_of::<F>() as u64))
    }

    pub fn new(size: usize) -> Self {
        let slots = Self::slots(size);
        Self {
            keys: std::iter::repeat_with(Key::default).take(slots).collect(),
            coefficients: vec![F::zero(); slots * size.pow(3)],
            scratch: vec![F::zero(); size],
            size,
        }
    }

    pub fn group(
        &mut self,
        volume: ArrayView3<F>,
        origins: &[Origin],
        spatial: &Array2<F>,
        haar: &Array2<F>,
    ) -> Array4<F> {
        let size = self.size;
        let len = size.pow(3);
        let (_, rows, cols) = volume.dim();
        let voxels = volume.as_slice().expect("contiguous slab");
        let mut group = Array4::zeros((origins.len(), size, size, size));
        for (index, destination) in group
            .as_slice_mut()
            .unwrap()
            .chunks_exact_mut(len)
            .enumerate()
        {
            let dc = index == 0;
            let level = 1 << index.max(1).ilog2();
            let width = origins.len() / level;
            let start = index.saturating_sub(level) * width;
            let support = &origins[start..start + width];
            let origin_hash = |[z, y, x]: Origin| {
                z.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663) ^ x.wrapping_mul(83_492_791)
            };
            let hash = origin_hash(support[0])
                ^ origin_hash(support[width - 1]).rotate_left(11)
                ^ (usize::from(dc) * 97)
                ^ width.wrapping_mul(503);
            let slot = hash & (self.keys.len() - 1);
            let entry = &mut self.coefficients[slot * len..(slot + 1) * len];
            let key = &mut self.keys[slot];
            if key.origins != support || key.dc != dc {
                entry.fill(F::zero());
                if size == 4 {
                    for (j, &[z, y, x]) in support.iter().enumerate() {
                        let factor = haar[[index, start + j]];
                        for dz in 0..4 {
                            for dy in 0..4 {
                                let s = ((z + dz) * rows + y + dy) * cols + x;
                                let t = (dz * 4 + dy) * 4;
                                entry[t] += factor * voxels[s];
                                entry[t + 1] += factor * voxels[s + 1];
                                entry[t + 2] += factor * voxels[s + 2];
                                entry[t + 3] += factor * voxels[s + 3];
                            }
                        }
                    }
                } else {
                    for (j, &[z, y, x]) in support.iter().enumerate() {
                        let factor = haar[[index, start + j]];
                        for dz in 0..size {
                            for dy in 0..size {
                                let source = ((z + dz) * rows + y + dy) * cols + x;
                                let target = (dz * size + dy) * size;
                                for (out, &value) in entry[target..target + size]
                                    .iter_mut()
                                    .zip(&voxels[source..source + size])
                                {
                                    *out += factor * value;
                                }
                            }
                        }
                    }
                }
                spatial_cube(entry, spatial.view(), &mut self.scratch);
                key.origins.clear();
                key.origins.extend_from_slice(support);
                key.dc = dc;
            }
            destination.copy_from_slice(entry);
        }
        group
    }
}
