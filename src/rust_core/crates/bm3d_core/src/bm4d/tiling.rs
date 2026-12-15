use std::ops::Range;

use ndarray::{Array3, ArrayView3, ArrayViewMut3, Zip, s};

use crate::Bm3dFloat;

const TILE_REFERENCES: [usize; 3] = [8, 16, 16];
const SHORT_SLAB: usize = 32;

pub(super) fn batch_size(threads: usize) -> usize {
    4 * threads
}

fn z_references(radius: usize, depth: usize) -> usize {
    // Narrow searches leave more room for shared z halos in the prethreshold cache.
    if radius <= 3 && depth <= SHORT_SLAB {
        16
    } else {
        TILE_REFERENCES[0]
    }
}

pub(super) fn active_workers(
    [depth, rows, cols]: [usize; 3],
    slab: usize,
    step: usize,
    size: usize,
    radius: usize,
    threads: usize,
) -> usize {
    let step = step.max(1);
    let references = |extent: usize| extent.saturating_sub(size).div_ceil(step).saturating_add(1);
    // A slab can include one final reference off the regular grid.
    let z = references(depth).min(slab.div_ceil(step).saturating_add(1));
    z.div_ceil(z_references(radius, slab))
        .saturating_mul(references(rows).div_ceil(TILE_REFERENCES[1]))
        .saturating_mul(references(cols).div_ceil(TILE_REFERENCES[2]))
        .min(threads)
}

pub(super) fn tile_shape_bound(
    [depth, rows, cols]: [usize; 3],
    step: usize,
    size: usize,
    radius: usize,
) -> [usize; 3] {
    // The last reference may extend one cube past the final regular interval.
    let span = |count: usize| (count - 1).saturating_mul(step).saturating_add(size);
    // A slab can start between reference planes, and its tail can use taller tiles.
    let z_span = |len| {
        span(z_references(radius, len))
            .saturating_add(step.saturating_sub(1))
            .min(len)
    };
    let z = z_span(depth).max(z_span(depth.min(SHORT_SLAB)));
    let y = span(TILE_REFERENCES[1]).min(rows);
    let x = span(TILE_REFERENCES[2]).min(cols);
    [z, y, x]
}

pub(super) fn batch_voxel_bound(
    [depth, rows, cols]: [usize; 3],
    step: usize,
    size: usize,
    radius: usize,
    threads: usize,
) -> u64 {
    let [z, y, x] = tile_shape_bound([depth, rows, cols], step, size, radius);
    let volume =
        |d: usize, r: usize, c: usize| (d as u64).saturating_mul(r as u64).saturating_mul(c as u64);
    volume(z, y, x)
        .saturating_mul(batch_size(threads) as u64)
        .min(volume(depth, rows, cols))
}

pub(super) struct Tile<'a> {
    pub bounds: [Range<usize>; 3],
    pub references: [&'a [usize]; 3],
    pub owned_count: usize,
}

fn tile_bounds(grid: &[usize], slab: Range<usize>, tile_references: usize) -> Vec<Range<usize>> {
    let cuts = grid
        .chunks(tile_references)
        .skip(1)
        .map(|chunk| chunk[0])
        .filter(|&cut| slab.start < cut && cut < slab.end)
        .chain(std::iter::once(slab.end));
    let mut start = slab.start;
    cuts.map(|end| std::mem::replace(&mut start, end)..end)
        .collect()
}

pub(super) fn tiles(
    grid: &[Vec<usize>; 3],
    shape: [usize; 3],
    slab: Range<usize>,
    radius: usize,
    size: usize,
) -> Vec<Tile<'_>> {
    let halo = radius.saturating_add(size - 1);
    let z_count = z_references(radius, slab.len());
    let [zs, ys, xs] = [
        tile_bounds(
            &grid[0][grid[0].partition_point(|&z| z < slab.start)..],
            slab,
            z_count,
        ),
        tile_bounds(&grid[1], 0..shape[1], TILE_REFERENCES[1]),
        tile_bounds(&grid[2], 0..shape[2], TILE_REFERENCES[2]),
    ];
    let mut tiles = Vec::new();
    for z in zs {
        for y in &ys {
            for x in &xs {
                let bounds = [z.clone(), y.clone(), x.clone()];
                let references = [0, 1, 2].map(|axis| {
                    let range = &bounds[axis];
                    // A reference reaches radius planes backward and halo planes forward.
                    let start = range.start.saturating_sub(halo);
                    let end = range.end.saturating_add(radius);
                    let positions = &grid[axis];
                    &positions[positions.partition_point(|&p| p < start)
                        ..positions.partition_point(|&p| p < end)]
                });
                let owned_count = references
                    .iter()
                    .zip(&bounds)
                    .map(|(positions, range)| {
                        positions.partition_point(|&p| p < range.end)
                            - positions.partition_point(|&p| p < range.start)
                    })
                    .product();
                tiles.push(Tile {
                    bounds,
                    references,
                    owned_count,
                });
            }
        }
    }
    tiles
}

pub(super) struct Accumulator<F> {
    sums: Array3<(F, F)>,
}

impl<F: Bm3dFloat> Accumulator<F> {
    pub fn new(bounds: &[Range<usize>; 3]) -> Self {
        let [z, y, x] = bounds.each_ref().map(Range::len);
        Self {
            sums: Array3::from_elem((z, y, x), (F::zero(), F::zero())),
        }
    }

    pub fn add_cube(
        &mut self,
        origin: [usize; 3],
        bounds: &[Range<usize>; 3],
        cube: ArrayView3<F>,
        window: ArrayView3<F>,
        weight: F,
    ) {
        let size = cube.dim().0;
        let [zs, ys, xs] = [0, 1, 2].map(|axis| {
            bounds[axis].start.max(origin[axis])..bounds[axis].end.min(origin[axis] + size)
        });
        if zs.is_empty() || ys.is_empty() || xs.is_empty() {
            return;
        }
        let local = [0, 1, 2].map(|axis| bounds[axis].start);
        let [z, y, x] = origin;
        let sub = s![
            zs.start - z..zs.end - z,
            ys.start - y..ys.end - y,
            xs.start - x..xs.end - x
        ];
        let source = cube.slice(sub);
        let taper = window.slice(sub);
        let destination = self.sums.slice_mut(s![
            zs.start - local[0]..zs.end - local[0],
            ys.start - local[1]..ys.end - local[1],
            xs.start - local[2]..xs.end - local[2]
        ]);
        Zip::from(destination)
            .and(source)
            .and(taper)
            .for_each(|cell, &value, &win| {
                let w = weight * win;
                cell.0 += w * value;
                cell.1 += w;
            });
    }

    pub fn finish(
        self,
        tile: &Tile<'_>,
        noisy: ArrayView3<F>,
        output: &mut ArrayViewMut3<F>,
        output_start: usize,
    ) -> Result<(), String> {
        let [z, y, x] = tile.bounds.clone();
        let region = s![z.clone(), y.clone(), x.clone()];
        Zip::from(output.slice_mut(s![
            z.start - output_start..z.end - output_start,
            y.clone(),
            x.clone()
        ]))
        .and(noisy.slice(region))
        .and(&self.sums)
        .fold_while(Ok(()), |_, out, &observed, &(sum, weight)| {
            use ndarray::FoldWhile::{Continue, Done};

            if !weight.is_finite() {
                return Done(Err("BM4D produced a nonfinite aggregation weight".into()));
            }
            *out = if weight > F::zero() {
                sum / weight
            } else {
                observed
            };
            Continue(Ok(()))
        })
        .into_inner()
    }
}
