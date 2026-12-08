use std::ops::Range;

use ndarray::{Array3, ArrayView3, Zip, s};

use crate::Bm3dFloat;

const TILE_REFERENCES: usize = 8;

pub(super) struct Tile<'a> {
    pub bounds: [Range<usize>; 3],
    pub references: [&'a [usize]; 3],
    pub owned_count: usize,
}

fn tile_bounds(grid: &[usize], slab: Range<usize>) -> Vec<Range<usize>> {
    let cuts = grid
        .chunks(TILE_REFERENCES)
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
    let [zs, ys, xs] = [
        tile_bounds(&grid[0], slab),
        tile_bounds(&grid[1], 0..shape[1]),
        tile_bounds(&grid[2], 0..shape[2]),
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

    pub fn add(&mut self, position: [usize; 3], bounds: &[Range<usize>; 3], sum: F, weight: F) {
        if bounds
            .iter()
            .zip(position)
            .all(|(range, p)| range.contains(&p))
        {
            let [z, y, x] = [0, 1, 2].map(|axis| position[axis] - bounds[axis].start);
            let cell = &mut self.sums[[z, y, x]];
            cell.0 += sum;
            cell.1 += weight;
        }
    }

    pub fn finish(
        self,
        tile: &Tile<'_>,
        noisy: ArrayView3<F>,
        output: &mut Array3<F>,
    ) -> Result<(), String> {
        let [z, y, x] = tile.bounds.clone();
        let region = s![z, y, x];
        Zip::from(output.slice_mut(region))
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
