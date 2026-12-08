use ndarray::ArrayView3;

use crate::Bm3dFloat;

use super::Bm4dStageParams;

pub(super) type Origin = [usize; 3];

pub(super) fn group_origins<F: Bm3dFloat>(
    volume: ArrayView3<F>,
    reference: Origin,
    params: &Bm4dStageParams<F>,
) -> Vec<Origin> {
    let size = params.cube_size;
    let radius = params.search_window / 2;
    let bounds = [0, 1, 2].map(|axis| {
        reference[axis].saturating_sub(radius)
            ..=reference[axis]
                .saturating_add(radius)
                .min(volume.shape()[axis] - size)
    });

    // Eq. 2–4 and 9. Keep the reference first, including when distances tie.
    let mut matches = Vec::new();
    let [rz, ry, rx] = reference;
    for z in bounds[0].clone() {
        for y in bounds[1].clone() {
            for x in bounds[2].clone() {
                if [z, y, x] == reference {
                    continue;
                }
                let mut squared_error = F::zero();
                for dz in 0..size {
                    for dy in 0..size {
                        for dx in 0..size {
                            let delta = volume[[rz + dz, ry + dy, rx + dx]]
                                - volume[[z + dz, y + dy, x + dx]];
                            squared_error += delta * delta;
                        }
                    }
                }
                let distance = squared_error / F::usize_as(size.pow(3));
                if distance <= params.match_threshold {
                    matches.push((distance, [z, y, x]));
                }
            }
        }
    }
    matches.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .expect("accepted distances are finite")
    });
    let cap = (matches.len() + 1).min(params.max_matches);
    let group_size = 1 << cap.ilog2();
    std::iter::once(reference)
        .chain(
            matches
                .into_iter()
                .take(group_size - 1)
                .map(|(_, origin)| origin),
        )
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array3;

    #[test]
    fn group_cap_applies_with_loose_threshold_and_preserves_reference() {
        let volume = Array3::from_elem((16, 16, 16), 1.0);
        let params = Bm4dStageParams {
            search_window: 5,
            match_threshold: 1.0,
            max_matches: 12,
            ..Bm4dStageParams::default()
        };
        let reference = [6, 6, 6];
        let group = group_origins(volume.view(), reference, &params);
        assert_eq!(group.len(), 8);
        assert_eq!(group[0], reference);
        assert!(!group[1..].contains(&reference));
    }
}
