use ndarray::Array3;
use rand::{Rng, SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, StandardNormal};

pub(super) fn boundary_cases(row: &impl Fn(&str, &Array3<f64>, &Array3<f64>, f64)) {
    let bands = Array3::from_shape_fn(
        (8, 16, 8),
        |(_, y, x)| {
            if x < 4 { 1. } else { (y / 4 % 2 * 2) as f64 }
        },
    );
    for (name, face) in [("outer_face", 0), ("inner_face", 1)] {
        let mut noisy = bands.clone();
        for z in (0..8).step_by(4) {
            for y in (0..16).step_by(4) {
                noisy[[z + 1, y + 1, face]] = 0.;
                noisy[[z + 2, y + 2, face]] = 2.;
            }
        }
        row(name, &bands, &noisy, 2.);
    }
    let layer = Array3::from_shape_fn((68, 4, 12), |(z, _, x)| match x / 4 {
        0 => 10.,
        2 if z % 4 < 3 => [100., 101., 100., 100.][x % 4],
        _ => 200.,
    });
    row("layer_with_gap", &layer, &layer, 200.);
    let blocks = Array3::from_shape_fn((68, 4, 12), |(z, _, x)| match (z % 4, x) {
        (0, 4) => 0.,
        (0, 7) => 2.,
        _ => (x / 4) as f64,
    });
    row("coherent_blocks", &blocks, &blocks, 2.);
    let mut noisy = blocks.clone();
    noisy[[1, 1, 1]] = 1.;
    row("blocks_one_flip", &blocks, &noisy, 2.);
}

pub(super) fn other_level(rng: &mut StdRng, levels: &[f64], v: f64) -> f64 {
    let i = rng.gen_range(0..levels.len());
    if levels[i] == v {
        levels[(i + 1) % levels.len()]
    } else {
        levels[i]
    }
}

pub(super) fn flips(clean: &Array3<f64>, levels: &[f64], rate: f64) -> Array3<f64> {
    let mut rng = StdRng::seed_from_u64(801);
    clean.mapv(|v| {
        if rng.r#gen::<f64>() >= rate {
            return v;
        }
        other_level(&mut rng, levels, v)
    })
}

pub(super) fn grouped_flips(
    levels: &[f64],
    offsets: &[[usize; 3]],
    rate: f64,
) -> (Array3<f64>, Array3<f64>) {
    let clean = Array3::from_shape_fn((64, 64, 64), |(z, y, x)| {
        let r2 = [z, y, x]
            .map(|i| (i as f64 - 31.5).powi(2))
            .iter()
            .sum::<f64>();
        levels[usize::from(r2 < 26.0_f64.powi(2))
            + usize::from(levels.len() == 3 && r2 < 16.0_f64.powi(2))]
    });
    let mut input = clean.clone();
    let mut rng = StdRng::seed_from_u64(901);
    for z in 1..61 {
        for y in 1..61 {
            for x in 1..61 {
                if rng.r#gen::<f64>() < rate {
                    let v = other_level(&mut rng, levels, clean[[z, y, x]]);
                    for [dz, dy, dx] in offsets {
                        input[[z + dz, y + dy, x + dx]] = v;
                    }
                }
            }
        }
    }
    (clean, input)
}

pub(super) fn beads(
    n: usize,
    rc: f64,
    t: f64,
    seed: u64,
    lv: [f64; 3],
    count: usize,
) -> Array3<f64> {
    let mut r = StdRng::seed_from_u64(seed);
    let mut v = Array3::from_elem((n, n, n), lv[0]);
    let cs: Vec<[f64; 3]> = (0..count)
        .map(|_| {
            [
                r.gen_range(rc + t..n as f64 - rc - t),
                r.gen_range(rc + t..n as f64 - rc - t),
                r.gen_range(rc + t..n as f64 - rc - t),
            ]
        })
        .collect();
    for ((z, y, x), a) in v.indexed_iter_mut() {
        for c in &cs {
            let d =
                ((z as f64 - c[0]).powi(2) + (y as f64 - c[1]).powi(2) + (x as f64 - c[2]).powi(2))
                    .sqrt();
            if d < rc {
                *a = lv[2];
            } else if d < rc + t && *a != lv[2] {
                *a = lv[1];
            }
        }
    }
    v
}

pub(super) fn random_beads(seed: u64) -> (Array3<f64>, Array3<f64>) {
    let mut r = StdRng::seed_from_u64(seed);
    let n = r.gen_range(3..=5usize);
    let mut levels: Vec<f64> = (0..n)
        .map(|_| (r.gen_range(0..40) as f64) * 6.0 + 8.0)
        .collect();
    levels.sort_by(f64::total_cmp);
    levels.dedup();
    let k = r.gen_range(0..levels.len());
    levels.swap(0, k);
    let clean = beads(
        64,
        r.gen_range(2.0..10.0),
        r.gen_range(1.0..5.0),
        seed,
        [levels[0], levels[1], *levels.last().unwrap()],
        r.gen_range(6..16usize),
    );
    let center = [0; 3].map(|_| r.gen_range(12.0..52.0));
    let mut noise = StdRng::seed_from_u64(seed + 5);
    let noisy = Array3::from_shape_fn(clean.dim(), |p @ (z, y, x)| {
        let sample: f64 = StandardNormal.sample(&mut noise);
        let r2 = [z, y, x]
            .into_iter()
            .zip(center)
            .map(|(x, c)| (x as f64 - c).powi(2))
            .sum::<f64>();
        if r2 < 64.0 {
            (clean[p] + sample * 0.5).round()
        } else {
            clean[p]
        }
    });
    (clean, noisy)
}
