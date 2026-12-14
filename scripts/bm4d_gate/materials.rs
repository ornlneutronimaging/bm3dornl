use super::super::super::beads::{beads, flips, grouped_flips, other_level};
use ndarray::Array3;
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use rand_distr::{Distribution, StandardNormal};

type V = Array3<f64>;
const N: usize = 64;

fn gauss(seed: u64, n: usize) -> V {
    let mut r = StdRng::seed_from_u64(seed);
    Array3::from_shape_simple_fn((n, n, n), || {
        let x: f64 = StandardNormal.sample(&mut r);
        x
    })
}
fn rad(n: usize, off: [f64; 3], p: (usize, usize, usize)) -> f64 {
    let c = (n as f64 - 1.0) / 2.0;
    let d = [
        p.0 as f64 - c - off[0],
        p.1 as f64 - c - off[1],
        p.2 as f64 - c - off[2],
    ];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

fn nested(n: usize, levels: &[f64], radii: &[f64], off: [f64; 3]) -> V {
    Array3::from_shape_fn((n, n, n), |p| {
        let r = rad(n, off, p);
        let mut l = levels[0];
        for (k, &rk) in radii.iter().enumerate() {
            if r < rk {
                l = levels[k + 1];
            }
        }
        l
    })
}
fn cylinders(n: usize, levels: &[f64], radii: &[f64]) -> V {
    let c = (n as f64 - 1.0) / 2.0;
    Array3::from_shape_fn((n, n, n), |(_, y, x)| {
        let r = ((y as f64 - c).powi(2) + (x as f64 - c).powi(2)).sqrt();
        let mut l = levels[0];
        for (k, &rk) in radii.iter().enumerate() {
            if r < rk {
                l = levels[k + 1];
            }
        }
        l
    })
}

fn stairs(n: usize, levels: &[f64], width: &[f64], dir: [f64; 3], off: f64) -> V {
    let nn = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    let tot: f64 = width.iter().sum();
    Array3::from_shape_fn((n, n, n), |(z, y, x)| {
        let t = ((z as f64 * dir[0] + y as f64 * dir[1] + x as f64 * dir[2]) / nn + off)
            .rem_euclid(tot);
        let mut acc = 0.0;
        let mut k = 0;
        for (i, w) in width.iter().enumerate() {
            acc += w;
            if t < acc {
                k = i;
                break;
            }
        }
        levels[k]
    })
}

fn phantom(n: usize, l: [f64; 4]) -> V {
    let c = (n as f64 - 1.0) / 2.0;
    Array3::from_shape_fn((n, n, n), |(z, y, x)| {
        let (dz, dy, dx) = (z as f64 - c, y as f64 - c, x as f64 - c);
        let mut v = l[0];
        if (dz * dz + dy * dy + dx * dx).sqrt() < 27.0 * n as f64 / 64.0 {
            v = l[1];
        }
        let s = n as f64 / 64.0;
        if ((dz - 8.0 * s) / (9.0 * s)).powi(2)
            + ((dy + 6.0 * s) / (12.0 * s)).powi(2)
            + ((dx) / (7.0 * s)).powi(2)
            < 1.0
        {
            v = l[2];
        }
        if dz.abs() < 6.0 * s && (dy - 12.0 * s).abs() < 6.0 * s && (dx + 12.0 * s).abs() < 6.0 * s
        {
            v = l[3];
        }
        v
    })
}
fn blur(v: &V, w: f64) -> V {
    let k: Vec<f64> = (-4i32..=4)
        .map(|k| (-0.5 * (k as f64 / w).powi(2)).exp())
        .collect();
    let m: f64 = k.iter().sum();
    let mut v = v.clone();
    let n = v.dim().0;
    for axis in 0..3 {
        let src = v.clone();
        for ((z, y, x), a) in v.indexed_iter_mut() {
            let mut i = [z, y, x];
            let c = i[axis] as i32;
            *a = k
                .iter()
                .enumerate()
                .map(|(j, w)| {
                    i[axis] = (c + j as i32 - 4).clamp(0, n as i32 - 1) as usize;
                    w * src[i]
                })
                .sum::<f64>()
                / m;
        }
    }
    v
}
fn quant(v: &V, hi: f64) -> V {
    v.mapv(|a| a.round().clamp(0.0, hi))
}
fn noisy(clean: &V, sd: f64, seed: u64, hi: f64) -> V {
    let g = gauss(seed, clean.dim().0);
    quant(&(clean + &(g * sd)), hi)
}

fn tri(t: f64) -> f64 {
    let u = t.rem_euclid(2.0);
    if u < 1.0 { u } else { 2.0 - u }
}
fn layout(kind: u32) -> V {
    let n = N;
    Array3::from_shape_fn((n, n, n), |(z, y, x)| {
        let (zf, yf, xf) = (z as f64, y as f64, x as f64);
        match kind {
            1 => {
                let lv = [30., 110., 190.];
                let w = [14., 10., 12.];
                let tot = 36.0;
                let (d, off) = if xf < 31.7 {
                    ((zf * 1.0 + yf * 0.37 + xf * 0.21) / 1.1747, 3.3)
                } else {
                    ((zf * 0.2 + yf * 1.0 + xf * 0.55) / 1.1572, 7.9)
                };
                let t = (d + off).rem_euclid(tot);
                let mut a = 0.0;
                let mut k = 2;
                for (i, ww) in w.iter().enumerate() {
                    a += ww;
                    if t < a {
                        k = i;
                        break;
                    }
                }
                lv[k]
            }

            2 => {
                let bar = |c: [f64; 3], h: [f64; 3], m: f64| {
                    (zf - c[0]).abs() < h[0] + m
                        && (yf - c[1]).abs() < h[1] + m
                        && (xf - c[2]).abs() < h[2] + m
                };
                if bar([20.3, 18.6, 20.1], [5.2, 6.1, 5.4], 0.0) {
                    200.
                } else if bar([20.3, 18.6, 20.1], [5.2, 6.1, 5.4], 3.0) {
                    120.
                } else if bar([44.1, 41.7, 40.2], [6.0, 5.3, 6.3], 0.0) {
                    60.
                } else if bar([44.1, 41.7, 40.2], [6.0, 5.3, 6.3], 2.5) {
                    150.
                } else if bar([20.0, 45.0, 44.0], [4.1, 4.1, 4.1], 0.0) {
                    250.
                } else {
                    10.
                }
            }

            3 => {
                let h = 24.0 + 9.0 * tri(xf / 17.3) + 5.0 * tri(yf / 23.1 + 0.3);
                let k = ((zf - h) / 5.0).floor();
                (20.0 + 25.0 * k.clamp(-3.0, 7.0).rem_euclid(9.0)).min(250.0)
            }

            _ => {
                let (pz, py, px) = (z / 16, y / 16, x / 16);
                let odd = (pz + py + px) % 2 == 1;
                if odd {
                    40.0 + 3.0 * (x % 16) as f64 + 2.0 * (y % 16) as f64
                } else {
                    let h = ((z * 7349 + y * 1013 + x * 31 + pz * 17) % 5) as f64;
                    120.0 + 2.0 * h
                }
            }
        }
    })
}

pub(super) fn compact_clusters(row: &impl Fn(&str, &V, &V, f64)) {
    let levels = [10., 100., 200.];
    let clean = nested(N, &levels, &[26., 16.], [0.; 3]);
    let plus = [[0, 1, 1], [0, 0, 1], [0, 2, 1], [0, 1, 0], [0, 1, 2]];
    let cube: Vec<_> = (0..27).map(|i| [i / 9, i / 3 % 3, i % 3]).collect();
    for (name, offsets, seed, rate) in [
        ("cluster_plus5", &plus[..], 1501, 0.004),
        ("cluster_plate3x3", &cube[9..18], 1701, 0.002),
        ("cluster_cube3", &cube[..], 1701, 0.001),
    ] {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut input = clean.clone();
        for z in 1..N - 6 {
            for y in 1..N - 6 {
                for x in 1..N - 6 {
                    if rng.r#gen::<f64>() < rate {
                        let v = other_level(&mut rng, &levels, clean[[z, y, x]]);
                        for [dz, dy, dx] in offsets {
                            input[[z + dz, y + dy, x + dx]] = v;
                        }
                    }
                }
            }
        }
        row(name, &clean, &input, 200.);
    }
}

pub(super) fn grouped(row: &impl Fn(&str, &V, &V, f64)) {
    let block: Vec<_> = (0..8).map(|i| [i / 4, i / 2 % 2, i % 2]).collect();
    for levels in [&[0., 100.][..], &[10., 100., 200.]] {
        let peak = *levels.last().unwrap();
        for (name, rate, offsets) in [
            ("single", 0.01, &[[0; 3]][..]),
            ("pair-x", 0.005, &[[0; 3], [0, 0, 1]]),
            ("pair-diag", 0.005, &[[0; 3], [1, 1, 0]]),
            ("line3", 0.003, &[[0; 3], [0, 0, 1], [0, 0, 2]]),
            ("cluster2", 0.0005, &block),
        ] {
            let (clean, input) = grouped_flips(levels, offsets, rate);
            row(
                &format!("grouped_901_{}_{name}", levels.len()),
                &clean,
                &input,
                peak,
            );
        }
        let clean = nested(32, levels, &[13., 8.][..levels.len() - 1], [0.; 3]);
        let mut rng = StdRng::seed_from_u64(901);
        for length in 1..=8 {
            // The upper half of the 3³ stencil contains one of each antipodal pair.
            for i in 14..27 {
                let [z, y, x] = [i / 9 - 1, i / 3 % 3 - 1, i % 3 - 1];
                let mut starts: Vec<_> = clean
                    .indexed_iter()
                    .map(|((a, b, c), _)| [a as i32, b as i32, c as i32])
                    .collect();
                starts.shuffle(&mut rng);
                let mut starts = starts.into_iter();
                let mut input = clean.clone();
                let mut changed = 0;
                for rate in [0.005, 0.01, 0.02, 0.05, 0.075, 0.1] {
                    // Non-overlapping runs in one material give the requested fraction of flipped voxels.
                    while changed < (rate * clean.len() as f64).round() as usize {
                        let [a, b, c] = starts.next().unwrap();
                        let line = || {
                            (0..length).map(|i| {
                                [
                                    (a + i * z) as usize,
                                    (b + i * y) as usize,
                                    (c + i * x) as usize,
                                ]
                            })
                        };
                        let level = clean[line().next().unwrap()];
                        if line().all(|p| clean.get(p) == Some(&level) && input[p] == level) {
                            let v = other_level(&mut rng, levels, level);
                            for p in line() {
                                input[p] = v;
                                changed += 1;
                            }
                        }
                    }
                    row(
                        &format!(
                            "grouped_run_{}_len{length}_{z}_{y}_{x}_{rate}",
                            levels.len()
                        ),
                        &clean,
                        &input,
                        peak,
                    );
                }
                if length == 1 {
                    break;
                }
            }
        }
    }
}

pub(super) fn cases(row: &impl Fn(&str, &V, &V, f64)) {
    super::super::super::beads::boundary_cases(row);
    compact_clusters(row);
    grouped(row);
    let binary = [0., 1.];
    let grey = [10., 150.];
    let three = [10., 100., 200.];
    let five = [10., 70., 130., 190., 250.];
    for (name, clean, levels) in [
        ("binary", nested(N, &binary, &[26.], [0.; 3]), &binary[..]),
        ("grey", nested(N, &grey, &[26.], [0.; 3]), &grey),
        ("nested", nested(N, &three, &[26., 18.], [0.; 3]), &three),
        ("beads", beads(N, 6., 3., 3, three, 12), &three),
        (
            "stairs",
            stairs(N, &five, &[13.; 5], [1., 0.6, 0.3], 0.),
            &five,
        ),
    ] {
        for rate in [0.0005, 0.002, 0.005, 0.01, 0.02, 0.05, 0.075, 0.1] {
            row(
                &format!("flips_{name}_{rate}"),
                &clean,
                &flips(&clean, levels, rate),
                *levels.last().unwrap(),
            );
        }
    }
    {
        let fx: Vec<(&str, V)> = vec![
            ("phantom10/100/200/40", phantom(N, [10., 100., 200., 40.])),
            (
                "nested10/100/200",
                nested(N, &[10., 100., 200.], &[26., 18.], [0.; 3]),
            ),
            ("cyl0/100/200", cylinders(N, &[0., 100., 200.], &[26., 16.])),
            (
                "oblslab50/120/200",
                stairs(N, &[50., 120., 200.], &[20., 20., 24.], [1., 0.6, 0.3], 0.0),
            ),
            (
                "two-level sphere10/150",
                nested(N, &[10., 150.], &[26.], [0.; 3]),
            ),
        ];
        for (n, c) in &fx {
            for sd in [0.0, 0.2, 0.35] {
                let i = if sd == 0.0 {
                    c.clone()
                } else {
                    noisy(c, sd, 7, 255.)
                };
                row(&format!("{n} sd={sd}"), c, &i, 255.);
            }
        }
    }
    {
        let sets: Vec<[f64; 3]> = vec![
            [10., 100., 200.],
            [200., 100., 10.],
            [10., 200., 100.],
            [100., 10., 200.],
            [10., 30., 250.],
            [10., 240., 250.],
            [0., 1., 2.],
            [0., 2., 4.],
            [0., 3., 6.],
            [0., 5., 10.],
            [0., 10., 20.],
            [100., 101., 102.],
            [100., 150., 100.],
            [10., 11., 250.],
            [0., 128., 129.],
            [0., 1., 0.],
            [0., 2., 0.],
        ];
        for l in sets {
            let c = nested(N, &l, &[26., 18.], [0.; 3]);
            for sd in [0.0, 0.15, 0.2, 0.3, 0.5] {
                let i = if sd == 0.0 {
                    c.clone()
                } else {
                    noisy(&c, sd, 11, 255.)
                };
                row(&format!("lv{:?} sd={sd}", l), &c, &i, 255.);
            }
        }
    }
    {
        for th in [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0] {
            let c = nested(N, &[10., 100., 200.], &[26., 26.0 - th], [0.; 3]);
            for sd in [0.0, 0.2] {
                let i = if sd == 0.0 {
                    c.clone()
                } else {
                    noisy(&c, sd, 5, 255.)
                };
                row(&format!("shell th={th} sd={sd}"), &c, &i, 255.);
            }
        }
        for w in [1.0, 2.0, 3.0, 4.0, 5.0, 8.0, 16.0] {
            for (dn, d) in [
                ("x", [0., 0., 1.]),
                ("y", [0., 1., 0.]),
                ("z", [1., 0., 0.]),
                ("obl", [1., 0.6, 0.3]),
                ("diag", [1., 1., 1.]),
            ] {
                let lv = [10., 70., 130., 190., 250.];
                let c = stairs(N, &lv, &[w; 5], d, 0.0);
                for sd in [0.0, 0.2] {
                    let i = if sd == 0.0 {
                        c.clone()
                    } else {
                        noisy(&c, sd, 5, 255.)
                    };
                    row(&format!("stairs w={w} dir={dn} sd={sd}"), &c, &i, 255.);
                }
            }
        }
        for (k, off) in [
            [0., 0., 0.],
            [0.5, 0., 0.],
            [0.3, 0.7, 1.1],
            [1., 1., 1.],
            [2., 0., 0.],
            [3.5, 0.2, 0.9],
        ]
        .iter()
        .enumerate()
        {
            let c = nested(N, &[10., 100., 200.], &[26., 14.], *off);
            for sd in [0.0, 0.2] {
                let i = if sd == 0.0 {
                    c.clone()
                } else {
                    noisy(&c, sd, 5, 255.)
                };
                row(&format!("gridoff#{k} sd={sd}"), &c, &i, 255.);
            }
        }

        for (nm, lv, wd) in [
            ("up+down eq", [10., 200., 10.], [20., 24., 20.]),
            ("up big,down small", [10., 200., 190.], [20., 24., 20.]),
            ("peak", [10., 200., 120.], [20., 6., 38.]),
            ("thin ridge", [10., 200., 10.], [30., 2., 32.]),
            ("thin ridge1", [10., 200., 10.], [30., 1., 33.]),
            ("thin valley", [200., 10., 200.], [30., 2., 32.]),
        ] {
            for (dn, d) in [("x", [0., 0., 1.]), ("obl", [1., 0.6, 0.3])] {
                let c = stairs(N, &lv, &wd, d, 0.0);
                for sd in [0.0, 0.2] {
                    let i = if sd == 0.0 {
                        c.clone()
                    } else {
                        noisy(&c, sd, 5, 255.)
                    };
                    row(&format!("{nm} dir={dn} sd={sd}"), &c, &i, 255.);
                }
            }
        }
    }
    {
        let fx: Vec<(&str, V)> = vec![
            (
                "nested10/100/200",
                nested(N, &[10., 100., 200.], &[26., 18.], [0.; 3]),
            ),
            ("phantom", phantom(N, [10., 100., 200., 40.])),
            ("two-level", nested(N, &[10., 150.], &[26.], [0.; 3])),
            (
                "flat3 slabs",
                stairs(N, &[10., 100., 200.], &[21., 21., 22.], [0., 0., 1.], 0.0),
            ),
        ];
        for (n, c) in &fx {
            for sd in [
                0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.7, 1.0, 2.0, 5.0,
            ] {
                for seed in [1u64, 2] {
                    let i = noisy(c, sd, seed, 255.);
                    row(&format!("{n} sd={sd} s{seed}"), c, &i, 255.);
                }
            }
        }
        for (n, c) in &fx {
            let c = c.mapv(|x| x / 255.);
            for sd in [0.0, 1e-5, 1e-4, 1e-3, 1e-2] {
                let i = if sd == 0.0 {
                    c.clone()
                } else {
                    &c + &(gauss(3, N) * sd)
                };
                row(&format!("float {n} sd={sd}"), &c, &i, 1.);
            }
        }
    }
    {
        let ph = phantom(N, [10., 100., 200., 40.]);
        for w in [0.3, 0.6, 1.0, 1.5] {
            let c = blur(&ph, w);
            for sd in [0.0, 0.2, 0.35] {
                let i = if sd == 0.0 {
                    quant(&c, 255.)
                } else {
                    noisy(&c, sd, 9, 255.)
                };
                row(&format!("blur{w} sd={sd}"), &c, &i, 255.);
            }
        }
        for (wl, sd) in [
            (57.0, 0.0),
            (57.0, 1e-8),
            (57.0, 1e-4),
            (57.0, 0.03),
            (114.0, 0.01),
        ] {
            let tau = std::f64::consts::TAU;
            let c = Array3::from_shape_fn((N, N, N), |(z, y, x)| {
                0.5 + 0.15
                    * ((tau * x as f64 / wl).sin()
                        + (tau * y as f64 / wl + 1.0).sin()
                        + (tau * z as f64 / wl + 2.0).sin())
            });
            let co = Array3::from_shape_fn((N, N, N), |(z, y, x)| {
                0.5 + 0.45
                    * ((tau * (x as f64 + 2.0 * y as f64 + 3.0 * z as f64) / 14f64.sqrt() / wl)
                        .sin())
            });
            for (nm, cc) in [("3axis", c), ("oblique", co)] {
                let i = if sd == 0.0 {
                    cc.clone()
                } else {
                    &cc + &(gauss(4, N) * sd)
                };
                row(&format!("sin wl={wl} {nm} sd={sd}"), &cc, &i, 1.);
            }
        }
    }
    {
        for rc in [2.0, 3.0, 4.0, 6.0, 10.0] {
            for t in [1.0, 2.0, 3.0, 5.0] {
                let c = beads(N, rc, t, 3, [10., 100., 200.], 12);
                for sd in [0.0, 0.2] {
                    let i = if sd == 0.0 {
                        c.clone()
                    } else {
                        noisy(&c, sd, 5, 255.)
                    };
                    row(&format!("beads core={rc} coat={t} sd={sd}"), &c, &i, 255.);
                }
            }
        }
        for r in [3.0, 4.0, 6.0, 8.0, 12.0] {
            let c = nested(N, &[10., 100., 200.], &[26., r], [0.; 3]);
            for sd in [0.0, 0.2] {
                let i = if sd == 0.0 {
                    c.clone()
                } else {
                    noisy(&c, sd, 5, 255.)
                };
                row(&format!("nested inner r={r} sd={sd}"), &c, &i, 255.);
            }
        }
    }
    {
        let c = nested(N, &[10., 100., 200.], &[26., 18.], [0.; 3]);
        let g = gauss(21, N);
        for (nm, lo, hi) in [
            ("noise only in middle shell", 18.0, 26.0),
            ("noise only in core", 0.0, 18.0),
            ("noise only in background", 26.0, 99.0),
            ("noise everywhere", 0.0, 99.0),
        ] {
            for sd in [0.2, 0.3, 0.5] {
                let i = Array3::from_shape_fn((N, N, N), |p| {
                    let r = rad(N, [0.; 3], p);
                    let a = c[[p.0, p.1, p.2]]
                        + if r >= lo && r < hi {
                            sd * g[[p.0, p.1, p.2]]
                        } else {
                            0.0
                        };
                    a.round()
                });
                row(&format!("{nm} sd={sd}"), &c, &i, 255.);
            }
        }

        for rate in [0.005, 0.02, 0.05, 0.15] {
            let mut r = StdRng::seed_from_u64(33);
            use rand::Rng;
            let i = c.mapv(|a| if r.r#gen::<f64>() < rate { a + 1.0 } else { a });
            row(&format!("sparse +1 counts rate={rate}"), &c, &i, 255.);
        }

        let c2 = nested(N, &[5., 20., 50.], &[26., 18.], [0.; 3]);
        let mut r = StdRng::seed_from_u64(77);
        use rand_distr::Poisson;
        let i = c2.mapv(|a| Poisson::new(a).unwrap().sample(&mut r));
        row("poisson counts 5/20/50", &c2, &i, 50.);
    }
    {
        let g = gauss(21, N);
        let fx: Vec<(&str, V, f64, f64)> = vec![
            (
                "3lvl core",
                nested(N, &[10., 100., 200.], &[26., 18.], [0.; 3]),
                0.0,
                18.0,
            ),
            (
                "3lvl shell",
                nested(N, &[10., 100., 200.], &[26., 18.], [0.; 3]),
                18.0,
                26.0,
            ),
            (
                "3lvl bg",
                nested(N, &[10., 100., 200.], &[26., 18.], [0.; 3]),
                26.0,
                99.0,
            ),
            (
                "2lvl core",
                nested(N, &[10., 200.], &[18.], [0.; 3]),
                0.0,
                18.0,
            ),
            (
                "2lvl bg",
                nested(N, &[10., 200.], &[18.], [0.; 3]),
                18.0,
                99.0,
            ),
        ];
        for (nm, c, lo, hi) in &fx {
            for sd in [0.35, 0.4, 0.5, 0.6, 0.7, 1.0, 2.0] {
                let i = Array3::from_shape_fn((N, N, N), |p| {
                    let r = rad(N, [0.; 3], p);
                    let a = c[[p.0, p.1, p.2]]
                        + if r >= *lo && r < *hi {
                            sd * g[[p.0, p.1, p.2]]
                        } else {
                            0.0
                        };
                    a.round()
                });
                row(&format!("{nm} local sd={sd}"), c, &i, 255.);
            }
        }
    }
    {
        let g = gauss(41, N);
        let c = (N as f64 - 1.0) / 2.0;
        for (rb, hb) in [(18.0f64, 20usize), (22.0, 24), (26.0, 28), (28.0, 36)] {
            let clean = Array3::from_shape_fn((N, N, N), |(z, y, x)| {
                let r = ((y as f64 - c).powi(2) + (x as f64 - c).powi(2)).sqrt();
                let zin = (z as f64 - c).abs() < hb as f64 / 2.0 + 10.0;
                if r >= rb || !zin {
                    0.0
                } else if (y as f64 - c).abs() < 6.0
                    && (x as f64 - c).abs() < 6.0
                    && (z as f64 - c).abs() < 6.0
                {
                    1.0
                } else {
                    0.4 + 0.2 * (x as f64 / N as f64)
                }
            });
            for sd in [0.0005, 0.002, 0.01, 0.05] {
                let i = Array3::from_shape_fn((N, N, N), |p| {
                    let v = clean[[p.0, p.1, p.2]];
                    if v > 0.0 && v < 1.0 {
                        v + sd * g[[p.0, p.1, p.2]]
                    } else {
                        v
                    }
                });
                row(
                    &format!("float body rb={rb} hb={hb} sd={sd}"),
                    &clean,
                    &i,
                    1.,
                );
            }

            let c8 = clean.mapv(|v| (v * 255.0).round());
            for sd in [0.5, 1.0, 3.0] {
                let i = Array3::from_shape_fn((N, N, N), |p| {
                    let v = c8[[p.0, p.1, p.2]];
                    if v > 0.0 && v < 255.0 {
                        (v + sd * g[[p.0, p.1, p.2]]).round().clamp(0., 255.)
                    } else {
                        v
                    }
                });
                row(&format!("8bit body rb={rb} hb={hb} sd={sd}"), &c8, &i, 255.);
            }
        }
    }
    {
        let g = gauss(21, N);
        let c = nested(N, &[10., 100., 200.], &[26., 18.], [0.; 3]).mapv(|x| x / 255.);
        for (nm, lo, hi) in [
            ("shell", 18.0, 26.0),
            ("core", 0.0, 18.0),
            ("bg", 26.0, 99.0),
        ] {
            for sd in [1e-4, 1e-3, 1e-2, 5e-2] {
                let i = Array3::from_shape_fn((N, N, N), |p| {
                    let r = rad(N, [0.; 3], p);
                    c[[p.0, p.1, p.2]]
                        + if r >= lo && r < hi {
                            sd * g[[p.0, p.1, p.2]]
                        } else {
                            0.0
                        }
                });
                row(&format!("float noise only in {nm} sd={sd}"), &c, &i, 1.);
            }
        }
    }
    {
        let g = gauss(301, N);
        for kind in 1..=4u32 {
            let c = layout(kind);
            let loc = |sd: f64, round: bool| {
                Array3::from_shape_fn((N, N, N), |p| {
                    let r = ((p.0 as f64 - 21.0).powi(2)
                        + (p.1 as f64 - 41.0).powi(2)
                        + (p.2 as f64 - 33.0).powi(2))
                    .sqrt();
                    let a = c[[p.0, p.1, p.2]]
                        + if r < 7.0 {
                            sd * g[[p.0, p.1, p.2]]
                        } else {
                            0.0
                        };
                    if round { a.round() } else { a }
                })
            };
            row(&format!("L{kind} clean"), &c, &c, 255.);
            for sd in [0.3, 0.5, 1.0] {
                let i = loc(sd, true);
                row(&format!("L{kind} local rounded sd={sd}"), &c, &i, 255.);
            }
            let cg = c.mapv(|x| x / 255.);
            row(&format!("L{kind} float clean"), &cg, &cg, 1.);
            for sd in [1e-3, 1e-2] {
                let i = Array3::from_shape_fn((N, N, N), |p| {
                    let r = ((p.0 as f64 - 21.0).powi(2)
                        + (p.1 as f64 - 41.0).powi(2)
                        + (p.2 as f64 - 33.0).powi(2))
                    .sqrt();
                    cg[[p.0, p.1, p.2]]
                        + if r < 7.0 {
                            sd * g[[p.0, p.1, p.2]]
                        } else {
                            0.0
                        }
                });
                row(&format!("L{kind} float local sd={sd}"), &cg, &i, 1.);
            }

            let i = noisy(&c, 0.3, 302, 255.);
            row(&format!("L{kind} global rounded sd=0.3"), &c, &i, 255.);
        }
    }
    {
        let fx: Vec<(&str, V)> = vec![
            (
                "nested10/100/200",
                nested(N, &[10., 100., 200.], &[26., 18.], [0.; 3]),
            ),
            ("two-level", nested(N, &[10., 150.], &[26.], [0.; 3])),
            (
                "flat3 slabs",
                stairs(N, &[10., 100., 200.], &[21., 21., 22.], [0., 0., 1.], 0.0),
            ),
        ];
        for (n, c) in &fx {
            for sd in [0.05, 0.08, 0.1, 0.12] {
                for seed in [1u64, 2, 3, 4, 5, 6] {
                    let i = noisy(c, sd, seed, 255.);
                    let nj = (&i - c).iter().filter(|x| x.abs() > 0.5).count();
                    row(&format!("{n} sd={sd} s{seed} nonzero={nj}"), c, &i, 255.);
                }
            }
        }
    }
    {
        use rand::Rng;
        let qs = 1000u64..1040;
        for seed in qs {
            let mut r = StdRng::seed_from_u64(seed);
            let kind = seed % 4;
            let nl = r.gen_range(3..=5usize);
            let mut lv: Vec<f64> = (0..nl)
                .map(|_| (r.gen_range(0..40) as f64) * 6.0 + 8.0)
                .collect();
            lv.sort_by(|a, b| a.partial_cmp(b).unwrap());
            lv.dedup();
            if kind % 2 == 1 {
                let k = r.gen_range(0..lv.len());
                lv.swap(0, k);
            }
            let c = match kind {
                0 | 1 => {
                    let w: Vec<f64> = (0..lv.len()).map(|_| r.gen_range(3.0..16.0)).collect();
                    let d = [
                        r.gen_range(-1.0..1.0),
                        r.gen_range(-1.0..1.0),
                        r.gen_range(0.2..1.0),
                    ];
                    let off = r.gen_range(0.0..30.0);
                    stairs(N, &lv, &w, d, off)
                }
                2 => {
                    let mut radii: Vec<f64> =
                        (0..lv.len() - 1).map(|_| r.gen_range(4.0..28.0)).collect();
                    radii.sort_by(|a, b| b.partial_cmp(a).unwrap());
                    let off = [
                        r.gen_range(-3.0..3.0),
                        r.gen_range(-3.0..3.0),
                        r.gen_range(-3.0..3.0),
                    ];
                    nested(N, &lv, &radii, off)
                }
                _ => beads(
                    N,
                    r.gen_range(2.0..10.0),
                    r.gen_range(1.0..5.0),
                    seed,
                    [lv[0], lv[1.min(lv.len() - 1)], *lv.last().unwrap()],
                    r.gen_range(6..16usize),
                ),
            };
            let tag = format!("Q{seed} kind={kind} levels={:?}", lv);
            row(&format!("{tag} clean"), &c, &c, 255.);
            let g = gauss(seed + 5, N);
            let ctr = [
                r.gen_range(12.0..52.0),
                r.gen_range(12.0..52.0),
                r.gen_range(12.0..52.0),
            ];
            let i = Array3::from_shape_fn((N, N, N), |p| {
                let d = ((p.0 as f64 - ctr[0]).powi(2)
                    + (p.1 as f64 - ctr[1]).powi(2)
                    + (p.2 as f64 - ctr[2]).powi(2))
                .sqrt();
                (c[[p.0, p.1, p.2]]
                    + if d < 8.0 {
                        0.5 * g[[p.0, p.1, p.2]]
                    } else {
                        0.0
                    })
                .round()
            });
            row(&format!("{tag} local sd0.5 r8"), &c, &i, 255.);
            let i = noisy(&c, 0.3, seed + 9, 255.);
            row(&format!("{tag} global sd0.3"), &c, &i, 255.);
        }
    }
    {
        let smooth = |v: &mut V| {
            let d = v.dim();
            for axis in 0..3 {
                let b = v.clone();
                let n = [d.0, d.1, d.2][axis];
                for ((z, y, x), a) in v.indexed_iter_mut() {
                    let i = [z, y, x];
                    let mut i1 = i;
                    i1[axis] = (i[axis] + n - 1) % n;
                    let mut i2 = i;
                    i2[axis] = (i[axis] + 1) % n;
                    *a = (b[i1] + 2.0 * *a + b[i2]) / 6f64.sqrt();
                }
            }
        };
        for (nm, sh, seed, passes) in [
            ("32^3 x5 s777", (32usize, 32usize, 32usize), 777u64, 5usize),
            ("32x64x64 x5 s778", (32, 64, 64), 778, 5),
            ("32x64x64 x6 s779", (32, 64, 64), 779, 6),
            ("32x64x64 x7 s779", (32, 64, 64), 779, 7),
            ("32x64x64 x8 s779", (32, 64, 64), 779, 8),
            ("32x64x64 x9 s779", (32, 64, 64), 779, 9),
            ("32x64x64 x9 s780", (32, 64, 64), 780, 9),
            ("32x64x64 x10 s781", (32, 64, 64), 781, 10),
        ] {
            let mut r = StdRng::seed_from_u64(seed);
            let mut v = Array3::from_shape_simple_fn(sh, || {
                let x: f64 = StandardNormal.sample(&mut r);
                x * 0.01
            });
            for _ in 0..passes {
                smooth(&mut v);
            }
            row(nm, &V::zeros(sh), &v, 1.0);
        }
    }
    {
        for &rate in &[0.05f64, 0.1, 0.15, 0.2, 0.25] {
            for k in 0..6u64 {
                let side = 24usize;
                let mut r = StdRng::seed_from_u64(101 * 100 + k + rate.to_bits() % 97);
                let v = Array3::from_shape_fn((side, side, side), |_| {
                    let x: f64 = rand::Rng::r#gen(&mut r);
                    let mut kk = 0.0;
                    let mut p = (-rate).exp();
                    let mut c = p;
                    while x > c && kk < 30.0 {
                        kk += 1.0;
                        p *= rate / kk;
                        c += p;
                    }
                    kk
                });
                let clean = Array3::from_elem((side, side, side), rate);
                row(&format!("poisson rate={rate} k={k}"), &clean, &v, 1.);
            }
        }
    }
    {
        let tau = std::f64::consts::TAU;
        let sinus = Array3::from_shape_fn((N, N, N), |(z, y, x)| {
            0.5 + 0.15
                * ((tau * x as f64 / 57.0).sin()
                    + (tau * y as f64 / 57.0 + 1.0).sin()
                    + (tau * z as f64 / 57.0 + 2.0).sin())
        });
        let fx: Vec<(&str, V)> = vec![
            ("sinus", sinus.clone()),
            ("sinus+1e-4", &sinus + &(gauss(4, N) * 1e-4)),
            (
                "nested",
                nested(N, &[10., 100., 200.], &[26., 18.], [0.; 3]),
            ),
            ("white", gauss(5, N)),
        ];
        for (n, c) in &fx {
            for (tag, val) in [("NaN", f64::NAN), ("inf", f64::INFINITY)] {
                for pos in [[32usize, 32, 32], [3, 3, 3]] {
                    let mut v = c.clone();
                    v[pos] = val;
                    row(&format!("{n} {tag} at {pos:?}"), c, &v, 1.0);
                }
            }
        }
    }
}
