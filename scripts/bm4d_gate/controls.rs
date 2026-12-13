use ndarray::Array3;
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, StandardNormal};
type V = Array3<f64>;
const SH: (usize, usize, usize) = (32, 64, 64);

fn white(seed: u64, sh: (usize, usize, usize)) -> V {
    let mut r = StdRng::seed_from_u64(seed);
    Array3::from_shape_simple_fn(sh, || {
        let x: f64 = StandardNormal.sample(&mut r);
        x
    })
}

fn corr(seed: u64, rho: f64) -> V {
    let raw = white(seed, (SH.0, SH.1 + 2, SH.2 + 2));
    let c = (1.0 - (1.0 - 2.0 * rho * rho).sqrt()) / (2.0 * rho);
    Array3::from_shape_fn(SH, |(z, y, x)| {
        let line = |j: usize| raw[[z, j, x + 1]] + c * (raw[[z, j, x]] + raw[[z, j, x + 2]]);
        (line(y + 1) + c * (line(y) + line(y + 2))) / (1.0 + 2.0 * c * c)
    })
}
fn ct_like() -> V {
    Array3::from_shape_fn(SH, |(z, y, x)| {
        let (dy, dx) = (y as f64 - 32., x as f64 - 32.);
        let rr = (dy * dy + dx * dx).sqrt();
        let body = if rr < 26.0 {
            0.6 + 0.3 * (1.0 - (rr / 26.0).powi(2))
        } else {
            0.02
        };
        body + 0.002 * z as f64
            + if ((dy - 8.).powi(2) + (dx + 6.).powi(2)) < 16.0 {
                0.15
            } else {
                0.0
            }
    })
}

pub(super) fn cases(row: &impl Fn(&str, &V, &V, f64)) {
    for seed in [101u64, 202] {
        let n = white(seed, SH);
        let info = |name: &str, a: &V, b: &V| row(&format!("control_{seed}_{name}"), a, b, 1.);
        for &rho in &[0.0, 0.3, 0.5] {
            for &ls in &[0.005, 0.02, 0.1] {
                let cn = if rho == 0.0 {
                    n.clone()
                } else {
                    corr(seed + 3, rho)
                };
                let g = Array3::from_shape_fn(SH, |(_, y, x)| {
                    0.2 + 0.6 * (x as f64 / 63.0) + 0.1 * (y as f64 / 63.0)
                });
                info(
                    &format!("I gradient rho={rho} latent={ls}"),
                    &g,
                    &(&g + &(&cn * ls)),
                );
                let c = ct_like();
                info(
                    &format!("I ct-like rho={rho} latent={ls}"),
                    &c,
                    &(&c + &(&cn * ls)),
                );
            }
        }
        for &c in &[0.3, 0.7] {
            for &sd0 in &[seed + 9, seed + 9000] {
                let raw = white(sd0, (SH.0 + 2, SH.1 + 2, SH.2 + 2));
                let nz = Array3::from_shape_fn(SH, |(z, y, x)| {
                    let mut a = 0.0;
                    for dz in 0..3 {
                        for dy in 0..3 {
                            for dx in 0..3 {
                                let w = (if dz == 1 { 1.0 } else { c })
                                    * (if dy == 1 { 1.0 } else { c })
                                    * (if dx == 1 { 1.0 } else { c });
                                a += w * raw[[z + dz, y + dy, x + dx]];
                            }
                        }
                    }
                    a / (1.0 + 2.0 * c * c).powf(1.5)
                });
                let sdn = (nz.iter().map(|v| v * v).sum::<f64>() / nz.len() as f64).sqrt();
                let nz = nz.mapv(|v| v / sdn);
                for &ls in &[0.01, 0.05] {
                    let g = Array3::from_shape_fn(SH, |(_, y, x)| {
                        0.2 + 0.6 * (x as f64 / 63.0) + 0.1 * (y as f64 / 63.0)
                    });
                    let w = Array3::from_shape_fn(SH, |(z, y, x)| {
                        0.5 + 0.5
                            * (std::f64::consts::TAU * ((x + 2 * y + 3 * z) as f64)
                                / (57.0 * 14f64.sqrt()))
                            .sin()
                    });
                    let z0 = Array3::zeros(SH);
                    let tag = if sd0 == seed + 9 { "A" } else { "B" };
                    info(
                        &format!("R1{tag} pure c={c} ls={ls}"),
                        &z0,
                        &(&z0 + &(&nz * ls)),
                    );
                    info(
                        &format!("R1{tag} gradient c={c} ls={ls}"),
                        &g,
                        &(&g + &(&nz * ls)),
                    );
                    info(
                        &format!("R1{tag} wave c={c} ls={ls}"),
                        &w,
                        &(&w + &(&nz * ls)),
                    );
                    info(
                        &format!("R1{tag} ct-like c={c} ls={ls}"),
                        &ct_like(),
                        &(&ct_like() + &(&nz * ls)),
                    );
                }
            }
        }
        let sh = (24usize, 24usize, 24usize);
        for &lam in &[0.02f64, 0.05] {
            let mut r = StdRng::seed_from_u64(seed + 5);
            let pois = Array3::from_shape_fn(sh, |_| {
                let x: f64 = rand::Rng::r#gen(&mut r);
                let mut k = 0.0;
                let mut p = (-lam).exp();
                let mut c = p;
                while x > c && k < 20.0 {
                    k += 1.0;
                    p *= lam / k;
                    c += p;
                }
                k
            });
            let truth = Array3::from_elem(sh, lam);

            info(&format!("counts_{lam}"), &truth, &pois);
        }
        let step = Array3::from_shape_fn(sh, |(_, _, x)| if x >= 12 { 10.0 } else { 0.0 });
        info("step", &step, &step);
        for &lam in &[0.05f64] {
            let sh = (32usize, 32usize, 32usize);
            let mut r = StdRng::seed_from_u64(seed + 6);
            let mut clean = Array3::<f64>::zeros(sh);
            let mut noisy = Array3::<f64>::zeros(sh);
            for ((z, y, x), c) in clean.indexed_iter_mut() {
                if z >= 16 {
                    *c = if (8..24).contains(&y) && (8..24).contains(&x) && (20..28).contains(&z) {
                        10.0
                    } else {
                        0.0
                    };
                } else {
                    *c = lam;
                }
            }
            for ((z, y, x), v) in noisy.indexed_iter_mut() {
                if z >= 16 {
                    *v = clean[[z, y, x]];
                } else {
                    let u: f64 = rand::Rng::r#gen(&mut r);
                    let mut k = 0.0;
                    let mut p = (-lam).exp();
                    let mut cc = p;
                    while u > cc && k < 20.0 {
                        k += 1.0;
                        p *= lam / k;
                        cc += p;
                    }
                    *v = k;
                }
            }
            info("half counts", &clean, &noisy);
        }
        let mut r = StdRng::seed_from_u64(seed + 77);
        for t in 0..6 {
            let u: Vec<f64> = (0..3)
                .map(|_| {
                    let x: f64 = StandardNormal.sample(&mut r);
                    x
                })
                .collect();
            let nn = (u.iter().map(|v| v * v).sum::<f64>()).sqrt();
            let dir = [u[0] / nn, u[1] / nn, u[2] / nn];
            let ph: f64 = rand::Rng::r#gen::<f64>(&mut r) * std::f64::consts::TAU;
            for &period in &[14., 20., 28., 40.0, 80.0, 160.0] {
                let wv = Array3::from_shape_fn(SH, |(z, y, x)| {
                    0.5 + 0.5
                        * (std::f64::consts::TAU
                            * (dir[0] * z as f64 + dir[1] * y as f64 + dir[2] * x as f64)
                            / period
                            + ph)
                            .sin()
                });
                for &ls in &[0.0, 0.01, 0.03] {
                    let noisy = &wv + &(&n * ls);
                    info(&format!("oblique_{t}_{period}_{ls}"), &wv, &noisy);
                }
            }
        }
        for &ls in &[0.0, 0.01, 0.03] {
            let sep = Array3::from_shape_fn(SH, |(z, y, x)| {
                0.5 + 0.25
                    * ((std::f64::consts::TAU * z as f64 / 70.0 + 0.3).sin()
                        + (std::f64::consts::TAU * y as f64 / 90.0 + 1.1).sin()
                            * (std::f64::consts::TAU * x as f64 / 110.0 + 2.0).sin())
            });
            let noisy = &sep + &(&n * ls);
            info(&format!("separable_{ls}"), &sep, &noisy);
            for &wd in &[3.0, 8.0, 20.0] {
                let edge = Array3::from_shape_fn(SH, |(z, y, x)| {
                    0.5 + 0.5
                        * (((x as f64 - 32.0) * 0.8
                            + (y as f64 - 32.0) * 0.5
                            + (z as f64 - 16.0) * 0.3)
                            / wd)
                            .tanh()
                });
                let noisy = &edge + &(&n * ls);
                info(&format!("edge_{wd}_{ls}"), &edge, &noisy);
            }
            let blob = Array3::from_shape_fn(SH, |(z, y, x)| {
                (-(((z as f64 - 16.) / 12.).powi(2)
                    + ((y as f64 - 30.) / 20.).powi(2)
                    + ((x as f64 - 34.) / 18.).powi(2)))
                .exp()
            });
            let noisy = &blob + &(&n * ls);
            info(&format!("blob_{ls}"), &blob, &noisy);
        }
        for sh in [(24usize, 48usize, 48usize), (12usize, 64usize, 64usize)] {
            let mut dirs: Vec<(String, [f64; 3])> = vec![
                ("py(1,-1,0)".into(), [1.0, -1.0, 0.0]),
                ("py(1,1,1)".into(), [1.0, 1.0, 1.0]),
                ("py(1,2,3)".into(), [1.0, 2.0, 3.0]),
            ];
            let mut r = StdRng::seed_from_u64(seed + 400);
            for t in 0..3 {
                let u: Vec<f64> = (0..3)
                    .map(|_| {
                        let x: f64 = StandardNormal.sample(&mut r);
                        x
                    })
                    .collect();
                dirs.push((format!("rand#{t}"), [u[0], u[1], u[2]]));
            }
            let nn0 = white(seed + 31, sh);
            let m = nn0.mean().unwrap();
            let sdv = (nn0.iter().map(|v| (v - m).powi(2)).sum::<f64>() / nn0.len() as f64).sqrt();
            let noise = nn0.mapv(|v| (v - m) / sdv * 0.01);
            for (name, d) in &dirs {
                for &period in &[20.0f64, 40.0] {
                    let nrm = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    let truth = Array3::from_shape_fn(sh, |(z, y, x)| {
                        0.5 + 0.5
                            * (std::f64::consts::TAU
                                * (d[0] * z as f64 + d[1] * y as f64 + d[2] * x as f64)
                                / (period * nrm))
                                .sin()
                    });
                    let noisy = &truth + &noise;
                    info(&format!("wave_{}_{name}_{period}", sh.0), &truth, &noisy);
                }
            }
        }
        let sh = (24usize, 24usize, 24usize);
        let nz = white(seed, sh);
        let rad = |z: usize, y: usize, x: usize| {
            ((z as f64 - 12.).powi(2) + (y as f64 - 12.).powi(2) + (x as f64 - 12.).powi(2)).sqrt()
        };
        for &(r, io) in &[(8.0f64, 0.325f64), (8.0, 0.45), (6.0, 0.325), (10.0, 0.325)] {
            let tr =
                Array3::from_shape_fn(sh, |(z, y, x)| if rad(z, y, x) < r { 200.0 } else { 40.0 });
            let noisy = Array3::from_shape_fn(sh, |(z, y, x)| {
                (tr[[z, y, x]] + nz[[z, y, x]] * (if rad(z, y, x) < r - 1.5 { io } else { 0.2 }))
                    .round()
            });
            row(&format!("sphere_{seed}_{r}_{io}"), &tr, &noisy, 255.);
        }
        let g = Array3::from_shape_fn(SH, |(_, y, x)| {
            0.2 + 0.6 * (x as f64 / 63.0) + 0.1 * (y as f64 / 63.0)
        });
        for &ls in &[0.003, 0.01, 0.03] {
            for &off in &[0.0, 1e2, 1e3, 1e4, 1e5] {
                let noisy = (&g + &(&n * ls)).mapv(|x| x + off);
                let clean = g.mapv(|x| x + off);
                info(&format!("offset_{ls}_{off}"), &clean, &noisy);
            }
        }
        for sh in [(24, 48, 48), SH, (64, 64, 64)] {
            let nz = white(seed, sh);
            for i in 1..=15 {
                let frac = 0.05 * i as f64;
                let (d, h, w) = sh;
                let k = frac.cbrt();
                let (a, b, c) = (
                    ((d as f64 * k) as usize).max(4),
                    ((h as f64 * k) as usize).max(4),
                    ((w as f64 * k) as usize).max(4),
                );
                let inside = |z: usize, y: usize, x: usize| {
                    z >= (d - a) / 2
                        && z < (d - a) / 2 + a
                        && y >= (h - b) / 2
                        && y < (h - b) / 2 + b
                        && x >= (w - c) / 2
                        && x < (w - c) / 2 + c
                };

                for slab in [true, false] {
                    let mask = |z, y, x| {
                        if slab {
                            (x as f64) < frac * w as f64
                        } else {
                            inside(z, y, x)
                        }
                    };
                    let clean = Array3::from_shape_fn(sh, |(z, y, x)| {
                        if mask(z, y, x) {
                            60.0 + 0.9 * x as f64 + 0.3 * y as f64 + 0.2 * z as f64
                        } else {
                            32.0
                        }
                    });
                    let noisy = (&clean + &(&nz * 0.2)).mapv(f64::round);
                    row(
                        &format!("occupancy_{seed}_{}_{i}_{slab}", sh.0),
                        &clean,
                        &noisy,
                        255.,
                    );
                }
            }
        }
    }
}

fn bg_object(frac: f64, background: f64, object: f64) -> V {
    mask_box(frac).mapv(|v| if v { object } else { background })
}
fn texture(seed: u64, v: &mut V, amp: f64) {
    let r = white(seed, SH);
    let m = v.iter().cloned().fold(f64::MIN, f64::max);
    for (a, &n) in v.iter_mut().zip(r.iter()) {
        if *a == m {
            *a += amp * n.signum();
        }
    }
}

fn mask_box(frac: f64) -> Array3<bool> {
    let (d, h, w) = SH;
    let k = frac.cbrt();
    let (a, b, c) = (
        ((d as f64 * k) as usize).max(4),
        ((h as f64 * k) as usize).max(4),
        ((w as f64 * k) as usize).max(4),
    );
    Array3::from_shape_fn(SH, |(z, y, x)| {
        z >= (d - a) / 2
            && z < (d - a) / 2 + a
            && y >= (h - b) / 2
            && y < (h - b) / 2 + b
            && x >= (w - c) / 2
            && x < (w - c) / 2 + c
    })
}

pub(super) fn textures(row: &impl Fn(&str, &V, &V, f64)) {
    for seed in [101u64, 202] {
        let n = white(seed, SH);
        let info = |name: &str, a: &V, b: &V| row(&format!("texture_{seed}_{name}"), a, b, 1.);
        for &frac in &[0.02, 0.05, 0.1, 0.2, 0.4] {
            for &ls in &[0.2, 0.3, 0.4, 0.5] {
                let m = mask_box(frac);
                let clean =
                    Array3::from_shape_fn(SH, |(z, y, x)| if m[[z, y, x]] { 100.0 } else { 32.0 });
                let noisy = (&clean + &(&n * ls)).mapv(f64::round);
                info(&format!("T plateau frac={frac} sd={ls}"), &clean, &noisy);
            }
        }
        let m = mask_box(0.2);
        let clean = Array3::from_shape_fn(SH, |(z, y, x)| if m[[z, y, x]] { 100.0 } else { 32.0 });
        let q = (&clean + &(&n * 0.3)).mapv(f64::round);
        for &(a, b) in &[
            (1.0, 0.0),
            (0.001, 0.0),
            (1000.0, 0.0),
            (1.0, 1e4),
            (0.01, 1e5),
            (1.0 / 3.0, 0.1),
            (0.37, 0.0),
        ] {
            let nz = q.mapv(|x| a * x + b);
            let cl = clean.mapv(|x| a * x + b);
            info(&format!("plateau_{a}_{b}"), &cl, &nz);
        }
        for &rho in &[0.3, 0.533, 0.7] {
            for &ls in &[0.01, 0.05] {
                let cn = corr(seed + 3, rho);
                let w = Array3::from_shape_fn(SH, |(z, y, x)| {
                    0.5 + 0.5
                        * (std::f64::consts::TAU * ((x + 2 * y + 3 * z) as f64)
                            / (57.0 * 14f64.sqrt()))
                        .sin()
                });
                info(
                    &format!("L wave inplane-corr rho={rho} latent={ls}"),
                    &w,
                    &(&w + &(&cn * ls)),
                );
                let ct = ct_like();
                info(
                    &format!("L ct-like inplane-corr rho={rho} latent={ls}"),
                    &ct,
                    &(&ct + &(&cn * ls)),
                );
            }
        }
        let m = mask_box(0.3);
        for &lam in &[0.02, 0.05, 0.2] {
            let mut r = StdRng::seed_from_u64(seed + 5);
            let u = Array3::from_shape_fn(SH, |_| {
                let x: f64 = rand::Rng::r#gen(&mut r);
                x
            });

            let pois = u.mapv(|x| {
                let mut k = 0.0;
                let mut p = (-lam as f64).exp();
                let mut c = p;
                while x > c && k < 20.0 {
                    k += 1.0;
                    p *= lam / k;
                    c += p;
                }
                k
            });
            let clean = Array3::from_elem(SH, lam);
            info(
                &format!("D sparse-poisson all-volume lambda={lam}"),
                &clean,
                &pois,
            );
            let obj = Array3::from_shape_fn(SH, |(z, y, x)| if m[[z, y, x]] { 100.0 } else { 0.0 });
            let clipped = (&obj + &(&n * 0.3)).mapv(|v| v.round().max(0.0));
            if lam == 0.02 {
                info("clipped", &obj, &clipped);
            }
        }
        for (name, v) in [
            ("dc-ramp x", Array3::from_shape_fn(SH, |(_, _, x)| x as f64)),
            (
                "step",
                Array3::from_shape_fn(SH, |(_, _, x)| if x >= 32 { 10.0 } else { 0.0 }),
            ),
            (
                "oblique step",
                Array3::from_shape_fn(
                    SH,
                    |(zz, y, x)| if x + y + 2 * zz >= 80 { 10.0 } else { 0.0 },
                ),
            ),
            (
                "sphere",
                Array3::from_shape_fn(SH, |(zz, y, x)| {
                    if ((zz as f64 - 16.).powi(2)
                        + (y as f64 - 32.).powi(2)
                        + (x as f64 - 32.).powi(2))
                        < 150.0
                    {
                        200.0
                    } else {
                        40.0
                    }
                }),
            ),
        ] {
            info(&format!("clean_{name}"), &v, &v);
        }
        for sh in [(32, 32, 32), SH] {
            let nn = white(seed, sh);
            let all = [
                ([0.42f64, 0.63, -0.65], 40.0f64),
                ([0.87, -0.22, -0.44], 40.0),
                ([0.26, 0.79, -0.55], 40.0),
            ];
            for (dir, period) in all {
                for &ls in &[0.01f64] {
                    let wv = Array3::from_shape_fn(sh, |(z, y, x)| {
                        0.5 + 0.5
                            * (std::f64::consts::TAU
                                * (dir[0] * z as f64 + dir[1] * y as f64 + dir[2] * x as f64)
                                / period
                                + 0.7)
                                .sin()
                    });
                    let noisy = &wv + &(&nn * ls);
                    info(&format!("wave_{}_{dir:?}", sh.1), &wv, &noisy);
                }
            }
        }
        {
            for &frac in &[0.1, 0.3, 0.5, 0.8] {
                for &ls in &[0.2, 0.4, 0.7, 1.5] {
                    let m = mask_box(frac);
                    let clean = Array3::from_shape_fn(SH, |(z, y, x)| {
                        if m[[z, y, x]] {
                            60.0 + 0.9 * (x as f64) + 0.3 * (y as f64) + 0.2 * (z as f64)
                        } else {
                            32.0
                        }
                    });
                    let noisy = (&clean + &(&n * ls)).mapv(f64::round);
                    info(
                        &format!("Q2 ramp-object frac={frac} sd={ls}"),
                        &clean,
                        &noisy,
                    );
                }
            }

            for &frac in &[0.2, 0.5] {
                for &ls in &[0.3, 0.7] {
                    let m = mask_box(frac);
                    let clean = Array3::from_shape_fn(
                        SH,
                        |(z, y, x)| if m[[z, y, x]] { 100.0 } else { 32.0 },
                    );
                    let noisy = (&clean + &(&n * ls)).mapv(f64::round);
                    info(
                        &format!("Q2 integer-plateau frac={frac} sd={ls}"),
                        &clean,
                        &noisy,
                    );
                }
            }
        }
        {
            for &frac in &[0.1, 0.3, 0.5] {
                for &ls in &[0.01, 0.05] {
                    let m = mask_box(frac);
                    let clean = Array3::from_shape_fn(SH, |(z, y, x)| {
                        if m[[z, y, x]] {
                            0.5 + 0.004 * (x as f64) + 0.002 * (y as f64)
                        } else {
                            0.0
                        }
                    });
                    let mut noisy = clean.clone();
                    for ((a, &nn), &k) in noisy.iter_mut().zip(n.iter()).zip(m.iter()) {
                        if k {
                            *a += ls * nn;
                        }
                    }
                    info(
                        &format!("U2 noisy-object/exact-bg frac={frac} sd={ls}"),
                        &clean,
                        &noisy,
                    );
                }
            }

            for &frac in &[0.1, 0.4] {
                for &ls in &[0.01, 0.05] {
                    let m = mask_box(frac);
                    let clean = Array3::from_shape_fn(SH, |(z, y, x)| {
                        if m[[z, y, x]] {
                            0.5 + 0.004 * (x as f64) + 0.002 * (y as f64)
                        } else {
                            0.1
                        }
                    });
                    let noisy = &clean + &(&n * ls);
                    info(
                        &format!("U2 noise-everywhere frac={frac} sd={ls}"),
                        &clean,
                        &noisy,
                    );
                }
            }
        }
        {
            for &frac in &[0.1, 0.4, 0.8] {
                for &ls in &[0.1, 0.2, 0.3, 0.5, 1.0] {
                    let mut clean = bg_object(frac, 32.0, 100.0);
                    texture(seed + 7, &mut clean, 90.0);
                    let noisy = (&clean + &(&n * ls)).mapv(f64::round);
                    info(&format!("Q frac_obj={frac} latent={ls}"), &clean, &noisy);
                }
            }
        }
        {
            for &ls in &[0.01, 0.05, 0.2] {
                let mut clean = bg_object(0.4, 0.2, 0.8);
                texture(seed + 7, &mut clean, 0.1);
                let noisy = &clean + &(&n * ls);
                info(&format!("U noisy-everywhere latent={ls}"), &clean, &noisy);
            }

            for &ls in &[0.01, 0.05] {
                let mut clean = bg_object(0.3, 0.0, 1.0);
                texture(seed + 7, &mut clean, 0.2);
                let mut noisy = clean.clone();
                for ((a, &nn), &c) in noisy.iter_mut().zip(n.iter()).zip(clean.iter()) {
                    if c != 0.0 {
                        *a += ls * nn;
                    }
                }
                info(
                    &format!("U clean-bg exact-zero, noisy object latent={ls}"),
                    &clean,
                    &noisy,
                );
            }
        }
        {
            for &ls in &[0.003, 0.01, 0.03, 0.1] {
                let g = Array3::from_shape_fn(SH, |(_, y, x)| {
                    0.2 + 0.6 * (x as f64 / 63.0) + 0.1 * (y as f64 / 63.0)
                });
                info(&format!("S gradient latent={ls}"), &g, &(&g + &(&n * ls)));
                let w = Array3::from_shape_fn(SH, |(z, y, x)| {
                    0.5 + 0.5
                        * (std::f64::consts::TAU * ((x + 2 * y + 3 * z) as f64)
                            / (57.0 * 14f64.sqrt()))
                        .sin()
                });
                info(&format!("S wave latent={ls}"), &w, &(&w + &(&n * ls)));
                let w2 = Array3::from_shape_fn(SH, |(_, y, x)| {
                    0.5 + 0.5 * (std::f64::consts::TAU * ((x + y) as f64) / 40.0).sin()
                });
                info(
                    &format!("S short-wave(40px) latent={ls}"),
                    &w2,
                    &(&w2 + &(&n * ls)),
                );
                let b = Array3::from_shape_fn(SH, |(z, y, x)| {
                    let r2 = ((y as f64 - 32.) / 32.).powi(2)
                        + ((x as f64 - 32.) / 32.).powi(2)
                        + ((z as f64 - 16.) / 16.).powi(2);
                    1.0 - 0.5 * r2
                });
                info(&format!("S bowl latent={ls}"), &b, &(&b + &(&n * ls)));
            }
        }
        {
            for deg in 1..=3 {
                for &ls in &[0.0, 0.002, 0.01, 0.05] {
                    let p = Array3::from_shape_fn(SH, |(z, y, x)| {
                        let [a, b, c] = [
                            z as f64 / 16. - 1.,
                            y as f64 / 32. - 1.,
                            x as f64 / 32. - 1.,
                        ];
                        a.powi(deg) + b.powi(deg) + c.powi(deg)
                    });
                    info(
                        &format!("P poly deg{deg} latent={ls}"),
                        &p,
                        &(&p + &(&n * ls)),
                    );
                }
            }
        }
        {
            for &rho in &[0.2, 0.5] {
                for &ls in &[0.01, 0.1] {
                    let cn = corr(seed + 3, rho);
                    let mut clean = bg_object(0.4, 0.2, 0.8);
                    texture(seed + 7, &mut clean, 0.1);
                    info(
                        &format!("C corr rho={rho} object+bg latent={ls}"),
                        &clean,
                        &(&clean + &(&cn * ls)),
                    );
                    let flat = Array3::from_elem(SH, 0.5);
                    info(
                        &format!("C corr rho={rho} pure-flat latent={ls}"),
                        &flat,
                        &(&flat + &(&cn * ls)),
                    );
                    let g = Array3::from_shape_fn(SH, |(_, y, x)| {
                        0.2 + 0.6 * (x as f64 / 63.0) + 0.1 * (y as f64 / 63.0)
                    });
                    info(
                        &format!("C corr rho={rho} gradient latent={ls}"),
                        &g,
                        &(&g + &(&cn * ls)),
                    );
                }
            }
        }
        {
            for &ls in &[0.01, 0.1, 1.0] {
                let z = Array3::zeros(SH);
                info(&format!("W white pure latent={ls}"), &z, &(&z + &(&n * ls)));
            }
        }
        {
            let mut clean = bg_object(0.4, 32.0, 100.0);
            texture(seed + 7, &mut clean, 90.0);
            let q = (&clean + &(&n * 0.3)).mapv(f64::round);
            for &(a, b) in &[
                (1.0, 0.0),
                (1.0, 10000.0),
                (0.001, 0.0),
                (1000.0, 0.0),
                (1e-3, 500.0),
            ] {
                info(
                    &format!("X quant latent=0.3 scale={a} offset={b}"),
                    &clean.mapv(|x| a * x + b),
                    &q.mapv(|x| a * x + b),
                );
            }
            let g = Array3::from_shape_fn(SH, |(_, y, x)| {
                0.2 + 0.6 * (x as f64 / 63.0) + 0.1 * (y as f64 / 63.0)
            });
            let gn = &g + &(&n * 0.01);
            for &(a, b) in &[(1.0, 0.0), (1.0, 1000.0), (1e4, 0.0), (1.0, 1e6)] {
                info(
                    &format!("X gradient latent=0.01 scale={a} offset={b}"),
                    &g.mapv(|x| a * x + b),
                    &gn.mapv(|x| a * x + b),
                );
            }
        }
    }
    for seed in [101u64, 202, 303] {
        for sh in [(24usize, 48usize, 48usize), SH] {
            let nz = white(seed, sh);
            for i in 1..=15 {
                let frac = 0.05 * i as f64;
                let (d, h, w) = sh;
                let mask = |p: (usize, usize, usize)| {
                    [p.0, p.1, p.2].into_iter().zip([d, h, w]).all(|(x, n)| {
                        let width = (n as f64 * frac.cbrt()) as usize;
                        let start = (n - width) / 2;
                        (start..start + width).contains(&x)
                    })
                };
                let clean = Array3::from_shape_fn(sh, |p @ (z, y, x)| {
                    if mask(p) {
                        60.0 + 0.9 * x as f64 + 0.3 * y as f64 + 0.2 * z as f64
                    } else {
                        32.0
                    }
                });
                for sd in [0.15, 0.2, 0.3] {
                    if seed != 303 && sd == 0.2 {
                        continue;
                    }
                    let noisy = (&clean + &(&nz * sd)).mapv(f64::round);
                    row(&format!("box_{seed}_{d}_{i}_{sd}"), &clean, &noisy, 255.);
                }
            }
        }
    }
}
