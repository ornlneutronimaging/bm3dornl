use super::{Array3, Bm3dFloat, NoiseProfile, estimates};
use crate::bm4d::{Bm4dOptions, bm4d_denoise_with_adaptation, estimate_noise_sigma_3d};
use ndarray::s;
use std::io::{BufRead, Write};
use std::sync::{Arc, Mutex, mpsc};
mod controls;
mod materials;

type Volume = Array3<f64>;
type Case = (String, Volume, Volume, f64);

fn measure<F: Bm3dFloat + Default>((name, truth, v, peak): &Case) -> String {
    let typ = std::any::type_name::<F>();
    let input = v.mapv(F::from_f64_c);
    let raw = || {
        NoiseProfile::estimate_streaming(input.dim(), 8, 4, 4, &mut |zs| {
            Ok(input.slice(s![zs, .., ..]).to_owned())
        })
    };
    if input.iter().any(|v| !v.is_finite()) {
        assert!(estimate_noise_sigma_3d(input.view()).is_nan());
        assert!(raw().is_err(), "{name}");
        return format!("{name}\t{typ}\tinvalid");
    }
    let ([public, internal], profile) = if input.iter().all(|x| *x == input[[0, 0, 0]]) {
        let p = raw().unwrap();
        (
            [
                estimate_noise_sigma_3d(input.view()).to_f64().unwrap(),
                p.sigma_global.to_f64().unwrap(),
            ],
            p,
        )
    } else {
        estimates::<F>(v)
    };
    let clean = if v == truth {
        input.mapv(|x| x.to_f64().unwrap())
    } else {
        truth.clone()
    };
    let err = input.mapv(|x| x.to_f64().unwrap()) - &clean;
    let sd = err.std(0.0);
    let mse = |a: &Array3<F>| {
        a.iter()
            .zip(&clean)
            .map(|(x, y)| (x.to_f64().unwrap() - y).powi(2))
            .sum::<f64>()
            / a.len() as f64
    };
    let before = mse(&input);
    let after = if !name.starts_with("scan_") {
        let (cfg, ad) = Bm4dOptions::<F>::default().resolve();
        let out = bm4d_denoise_with_adaptation(input.view(), &cfg, ad, None).unwrap();
        if let Some(folder) = std::env::var_os("BM4D_OUTPUT_BYTES") {
            let dir = std::path::Path::new(&folder);
            let id: String = name.bytes().map(|b| format!("{b:02x}")).collect();
            let filename = dir.join(format!("{id}.{typ}"));
            let mut bytes = Vec::with_capacity(out.len() * size_of::<F>());
            for &sample in &out {
                if size_of::<F>() == 4 {
                    bytes.extend_from_slice(&sample.to_f32().unwrap().to_le_bytes());
                } else {
                    bytes.extend_from_slice(&sample.to_f64().unwrap().to_le_bytes());
                }
            }
            if std::env::var_os("BM4D_COMPARE_BYTES").is_some() {
                let expected = std::fs::read(filename).unwrap();
                assert!(expected == bytes, "Output bytes differ for {name} ({typ})");
            } else {
                std::fs::File::create_new(filename)
                    .unwrap()
                    .write_all(&bytes)
                    .unwrap();
            }
        }
        mse(&out)
    } else {
        before
    };
    assert!(
        public.is_finite() && internal.is_finite() && after.is_finite(),
        "{name}"
    );
    format!(
        "{name}\t{typ}\t{sd}\t{public}\t{internal}\t{}\t{peak}\t{before}\t{after}",
        profile.colored
    )
}

fn numpy(path: &std::path::Path, send: &impl Fn(&str, &Volume, &Volume, f64)) {
    let index = std::fs::File::open(path.join("index.tsv")).unwrap();
    for line in std::io::BufReader::new(index).lines() {
        let line = line.unwrap();
        let mut fields = line.split('\t');
        let id = fields.next().unwrap();
        let name = fields.next().unwrap();
        let peak = fields.next().unwrap().parse().unwrap();
        let shape: [usize; 3] = std::array::from_fn(|_| fields.next().unwrap().parse().unwrap());
        let bytes = std::fs::read(path.join(id)).unwrap();
        let mut values = bytes
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().unwrap()));
        let mut take = || Volume::from_shape_simple_fn(shape, || values.next().unwrap());
        send(name, &take(), &take(), peak);
        assert!(values.next().is_none());
    }
}

#[test]
fn volume_suite() {
    let output = Mutex::new(std::fs::File::create(std::env::var("RESULTS").unwrap()).unwrap());
    let workers: usize = std::env::var("WORKERS").unwrap().parse().unwrap();
    let (tx, rx) = mpsc::sync_channel::<Case>(workers);
    let rx = Arc::new(Mutex::new(rx));
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let rx = Arc::clone(&rx);
            let output = &output;
            scope.spawn(move || {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .use_current_thread()
                    .build()
                    .unwrap();
                loop {
                    let Ok(case) = rx.lock().unwrap().recv() else {
                        break;
                    };
                    let (a, b) = pool.install(|| (measure::<f32>(&case), measure::<f64>(&case)));
                    writeln!(output.lock().unwrap(), "{a}\n{b}").unwrap();
                }
            });
        }
        drop(rx);
        let row = |name: &str, truth: &Volume, input: &Volume, peak: f64| {
            tx.send((name.to_string(), truth.clone(), input.clone(), peak))
                .unwrap()
        };
        materials::cases(&row);
        controls::cases(&row);
        controls::textures(&row);
        let path = std::env::var_os("FIXTURES").unwrap();
        numpy(std::path::Path::new(&path), &row);
        drop(tx);
    });
}
