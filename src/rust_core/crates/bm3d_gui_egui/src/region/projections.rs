use crate::data::Volume3D;
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
    mpsc,
};

pub const AXES: [[usize; 2]; 3] = [[2, 1], [2, 0], [1, 0]];
const SIDE: usize = 384;

struct Mean {
    size: [usize; 2],
    values: Vec<(f64, usize)>,
}

impl Mean {
    fn new([width, height]: [usize; 2]) -> Self {
        Self {
            size: [width, height],
            values: vec![(0., 0); width * height],
        }
    }

    fn add(&mut self, x: usize, y: usize, v: f32) {
        let (sum, count) = &mut self.values[y * self.size[0] + x];
        *sum += f64::from(v);
        *count += 1;
    }

    fn pixels(&self) -> impl Iterator<Item = f64> + '_ {
        self.values.iter().map(|&(sum, n)| sum / n as f64)
    }

    fn grayscale(&self) -> Vec<u8> {
        let (lo, hi) = self
            .pixels()
            .filter(|v| v.is_finite())
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                (lo.min(v), hi.max(v))
            });
        self.pixels()
            .map(|v| {
                if !v.is_finite() {
                    0
                } else if lo == hi {
                    128
                } else {
                    ((v - lo) * 255. / (hi - lo)).round() as u8
                }
            })
            .collect()
    }
}

#[derive(Default)]
struct Progress {
    done: AtomicUsize,
    cancel: AtomicBool,
}

fn means(data: &Volume3D, progress: &Progress) -> Option<[Mean; 3]> {
    let shape = data.original_shape();
    let display = shape.map(|n| n.min(SIDE));
    let mut images = AXES.map(|axes| Mean::new(axes.map(|a| display[a])));
    let bin = |a: usize, v: usize| v * display[a] / shape[a];
    for (z, plane) in data.raw_data().outer_iter().enumerate() {
        let k = bin(0, z);
        for (y, row) in plane.outer_iter().enumerate() {
            if progress.cancel.load(Ordering::Relaxed) {
                return None;
            }
            let j = bin(1, y);
            for (x, &v) in row.iter().enumerate() {
                let i = bin(2, x);
                if v.is_finite() {
                    images[0].add(i, j, v);
                    images[1].add(i, k, v);
                    images[2].add(j, k, v);
                }
            }
        }
        progress.done.store(z + 1, Ordering::Relaxed);
    }
    Some(images)
}

pub struct Projections {
    progress: Arc<Progress>,
    result: mpsc::Receiver<[eframe::egui::ColorImage; 3]>,
}

impl Projections {
    pub fn start(data: Volume3D) -> Self {
        let (tx, result) = mpsc::channel();
        let progress = Arc::new(Progress::default());
        let worker = progress.clone();
        std::thread::spawn(move || {
            if data.original_shape().contains(&0) {
                return;
            }
            if let Some(images) = means(&data, &worker) {
                let _ = tx.send(images.map(|image| {
                    eframe::egui::ColorImage::from_gray(image.size, &image.grayscale())
                }));
            }
        });
        Self { progress, result }
    }
    pub fn done(&self) -> usize {
        self.progress.done.load(Ordering::Relaxed)
    }
    pub fn poll(&self) -> Result<Option<[eframe::egui::ColorImage; 3]>, String> {
        match self.result.try_recv() {
            Ok(images) => Ok(Some(images)),
            Err(mpsc::TryRecvError::Empty) => Ok(None),
            Err(mpsc::TryRecvError::Disconnected) => {
                Err("Projection worker stopped. Reopen Test region to retry.".into())
            }
        }
    }
}
impl Drop for Projections {
    fn drop(&mut self) {
        self.progress.cancel.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array3;

    #[test]
    fn closing_the_dialog_signals_cancel_and_discards_late_images() {
        let progress = Arc::new(Progress::default());
        let (tx, result) = mpsc::channel();
        let job = Projections {
            progress: progress.clone(),
            result,
        };
        assert!(job.poll().unwrap().is_none());
        drop(job);
        assert!(progress.cancel.load(Ordering::Relaxed));
        let images = std::array::from_fn(|_| eframe::egui::ColorImage::from_gray([1, 1], &[0]));
        assert!(tx.send(images).is_err());
    }

    #[test]
    fn means_match_each_axis_with_missing_values() {
        let mut data = Array3::from_shape_fn((3, 4, 5), |(i, j, k)| (100 * i + 10 * j + k) as f32);
        data[[1, 1, 1]] = f32::NAN;
        let volume = Volume3D::new(data.clone());
        let progress = Progress::default();
        let images = means(&volume, &progress).unwrap();
        assert_eq!(progress.done.load(Ordering::Relaxed), 3);
        for (axis, mean) in images.iter().enumerate() {
            let mut expected = Vec::new();
            for lane in data.lanes(ndarray::Axis(axis)) {
                let finite: Vec<_> = lane
                    .iter()
                    .copied()
                    .filter(|x| x.is_finite())
                    .map(f64::from)
                    .collect();
                expected.push(finite.iter().sum::<f64>() / finite.len() as f64);
            }
            assert_eq!(mean.pixels().collect::<Vec<_>>(), expected);
        }
        progress.cancel.store(true, Ordering::Relaxed);
        assert!(means(&volume, &progress).is_none());
    }

    #[test]
    fn previews_are_bounded_and_ignore_nonfinite_voxels() {
        let data = Volume3D::new(Array3::from_elem((2, 1, SIDE + 3), f32::INFINITY));
        let images = means(&data, &Progress::default()).unwrap();
        assert_eq!(images[0].size, [SIDE, 1]);
        assert_eq!(images[0].grayscale(), vec![0; SIDE]);
    }
}
