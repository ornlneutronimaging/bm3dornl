use super::{Arc, Bm3dFloat, NoiseProfile};

// Fraction of the measured voxel SD used by the fine-scale filter at full detail.
const DETAIL_SIGMA: f64 = 0.90;

impl<F: Bm3dFloat> NoiseProfile<F> {
    pub(in crate::bm4d) fn apply_detail(&mut self, detail: f64) {
        if detail == 0.0 {
            return;
        }
        let keep = 1.0 - detail;
        let scale = F::from_f64_c(keep + detail * DETAIL_SIGMA);
        self.sigma_global *= scale;
        for sigma in &mut self.sigma_z {
            *sigma *= scale;
        }

        // Flatten the spectrum and field while retaining the relative plane and column levels.
        let weight = F::from_f64_c(keep);
        self.pair_weight = weight;
        let flatten = |v: &mut F| *v = weight * *v + F::from_f64_c(detail);
        self.psd_hard.iter_mut().for_each(flatten);
        self.psd_wiener.iter_mut().for_each(flatten);
        for rho in self.autocorr.iter_mut().flatten().flatten().skip(1) {
            *rho *= weight;
        }
        if detail == 1.0 {
            self.colored = false;
            self.background = None;
            self.spatial.values = Arc::from([]);
            self.spatial.spectrum = None;
        } else {
            Arc::make_mut(&mut self.spatial.values)
                .iter_mut()
                .for_each(flatten);
            if let Some(spectrum) = &mut self.spatial.spectrum {
                for ratio in &mut Arc::make_mut(spectrum).ratio {
                    *ratio = keep * *ratio + detail;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detail_preserves_relative_plane_sd_and_flattens_color() {
        for detail in [0., 0.5, 1.] {
            let mut noise = NoiseProfile::white(2, 1.0_f64, 4, 4);
            noise.sigma_z = vec![0.5, 1.5];
            noise.colored = true;
            noise.psd_hard[1] = 2.;
            noise.autocorr[0][1][0] = 0.5;
            noise.apply_detail(detail);
            assert_eq!(noise.sigma_global, 1.0 - detail + detail * DETAIL_SIGMA);
            assert_eq!(
                noise.sigma_z,
                [0.5 * noise.sigma_global, 1.5 * noise.sigma_global]
            );
            assert_eq!(noise.psd_hard[1], 2.0 - detail);
            assert_eq!(noise.autocorr[0][1][0], 0.5 * (1.0 - detail));
            assert_eq!(noise.autocorr[0][0][0], 1.);
            assert_eq!(noise.pair_weight, 1.0 - detail);
            assert_eq!(noise.colored, detail < 1.0);
        }
    }
}
