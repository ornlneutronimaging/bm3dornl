use super::{Bm3dFloat, NoiseProfile};
use crate::bm4d::Bm4dConfig;

// Fraction of the measured voxel SD used at full detail.
const DETAIL_SIGMA: f64 = 0.90;

impl<F: Bm3dFloat> NoiseProfile<F> {
    // Flatten the spectrum and field while keeping relative plane and column noise.
    pub(in crate::bm4d) fn fine_profile(&self, config: &Bm4dConfig<F>) -> Self {
        let scale = F::from_f64_c(DETAIL_SIGMA);
        let mut fine = Self::white(
            self.sigma_z.len(),
            self.sigma_global * scale,
            config.hard.cube_size,
            config.wiener.cube_size,
        );
        for (level, &sigma) in fine.sigma_z.iter_mut().zip(&self.sigma_z) {
            *level = sigma * scale;
        }
        fine.spatial.column = self.spatial.column.clone();
        fine
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detail_preserves_relative_plane_sd_and_flattens_color() {
        let mut noise = NoiseProfile::white(2, 1.0_f64, 4, 5);
        noise.sigma_z = vec![0.5, 1.5];
        noise.colored = true;
        noise.psd_hard[1] = 2.;
        noise.autocorr[0][1][0] = 0.5;
        let fine = noise.fine_profile(&Bm4dConfig::default());
        assert_eq!(fine.sigma_global, DETAIL_SIGMA);
        assert_eq!(fine.sigma_z, [0.5 * DETAIL_SIGMA, 1.5 * DETAIL_SIGMA]);
        assert_eq!(fine.psd_hard, [1.; 64]);
        assert_eq!(fine.psd_wiener, [1.; 64]);
        assert_eq!(fine.autocorr[0][1][0], 0.);
        assert!(!fine.colored);
    }
}
