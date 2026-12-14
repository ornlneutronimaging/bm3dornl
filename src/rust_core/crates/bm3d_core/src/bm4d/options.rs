use super::{Bm3dFloat, Bm4dAdaptation, Bm4dConfig};

/// Table I parameter set for volumetric filtering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Bm4dProfile {
    #[default]
    Normal,
    Modified,
}

/// Overrides apply to both stages and pin the corresponding adaptive defaults.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Bm4dOptions<F: Bm3dFloat> {
    pub profile: Bm4dProfile,
    pub detail: f64,
    pub sigma: Option<F>,
    pub signal_range: Option<F>,
    pub threshold: Option<F>,
    pub cube_size: Option<usize>,
    pub step_size: Option<usize>,
    pub search_window: Option<usize>,
    pub max_matches: Option<usize>,
    pub slab_depth: Option<usize>,
}

impl<F: Bm3dFloat> Bm4dOptions<F> {
    /// Resolve the stage parameters and automatic noise policy.
    pub fn resolve(self) -> (Bm4dConfig<F>, Bm4dAdaptation) {
        let (mut config, mut adaptation) = match self.profile {
            Bm4dProfile::Normal => (Bm4dConfig::default(), Bm4dAdaptation::normal_defaults()),
            Bm4dProfile::Modified => (Bm4dConfig::modified_profile(), Bm4dAdaptation::default()),
        };
        adaptation.escalate_max_matches &= self.max_matches.is_none();
        adaptation.escalate_wiener_cube_size &= self.cube_size.is_none();
        adaptation.escalate_threshold &= self.threshold.is_none();
        adaptation.narrow_search &= self.search_window.is_none();
        config.detail = self.detail;
        config.sigma = self.sigma.unwrap_or(config.sigma);
        config.threshold = self.threshold.unwrap_or(config.threshold);
        config.signal_range = self.signal_range;
        config.slab_depth = self.slab_depth.unwrap_or(config.slab_depth);
        for stage in [&mut config.hard, &mut config.wiener] {
            stage.cube_size = self.cube_size.unwrap_or(stage.cube_size);
            stage.step_size = self.step_size.unwrap_or(stage.step_size);
            stage.search_window = self.search_window.unwrap_or(stage.search_window);
            stage.max_matches = self.max_matches.unwrap_or(stage.max_matches);
        }
        (config, adaptation)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detail_is_bounded_in_both_profiles() {
        for profile in [Bm4dProfile::Normal, Bm4dProfile::Modified] {
            for detail in [-0.01, 0., 0.5, 1., 1.01, f64::NAN, f64::INFINITY] {
                let (config, _) = Bm4dOptions::<f32> {
                    profile,
                    detail,
                    ..Default::default()
                }
                .resolve();
                assert_eq!(config.validate().is_ok(), (0.0..=1.0).contains(&detail));
                assert_eq!(config.detail.to_bits(), detail.to_bits());
            }
        }
    }

    #[test]
    fn profiles_preserve_defaults_and_only_pin_explicit_overrides() {
        let mut options = Bm4dOptions::<f64>::default();
        assert_eq!(
            options.resolve(),
            (Bm4dConfig::default(), Bm4dAdaptation::normal_defaults())
        );
        options.profile = Bm4dProfile::Modified;
        assert_eq!(
            options.resolve(),
            (Bm4dConfig::modified_profile(), Bm4dAdaptation::default())
        );
        options.profile = Bm4dProfile::Normal;
        options.threshold = Some(2.7);
        options.search_window = Some(11);
        let (config, policy) = options.resolve();
        assert_eq!(config, Bm4dConfig::default());
        assert_eq!(
            policy,
            Bm4dAdaptation {
                escalate_threshold: false,
                narrow_search: false,
                ..Bm4dAdaptation::normal_defaults()
            }
        );
    }
}
