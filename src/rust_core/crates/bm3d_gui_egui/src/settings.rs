mod dialog;
pub use dialog::SettingsJob;

use crate::{
    data::{Bounds, Detector, Volume3D},
    ui::{Bm3dParameters, MAX_SIGMA_FRACTION, SigmaUnits, rounds_to_zero},
};
use bm3d_core::{
    RingRemovalMode,
    bm4d::{Bm4dOptions, Bm4dProfile},
};
use serde::{Deserialize, Serialize};
use std::path::Path;

const VERSION: u32 = 1;

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
enum Method {
    Generic,
    Streak,
    MultiscaleStreak,
    FourierSvd,
    Bm4d,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "Bm4dProfile", rename_all = "lowercase")]
enum Profile {
    Normal,
    Modified,
}

type VolumeOptions = Bm4dOptions<f32>;

fn volume_v1() -> VolumeOptions {
    VolumeOptions {
        profile: Bm4dProfile::Normal,
        detail: 0.,
        sigma: None,
        strength: None,
        signal_range: None,
        threshold: None,
        cube_size: None,
        step_size: None,
        search_window: None,
        max_matches: None,
        slab_depth: None,
        rounded_integers: false,
    }
}

// An automatic value permits adaptation even when an explicit equal number would pin it.
mod automatic {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Setting<T> {
        Value(T),
        Mode(String),
    }

    pub fn serialize<S: Serializer, T: Serialize>(
        value: &Option<T>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match value {
            Some(v) => v.serialize(serializer),
            None => serializer.serialize_str("auto"),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
        deserializer: D,
    ) -> Result<Option<T>, D::Error> {
        match Setting::<T>::deserialize(deserializer)? {
            Setting::Value(v) => Ok(Some(v)),
            Setting::Mode(name) if name == "auto" => Ok(None),
            _ => Err(serde::de::Error::custom("expected a number or 'auto'")),
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "VolumeOptions", default = "volume_v1", deny_unknown_fields)]
struct Volume {
    #[serde(with = "Profile")]
    profile: Bm4dProfile,
    detail: f64,
    #[serde(with = "automatic")]
    sigma: Option<f32>,
    #[serde(with = "automatic", skip_serializing_if = "Option::is_none")]
    strength: Option<f32>,
    #[serde(with = "automatic")]
    signal_range: Option<f32>,
    #[serde(with = "automatic")]
    threshold: Option<f32>,
    #[serde(with = "automatic")]
    cube_size: Option<usize>,
    #[serde(with = "automatic")]
    step_size: Option<usize>,
    #[serde(with = "automatic")]
    search_window: Option<usize>,
    #[serde(with = "automatic")]
    max_matches: Option<usize>,
    #[serde(with = "automatic")]
    slab_depth: Option<usize>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    rounded_integers: bool,
}

/// Refuse a nonzero sigma that float32 rounds to 0, which selects the estimate.
fn check_underflow(text: &str) -> Result<(), String> {
    let table = toml::de::DeTable::parse(text).map_err(|e| e.to_string())?;
    for (section, field) in [
        ("plane", "sigma_random"),
        ("plane", "sigma_data"),
        ("bm4d", "sigma"),
    ] {
        let value = table
            .get_ref()
            .get(section)
            .and_then(|v| v.get_ref().get(field));
        if value
            .and_then(|v| v.get_ref().as_float())
            .is_some_and(|v| rounds_to_zero(&v.as_str().replace('_', "")))
        {
            return Err(format!(
                "{section}.{field} is too small. Use 0 to estimate the noise."
            ));
        }
    }
    Ok(())
}

#[derive(Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Plane {
    auto_sigma: bool,
    sigma_random: f32,
    /// Selects data units when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    sigma_data: Option<f32>,
    patch_size: usize,
    search_window: usize,
    max_matches: usize,
    use_hadamard_fast_mode: bool,
    fft_alpha: f32,
    notch_width: f32,
    num_scales: usize,
    log_domain_input: bool,
}

impl From<&Bm3dParameters> for Plane {
    fn from(p: &Bm3dParameters) -> Self {
        Self {
            auto_sigma: p.auto_sigma,
            sigma_random: p.sigma_random,
            sigma_data: p.saved_data_sigma(),
            patch_size: p.patch_size,
            search_window: p.search_window,
            max_matches: p.max_matches,
            use_hadamard_fast_mode: p.use_hadamard_fast_mode,
            fft_alpha: p.fft_alpha,
            notch_width: p.notch_width,
            num_scales: p.num_scales,
            log_domain_input: p.log_domain_input,
        }
    }
}

impl Default for Plane {
    fn default() -> Self {
        Self {
            auto_sigma: true,
            sigma_random: 0.,
            sigma_data: None,
            patch_size: 8,
            search_window: 24,
            max_matches: 16,
            use_hadamard_fast_mode: false,
            fft_alpha: 1.,
            notch_width: 2.,
            num_scales: 0,
            log_domain_input: false,
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    version: u32,
    method: Method,
    processing_axis: usize,
    pub detector: Detector,
    #[serde(default)]
    plane: Plane,
    #[serde(default = "volume_v1", with = "Volume")]
    bm4d: VolumeOptions,
    pub region: Option<Bounds>,
}

impl Settings {
    pub fn capture(p: &Bm3dParameters, detector: Detector, region: Option<Bounds>) -> Self {
        let method = if p.volumetric {
            Method::Bm4d
        } else {
            match p.mode {
                RingRemovalMode::Generic => Method::Generic,
                RingRemovalMode::Streak => Method::Streak,
                RingRemovalMode::MultiscaleStreak => Method::MultiscaleStreak,
                RingRemovalMode::FourierSvd => Method::FourierSvd,
            }
        };
        Self {
            version: VERSION,
            method,
            processing_axis: p.processing_axis,
            detector,
            plane: p.into(),
            bm4d: p.volume_options,
            region,
        }
    }

    fn parse(text: &str) -> Result<Self, String> {
        #[derive(Deserialize)]
        struct Header {
            version: u32,
        }
        let header: Header = toml::from_str(text).map_err(|e| e.to_string())?;
        if header.version != VERSION {
            return Err(format!(
                "Unsupported settings version {}. This program reads version {VERSION}.",
                header.version
            ));
        }
        check_underflow(text)?;
        let settings: Self = toml::from_str(text).map_err(|e| e.to_string())?;
        settings.validate()?;
        Ok(settings)
    }

    pub fn read(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse(&text)
    }

    pub(crate) fn encode(&self) -> Result<String, String> {
        self.validate()?;
        toml::to_string_pretty(self).map_err(|e| e.to_string())
    }

    fn validate(&self) -> Result<(), String> {
        let p = &self.plane;
        let b = self.bm4d;
        fn range<T: PartialOrd + std::fmt::Display>(
            field: &str,
            x: T,
            min: T,
            max: T,
        ) -> Result<(), String> {
            if x >= min && x <= max {
                Ok(())
            } else {
                Err(format!("{field} must be between {min} and {max}."))
            }
        }
        range("processing_axis", self.processing_axis, 0, 2)?;
        range("plane.sigma_random", p.sigma_random, 0., MAX_SIGMA_FRACTION)?;
        if let Some(sigma) = p.sigma_data {
            range("plane.sigma_data", sigma, 0., f32::MAX)?;
        }
        range("plane.patch_size", p.patch_size, 4, 16)?;
        range("plane.search_window", p.search_window, 16, 64)?;
        range("plane.max_matches", p.max_matches, 8, 64)?;
        range("plane.fft_alpha", p.fft_alpha, 0., 5.)?;
        range("plane.notch_width", p.notch_width, 0.5, 5.)?;
        range("plane.num_scales", p.num_scales, 0, 6)?;
        for (field, value, max) in [
            ("bm4d.cube_size", b.cube_size, 8),
            ("bm4d.step_size", b.step_size, 8),
            ("bm4d.search_window", b.search_window, 51),
            ("bm4d.max_matches", b.max_matches, 128),
            ("bm4d.slab_depth", b.slab_depth, 1024),
        ] {
            if let Some(x) = value {
                range(field, x, 1, max)?;
            }
        }
        if let Some(span) = b.signal_range {
            range("bm4d.signal_range", span, f32::MIN_POSITIVE, f32::MAX)?;
        }
        b.resolve().0.validate().map_err(|e| format!("bm4d.{e}"))?;
        if let Some(bounds) = self.region {
            for a in 0..3 {
                if bounds.start[a] >= bounds.end[a] {
                    return Err(format!(
                        "region.end[{a}] must be greater than region.start[{a}]."
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn apply(&self, p: &mut Bm3dParameters) {
        p.volumetric = matches!(self.method, Method::Bm4d);
        p.mode = match self.method {
            Method::Generic => RingRemovalMode::Generic,
            Method::Streak => RingRemovalMode::Streak,
            Method::MultiscaleStreak => RingRemovalMode::MultiscaleStreak,
            Method::FourierSvd => RingRemovalMode::FourierSvd,
            Method::Bm4d => p.mode,
        };
        p.processing_axis = self.processing_axis;
        p.set_volume_options(self.bm4d);
        p.auto_sigma = self.plane.auto_sigma;
        p.sigma_random = self.plane.sigma_random;
        p.sigma_data = self.plane.sigma_data;
        p.sigma_units = match p.sigma_data {
            Some(_) => SigmaUnits::Data,
            None => SigmaUnits::Fraction,
        };
        p.patch_size = self.plane.patch_size;
        p.search_window = self.plane.search_window;
        p.max_matches = self.plane.max_matches;
        p.use_hadamard_fast_mode = self.plane.use_hadamard_fast_mode;
        p.fft_alpha = self.plane.fft_alpha;
        p.notch_width = self.plane.notch_width;
        p.num_scales = self.plane.num_scales;
        p.log_domain_input = self.plane.log_domain_input;
    }

    pub fn parameters(&self) -> Bm3dParameters {
        let mut p = Bm3dParameters::default();
        self.apply(&mut p);
        p
    }

    pub fn check_input(&self, input: &Volume3D, use_region: bool) -> Result<Bounds, String> {
        if (input.sequence
            || input
                .inputs
                .first()
                .is_some_and(|path| crate::is_tiff(path)))
            && input.detector != self.detector
        {
            return Err(
                "detector differs from the open TIFF. Load these settings before opening the TIFF."
                    .into(),
            );
        }
        let p = self.parameters();
        let shape = input.original_shape();
        if shape.contains(&0) {
            return Err("Input shape has an empty axis.".into());
        }
        let bounds = if use_region {
            self.region
                .ok_or("region is missing. Save a test box or omit --use-region.")?
        } else {
            Bounds {
                start: [0; 3],
                end: shape,
            }
        };
        if !bounds.fits(shape) {
            return Err(format!("region exceeds the input shape {shape:?}."));
        }
        crate::region::filter::context(input, bounds, &p)
            .map_err(|e| format!("{}: {e}", p.method_label()))
    }
}

#[cfg(test)]
mod tests;
