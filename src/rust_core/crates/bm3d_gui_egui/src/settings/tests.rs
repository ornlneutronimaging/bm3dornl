use super::*;
use crate::App;
use ndarray::Array3;

pub(super) const BASE: &str =
    "version = 1\nmethod = \"generic\"\nprocessing_axis = 1\ndetector = \"as-is\"\n";

#[test]
fn every_control_round_trips_without_view_state_or_paths() {
    let mut app = App::default();
    let p = &mut app.bm3d_params;
    p.processing_axis = 2;
    p.auto_sigma = false;
    p.sigma_random = 0.016;
    p.patch_size = 7;
    p.search_window = 36;
    p.max_matches = 12;
    p.use_hadamard_fast_mode = true;
    p.fft_alpha = 2.4;
    p.notch_width = 1.4;
    p.num_scales = 3;
    p.log_domain_input = true;
    p.volume_options = VolumeOptions {
        profile: Bm4dProfile::Modified,
        detail: 0.42,
        sigma: Some(1.57),
        strength: Some(1.0),
        signal_range: Some(255.),
        threshold: Some(1.9),
        cube_size: Some(4),
        step_size: Some(2),
        search_window: Some(13),
        max_matches: Some(23),
        slab_depth: Some(8),
        rounded_integers: true,
    };
    let bounds = Some(Bounds {
        start: [3, 1, 0],
        end: [8, 5, 6],
    });
    for method in [
        Method::Bm4d,
        Method::Generic,
        Method::FourierSvd,
        Method::MultiscaleStreak,
        Method::Streak,
    ] {
        let mut original = Settings::capture(p, Detector::Qhy, bounds);
        original.method = method;
        let text = original.encode().unwrap();
        for key in [
            "path",
            "expert",
            "window_level",
            "display",
            "theme",
            "file_name",
        ] {
            assert!(!text.contains(key));
        }
        let restored = Settings::parse(&text).unwrap();
        assert_eq!(restored.region, bounds);
        assert_eq!(restored.detector, Detector::Qhy);
        let r = restored.parameters();
        assert_eq!(r.volume_options, p.volume_options);
        assert_eq!(
            Settings::capture(&r, restored.detector, restored.region)
                .encode()
                .unwrap(),
            text
        );
    }
}

#[test]
fn rounded_integers_round_trips_and_is_omitted_when_off() {
    let settings = Settings::parse(&format!("{BASE}[bm4d]\nrounded_integers = true")).unwrap();
    let text = settings.encode().unwrap();
    assert!(Settings::parse(&text).unwrap().bm4d.rounded_integers);
    let default = Settings::parse(BASE).unwrap();
    assert!(!default.bm4d.rounded_integers);
    assert!(!default.encode().unwrap().contains("rounded_integers"));
}

#[test]
fn strength_round_trips_with_automatic_sigma() {
    let settings = Settings::parse(&format!("{BASE}[bm4d]\nstrength = 0.7")).unwrap();
    let restored = Settings::parse(&settings.encode().unwrap()).unwrap();
    assert_eq!(restored.bm4d.strength, Some(0.7));
    assert_eq!(restored.bm4d.sigma, None);
}

#[test]
fn data_sigma_round_trips_and_only_its_presence_selects_data_units() {
    let load = |plane: &str| {
        let settings = Settings::parse(&format!("{BASE}[plane]\n{plane}")).unwrap();
        let text = settings.encode().unwrap();
        let p = Settings::parse(&text).unwrap().parameters();
        let saved = Settings::capture(&p, Detector::AsIs, None);
        assert_eq!(saved.encode().unwrap(), text);
        (p, text)
    };
    for sigma in ["3000", "3000.0", "3e3"] {
        let (p, text) = load(&format!("auto_sigma = false\nsigma_data = {sigma}"));
        assert_eq!(p.data_sigma(), Some(3000.0));
        assert!(text.contains("sigma_data = 3000.0"));
    }
    let (p, text) = load("auto_sigma = false\nsigma_random = 0.05");
    assert_eq!(p.sigma_units, SigmaUnits::Fraction);
    assert_eq!(p.data_sigma(), None);
    assert_eq!(p.to_config().sigma_random, 0.05);
    assert!(!text.contains("sigma_data"));
    let (p, _) = load("auto_sigma = false\nsigma_random = 0.05\nsigma_data = 0");
    assert_eq!(p.sigma_units, SigmaUnits::Data);
    assert_eq!(p.to_config().sigma_random, 0.0);
    for plane in ["", "auto_sigma = false"] {
        let (p, text) = load(plane);
        assert_eq!(p.data_sigma(), None);
        assert_eq!(p.to_config().sigma_random, 0.0);
        assert!(!text.contains("sigma_data"));
    }
}

#[test]
fn a_missing_data_key_always_means_the_fraction() {
    for plane in [
        "",
        "auto_sigma = false",
        "auto_sigma = false\nsigma_random = 0.0",
        "auto_sigma = true\nsigma_random = 0.05",
        "auto_sigma = false\nsigma_random = 1e-7",
    ] {
        let settings = Settings::parse(&format!("{BASE}[plane]\n{plane}")).unwrap();
        let p = settings.parameters();
        assert_eq!(p.sigma_units, SigmaUnits::Fraction, "{plane}");
        assert_eq!(p.sigma_random, settings.plane.sigma_random);
        let text = settings.encode().unwrap();
        assert!(!text.contains("sigma_data"), "{text}");
        let again = Settings::capture(&p, Detector::AsIs, None);
        assert_eq!(again.encode().unwrap(), text);
    }
    let zero = Settings::parse(&format!("{BASE}[plane]\nsigma_data = 0")).unwrap();
    assert_eq!(zero.parameters().sigma_units, SigmaUnits::Data);
    assert!(zero.encode().unwrap().contains("sigma_data = 0.0"));
}

#[test]
fn a_nonzero_sigma_that_rounds_to_zero_is_refused() {
    for (section, field) in [
        ("plane", "sigma_data"),
        ("plane", "sigma_random"),
        ("bm4d", "sigma"),
    ] {
        for value in [
            "1e-90",
            "-1e-90",
            "1e-46",
            "0.000_1e-99",
            "1e-999",
            "7.0064923216240854e-46",
            "-7.0064923216240854e-46",
        ] {
            let text = format!("{BASE}[{section}]\n{field} = {value}");
            let error = Settings::parse(&text).err();
            let error = error.unwrap_or_else(|| panic!("{field} = {value}"));
            assert!(error.contains("too small"), "{error}");
        }
        for value in ["0", "0.0", "-0.0", "1e-45", "0.25"] {
            assert!(Settings::parse(&format!("{BASE}[{section}]\n{field} = {value}")).is_ok());
        }
    }
}

#[test]
fn settings_with_a_sigma_beyond_the_open_volume_are_refused() {
    let mut app = App::default();
    let ramp = Array3::from_shape_fn((10, 11, 12), |(z, y, x)| (z + y + x) as f32);
    app.setup_volume(Volume3D::from_input(ramp));
    let before = Settings::capture(&app.bm3d_params, app.detector, None)
        .encode()
        .unwrap();
    let text = format!("{BASE}[plane]\nauto_sigma = false\nsigma_data = 3000");
    let error = app
        .install_settings(Settings::parse(&text).unwrap())
        .unwrap_err();
    assert!(error.contains("Sigma is too large"), "{error}");
    let after = Settings::capture(&app.bm3d_params, app.detector, None);
    assert_eq!(after.encode().unwrap(), before);
}

#[test]
fn rejects_unknown_missing_out_of_range_and_inactive_fields() {
    for (text, field) in [
        (
            BASE.replace("version = 1", "version = 2\nfuture = true"),
            "version 2",
        ),
        (
            BASE.replace("processing_axis = 1", "processing_axis = 3"),
            "processing_axis",
        ),
        (BASE.replace("generic", "imaginary"), "method"),
        (BASE.replace("as-is", "unknown"), "detector"),
        (format!("{BASE}path='input'"), "path"),
        (format!("{BASE}[plane]\nunknown = 4"), "unknown"),
        (format!("{BASE}[bm4d]\nslab_depth = 0"), "slab_depth"),
        (format!("{BASE}[bm4d]\nsearch_window = 8"), "search_window"),
        (format!("{BASE}[bm4d]\nsigma = nan"), "sigma"),
        (
            format!("{BASE}[bm4d]\nsigma = 2\nstrength = 0.7"),
            "strength",
        ),
        (format!("{BASE}[plane]\nnotch_width = inf"), "notch_width"),
        (format!("{BASE}[plane]\nsigma_data = nan"), "sigma_data"),
        (format!("{BASE}[plane]\nsigma_data = -1"), "sigma_data"),
        (format!("{BASE}[plane]\nsigma_data = 1e39"), "sigma_data"),
        (format!("{BASE}[plane]\nsigma_data = 1e-90"), "sigma_data"),
        (
            format!("{BASE}[region]\nstart=[0,1,2]\nend=[1,1,8]"),
            "region.end[1]",
        ),
        (format!("{BASE}[region]\nstart=[0,1,2]"), "end"),
        (
            format!("{BASE}[region]\nstart=[0,1,2]\nend=[1,2,8]\ntest=5"),
            "test",
        ),
    ] {
        let err = Settings::parse(&text).err().unwrap();
        assert!(err.contains(field), "{field}: {err}");
    }
}

#[test]
fn pending_crop_survives_first_load_then_clears_on_switch() {
    let mut app = App::default();
    let bounds = Bounds {
        start: [1, 1, 1],
        end: [8, 8, 8],
    };
    app.install_settings(Settings::capture(
        &app.bm3d_params,
        Detector::Timepix,
        Some(bounds),
    ))
    .unwrap();
    app.setup_volume(Volume3D::new(Array3::zeros((10, 11, 12))));
    assert_eq!(app.last_region, Some(bounds));
    app.setup_volume(Volume3D::new(Array3::zeros((10, 11, 12))));
    assert_eq!(app.last_region, None);
    assert_eq!(app.detector, Detector::Timepix);
}

#[test]
fn incompatible_settings_leave_method_detector_result_and_region_untouched() {
    let mut app = App::default();
    let mut input = Volume3D::new(Array3::zeros((10, 11, 12)));
    input.inputs = std::sync::Arc::from(["input.tif".into()]);
    app.setup_volume(input.clone());
    app.processed_volume = Some(input);
    app.last_region = Some(Bounds::center([10, 11, 12]));
    let before = Settings::capture(&app.bm3d_params, app.detector, app.last_region)
        .encode()
        .unwrap();
    for change in [
        BASE.replace("as-is", "ccd"),
        format!("{BASE}[region]\nstart=[1,1,1]\nend=[100,8,8]"),
    ] {
        assert!(
            app.install_settings(Settings::parse(&change).unwrap())
                .is_err()
        );
        assert_eq!(
            Settings::capture(&app.bm3d_params, app.detector, app.last_region)
                .encode()
                .unwrap(),
            before
        );
        assert!(app.processed_volume.is_some());
    }
    app.install_settings(Settings::parse(BASE).unwrap())
        .unwrap();
    assert!(app.processed_volume.is_some());
    assert_eq!(app.bm3d_params.mode, RingRemovalMode::Generic);
    assert!(app.last_region.is_none());
}

#[test]
fn version_one_defaults_are_independent_of_ui_state() {
    let mut p = App::default().bm3d_params;
    p.volume_options.profile = Bm4dProfile::Modified;
    p.volume_options.detail = 0.7;
    p.volume_options.cube_size = Some(2);
    p.search_window = 63;
    p.auto_sigma = false;
    let minimal = Settings::parse(BASE).unwrap();
    minimal.apply(&mut p);
    let text = Settings::capture(&p, Detector::AsIs, None)
        .encode()
        .unwrap();
    let expected = format!(
        "{BASE}{}",
        r#"
[plane]
auto_sigma = true
sigma_random = 0.0
patch_size = 8
search_window = 24
max_matches = 16
use_hadamard_fast_mode = false
fft_alpha = 1.0
notch_width = 2.0
num_scales = 0
log_domain_input = false

[bm4d]
profile = "normal"
detail = 0.0
sigma = "auto"
signal_range = "auto"
threshold = "auto"
cube_size = "auto"
step_size = "auto"
search_window = "auto"
max_matches = "auto"
slab_depth = "auto"
"#
    );
    assert_eq!(
        text.parse::<toml::Table>().unwrap(),
        expected.parse::<toml::Table>().unwrap()
    );
    for tail in [
        "[plane]\n[bm4d]",
        "[plane]\npatch_size=8\n[bm4d]\ndetail=0.0",
    ] {
        assert_eq!(
            Settings::parse(&format!("{BASE}{tail}"))
                .unwrap()
                .encode()
                .unwrap(),
            text
        );
    }
    let (cfg, policy) = Settings::parse(&text).unwrap().bm4d.resolve();
    assert_eq!(
        (
            cfg.hard.cube_size,
            cfg.hard.step_size,
            cfg.hard.search_window,
            cfg.hard.max_matches
        ),
        (4, 3, 11, 16)
    );
    assert_eq!(
        (
            cfg.wiener.cube_size,
            cfg.wiener.step_size,
            cfg.wiener.search_window,
            cfg.wiener.max_matches
        ),
        (4, 3, 11, 32)
    );
    assert_eq!(
        (
            cfg.threshold,
            cfg.sigma,
            cfg.slab_depth,
            policy.binned_levels
        ),
        (2.7, 0., 32, 2)
    );
    assert!(
        policy.escalate_max_matches
            && policy.escalate_threshold
            && policy.escalate_wiener_cube_size
            && policy.narrow_search
    );
    let supplied = Settings::parse(&format!("{BASE}[bm4d]\nsigma=0.02")).unwrap();
    let (cfg, policy) = supplied.bm4d.resolve();
    assert_eq!(cfg.sigma, 0.02);
    assert_eq!(cfg.binned_levels(policy, [64, 256, 256]), 2);
    assert!(policy.narrow_search);
    let typed = Settings::parse(&format!("{BASE}[bm4d]\nsigma=0.02\nsearch_window=11")).unwrap();
    let (cfg, policy) = typed.bm4d.resolve();
    assert_eq!(cfg.binned_levels(policy, [64, 256, 256]), 2);
    assert!(!policy.narrow_search);
    assert_eq!(cfg.hard.search_window, 11);
    let modified = Settings::parse(&format!("{BASE}[bm4d]\nprofile='modified'")).unwrap();
    let (cfg, policy) = modified.bm4d.resolve();
    assert_eq!(
        (
            cfg.threshold,
            cfg.hard.max_matches,
            cfg.wiener.cube_size,
            cfg.wiener.max_matches
        ),
        (2.8, 32, 5, 32)
    );
    assert_eq!(policy.binned_levels, 0);
    assert!(
        !policy.escalate_max_matches
            && !policy.escalate_wiener_cube_size
            && !policy.narrow_search
            && !policy.escalate_threshold
    );
    let pinned = Settings::parse(&text.replace("threshold = \"auto\"", "threshold = 2.7")).unwrap();
    assert!(!pinned.bm4d.resolve().1.escalate_threshold);
}
