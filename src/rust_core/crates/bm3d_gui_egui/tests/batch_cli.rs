use std::process::Command;
use std::sync::{Mutex, MutexGuard, PoisonError};

// A child inherits the descriptor, and so the lock, of any HDF5 file open when it starts.
fn one_at_a_time() -> MutexGuard<'static, ()> {
    static RUNNING: Mutex<()> = Mutex::new(());
    RUNNING.lock().unwrap_or_else(PoisonError::into_inner)
}

fn command(dir: &std::path::Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_bm3dornl-gui"));
    cmd.env("HOME", dir)
        .env("XDG_DATA_HOME", dir)
        .env("LOCALAPPDATA", dir);
    cmd.env_remove("DISPLAY").env_remove("WAYLAND_DISPLAY");
    cmd
}

#[test]
fn redirected_streams_and_status_reach_the_caller_without_a_window() {
    let _guard = one_at_a_time();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let settings = dir.join("settings.toml");
    let input = dir.join("scan.h5");
    let target = dir.join("filtered");
    {
        let file = hdf5_metno::File::create(&input).unwrap();
        file.new_dataset::<f32>()
            .shape((8, 8, 8))
            .create("scan")
            .unwrap();
    }
    std::fs::write(
        &settings,
        "version=1\nmethod='generic'\nprocessing_axis=1\ndetector='as-is'\n",
    )
    .unwrap();
    let mut cmd = command(dir);
    cmd.arg("--batch")
        .arg(&settings)
        .arg("--output")
        .arg(&target)
        .arg("--dry-run")
        .arg(&input);
    let output = cmd.output().unwrap();
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stdout).contains("scan_processed.h5"));
    assert!(!target.exists());
    assert!(String::from_utf8_lossy(&output.stdout).contains("write access was not checked"));
    #[cfg(target_os = "macos")]
    let root = dir.join("Library/Application Support/bm3dornl");
    #[cfg(not(target_os = "macos"))]
    let root = dir.join("bm3dornl");
    assert!(!root.exists());
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(
        root.join("diagnostics.enabled"),
        "on-0123456789abcdefghijklmn",
    )
    .unwrap();
    std::fs::write(&settings, "version=2").unwrap();
    let output = cmd.output().unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("version 2"));
    let path = std::fs::read_dir(root.join("logs"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let log = std::fs::read_to_string(path).unwrap();
    assert!(log.contains("ERROR Batch failed."));
    assert!(!log.contains("settings.toml") && !log.contains("scan.h5"));
    assert_eq!(
        command(dir).arg("--batch").output().unwrap().status.code(),
        Some(2)
    );
}

#[test]
fn a_closed_reader_does_not_interrupt_filtering_or_change_exit_status() {
    use std::process::Stdio;
    let _guard = one_at_a_time();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let settings = dir.join("settings.toml");
    std::fs::write(
        &settings,
        "version=1\nmethod='generic'\nprocessing_axis=0\ndetector='as-is'\n",
    )
    .unwrap();
    let target = dir.join("out");
    let mut cmd = command(dir);
    cmd.arg("--batch")
        .arg(&settings)
        .arg("--output")
        .arg(&target);
    for name in ["one.tif", "two.tif"] {
        let input = dir.join(name);
        let file = std::fs::File::create(&input).unwrap();
        tiff::encoder::TiffEncoder::new(file)
            .unwrap()
            .write_image::<tiff::encoder::colortype::Gray32Float>(12, 8, &[1.; 96])
            .unwrap();
        cmd.arg(input);
    }
    let closed = |cmd: &mut Command| {
        let mut child = cmd
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        drop(child.stdout.take());
        drop(child.stderr.take());
        child.wait().unwrap().code()
    };
    assert_eq!(closed(&mut cmd), Some(0));
    assert!(target.join("one_processed.tiff").exists());
    assert!(target.join("two_processed.tiff").exists());
    assert_eq!(closed(&mut cmd), Some(1));
    assert_eq!(closed(command(dir).arg("--batch")), Some(2));
}

#[test]
fn unfiltered_slices_are_explained_in_the_batch_output() {
    let _guard = one_at_a_time();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let input = dir.join("input.tif");
    let mut pages =
        tiff::encoder::TiffEncoder::new(std::fs::File::create(&input).unwrap()).unwrap();
    for range in [4000.0, 4e9, 60000.0, 5000.0, 0.0f32] {
        let page: Vec<_> = (0..96)
            .map(|i| range * (i * 7 % 11) as f32 / 10.0)
            .collect();
        pages
            .write_image::<tiff::encoder::colortype::Gray32Float>(12, 8, &page)
            .unwrap();
    }
    drop(pages);
    let large = "2 slices left unfiltered: sigma is more than half their gray range. Lower sigma to filter them.";
    let small =
        "1 slice left unfiltered: sigma is too small for its gray range. Raise sigma to filter it.";
    for (method, last) in [
        ("generic", small.to_owned()),
        (
            "streak",
            format!("{small} Streaks in these slices were not removed."),
        ),
    ] {
        let settings = dir.join("settings.toml");
        std::fs::write(
            &settings,
            format!("version=1\nmethod='{method}'\nprocessing_axis=0\ndetector='as-is'\n[plane]\nauto_sigma=false\nsigma_data=3000\n"),
        )
        .unwrap();
        let run = command(dir)
            .arg("--batch")
            .arg(&settings)
            .arg("--output")
            .arg(dir.join(method))
            .arg(&input)
            .output()
            .unwrap();
        assert!(run.status.success(), "{run:?}");
        let stdout = String::from_utf8_lossy(&run.stdout);
        let notes: Vec<_> = stdout
            .lines()
            .filter(|l| l.contains("unfiltered"))
            .collect();
        assert_eq!(notes, [large, &last], "{stdout}");
    }
}

#[cfg(unix)]
#[test]
fn dry_run_skips_the_output_write_check() {
    use std::os::unix::fs::PermissionsExt;
    let _guard = one_at_a_time();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let input = dir.join("input.tif");
    tiff::encoder::TiffEncoder::new(std::fs::File::create(&input).unwrap())
        .unwrap()
        .write_image::<tiff::encoder::colortype::Gray32Float>(12, 8, &[1.; 96])
        .unwrap();
    let settings = dir.join("settings.toml");
    std::fs::write(
        &settings,
        "version=1\nmethod='generic'\nprocessing_axis=0\ndetector='as-is'\n",
    )
    .unwrap();
    let target = dir.join("out");
    std::fs::create_dir(&target).unwrap();
    std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o555)).unwrap();
    if tempfile::NamedTempFile::new_in(&target).is_ok() {
        return;
    }
    let mut cmd = command(dir);
    cmd.arg("--batch")
        .arg(settings)
        .arg("--output")
        .arg(&target)
        .arg(&input);
    let run = cmd.output().unwrap();
    assert_eq!(run.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&run.stderr).contains("Cannot write"));
    assert!(!String::from_utf8_lossy(&run.stdout).contains("[1/1]"));
    let dry = cmd.arg("--dry-run").output().unwrap();
    assert!(dry.status.success());
    assert!(String::from_utf8_lossy(&dry.stdout).contains("write access was not checked"));
}
