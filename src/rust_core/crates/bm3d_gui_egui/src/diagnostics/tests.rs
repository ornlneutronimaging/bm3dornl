use super::*;
use crate::ui::ErrorNotice;

#[test]
fn setting_defaults_off_and_survives_restarts() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("app");
    let settings = Diagnostics::load(root.clone());
    assert!(!settings.active());
    assert!(!root.exists());
    settings.set_enabled(true).unwrap();
    let restored = Diagnostics::load(root.clone());
    assert!(restored.active());
    restored.set_enabled(false).unwrap();
    assert!(!settings.active());
    assert!(
        settings
            .recording_permit(&settings.session().unwrap())
            .unwrap()
            .is_none()
    );
    assert!(!Diagnostics::load(root).active());
}

#[test]
fn inactive_window_can_revoke_shared_recording_in_one_click() {
    use egui::{Event, Role, accesskit};
    let temp = tempfile::tempdir().unwrap();
    let inactive = Diagnostics::load(temp.path().to_owned());
    let other = Diagnostics::load(temp.path().to_owned());
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let frame = |events| {
        let input = egui::RawInput {
            events,
            ..Default::default()
        };
        let mut output = ctx.run_ui(input, |ui| inactive.preference_ui(ui));
        output.textures_delta.clear();
        output.platform_output.accesskit_update.unwrap()
    };
    let click = |role, label, concurrent_off| {
        let tree = frame(vec![]);
        let (id, _) = tree
            .nodes
            .iter()
            .find(|(_, node)| node.role() == role && node.label() == Some(label))
            .unwrap();
        if concurrent_off {
            other.set_enabled(false).unwrap();
        }
        frame(vec![Event::AccessKitActionRequest(
            accesskit::ActionRequest {
                action: accesskit::Action::Click,
                target_tree: tree.tree_id,
                target_node: *id,
                data: None,
            },
        )]);
    };
    for concurrent_off in [false, true] {
        other.set_enabled(true).unwrap();
        assert!(!inactive.active());
        click(Role::RadioButton, "Off", concurrent_off);
        assert!(!other.active());
        assert!(inactive.shared_token().is_none());
        assert!(inactive.log.lock().unwrap().is_none());
    }

    other.set_enabled(true).unwrap();
    click(Role::Button, "Start in this window", false);
    assert!(inactive.active());
    assert!(inactive.log.lock().unwrap().is_some());
    click(Role::RadioButton, "Off", false);
    assert!(!inactive.active());
    click(Role::RadioButton, "On", false);
    assert!(inactive.active());
    assert!(!other.active());
    other.set_enabled(true).unwrap();
    let permit = other
        .recording_permit(&other.session().unwrap())
        .unwrap()
        .unwrap();
    click(Role::RadioButton, "Off", false);
    assert!(inactive.problem().unwrap().contains("Choose Off again"));
    assert!(
        inactive
            .problem()
            .unwrap()
            .contains("saved setting is still On")
    );
    assert!(!inactive.active());
    drop(permit);
    click(Role::RadioButton, "Off", false);
    assert!(inactive.problem().is_none());
    assert!(!other.active());
    fs::write(inactive.marker(), b"unknown").unwrap();
    for choice in ["On", "Off"] {
        click(Role::RadioButton, choice, false);
        assert_eq!(inactive.problem(), Some(INVALID_SETTING));
        assert_eq!(fs::read(inactive.marker()).unwrap(), b"unknown");
    }
}

#[test]
fn opt_out_locks_a_writable_marker_without_creating_or_truncating_it() {
    let temp = tempfile::tempdir().unwrap();
    let settings = Diagnostics::load(temp.path().to_owned());
    assert_eq!(
        settings.lock_for_opt_out("missing").unwrap_err().kind(),
        io::ErrorKind::NotFound
    );
    assert!(!settings.marker().exists());
    settings.set_enabled(true).unwrap();
    let token = settings.shared_token().unwrap();
    assert!(settings.lock_for_opt_out("stale").is_err());
    let lock = settings.lock_for_opt_out(&token).unwrap();
    let mut file = lock.0.as_file();
    assert_eq!(file.metadata().unwrap().len(), MARKER_LEN);
    file.rewind().unwrap();
    file.write_all(token.as_bytes()).unwrap();
    drop(lock);
    assert_eq!(settings.shared_token(), Some(token));
}

#[test]
fn new_opt_in_elsewhere_does_not_resume_recording() {
    let temp = tempfile::tempdir().unwrap();
    let local = Diagnostics::load(temp.path().to_owned());
    local.set_enabled(true).unwrap();
    let other = Diagnostics::load(temp.path().to_owned());
    other.set_enabled(false).unwrap();
    assert!(!local.active());
    other.set_enabled(true).unwrap();
    assert!(other.active());
    assert!(!local.active());
    let pending = local.session().unwrap();
    assert!(local.recording_permit(&pending).unwrap().is_none());
    local.write_report(&pending, b"old panic").unwrap();
    local.set_enabled(true).unwrap();
    assert!(local.active());
    local.write_report(&pending, b"old panic").unwrap();
    assert!(
        fs::read_dir(temp.path().join("logs")).unwrap().all(|e| e
            .unwrap()
            .path()
            .extension()
            .unwrap()
            == "log")
    );
}

#[test]
fn local_off_discards_a_prepared_report_even_when_revocation_is_busy() {
    let temp = tempfile::tempdir().unwrap();
    let local = Diagnostics::load(temp.path().to_owned());
    local.set_enabled(true).unwrap();
    let pending = local.session().unwrap();
    let _permit = local.recording_permit(&pending).unwrap().unwrap();
    assert_eq!(
        local.set_enabled(false).unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
    local.write_report(&pending, b"old panic").unwrap();
    local.set_enabled(true).unwrap();
    local.write_report(&pending, b"old panic").unwrap();
    assert_eq!(fs::read_dir(temp.path().join("logs")).unwrap().count(), 2);
}

#[test]
fn a_busy_writer_cannot_block_opt_out() {
    let temp = tempfile::tempdir().unwrap();
    let local = Diagnostics::load(temp.path().to_owned());
    local.set_enabled(true).unwrap();
    let other = Diagnostics::load(temp.path().to_owned());
    let permit = other
        .recording_permit(&other.session().unwrap())
        .unwrap()
        .unwrap();
    let result = std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::channel();
        let settings = &local;
        let worker = scope.spawn(move || tx.send(settings.set_enabled(false)).unwrap());
        let result = rx.recv_timeout(std::time::Duration::from_secs(3));
        drop(permit);
        worker.join().unwrap();
        result
    });
    assert_eq!(
        result.unwrap().unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
    assert!(!local.active());
    assert!(other.active());
    local.set_enabled(false).unwrap();
    assert!(!other.active());
}

#[test]
#[cfg(unix)]
fn a_descriptor_inherited_by_a_child_does_not_keep_the_lock() {
    let temp = tempfile::tempdir().unwrap();
    let settings = Diagnostics::load(temp.path().to_owned());
    settings.set_enabled(true).unwrap();
    let permit = settings
        .recording_permit(&settings.session().unwrap())
        .unwrap()
        .unwrap();
    let inherited = permit.0.as_file().try_clone().unwrap();
    drop(permit);
    settings.set_enabled(false).unwrap();
    drop(inherited);
}

#[test]
fn local_opt_out_blocks_a_pending_report_on_a_fresh_marker() {
    let temp = tempfile::tempdir().unwrap();
    let local = Diagnostics::load(temp.path().to_owned());
    let other = Diagnostics::load(temp.path().to_owned());
    local.set_enabled(true).unwrap();
    let session = local.session().unwrap();
    local.set_enabled(false).unwrap();
    other.set_enabled(true).unwrap();
    let marker = File::open(local.marker()).unwrap();
    assert!(
        local
            .lock_for_recording(&session, marker)
            .unwrap()
            .is_none()
    );
    assert!(
        other
            .recording_permit(&other.session().unwrap())
            .unwrap()
            .is_some()
    );
}

#[test]
#[cfg(unix)]
fn replaced_marker_cannot_authorize_a_write() {
    let temp = tempfile::tempdir().unwrap();
    let settings = Diagnostics::load(temp.path().to_owned());
    settings.set_enabled(true).unwrap();
    let old = File::open(settings.marker()).unwrap();
    settings.set_enabled(false).unwrap();
    settings.set_enabled(true).unwrap();
    assert!(
        settings
            .lock_for_recording(&settings.session().unwrap(), old)
            .unwrap()
            .is_none()
    );
    let permit = settings
        .recording_permit(&settings.session().unwrap())
        .unwrap()
        .unwrap();
    assert!(matches!(
        File::open(settings.marker()).unwrap().try_lock(),
        Err(std::fs::TryLockError::WouldBlock)
    ));
    drop(permit);
    settings.set_enabled(false).unwrap();
}

#[test]
fn partial_event_rolls_back_to_the_current_header_or_previous_event() {
    for rotate in [true, false] {
        let temp = tempfile::tempdir().unwrap();
        let settings = Diagnostics::load(temp.path().to_owned());
        settings.set_enabled(true).unwrap();
        let path = fs::read_dir(temp.path().join("logs"))
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let expected = if rotate {
            let mut guard = settings.log.lock().unwrap();
            let file = guard.as_mut().unwrap();
            file.set_len(MAX_BYTES).unwrap();
            file.seek(io::SeekFrom::End(0)).unwrap();
            header()
        } else {
            fs::read_to_string(&path).unwrap()
        };
        let failed = settings.append_with("INFO", format_args!("unwritten"), |file, line| {
            file.write_all(&line[..8])?;
            Err(io::Error::other("short event"))
        });
        assert!(failed.is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), expected);
        settings.append("ERROR", format_args!("retry")).unwrap();
        let text = fs::read_to_string(&path).unwrap();
        let event = text.strip_prefix(&expected).unwrap();
        let (time, message) = event.split_once(' ').unwrap();
        assert!(time.parse::<u64>().is_ok());
        assert_eq!(message, "ERROR retry\n");
    }
}

#[test]
fn unrelated_setting_file_cannot_enable_logging_or_be_replaced() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("diagnostics.enabled");
    fs::write(&path, b"bad").unwrap();
    let settings = Diagnostics::load(temp.path().to_owned());
    assert!(!settings.active());
    assert_eq!(settings.problem(), Some(INVALID_SETTING));
    assert!(settings.set_enabled(true).is_err());
    assert!(!temp.path().join("logs").exists());
    assert_eq!(fs::read(path).unwrap(), b"bad");
}

#[test]
fn incomplete_header_is_replaced_on_retry() {
    let temp = tempfile::tempdir().unwrap();
    let settings = Diagnostics::load(temp.path().to_owned());
    settings.set_enabled(true).unwrap();
    let mut guard = settings.log.lock().unwrap();
    let file = guard.as_mut().unwrap();
    file.set_len(8).unwrap();
    file.seek(io::SeekFrom::End(0)).unwrap();
    drop(guard);
    settings.append("INFO", format_args!("retry")).unwrap();
    let path = fs::read_dir(temp.path().join("logs"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let log = fs::read_to_string(path).unwrap();
    assert!(log.contains(env!("CARGO_PKG_VERSION")), "{log}");
    assert!(log.contains(env::consts::OS));
    assert!(log.ends_with("INFO retry\n"));
}

#[test]
fn full_log_restarts_with_version_and_latest_event() {
    let temp = tempfile::tempdir().unwrap();
    let settings = Diagnostics::load(temp.path().to_owned());
    settings.set_enabled(true).unwrap();
    let mut guard = settings.log.lock().unwrap();
    let file = guard.as_mut().unwrap();
    file.set_len(MAX_BYTES).unwrap();
    file.seek(io::SeekFrom::End(0)).unwrap();
    drop(guard);
    settings
        .append("ERROR", format_args!("last error"))
        .unwrap();
    let log = fs::read_dir(temp.path().join("logs"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    let text = fs::read_to_string(log.path()).unwrap();
    assert!(text.len() < MAX_BYTES as usize);
    assert!(text.contains(env!("CARGO_PKG_VERSION")));
    assert!(text.ends_with("ERROR last error\n"));
}

fn run_process(root: &std::path::Path, case: &str) -> std::process::Output {
    Command::new(env::current_exe().unwrap())
        .args([
            "--exact",
            "diagnostics::tests::panic_process",
            "--nocapture",
        ])
        .env("BM3D_TEST_DIAGNOSTICS_ROOT", root)
        .env("BM3D_TEST_DIAGNOSTICS_CASE", case)
        .output()
        .unwrap()
}

#[test]
fn panic_process() {
    let Some(root) = env::var_os("BM3D_TEST_DIAGNOSTICS_ROOT") else {
        return;
    };
    install_at(root.into());
    let settings = DIAGNOSTICS.get().unwrap();
    match env::var("BM3D_TEST_DIAGNOSTICS_CASE").unwrap().as_str() {
        "off" => {}
        "off-batch" => {
            assert!(!settings.active());
            let args = [
                "--batch".into(),
                settings.root.join("missing.toml").into_os_string(),
                "--output".into(),
                settings.root.join("out").into_os_string(),
                settings.root.join("input.tif").into_os_string(),
            ];
            assert_eq!(crate::batch::main(args.into_iter()), 1);
            error("Batch failed.");
            return;
        }
        "on" => {
            settings.set_enabled(true).unwrap();
            crate::ui::save_dialog::tests::sequence_permissions_notice();
            crate::ui::save_dialog::tests::sequence_destination_notice();
        }
        "revoked" => {
            settings.set_enabled(true).unwrap();
            assert!(run_process(&settings.root, "revoke").status.success());
        }
        "revoke" => {
            assert!(settings.active());
            settings.set_enabled(false).unwrap();
            return;
        }
        "disable" => {
            settings.set_enabled(true).unwrap();
            settings.set_enabled(false).unwrap();
            assert!(run_process(&settings.root, "off-batch").status.success());
            let gui = run_process(&settings.root, "off");
            assert!(String::from_utf8_lossy(&gui.stderr).contains("diagnostic test panic"));
        }
        _ => settings.set_enabled(true).unwrap(),
    }
    let _ = ErrorNotice::new("Could not load the data.", "Retry.")
        .with_details("/home/private/scan.h5");
    let mut app = crate::App {
        volume: Some(crate::Volume3D::new(ndarray::Array3::from_elem(
            (9, 10, 11),
            7890.25,
        ))),
        ..Default::default()
    };
    app.bm3d_params.auto_sigma = false;
    app.bm3d_params.sigma_random = 0.125;
    app.bm3d_params.sigma_units = crate::ui::SigmaUnits::Fraction;
    app.start_processing(None, true);
    app.processing_manager.cancel();
    app.bm3d_params.volumetric = true;
    app.bm3d_params.volume_options.sigma = Some(0.25);
    app.start_processing(None, true);
    app.processing_manager.cancel();
    if env::var("BM3D_TEST_DIAGNOSTICS_CASE").unwrap() == "private" {
        let value = r"C:\private\scan.h5";
        panic!("Bad data in {value}");
    }
    panic!("diagnostic test panic");
}

#[test]
fn only_opted_in_process_writes_errors_and_reports() {
    let _guard = crate::HDF5_OR_SPAWN.lock().unwrap();
    for case in ["off", "on", "disable", "private", "revoked"] {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("app");
        let output = run_process(&root, case);
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(if case == "private" {
                "Bad data in"
            } else {
                "diagnostic test panic"
            }),
            "{stderr}"
        );
        if case == "off" {
            assert!(!root.exists());
            continue;
        }
        let mut files = fs::read_dir(root.join("logs"))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect::<Vec<_>>();
        files.sort();
        if case == "revoked" {
            assert_eq!(files.len(), 2);
            for path in files {
                assert_eq!(path.extension().unwrap(), "log");
                let text = fs::read_to_string(path).unwrap();
                assert_eq!(text.lines().count(), 3, "{text}");
            }
            continue;
        }
        let log = fs::read_to_string(files.pop().unwrap()).unwrap();
        assert!(log.contains(env::consts::OS));
        assert!(!log.contains("private"));
        if case == "disable" {
            assert!(files.is_empty());
            assert!(!log.contains("ERROR"));
            continue;
        }
        assert!(log.contains("ERROR Could not load the data."));
        if case == "on" {
            assert!(log.contains("ERROR Could not set TIFF sequence permissions."));
            assert!(log.contains("ERROR Invalid export destination."));
            assert!(!log.contains("Choose a new folder name"));
        }
        assert!(log.contains("BM3D shape=[9, 10, 11] axis=1"), "{log}");
        assert!(log.contains("sigma_random: 0.125"));
        assert!(log.contains("BM4D shape=[9, 10, 11]"));
        assert!(log.contains("sigma: Some(0.25)"));
        assert!(!log.contains("7890.25"));
        assert_eq!(files.len(), 1);
        let report = fs::read_to_string(&files[0]).unwrap();
        assert!(report.contains("Location: tests.rs:"));
        assert!(report.split_once("Backtrace:\n").unwrap().1.contains("0:"));
        assert!(!report.contains(['/', '\\']));
        if case == "private" {
            assert!(report.contains("withheld"));
            assert!(!report.contains("scan.h5"));
        } else {
            assert!(report.contains("Panic: diagnostic test panic"));
        }
    }
}

#[test]
fn cpu_line_lists_brand_cores_and_each_feature() {
    let features = [("sse2", true), ("avx2", true), ("avx512f", false)];
    assert_eq!(
        cpu::format_line(Some("  Intel(R) Core(TM)\0 i9 w/ C:\\x  "), 36, &features),
        "CPU Intel(R) Core(TM) i9 w? C:?x, estimated parallelism 36, +sse2 +avx2 -avx512f"
    );
    assert_eq!(
        cpu::format_line(None, 0, &[]),
        "CPU unknown, estimated parallelism 0,"
    );
    let long = cpu::format_line(Some(&"é".repeat(100)), 1, &[]);
    assert_eq!(
        long,
        format!("CPU {}, estimated parallelism 1,", "?".repeat(64))
    );
    let line = cpu::summary();
    assert!(line.starts_with("CPU "), "{line}");
    #[cfg(target_arch = "x86_64")]
    assert!(line.contains(" +sse2"), "{line}");
    #[cfg(target_arch = "aarch64")]
    assert!(line.contains(" +neon"), "{line}");
    assert!(header().lines().nth(1) == Some(line));
}

#[test]
fn crash_line_names_code_module_offset_and_thread() {
    let mut buf = [0; crash::LINE];
    let len = crash::format_line(
        &mut buf,
        1766300000,
        0xC000_001D,
        Some(("bm3dornl-gui.exe", 0x1a2b3c)),
        true,
    );
    assert_eq!(
        std::str::from_utf8(&buf[..len]).unwrap(),
        "1766300000 CRASH 0xC000001D illegal instruction in bm3dornl-gui.exe+0x1A2B3C thread=main\n"
    );
    for (code, name) in [
        (0xC000_0005, "access violation"),
        (0xC000_00FD, "stack overflow"),
        (0xC000_0094, "integer divide by zero"),
        (0x1234, "unknown exception"),
    ] {
        let len = crash::format_line(&mut buf, 1, code, None, false);
        assert_eq!(
            std::str::from_utf8(&buf[..len]).unwrap(),
            format!("1 CRASH 0x{code:08X} {name} in unknown module thread=worker\n")
        );
    }
    let long = "m".repeat(400);
    let len = crash::format_line(
        &mut buf,
        u64::MAX,
        0xC000_0005,
        Some((&long, usize::MAX)),
        false,
    );
    assert!(len <= crash::LINE);
    assert_eq!(buf[len - 1], b'\n');
}

#[test]
fn crash_module_is_a_file_name_or_placeholder() {
    let name_of = |path: &str, size: usize| {
        let mut wide = vec![0u16; size];
        let units = path.encode_utf16().collect::<Vec<_>>();
        let len = units.len().min(size);
        wide[..len].copy_from_slice(&units[..len]);
        let mut name = [0; 64];
        let written = crash::file_name(&wide, len, &mut name);
        String::from_utf8(name[..written].to_vec()).unwrap()
    };
    let path = r"C:\Program Files\bm3dornl\bm3dornl-gui.exe";
    assert_eq!(name_of(path, 1024), "bm3dornl-gui.exe");
    assert_eq!(name_of(r"C:\Users\é\a/b.dll", 64), "b.dll");
    assert_eq!(name_of(r"C:\é\ö.dll", 64), "?.dll");
    // A full buffer means Windows truncated the path, possibly inside a folder name.
    assert_eq!(name_of(path, 20), "?");
    assert_eq!(name_of("", 8), "?");
    assert_eq!(name_of(&"x".repeat(100), 1024), "x".repeat(64));
}

#[cfg(windows)]
fn run_crash_child(root: &std::path::Path, case: &str) -> std::process::ExitStatus {
    let stderr = root.with_extension(format!("{case}.stderr"));
    let mut child = Command::new(env::current_exe().unwrap())
        .args([
            "--exact",
            "diagnostics::tests::native_crash_process",
            "--nocapture",
        ])
        .env("BM3D_TEST_CRASH_ROOT", root)
        .env("BM3D_TEST_CRASH_CASE", case)
        .stdout(std::process::Stdio::null())
        .stderr(File::create(&stderr).unwrap())
        .spawn()
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            return status;
        }
        if std::time::Instant::now() > deadline {
            let _ = child.kill();
            panic!(
                "{case} child timed out: {}",
                fs::read_to_string(stderr).unwrap()
            );
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

/// Replaces the marker with a new file holding the same token.
#[cfg(windows)]
fn swap_marker() {
    let settings = DIAGNOSTICS.get().unwrap();
    let copy = settings.root.join("copy");
    fs::copy(settings.marker(), &copy).unwrap();
    fs::rename(copy, settings.marker()).unwrap();
}

/// Records `busy` if an opt-out lock attempt would block, otherwise `free`.
#[cfg(windows)]
fn probe_opt_out() {
    let settings = DIAGNOSTICS.get().unwrap();
    let busy = settings
        .lock_for_opt_out(&settings.shared_token().unwrap())
        .is_err_and(|e| e.kind() == io::ErrorKind::WouldBlock);
    fs::write(
        settings.root.join("probe"),
        if busy { "busy" } else { "free" },
    )
    .unwrap();
}

/// Turns diagnostics off in this window while the filter holds the marker lock.
#[cfg(windows)]
fn local_off() {
    let settings = DIAGNOSTICS.get().unwrap();
    assert!(settings.set_enabled(false).is_err());
    let state = if crash::installed() {
        "published"
    } else {
        "unpublished"
    };
    fs::write(settings.root.join("probe"), state).unwrap();
}

#[cfg(windows)]
#[test]
fn native_crash_process() {
    let Some(root) = env::var_os("BM3D_TEST_CRASH_ROOT") else {
        return;
    };
    install_at(root.into());
    let settings = DIAGNOSTICS.get().unwrap();
    let case = env::var("BM3D_TEST_CRASH_CASE").unwrap();
    match case.as_str() {
        "reenable" => {
            settings.set_enabled(false).unwrap();
            settings.set_enabled(true).unwrap();
            return;
        }
        "off" => assert!(!crash::installed()),
        _ => {
            settings.set_enabled(true).unwrap();
            assert!(crash::installed());
        }
    }
    if case == "refused" || case == "restart" {
        assert!(run_crash_child(&settings.root, "reenable").success());
        assert!(!settings.active());
    }
    if case == "restart" {
        let token = settings.shared_token().unwrap();
        settings.start_session(token.clone(), "Diagnostics enabled in this window");
        assert!(crash::armed_for(&token));
    }
    if case == "swapped" {
        crash::BEFORE_LOCK.set(swap_marker).unwrap();
    }
    if case == "locked" {
        crash::BEFORE_WRITE.set(probe_opt_out).unwrap();
    }
    if case == "revoked" {
        crash::AFTER_CONSENT.set(local_off).unwrap();
    }
    if case == "stale" {
        let session = settings.session().unwrap();
        let permit = settings.recording_permit(&session).unwrap().unwrap();
        assert!(settings.set_enabled(false).is_err());
        let log = tempfile::tempfile().unwrap();
        crash::arm(&log, &settings.marker(), &session, || {
            settings.current(&session)
        })
        .unwrap();
        drop(permit);
        assert!(!crash::installed());
        assert_eq!(settings.shared_token().as_deref(), Some(&*session));
    }
    use windows_sys::Win32::System::Diagnostics::Debug::{SEM_NOGPFAULTERRORBOX, SetErrorMode};
    // SAFETY: Not upheld; the deliberate fault ends this child process.
    unsafe {
        SetErrorMode(SEM_NOGPFAULTERRORBOX);
        if case == "access" {
            std::ptr::without_provenance_mut::<u8>(8).write_volatile(1);
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        std::arch::asm!("ud2");
        #[cfg(target_arch = "aarch64")]
        std::arch::asm!("udf #0");
    }
}

#[cfg(windows)]
#[test]
fn native_crash_is_logged_only_when_on() {
    let exe = fs::read(env::current_exe().unwrap()).unwrap();
    let pe = u32::from_le_bytes(exe[0x3c..0x40].try_into().unwrap()) as usize;
    assert_eq!(&exe[pe..pe + 4], b"PE\0\0");
    let image_size = u32::from_le_bytes(exe[pe + 80..pe + 84].try_into().unwrap()) as u64;
    for (case, code, name) in [
        ("illegal", 0xC000_001Du32, Some("illegal instruction")),
        ("access", 0xC000_0005, Some("access violation")),
        ("restart", 0xC000_001D, Some("illegal instruction")),
        ("off", 0xC000_001D, None),
        ("refused", 0xC000_001D, None),
        ("stale", 0xC000_001D, None),
        ("swapped", 0xC000_001D, None),
        ("revoked", 0xC000_001D, None),
        ("locked", 0xC000_001D, Some("illegal instruction")),
    ] {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("app");
        let status = run_crash_child(&root, case);
        let stderr = fs::read_to_string(root.with_extension(format!("{case}.stderr"))).unwrap();
        assert_eq!(status.code(), Some(code as i32), "{case}: {stderr}");
        if case == "off" {
            assert!(!root.exists());
            continue;
        }
        let mut records = Vec::new();
        for entry in fs::read_dir(root.join("logs")).unwrap() {
            let log = fs::read_to_string(entry.unwrap().path()).unwrap();
            assert!(!log.contains('\\'), "{log}");
            records.extend(
                log.lines()
                    .filter(|line| line.contains(" CRASH "))
                    .map(str::to_owned),
            );
        }
        if case == "locked" {
            assert_eq!(fs::read_to_string(root.join("probe")).unwrap(), "busy");
        }
        if case == "revoked" {
            assert_eq!(
                fs::read_to_string(root.join("probe")).unwrap(),
                "unpublished"
            );
        }
        let Some(name) = name else {
            assert!(records.is_empty(), "{case}: {records:?}");
            continue;
        };
        assert_eq!(records.len(), 1, "{case}: {records:?}");
        println!("{}\n{}", cpu::summary(), records[0]);
        let (time, record) = records[0].split_once(" CRASH ").unwrap();
        assert!(time.parse::<u64>().is_ok());
        let place = record
            .strip_prefix(&format!("0x{code:08X} {name} in "))
            .and_then(|rest| rest.strip_suffix(" thread=main"))
            .unwrap_or_else(|| panic!("{case}: {record}"));
        let (module, offset) = place.rsplit_once("+0x").unwrap();
        assert!(module.starts_with("bm3dornl_gui-") && module.ends_with(".exe"));
        let offset = u64::from_str_radix(offset, 16).unwrap();
        assert!((0x1000..image_size).contains(&offset), "{case}: {record}");
    }
}
