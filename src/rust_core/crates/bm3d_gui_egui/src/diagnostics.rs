use eframe::egui;
use same_file::Handle;
use std::backtrace::Backtrace;
use std::env;
use std::fmt::Arguments;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::panic::{self, PanicHookInfo};
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

mod cpu;
mod crash;
#[cfg(test)]
mod tests;

const MAX_BYTES: u64 = 1024 * 1024;
const TOKEN_LEN: usize = 24;
const TOKEN_PREFIX: &str = "on-";
const MARKER_LEN: u64 = (TOKEN_LEN + TOKEN_PREFIX.len()) as u64;
const INVALID_SETTING: &str = "Unrecognized diagnostics.enabled file. Recording is off. Inspect this file in the parent of the log folder before moving it aside.";
static DIAGNOSTICS: OnceLock<Diagnostics> = OnceLock::new();

struct Diagnostics {
    root: PathBuf,
    session: RwLock<Option<Arc<str>>>,
    log: Mutex<Option<File>>,
    problem: Mutex<Option<&'static str>>,
}

#[derive(Debug)]
struct MarkerLock(Handle);

impl Drop for MarkerLock {
    fn drop(&mut self) {
        // A child process holds a copy of the descriptor, and so the lock, between fork and exec.
        let _ = self.0.as_file().unlock();
    }
}

fn data_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    let base = env::var_os("LOCALAPPDATA").map(PathBuf::from);
    #[cfg(target_os = "macos")]
    let base = env::home_dir().map(|home| home.join("Library/Application Support"));
    #[cfg(not(any(windows, target_os = "macos")))]
    let base = env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .or_else(|| env::home_dir().map(|home| home.join(".local/share")));
    base.filter(|path| path.is_absolute())
        .map(|path| path.join("bm3dornl"))
}

pub fn install() {
    if let Some(root) = data_dir() {
        install_at(root);
    }
}

fn install_at(root: PathBuf) {
    crash::set_main_thread();
    let diagnostics = DIAGNOSTICS.get_or_init(|| Diagnostics::load(root));
    let previous = panic::take_hook();
    panic::set_hook(Box::new(move |info| {
        // A panic can happen while the log is locked.
        if let Some(session) = diagnostics.session() {
            let _ = diagnostics.report(&session, info);
        }
        previous(info);
    }));
}

pub fn info(message: Arguments<'_>) {
    record("INFO", message);
}

pub fn error(summary: &'static str) {
    record("ERROR", format_args!("{summary}"));
}

fn record(level: &str, message: Arguments<'_>) {
    if let Some(diagnostics) = DIAGNOSTICS.get()
        && diagnostics.append(level, message).is_err()
    {
        diagnostics.warn("Cannot write the log. Check free space and folder permissions.");
    }
}

fn timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn header() -> String {
    format!(
        "bm3dornl {} {} {}\n{}\n",
        env!("CARGO_PKG_VERSION"),
        env::consts::OS,
        env::consts::ARCH,
        cpu::summary()
    )
}

impl Diagnostics {
    fn load(root: PathBuf) -> Self {
        let diagnostics = Self {
            root,
            session: RwLock::default(),
            log: Mutex::default(),
            problem: Mutex::default(),
        };
        match diagnostics.read_setting() {
            Ok(Some(token)) => diagnostics.start_session(token, "Application started"),
            Ok(None) => {}
            Err(e) if e.kind() == io::ErrorKind::InvalidData => diagnostics.warn(INVALID_SETTING),
            Err(_) => {
                diagnostics.warn("Cannot read the diagnostics setting. Check folder permissions.")
            }
        }
        diagnostics
    }

    fn start_session(&self, token: String, message: &'static str) {
        *self.session.write().unwrap_or_else(|e| e.into_inner()) = Some(token.into());
        if self.append("INFO", format_args!("{message}")).is_err() {
            self.warn("Cannot start the log. Check free space and folder permissions.");
        }
    }

    fn marker(&self) -> PathBuf {
        self.root.join("diagnostics.enabled")
    }

    fn shared_token(&self) -> Option<String> {
        self.read_setting().ok().flatten()
    }

    fn read_setting(&self) -> io::Result<Option<String>> {
        let path = self.marker();
        let meta = match path.symlink_metadata() {
            Ok(meta) => meta,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        let invalid = || io::Error::new(io::ErrorKind::InvalidData, INVALID_SETTING);
        if !meta.is_file() || meta.len() != MARKER_LEN {
            return Err(invalid());
        }
        let mut token = String::new();
        File::open(path)?
            .take(MARKER_LEN + 1)
            .read_to_string(&mut token)?;
        let id = token.strip_prefix(TOKEN_PREFIX).ok_or_else(invalid)?;
        if id.len() != TOKEN_LEN || !id.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return Err(invalid());
        }
        Ok(Some(token))
    }

    fn session(&self) -> Option<Arc<str>> {
        self.session.try_read().ok()?.clone()
    }

    fn current(&self, session: &Arc<str>) -> bool {
        self.session().is_some_and(|s| Arc::ptr_eq(&s, session))
    }

    fn active(&self) -> bool {
        self.session()
            .is_some_and(|s| self.shared_token().as_deref() == Some(&s))
    }

    fn recording_permit(&self, session: &Arc<str>) -> io::Result<Option<MarkerLock>> {
        if !self.current(session) || self.shared_token().as_deref() != Some(session) {
            return Ok(None);
        }
        self.lock_for_recording(session, File::open(self.marker())?)
    }

    fn lock_for_recording(
        &self,
        session: &Arc<str>,
        marker: File,
    ) -> io::Result<Option<MarkerLock>> {
        // A panic must never wait for a lock.
        let locked = MarkerLock(Handle::from_file(marker)?);
        locked.0.as_file().try_lock_shared()?;
        let current = self.shared_token().as_deref() == Some(session)
            && locked.0 == Handle::from_path(self.marker())?
            && self.current(session);
        Ok(current.then_some(locked))
    }

    fn lock_for_opt_out(&self, token: &str) -> io::Result<MarkerLock> {
        let path = self.marker();
        // An exclusive NFS lock requires a writable descriptor.
        let file = File::options().read(true).write(true).open(&path)?;
        let marker = MarkerLock(Handle::from_file(file)?);
        marker.0.as_file().try_lock()?;
        let mut locked_token = String::new();
        marker
            .0
            .as_file()
            .take(MARKER_LEN + 1)
            .read_to_string(&mut locked_token)?;
        if locked_token != token || marker.0 != Handle::from_path(path)? {
            return Err(io::Error::other("Diagnostics setting changed"));
        }
        Ok(marker)
    }

    fn set_enabled(&self, enabled: bool) -> io::Result<()> {
        if enabled {
            fs::create_dir_all(&self.root)?;
            let token = if let Some(token) = self.read_setting()? {
                token
            } else {
                // A fresh opt-in must not authorize pending events from another process.
                let mut marker = tempfile::Builder::new()
                    .prefix(TOKEN_PREFIX)
                    .rand_bytes(TOKEN_LEN)
                    .tempfile_in(&self.root)?;
                let token = marker
                    .path()
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned();
                marker.write_all(token.as_bytes())?;
                marker.persist_noclobber(self.marker())?;
                token
            };
            self.start_session(token, "Diagnostics enabled");
        } else {
            *self.session.write().unwrap_or_else(|e| e.into_inner()) = None;
            crash::disarm();
            if let Ok(mut log) = self.log.try_lock() {
                *log = None;
            }
            if let Some(token) = self.read_setting()? {
                let _marker = self.lock_for_opt_out(&token)?;
                fs::remove_file(self.marker())?;
            }
        }
        Ok(())
    }

    fn new_file(&self, prefix: &str, suffix: &str) -> io::Result<tempfile::NamedTempFile> {
        let folder = self.root.join("logs");
        fs::create_dir_all(&folder)?;
        tempfile::Builder::new()
            .prefix(&format!("{prefix}-{}-", timestamp()))
            .suffix(suffix)
            .tempfile_in(folder)
    }

    fn append(&self, level: &str, message: Arguments<'_>) -> io::Result<()> {
        self.append_with(level, message, File::write_all)
    }

    fn append_with(
        &self,
        level: &str,
        message: Arguments<'_>,
        write_event: impl FnOnce(&mut File, &[u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        let Some(session) = self.session() else {
            return Ok(());
        };
        let mut log = self.log.lock().unwrap_or_else(|e| e.into_inner());
        let Some(_permit) = self.recording_permit(&session)? else {
            return Ok(());
        };
        let opened = log.is_none();
        if opened {
            *log = Some(self.new_file("gui", ".log")?.keep()?.0);
        }
        let file = log.as_mut().unwrap();
        if opened || !crash::armed_for(&session) {
            // If arming fails, logging goes on and later appends retry.
            let _ = crash::arm(file, &self.marker(), &session, || self.current(&session));
        }
        let mut line = format!("{} {level} {message}\n", timestamp());
        if line.len() as u64 > MAX_BYTES - 128 {
            line = format!("{} {level} [oversized message omitted]\n", timestamp());
        }
        let size = file.stream_position()?;
        let header = header();
        if !self.current(&session) {
            return Ok(());
        }
        if size < header.len() as u64 || size + line.len() as u64 > MAX_BYTES {
            file.rewind()?;
            file.set_len(0)?;
            file.write_all(header.as_bytes())?;
        }
        let start = file.stream_position()?;
        if !self.current(&session) {
            return Ok(());
        }
        if let Err(error) = write_event(file, line.as_bytes()) {
            if file.set_len(start).is_err() || file.seek(SeekFrom::Start(start)).is_err() {
                crash::disarm();
                *log = None;
            }
            return Err(error);
        }
        Ok(())
    }

    fn report(&self, session: &Arc<str>, info: &PanicHookInfo<'_>) -> io::Result<()> {
        if self.shared_token().as_deref() != Some(session) {
            return Ok(());
        }
        let mut report = Vec::new();
        // Formatted panic payloads can contain paths, metadata or pixel values.
        let message = info
            .payload()
            .downcast_ref::<&str>()
            .copied()
            .filter(|text| !text.contains(['/', '\\', '\n', '\r']))
            .unwrap_or("[message withheld for privacy]");
        writeln!(report, "{}Panic: {message}", header())?;
        if let Some(location) = info.location() {
            let name = location
                .file()
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or_default();
            writeln!(
                report,
                "Location: {name}:{}:{}",
                location.line(),
                location.column()
            )?;
        }
        writeln!(report, "Backtrace:")?;
        for line in Backtrace::force_capture().to_string().lines() {
            if !line.contains(['/', '\\']) && !line.trim_start().starts_with("at ") {
                writeln!(report, "{line}")?;
            }
        }
        self.write_report(session, &report)
    }

    fn write_report(&self, session: &Arc<str>, report: &[u8]) -> io::Result<()> {
        let Some(_permit) = self.recording_permit(session)? else {
            return Ok(());
        };
        if !self.current(session) {
            return Ok(());
        }
        let mut file = self.new_file("crash", ".txt")?;
        if !self.current(session) {
            return Ok(());
        }
        file.write_all(report)?;
        if self.current(session) {
            file.keep()?;
        }
        Ok(())
    }

    fn warn(&self, message: &'static str) {
        *self.problem.lock().unwrap_or_else(|e| e.into_inner()) = Some(message);
    }

    fn problem(&self) -> Option<&'static str> {
        *self.problem.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn preference_ui(&self, ui: &mut egui::Ui) {
        let token = self.shared_token();
        let shared = token.is_some();
        ui.label("Save error logs and crash reports");
        let mut choice = None;
        // Another window can change the setting between drawing and clicking.
        ui.horizontal(|ui| {
            if ui.radio(!shared, "Off").clicked() {
                choice = Some(false);
            }
            if ui.radio(shared, "On").clicked() {
                choice = Some(true);
            }
        });
        if let Some(enabled) = choice {
            *self.problem.lock().unwrap_or_else(|e| e.into_inner()) = None;
            if let Err(error) = self.set_enabled(enabled) {
                self.warn(if error.kind() == io::ErrorKind::InvalidData {
                    INVALID_SETTING
                } else if enabled {
                    "Could not save the setting. Check folder permissions."
                } else if error.kind() == io::ErrorKind::WouldBlock {
                    "Off here only. The saved setting is still On. Diagnostics are busy. Choose Off again to stop all copies."
                } else {
                    "Off here only. The saved setting is still On. Check file and folder permissions and choose Off again."
                });
            }
        } else if let Some(token) = token
            && !self.active()
        {
            ui.small("Enabled for new windows. Recording is off in this window.");
            if ui.button("Start in this window").clicked() {
                *self.problem.lock().unwrap_or_else(|e| e.into_inner()) = None;
                self.start_session(token, "Diagnostics enabled in this window");
            }
        }
        ui.small("Off stops recording in all windows.");
    }

    fn open_folder(&'static self, folder: PathBuf) {
        const FAILED: &str = "Cannot open the folder. Copy the path above.";
        #[cfg(windows)]
        let Some(opener) = env::var_os("SystemRoot")
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
            .map(|path| path.join("explorer.exe"))
        else {
            self.warn(FAILED);
            return;
        };
        #[cfg(target_os = "macos")]
        let opener = "/usr/bin/open";
        #[cfg(not(any(windows, target_os = "macos")))]
        let opener = "xdg-open";
        let launch = std::thread::Builder::new().spawn(move || {
            let result = Command::new(opener).arg(folder).status();
            if !result.is_ok_and(|status| cfg!(windows) || status.success()) {
                self.warn(FAILED);
            }
        });
        if launch.is_err() {
            self.warn(FAILED);
        }
    }
}

pub fn menu(ui: &mut egui::Ui) {
    let title = if DIAGNOSTICS.get().and_then(Diagnostics::problem).is_some() {
        "⚠ Diagnostics"
    } else {
        "Diagnostics"
    };
    ui.menu_button(title, |ui| {
        ui.set_max_width(360.0);
        let Some(diagnostics) = DIAGNOSTICS.get() else {
            ui.label("No user data folder available.");
            return;
        };
        let folder = diagnostics.root.join("logs");
        diagnostics.preference_ui(ui);
        ui.small(
            "The app does not upload diagnostics. No input paths or file contents are recorded.",
        );
        ui.add(
            egui::Label::new(folder.display().to_string())
                .wrap()
                .selectable(true),
        );
        if ui
            .add_enabled(folder.is_dir(), egui::Button::new("Open log folder"))
            .clicked()
        {
            diagnostics.open_folder(folder);
        }
        if let Some(message) = diagnostics.problem() {
            ui.colored_label(crate::ui::colors::warning(ui), message);
        }
    });
}
