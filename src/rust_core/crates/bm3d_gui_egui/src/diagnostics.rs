use eframe::egui;
use same_file::Handle;
use std::backtrace::Backtrace;
use std::env;
use std::fmt::Arguments;
use std::fs::{self, File};
use std::io::{self, Seek, SeekFrom, Write};
use std::panic::{self, PanicHookInfo};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(test)]
mod tests;

const MAX_BYTES: u64 = 1024 * 1024;
static DIAGNOSTICS: OnceLock<Diagnostics> = OnceLock::new();

struct Diagnostics {
    root: PathBuf,
    enabled: AtomicBool,
    log: Mutex<Option<File>>,
    problem: Mutex<Option<&'static str>>,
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
    let diagnostics = DIAGNOSTICS.get_or_init(|| Diagnostics::load(root));
    let previous = panic::take_hook();
    panic::set_hook(Box::new(move |info| {
        // A panic can happen while the log is locked.
        if diagnostics.enabled.load(Ordering::Acquire) {
            let _ = diagnostics.report(info);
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
        && diagnostics.enabled.load(Ordering::Acquire)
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
        "bm3dornl {} {} {}\n",
        env!("CARGO_PKG_VERSION"),
        env::consts::OS,
        env::consts::ARCH
    )
}

impl Diagnostics {
    fn load(root: PathBuf) -> Self {
        let diagnostics = Self {
            root,
            enabled: AtomicBool::new(false),
            log: Mutex::default(),
            problem: Mutex::default(),
        };
        if diagnostics.opted_in() {
            diagnostics.start_session("GUI started");
        }
        diagnostics
    }

    fn start_session(&self, message: &'static str) {
        self.enabled.store(true, Ordering::Release);
        if self.append("INFO", format_args!("{message}")).is_err() {
            self.warn("Cannot start the log. Check free space and folder permissions.");
        }
    }

    fn marker(&self) -> PathBuf {
        self.root.join("diagnostics.enabled")
    }

    fn opted_in(&self) -> bool {
        self.marker()
            .symlink_metadata()
            .is_ok_and(|m| m.is_file() && m.len() == 3)
            && fs::read(self.marker()).is_ok_and(|bytes| bytes == b"on\n")
    }

    fn active(&self) -> bool {
        self.enabled.load(Ordering::Acquire) && self.opted_in()
    }

    fn recording_permit(&self) -> io::Result<Option<Handle>> {
        if !self.active() {
            return Ok(None);
        }
        self.lock_for_recording(File::open(self.marker())?)
    }

    fn lock_for_recording(&self, marker: File) -> io::Result<Option<Handle>> {
        // A panic must never wait for a lock.
        marker.try_lock_shared()?;
        let locked = Handle::from_file(marker)?;
        let current = self.active() && locked == Handle::from_path(self.marker())?;
        Ok(current.then_some(locked))
    }

    fn set_enabled(&self, enabled: bool) -> io::Result<()> {
        if enabled {
            fs::create_dir_all(&self.root)?;
            if !self.opted_in() {
                let mut marker = tempfile::NamedTempFile::new_in(&self.root)?;
                marker.write_all(b"on\n")?;
                marker.persist_noclobber(self.marker())?;
            }
            self.start_session("Diagnostics enabled");
        } else {
            self.enabled.store(false, Ordering::Release);
            if let Ok(mut log) = self.log.try_lock() {
                *log = None;
            }
            if self.marker().try_exists()? {
                if !self.opted_in() {
                    return Err(io::Error::other("Unexpected diagnostics setting"));
                }
                let marker = Handle::from_path(self.marker())?;
                marker.as_file().try_lock()?;
                if marker != Handle::from_path(self.marker())? {
                    return Err(io::Error::other("Diagnostics setting changed"));
                }
                fs::remove_file(self.marker())?;
            }
        }
        Ok(())
    }

    fn new_file(&self, prefix: &str, suffix: &str) -> io::Result<File> {
        let folder = self.root.join("logs");
        fs::create_dir_all(&folder)?;
        let (file, _) = tempfile::Builder::new()
            .prefix(&format!("{prefix}-{}-", timestamp()))
            .suffix(suffix)
            .tempfile_in(folder)?
            .keep()?;
        Ok(file)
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
        let mut log = self.log.lock().unwrap_or_else(|e| e.into_inner());
        let Some(_permit) = self.recording_permit()? else {
            return Ok(());
        };
        if log.is_none() {
            *log = Some(self.new_file("gui", ".log")?);
        }
        let file = log.as_mut().unwrap();
        let mut line = format!("{} {level} {message}\n", timestamp());
        if line.len() as u64 > MAX_BYTES - 128 {
            line = format!("{} {level} [oversized message omitted]\n", timestamp());
        }
        let size = file.stream_position()?;
        let header = header();
        if size < header.len() as u64 || size + line.len() as u64 > MAX_BYTES {
            file.rewind()?;
            file.set_len(0)?;
            file.write_all(header.as_bytes())?;
        }
        let start = file.stream_position()?;
        if let Err(error) = write_event(file, line.as_bytes()) {
            if file.set_len(start).is_err() || file.seek(SeekFrom::Start(start)).is_err() {
                *log = None;
            }
            return Err(error);
        }
        Ok(())
    }

    fn report(&self, info: &PanicHookInfo<'_>) -> io::Result<()> {
        let Some(_permit) = self.recording_permit()? else {
            return Ok(());
        };
        let mut file = self.new_file("crash", ".txt")?;
        // Formatted panic payloads can contain paths, metadata or pixel values.
        let message = info
            .payload()
            .downcast_ref::<&str>()
            .copied()
            .filter(|text| !text.contains(['/', '\\', '\n', '\r']))
            .unwrap_or("[message withheld for privacy]");
        writeln!(file, "{}Panic: {message}", header())?;
        if let Some(location) = info.location() {
            let name = location
                .file()
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or_default();
            writeln!(
                file,
                "Location: {name}:{}:{}",
                location.line(),
                location.column()
            )?;
        }
        writeln!(file, "Backtrace:")?;
        for line in Backtrace::force_capture().to_string().lines() {
            if !line.contains(['/', '\\']) && !line.trim_start().starts_with("at ") {
                writeln!(file, "{line}")?;
            }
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
        let shared = self.opted_in();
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
                self.warn(if enabled {
                    "Could not save the setting. Check folder permissions."
                } else if error.kind() == io::ErrorKind::WouldBlock {
                    "Off in this window only. Diagnostics are busy. Choose Off again to stop all windows."
                } else {
                    "Off in this window only. Check folder permissions and choose Off again."
                });
            }
        } else if shared && !self.enabled.load(Ordering::Acquire) {
            ui.small("Enabled for new windows. Recording is off in this window.");
            if ui.button("Start in this window").clicked() {
                *self.problem.lock().unwrap_or_else(|e| e.into_inner()) = None;
                self.start_session("Diagnostics enabled in this window");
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
        ui.small("Files stay on this device. No input paths or file contents are recorded.");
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
