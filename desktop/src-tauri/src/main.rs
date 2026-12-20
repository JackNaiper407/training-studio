//! Training Studio desktop app.
//!
//! A thin shell: it starts the Python backend (`uv run studio serve`) for the project folder,
//! shows the app's screens (served by that backend) in a native window, and on close asks the
//! backend to shut down cleanly so trainings on this machine save a checkpoint. The screens are
//! the same build as the browser version, so desktop and web never drift apart.

// No console window behind the app in release builds on Windows.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tauri::{AppHandle, Manager, RunEvent, Url, WebviewUrl, WebviewWindow, WebviewWindowBuilder};

/// The port `studio serve` uses by default; the app uses it too when it's free.
const DEFAULT_PORT: u16 = 8765;
/// The first start on a machine may install Python packages (`uv run` syncs the environment).
const START_TIMEOUT: Duration = Duration::from_secs(900);
/// How long a clean shutdown may take (a running training saves a checkpoint first).
const STOP_TIMEOUT: Duration = Duration::from_secs(120);
/// The environment variable the backend reads its shutdown secret from (see `studio serve`).
const TOKEN_ENV: &str = "STUDIO_SHUTDOWN_TOKEN";

struct Backend {
    /// The `uv run studio serve` process, if this app started it. None = reusing one that was running.
    child: Option<Child>,
    port: u16,
    token: String,
}

#[derive(Default)]
struct BackendState(Mutex<Option<Backend>>);

type Failure = (String, String); // (message, details)

fn main() {
    tauri::Builder::default()
        .manage(BackendState::default())
        .setup(|app| {
            let window = WebviewWindowBuilder::new(app, "main", WebviewUrl::App("index.html".into()))
                .title("Training Studio")
                .inner_size(1280.0, 820.0)
                .min_inner_size(900.0, 600.0)
                .build()?;
            let handle = app.handle().clone();
            std::thread::spawn(move || {
                let started = Instant::now();
                match open_backend(&handle, &window) {
                    Ok(url) => {
                        if let Err(e) = window.navigate(url) {
                            show_error(&window, started, ("Couldn't open the app's screens.".into(), e.to_string()));
                        }
                    }
                    Err(failure) => show_error(&window, started, failure),
                }
            });
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building the Training Studio app")
        .run(|handle, event| {
            if let RunEvent::Exit = event {
                stop_backend(handle);
            }
        });
}

// ---------------------------------------------------------------------------------------------
// Starting

fn open_backend(app: &AppHandle, window: &WebviewWindow) -> Result<Url, Failure> {
    let config_dir = app.path().app_config_dir().ok();
    let root = find_project(config_dir.as_deref())?;
    if let Some(dir) = &config_dir {
        remember_project(dir, &root);
    }

    // Reuse a backend that's already running for this project (for example `uv run studio serve`
    // in a terminal): two backends on one project would share one job queue.
    if let Some(home) = health_home(DEFAULT_PORT) {
        if same_path(&home, &root) {
            set_backend(app, Backend { child: None, port: DEFAULT_PORT, token: String::new() });
            return Ok(app_url(DEFAULT_PORT));
        }
    }
    let port = if port_is_free(DEFAULT_PORT) { DEFAULT_PORT } else { free_port() };
    let uv = find_uv().ok_or_else(|| {
        (
            "uv isn't installed on this machine (or the app can't find it).".to_string(),
            "Install it (see the README, section Setup), then open Training Studio again.\n\
             If it's installed somewhere unusual, set the STUDIO_UV environment variable to its full path."
                .to_string(),
        )
    })?;
    let token = new_token();
    let log_path = root.join(".studio").join("desktop-backend.log");
    let child = start_backend(&uv, &root, port, &token, &log_path)?;
    set_backend(app, Backend { child: Some(child), port, token });

    let started = Instant::now();
    let mut last_note = 0;
    while started.elapsed() < START_TIMEOUT {
        if health_home(port).is_some() {
            return Ok(app_url(port));
        }
        if let Some(code) = backend_exit_code(app) {
            return Err((
                format!("The backend stopped while starting (exit code {code})."),
                format!("{}\n\nFull log: {}", log_tail(&log_path, 40), log_path.display()),
            ));
        }
        let secs = started.elapsed().as_secs();
        if secs >= 10 && secs / 10 != last_note {
            last_note = secs / 10;
            eval(window, "showStatus", &[&format!("Starting the backend… {secs} s")]);
        }
        std::thread::sleep(Duration::from_millis(400));
    }
    Err((
        "The backend took too long to start.".to_string(),
        format!("{}\n\nFull log: {}", log_tail(&log_path, 40), log_path.display()),
    ))
}

fn start_backend(uv: &Path, root: &Path, port: u16, token: &str, log_path: &Path) -> Result<Child, Failure> {
    let fail = |what: &str, e: std::io::Error| (what.to_string(), e.to_string());
    if let Some(dir) = log_path.parent() {
        fs::create_dir_all(dir).map_err(|e| fail("Couldn't create the .studio folder.", e))?;
    }
    let log = File::create(log_path).map_err(|e| fail("Couldn't write the backend log.", e))?;
    let log_err = log.try_clone().map_err(|e| fail("Couldn't write the backend log.", e))?;
    let mut cmd = Command::new(uv);
    cmd.arg("run")
        .arg("--project")
        .arg(root)
        .args(["studio", "serve", "--port", &port.to_string(), "--home"])
        .arg(root)
        .args(["--exit-with-parent", &std::process::id().to_string()])
        .current_dir(root)
        .env(TOKEN_ENV, token)
        .env("PYTHONUNBUFFERED", "1")
        .stdin(Stdio::null())
        .stdout(log)
        .stderr(log_err);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd.spawn().map_err(|e| fail(&format!("Couldn't start {}.", uv.display()), e))
}

// ---------------------------------------------------------------------------------------------
// Stopping

fn stop_backend(app: &AppHandle) {
    let backend = app.state::<BackendState>().0.lock().ok().and_then(|mut b| b.take());
    let Some(Backend { child: Some(mut child), port, token }) = backend else {
        return; // nothing started by this app (or reused a running backend: leave it running)
    };
    // Ask for a clean shutdown: the backend stops local trainings with a checkpoint first.
    let asked = http(port, "POST", "/api/shutdown", &[("X-Studio-Shutdown", &token)], Duration::from_secs(5))
        .map(|(status, _)| status == 202)
        .unwrap_or(false);
    if asked {
        let deadline = Instant::now() + STOP_TIMEOUT;
        while Instant::now() < deadline {
            if let Ok(Some(_)) = child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(250));
        }
    }
    // Still running (or it never got as far as answering): end `uv`. The Python backend also
    // notices this app has gone (--exit-with-parent) and shuts itself down cleanly.
    let _ = child.kill();
    let _ = child.wait();
}

// ---------------------------------------------------------------------------------------------
// Finding the project and uv

fn is_project(dir: &Path) -> bool {
    fs::read_to_string(dir.join("pyproject.toml"))
        .map(|text| text.lines().any(|l| l.trim() == "name = \"training-studio\""))
        .unwrap_or(false)
}

/// The project folder: STUDIO_PROJECT_DIR, then `desktop.json` in the app's settings folder, then
/// the folders around the app itself (a build made inside the repo).
fn find_project(config_dir: Option<&Path>) -> Result<PathBuf, Failure> {
    if let Some(dir) = std::env::var_os("STUDIO_PROJECT_DIR").map(PathBuf::from) {
        if is_project(&dir) {
            return Ok(dir);
        }
        return Err((
            "STUDIO_PROJECT_DIR doesn't point at the Training Studio project folder.".to_string(),
            format!("It is set to {}, which has no Training Studio pyproject.toml.", dir.display()),
        ));
    }
    let settings = config_dir.map(|d| d.join("desktop.json"));
    if let Some(dir) = settings.as_deref().and_then(read_project_setting) {
        if is_project(&dir) {
            return Ok(dir);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.ancestors().skip(1).find(|d| is_project(d)) {
            return Ok(dir.to_path_buf());
        }
    }
    let where_ = settings.map(|p| p.display().to_string()).unwrap_or_else(|| "desktop.json".into());
    Err((
        "The app can't find the Training Studio project folder.".to_string(),
        format!(
            "Open the app once from a build inside the project (desktop/src-tauri/target/...), or create\n\
             {where_}\nwith:\n{{ \"project_dir\": \"<full path to the training-studio folder>\" }}"
        ),
    ))
}

fn read_project_setting(file: &Path) -> Option<PathBuf> {
    let text = fs::read_to_string(file).ok()?;
    let value: serde_json::Value = serde_json::from_str(&text).ok()?;
    value.get("project_dir")?.as_str().map(PathBuf::from)
}

/// Remember the project, so an installed copy of the app (outside the repo) finds it too.
fn remember_project(config_dir: &Path, root: &Path) {
    let file = config_dir.join("desktop.json");
    if read_project_setting(&file).as_deref() == Some(root) {
        return;
    }
    let _ = fs::create_dir_all(config_dir);
    let body = serde_json::json!({ "project_dir": root.to_string_lossy() });
    let _ = fs::write(file, serde_json::to_string_pretty(&body).unwrap_or_default());
}

fn find_uv() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("STUDIO_UV") {
        return Some(PathBuf::from(p));
    }
    let exe = if cfg!(windows) { "uv.exe" } else { "uv" };
    if let Some(paths) = std::env::var_os("PATH") {
        if let Some(found) = std::env::split_paths(&paths).map(|d| d.join(exe)).find(|c| c.is_file()) {
            return Some(found);
        }
    }
    // Apps started from the Dock / Start menu may not get the shell's PATH: try uv's usual places.
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from);
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(home) = home {
        candidates.push(home.join(".local").join("bin").join(exe));
        candidates.push(home.join(".cargo").join("bin").join(exe));
    }
    candidates.push(PathBuf::from("/opt/homebrew/bin/uv"));
    candidates.push(PathBuf::from("/usr/local/bin/uv"));
    candidates.into_iter().find(|c| c.is_file())
}

// ---------------------------------------------------------------------------------------------
// Small helpers

fn set_backend(app: &AppHandle, backend: Backend) {
    if let Ok(mut slot) = app.state::<BackendState>().0.lock() {
        *slot = Some(backend);
    }
}

fn backend_exit_code(app: &AppHandle) -> Option<String> {
    let state = app.state::<BackendState>();
    let mut slot = state.0.lock().ok()?;
    let child = slot.as_mut()?.child.as_mut()?;
    match child.try_wait() {
        Ok(Some(status)) => Some(status.code().map(|c| c.to_string()).unwrap_or_else(|| "none".into())),
        _ => None,
    }
}

fn app_url(port: u16) -> Url {
    Url::parse(&format!("http://127.0.0.1:{port}/")).expect("valid URL")
}

fn port_is_free(port: u16) -> bool {
    TcpListener::bind(("127.0.0.1", port)).is_ok()
}

fn free_port() -> u16 {
    TcpListener::bind(("127.0.0.1", 0))
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .unwrap_or(DEFAULT_PORT + 1)
}

fn same_path(a: &Path, b: &Path) -> bool {
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

/// The project folder a backend on `port` serves, if a Training Studio backend answers there.
fn health_home(port: u16) -> Option<PathBuf> {
    let (status, body) = http(port, "GET", "/api/health", &[], Duration::from_secs(2))?;
    if status != 200 {
        return None;
    }
    let value: serde_json::Value = serde_json::from_str(&body).ok()?;
    if value.get("ok")?.as_bool()? {
        value.get("home")?.as_str().map(PathBuf::from)
    } else {
        None
    }
}

/// A minimal HTTP/1.1 request to the local backend (no extra dependencies needed).
fn http(port: u16, method: &str, path: &str, headers: &[(&str, &str)], timeout: Duration) -> Option<(u16, String)> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = TcpStream::connect_timeout(&addr, timeout).ok()?;
    stream.set_read_timeout(Some(timeout)).ok()?;
    stream.set_write_timeout(Some(timeout)).ok()?;
    let mut request =
        format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\nContent-Length: 0\r\n");
    for (name, value) in headers {
        request.push_str(&format!("{name}: {value}\r\n"));
    }
    request.push_str("\r\n");
    stream.write_all(request.as_bytes()).ok()?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).ok()?;
    let text = String::from_utf8_lossy(&raw);
    let status = text.split_whitespace().nth(1)?.parse().ok()?;
    let body = text.split_once("\r\n\r\n").map(|(_, b)| b.to_string()).unwrap_or_default();
    Some((status, body))
}

fn log_tail(path: &Path, lines: usize) -> String {
    let text = fs::read_to_string(path).unwrap_or_default();
    let all: Vec<&str> = text.lines().collect();
    all[all.len().saturating_sub(lines)..].join("\n")
}

/// A random secret for the shutdown request (std only: RandomState is seeded from the OS).
fn new_token() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    (0..4u64)
        .map(|i| {
            let mut h = RandomState::new().build_hasher();
            h.write_u64(i);
            h.write_u128(nanos);
            h.write_u32(std::process::id());
            format!("{:016x}", h.finish())
        })
        .collect()
}

/// Call a function of the start-up page with string arguments.
fn eval(window: &WebviewWindow, function: &str, args: &[&str]) {
    let args: Vec<String> = args.iter().map(|a| serde_json::to_string(a).unwrap_or_else(|_| "\"\"".into())).collect();
    let _ = window.eval(format!("window.{function} && window.{function}({})", args.join(", ")));
}

fn show_error(window: &WebviewWindow, started: Instant, (message, details): Failure) {
    // The start-up page may still be loading if the failure came straight away.
    if let Some(wait) = Duration::from_millis(1500).checked_sub(started.elapsed()) {
        std::thread::sleep(wait);
    }
    eval(window, "showError", &[&message, &details]);
}
