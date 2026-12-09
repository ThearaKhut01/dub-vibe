use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command};
use std::sync::Mutex;
use std::time::Duration;
use tauri::{Manager, WindowEvent};

struct LocalBackend {
    child: Mutex<Option<Child>>,
}

impl Drop for LocalBackend {
    fn drop(&mut self) {
        if let Ok(Some(child)) = self.child.get_mut() {
            let _ = child.kill();
        }
    }
}

fn backend_is_running() -> bool {
    let address = SocketAddr::from(([127, 0, 0, 1], 8001));
    TcpStream::connect_timeout(&address, Duration::from_millis(200)).is_ok()
}

fn spawn_backend(mut command: Command) -> std::io::Result<Child> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }

    command.spawn()
}

fn sidecar_candidates(app: &tauri::AppHandle) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(resource_dir) = app.path().resource_dir() {
        candidates.push(resource_dir.join("binaries").join("dubvibe-backend-complete").join("dubvibe-backend-complete.exe"));
    }
    if let Ok(executable) = std::env::current_exe() {
        if let Some(executable_dir) = executable.parent() {
            candidates.push(
                executable_dir
                    .join("binaries")
                    .join("dubvibe-backend-complete")
                    .join("dubvibe-backend-complete.exe"),
            );
            // Legacy single-file sidecar layout, kept as a fallback.
            candidates.push(executable_dir.join("binaries").join("dubvibe-backend-complete.exe"));
        }
    }
    candidates
}

fn walk_up_for_backend(start: PathBuf) -> Option<PathBuf> {
    let mut dir = start;
    loop {
        if dir.join("backend").join("app").join("main.py").is_file() {
            return Some(dir);
        }
        if !dir.pop() {
            return None;
        }
    }
}

fn find_project_root(app: &tauri::AppHandle) -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("DUBVIBE_ROOT") {
        let candidate = PathBuf::from(explicit);
        if candidate.join("backend").join("app").join("main.py").is_file() {
            return Some(candidate);
        }
    }
    if let Ok(executable) = std::env::current_exe() {
        if let Some(parent) = executable.parent() {
            if let Some(found) = walk_up_for_backend(parent.to_path_buf()) {
                return Some(found);
            }
        }
    }
    if let Ok(resource_dir) = app.path().resource_dir() {
        if resource_dir.join("backend").join("app").join("main.py").is_file() {
            return Some(resource_dir);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        if let Some(found) = walk_up_for_backend(cwd) {
            return Some(found);
        }
    }
    None
}

fn find_python(project_root: Option<&PathBuf>) -> String {
    if let Ok(explicit) = std::env::var("PYTHON") {
        if !explicit.trim().is_empty() {
            return explicit;
        }
    }
    if let Some(root) = project_root {
        let repo_venv = root.join(".venv").join("Scripts").join("python.exe");
        if repo_venv.is_file() {
            return repo_venv.to_string_lossy().into_owned();
        }
    }
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        let user_venv = PathBuf::from(local_app_data)
            .join("DubVibe Studio")
            .join(".venv")
            .join("Scripts")
            .join("python.exe");
        if user_venv.is_file() {
            return user_venv.to_string_lossy().into_owned();
        }
    }
    "python".to_string()
}

fn start_backend(app: &tauri::AppHandle) -> Option<Child> {
    if backend_is_running() {
        return None;
    }

    if let Some(sidecar) = sidecar_candidates(app)
        .into_iter()
        .find(|candidate| candidate.is_file())
    {
        return spawn_backend(Command::new(sidecar)).ok();
    }

    // Lightweight mode (no bundled PyInstaller sidecar): run the backend using
    // the user's local Python / .venv so heavy AI packages & models stay external.
    let project_root = find_project_root(app);
    let python_cmd = find_python(project_root.as_ref());
    let mut command = Command::new(python_cmd);
    if let Some(ref root) = project_root {
        command.current_dir(root);
        let ffmpeg_bin = root.join("tools").join("ffmpeg").join("bin");
        if ffmpeg_bin.is_dir() {
            let current_path = std::env::var("PATH").unwrap_or_default();
            command.env("PATH", format!("{};{}", ffmpeg_bin.to_string_lossy(), current_path));
        }
    }
    command.args([
        "-m",
        "uvicorn",
        "backend.app.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        "8001",
    ]);
    spawn_backend(command).ok()
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .setup(|app| {
            app.manage(LocalBackend {
                child: Mutex::new(start_backend(app.handle())),
            });
            let window = app.get_webview_window("main").unwrap();
            let app_handle = app.handle().clone();
            window.on_window_event(move |event| {
                if let WindowEvent::CloseRequested { .. } = event {
                    if let Some(backend) = app_handle.try_state::<LocalBackend>() {
                        if let Ok(mut guard) = backend.child.lock() {
                            if let Some(mut child) = guard.take() {
                                let _ = child.kill();
                            }
                        }
                    }
                    app_handle.exit(0);
                }
            });
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
