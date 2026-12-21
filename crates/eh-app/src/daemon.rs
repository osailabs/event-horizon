//! Background `ehd` daemon lifecycle management and low-latency local Named Pipe JSON-RPC client.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use eh_proto::{default_ipc_endpoint, methods, RpcRequest, RpcResponse};
use serde_json::{json, Value};

static NEXT_RPC_ID: AtomicU64 = AtomicU64::new(1);

/// Owns an optional auto-spawned background `ehd.exe` child process and talks to `ehd` over IPC.
pub struct DaemonClient {
    pipe_name: String,
    work_dir: PathBuf,
    managed_child: Mutex<Option<Child>>,
}

impl DaemonClient {
    pub fn new(work_dir: PathBuf) -> Self {
        Self {
            pipe_name: default_ipc_endpoint(),
            work_dir,
            managed_child: Mutex::new(None),
        }
    }

    pub fn is_healthy(&self) -> bool {
        self.call(methods::HELLO, json!({})).is_ok()
    }

    /// Ensure `ehd` is reachable; if not already running, launch `ehd.exe` silently with no console window.
    pub fn ensure_started(&self) -> Result<(), String> {
        if self.is_healthy() {
            return Ok(());
        }
        let bin = find_ehd_binary(&self.work_dir)
            .ok_or_else(|| "Could not locate `ehd.exe` alongside `event-horizon.exe` or in target/.".to_string())?;

        tracing::info!(bin = %bin.display(), cwd = %self.work_dir.display(), "Launching background ehd daemon");
        let mut cmd = Command::new(&bin);
        cmd.current_dir(&self.work_dir)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let child = cmd
            .spawn()
            .map_err(|e| format!("Failed starting {}: {e}", bin.display()))?;
        *self.managed_child.lock().unwrap() = Some(child);

        let deadline = Instant::now() + Duration::from_secs(6);
        while Instant::now() < deadline {
            if self.is_healthy() {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(80));
        }

        Err("Timed out waiting for background Event Horizon daemon (`ehd`) to initialize".into())
    }

    /// Restart the managed `ehd.exe` process (used after installing new model packs).
    pub fn restart(&self) -> Result<(), String> {
        self.stop_managed();
        std::thread::sleep(Duration::from_millis(250));
        self.ensure_started()
    }

    /// Cleanly stop our managed `ehd.exe` child (if we spawned it), unloading Tier 2 GPU VRAM first.
    pub fn stop_managed(&self) {
        if self.managed_child.lock().unwrap().is_some() {
            let _ = self.call(methods::TIER2_UNLOAD, json!({}));
        }
        if let Some(mut child) = self.managed_child.lock().unwrap().take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    /// Send one synchronous JSON-RPC 2.0 request over the local Windows Named Pipe (`< 0.3 ms`).
    pub fn call(&self, method: &str, params: Value) -> Result<Value, String> {
        let id = NEXT_RPC_ID.fetch_add(1, Ordering::Relaxed);
        let req = RpcRequest {
            jsonrpc: "2.0".into(),
            id,
            method: method.into(),
            params,
        };
        let mut line = serde_json::to_string(&req).map_err(|e| e.to_string())?;
        line.push('\n');

        #[cfg(windows)]
        {
            use std::fs::OpenOptions;

            let mut file = None;
            let mut last_err = String::new();
            for _ in 0..18 {
                match OpenOptions::new().read(true).write(true).open(&self.pipe_name) {
                    Ok(f) => {
                        file = Some(f);
                        break;
                    }
                    Err(e) => {
                        last_err = e.to_string();
                        if e.raw_os_error() == Some(231) {
                            // ERROR_PIPE_BUSY: wait briefly for next pipe instance
                            std::thread::sleep(Duration::from_millis(12));
                            continue;
                        }
                        break;
                    }
                }
            }
            let mut f = file.ok_or_else(|| {
                format!("Daemon offline ({}): {last_err}", self.pipe_name)
            })?;
            f.write_all(line.as_bytes())
                .map_err(|e| format!("Pipe write failed: {e}"))?;
            f.flush().map_err(|e| format!("Pipe flush failed: {e}"))?;

            let mut reader = BufReader::new(f);
            let mut resp_line = String::new();
            reader
                .read_line(&mut resp_line)
                .map_err(|e| format!("Pipe read failed: {e}"))?;
            if resp_line.trim().is_empty() {
                return Err("Empty response from Event Horizon daemon".into());
            }
            let resp: RpcResponse = serde_json::from_str(&resp_line)
                .map_err(|e| format!("Invalid daemon JSON: {e}"))?;
            if let Some(err) = resp.error {
                return Err(err.message);
            }
            Ok(resp.result.unwrap_or(Value::Null))
        }

        #[cfg(not(windows))]
        {
            let _ = line;
            Err("Local pipe client is implemented for Windows".into())
        }
    }
}

impl Drop for DaemonClient {
    fn drop(&mut self) {
        self.stop_managed();
    }
}

/// Resolve the workspace/portable root directory holding `models/` and `event-horizon.toml`.
pub fn resolve_work_dir() -> PathBuf {
    if let Ok(cwd) = std::env::current_dir() {
        if cwd.join("models").is_dir() || cwd.join("event-horizon.example.toml").is_file() {
            return cwd;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            // Portable release folder: `event-horizon.exe`, `ehd.exe`, and `models/` side-by-side
            if dir.join("models").is_dir() || dir.join("ehd.exe").is_file() {
                // If running inside `target/release` or `target/debug`, step up to repo root if it has `models/`
                if let Some(parent) = dir.parent().and_then(|p| p.parent()) {
                    if parent.join("models").is_dir() || parent.join("Cargo.toml").is_file() {
                        return parent.to_path_buf();
                    }
                }
                return dir.to_path_buf();
            }
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn find_ehd_binary(work_dir: &Path) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("ehd.exe"));
        }
    }
    candidates.push(work_dir.join("ehd.exe"));
    candidates.push(work_dir.join("target").join("release").join("ehd.exe"));
    candidates.push(work_dir.join("target").join("debug").join("ehd.exe"));

    candidates.into_iter().find(|p| p.is_file())
}
