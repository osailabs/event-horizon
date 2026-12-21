//! Agent Client Protocol (ACP) Client over UTF-8 line-delimited JSON-RPC 2.0 (`stdio`).
//!
//! Implements the full lifecycle from `docs/05-protocols-and-ipc.md` plus first-class presets for:
//! - **Antigravity (`agy acp`)** — supports **Gemini Helium** (`gemini-helium`), Gemini Neon,
//!   Gemini Carbon, Gemini Hydrogen, Claude, etc., with isolated `--app-data-dir` (matching T3 Code),
//!   live `session/set_config_option` (`model`, `thought_level`), and multimodal PNG screenshots!
//! - **Claude Code (`claude-agent-acp`)**
//! - **Codex (`codex-acp`)**
//! - **Custom ACP stdio agents**
//!
//! Lifecycle:
//! 1. `initialize` -> negotiate protocol version & capabilities (`promptCapabilities.image`, auth)
//! 2. `session/new` (or `session/resume`) -> pass `cwd` + Event Horizon's safety-gated `ehd --mcp-stdio`
//! 3. Apply configured `model` & `thought_level` (`session/set_config_option` / `session/set_model`)
//! 4. `session/prompt` -> stream text + optional redacted desktop PNG screenshot, bridging
//!    `session/update` progress & `session/request_permission` into Event Horizon's `AwaitingConfirm`
//! 5. Cancellation / double-`Esc` -> polls `CancelHandle` every <= 40 ms and sends `session/cancel` immediately!

use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use eh_core::{AcpAgentConfig, RiskClass};
use eh_llama::CancelHandle;
use eh_proto::{
    AcpModelOption, AcpPermissionOptionInfo, AcpPermissionPrompt, AcpStatusResponse,
};
use serde_json::{json, Value};

use crate::Tier3Error;

/// Decision supplied by Event Horizon's `AwaitingConfirm` gate (voice, keyboard CLI, or Flow 1 `TaskSpec`).
#[derive(Debug, Clone)]
pub struct AcpPermissionDecision {
    pub approve: bool,
    pub option_id: Option<String>,
}

/// Callback interface allowing `ehd` to mirror live ACP updates & permission prompts onto HUD/state.
pub trait AcpObserver: Send + Sync {
    fn on_update(&self, text: &str);
    fn on_permission_requested(&self, prompt: &AcpPermissionPrompt) -> Option<AcpPermissionDecision>;
}

struct NoopAcpObserver;
impl AcpObserver for NoopAcpObserver {
    fn on_update(&self, _text: &str) {}
    fn on_permission_requested(&self, _prompt: &AcpPermissionPrompt) -> Option<AcpPermissionDecision> {
        None
    }
}

/// Shared synchronization handle letting the daemon inspect live ACP status or answer a pending
/// `session/request_permission` prompt without blocking on the active `session/prompt` thread.
#[derive(Clone)]
pub struct AcpControlHandle {
    state: Arc<Mutex<AcpLiveState>>,
}

struct AcpLiveState {
    enabled: bool,
    name: String,
    preset: String,
    command: String,
    pass_eh_mcp_server: bool,
    connected: bool,
    busy: bool,
    active_session_id: Option<String>,
    current_model: Option<String>,
    thought_level: Option<String>,
    available_models: Vec<AcpModelOption>,
    supports_image_input: bool,
    auth_required: bool,
    pending_permission: Option<(AcpPermissionPrompt, mpsc::Sender<AcpPermissionDecision>)>,
    recent_updates: Vec<String>,
    last_result: Option<String>,
    error: Option<String>,
}

impl AcpControlHandle {
    pub fn status(&self) -> AcpStatusResponse {
        let st = self.state.lock().unwrap();
        AcpStatusResponse {
            enabled: st.enabled,
            name: st.name.clone(),
            preset: st.preset.clone(),
            command: st.command.clone(),
            connected: st.connected,
            busy: st.busy,
            pass_eh_mcp_server: st.pass_eh_mcp_server,
            active_session_id: st.active_session_id.clone(),
            current_model: st.current_model.clone(),
            thought_level: st.thought_level.clone(),
            available_models: st.available_models.clone(),
            supports_image_input: st.supports_image_input,
            auth_required: st.auth_required,
            pending_permission: st.pending_permission.as_ref().map(|(p, _)| p.clone()),
            recent_updates: st.recent_updates.clone(),
            last_result: st.last_result.clone(),
            error: st.error.clone(),
        }
    }

    pub fn has_pending_permission(&self) -> bool {
        self.state.lock().unwrap().pending_permission.is_some()
    }

    /// Resolve a pending ACP `session/request_permission` prompt (called from `eh/acp.permission` or voice confirm).
    pub fn resolve_permission(&self, decision: AcpPermissionDecision) -> Result<String, Tier3Error> {
        let entry = self.state.lock().unwrap().pending_permission.take();
        match entry {
            Some((prompt, tx)) => {
                let title = prompt.title.clone();
                let _ = tx.send(decision.clone());
                Ok(format!(
                    "{} ACP permission: '{}'",
                    if decision.approve { "Approved" } else { "Denied" },
                    title
                ))
            }
            None => Err(Tier3Error::Acp("no pending ACP permission request".into())),
        }
    }
}

/// Resolve the default isolated Antigravity app-data-dir for Event Horizon (mirroring T3 Code).
pub fn default_antigravity_data_dir() -> PathBuf {
    let base = std::env::var("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .ok()
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .map(|h| PathBuf::from(h).join(".config"))
        })
        .or_else(|| std::env::var("APPDATA").ok().map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("event-horizon").join("antigravity-acp")
}

/// Resolve `(command, args)` for an `AcpAgentConfig`, applying built-in presets (`antigravity`, `claude`, `codex`).
pub fn resolve_acp_launch(cfg: &AcpAgentConfig) -> Result<(String, Vec<String>), Tier3Error> {
    let preset = cfg.preset.trim().to_ascii_lowercase();
    match preset.as_str() {
        "antigravity" | "agy" => {
            let bin = if !cfg.command.trim().is_empty() {
                expand_tilde(cfg.command.trim())
            } else {
                find_binary(&["agy", "antigravity-acp"])
                    .ok_or_else(|| {
                        Tier3Error::Config(
                            "Antigravity `agy` binary not found in PATH or ~/.local/bin/agy".into(),
                        )
                    })?
                    .to_string_lossy()
                    .into_owned()
            };

            let mut args = Vec::new();
            let has_subcmd = cfg
                .args
                .first()
                .map(|a| a == "acp")
                .unwrap_or(false);
            if !has_subcmd && !bin.to_ascii_lowercase().contains("antigravity-acp") {
                args.push("acp".into());
            }

            let has_data_dir = cfg
                .args
                .iter()
                .any(|a| a == "--app-data-dir" || a == "--app_data_dir");
            let has_gemini_dir = cfg
                .args
                .iter()
                .any(|a| a == "--gemini-dir" || a == "--gemini_dir");
            if !has_data_dir {
                let raw_dir = cfg
                    .app_data_dir
                    .as_deref()
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .map(expand_tilde)
                    .unwrap_or_else(|| default_antigravity_data_dir().to_string_lossy().into_owned());
                let path = PathBuf::from(&raw_dir);
                // `agy acp --app-data-dir` requires a relative name under `--gemini-dir`
                // (it rejects absolute paths with "must not be absolute"). When an absolute path
                // is configured (including our isolated `~/.config/event-horizon/antigravity-acp`),
                // split it cleanly into `--gemini-dir <parent> --app-data-dir <name>`.
                if path.is_absolute() {
                    if let (Some(parent), Some(name)) = (path.parent(), path.file_name()) {
                        let _ = std::fs::create_dir_all(parent);
                        if !has_gemini_dir {
                            args.push("--gemini-dir".into());
                            args.push(parent.to_string_lossy().into_owned());
                        }
                        args.push("--app-data-dir".into());
                        args.push(name.to_string_lossy().into_owned());
                    } else {
                        args.push("--app-data-dir".into());
                        args.push("event-horizon".into());
                    }
                } else {
                    args.push("--app-data-dir".into());
                    args.push(raw_dir);
                }
            }

            args.extend(cfg.args.iter().cloned());
            Ok((bin, args))
        }
        "claude" | "claude-code" => {
            let bin = if !cfg.command.trim().is_empty() {
                expand_tilde(cfg.command.trim())
            } else {
                find_binary(&["claude-agent-acp"])
                    .ok_or_else(|| {
                        Tier3Error::Config(
                            "`claude-agent-acp` not found in PATH or ~/.local/bin".into(),
                        )
                    })?
                    .to_string_lossy()
                    .into_owned()
            };
            Ok((bin, cfg.args.clone()))
        }
        "codex" => {
            let bin = if !cfg.command.trim().is_empty() {
                expand_tilde(cfg.command.trim())
            } else {
                find_binary(&["codex-acp"])
                    .ok_or_else(|| {
                        Tier3Error::Config("`codex-acp` not found in PATH or ~/.local/bin".into())
                    })?
                    .to_string_lossy()
                    .into_owned()
            };
            Ok((bin, cfg.args.clone()))
        }
        _ => {
            if cfg.command.trim().is_empty() {
                return Err(Tier3Error::Config(
                    "ACP agent `command` is empty in configuration (set `preset = \"antigravity\"` or specify `command`)".into(),
                ));
            }
            Ok((expand_tilde(cfg.command.trim()), cfg.args.clone()))
        }
    }
}

/// Scrub inherited parent-harness & SSH-session env vars that cause `agy acp` / `agy acp --login`
/// to silently switch token storage backends (OS Keyring vs file storage) or inherit another
/// application's Antigravity RPC/data-dir state, then apply explicit `user_env` overrides.
pub fn sanitize_antigravity_env(
    cmd: &mut Command,
    user_env: &std::collections::BTreeMap<String, String>,
) {
    for (k, _) in std::env::vars() {
        if k.starts_with("ANTIGRAVITY_") {
            cmd.env_remove(&k);
        }
    }
    for key in [
        "AGY_CLI_FORCE_FILE_TOKEN_STORAGE",
        "AGY_ACP_FORCE_FILE_STORAGE",
        "GEMINI_HOME",
        "SSH_CONNECTION",
        "SSH_CLIENT",
        "SSH_TTY",
    ] {
        cmd.env_remove(key);
    }
    for (k, v) in user_env {
        cmd.env(k, v);
    }
}

/// Build the interactive login command for Antigravity ACP (`agy acp --app-data-dir <dir> --login`).
pub fn resolve_antigravity_login_command(
    cfg: &AcpAgentConfig,
) -> Result<(String, Vec<String>), Tier3Error> {
    let mut agy_cfg = cfg.clone();
    if agy_cfg.preset.trim().is_empty() || agy_cfg.preset == "custom" {
        agy_cfg.preset = "antigravity".into();
    }
    let (bin, mut args) = resolve_acp_launch(&agy_cfg)?;
    if !args.iter().any(|a| a == "--login") {
        args.push("--login".into());
    }
    Ok((bin, args))
}

fn expand_tilde(raw: &str) -> String {
    if let Some(rest) = raw.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home).join(rest).to_string_lossy().into_owned();
        }
    }
    raw.to_string()
}

fn find_binary(names: &[&str]) -> Option<PathBuf> {
    let home = std::env::var("HOME").ok().map(PathBuf::from);
    for &name in names {
        if let Ok(path_var) = std::env::var("PATH") {
            for dir in std::env::split_paths(&path_var) {
                let p = dir.join(name);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
        if let Some(ref h) = home {
            let local = h.join(".local/bin").join(name);
            if local.is_file() {
                return Some(local);
            }
        }
    }
    None
}

/// Stateful ACP client owning the stdio child process and background stdout line reader.
pub struct AcpClient {
    cfg: AcpAgentConfig,
    eh_mcp_command: Option<(String, Vec<String>)>,
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    stdout_rx: Option<mpsc::Receiver<String>>,
    next_id: AtomicU64,
    handle: AcpControlHandle,
}

impl AcpClient {
    pub fn new(cfg: AcpAgentConfig, eh_mcp_command: Option<(String, Vec<String>)>) -> Self {
        let resolved_cmd = resolve_acp_launch(&cfg)
            .map(|(c, _)| c)
            .unwrap_or_else(|_| cfg.command.clone());
        let handle = AcpControlHandle {
            state: Arc::new(Mutex::new(AcpLiveState {
                enabled: cfg.enabled,
                name: cfg.name.clone(),
                preset: cfg.preset.clone(),
                command: resolved_cmd,
                pass_eh_mcp_server: cfg.pass_eh_mcp_server,
                connected: false,
                busy: false,
                active_session_id: None,
                current_model: cfg.model.clone(),
                thought_level: cfg.thought_level.clone(),
                available_models: Vec::new(),
                supports_image_input: false,
                auth_required: false,
                pending_permission: None,
                recent_updates: Vec::new(),
                last_result: None,
                error: None,
            })),
        };
        Self {
            cfg,
            eh_mcp_command,
            child: None,
            stdin: None,
            stdout_rx: None,
            next_id: AtomicU64::new(1),
            handle,
        }
    }

    pub fn control_handle(&self) -> AcpControlHandle {
        self.handle.clone()
    }

    pub fn status(&self) -> AcpStatusResponse {
        self.handle.status()
    }

    fn record_update(&self, msg: String) {
        let mut st = self.handle.state.lock().unwrap();
        st.recent_updates.push(msg);
        if st.recent_updates.len() > 24 {
            let excess = st.recent_updates.len() - 24;
            st.recent_updates.drain(0..excess);
        }
    }

    pub fn ensure_connected(&mut self, cancel: &CancelHandle) -> Result<(), Tier3Error> {
        if !self.cfg.enabled {
            return Err(Tier3Error::Disabled);
        }
        if self.child.is_some() && self.stdin.is_some() && self.stdout_rx.is_some() {
            return Ok(());
        }

        let (bin, args) = resolve_acp_launch(&self.cfg)?;

        let mut cmd = Command::new(&bin);
        cmd.args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        if let Some(ref cwd) = self.cfg.cwd {
            cmd.current_dir(expand_tilde(cwd));
        }
        let preset_lc = self.cfg.preset.trim().to_ascii_lowercase();
        let bin_lc = bin.to_ascii_lowercase();
        if preset_lc == "antigravity"
            || preset_lc == "agy"
            || bin_lc.ends_with("/agy")
            || bin_lc == "agy"
            || bin_lc.contains("antigravity")
        {
            sanitize_antigravity_env(&mut cmd, &self.cfg.env);
        } else {
            for (k, v) in &self.cfg.env {
                cmd.env(k, v);
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        tracing::info!(
            preset = %self.cfg.preset,
            bin = %bin,
            args = ?args,
            model = ?self.cfg.model,
            "Spawning ACP agent subprocess"
        );

        let mut child = cmd
            .spawn()
            .map_err(|e| Tier3Error::Acp(format!("failed spawning ACP agent '{bin}': {e}")))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| Tier3Error::Acp("ACP agent stdin unavailable".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| Tier3Error::Acp("ACP agent stdout unavailable".into()))?;

        let (tx, rx) = mpsc::channel::<String>();
        std::thread::Builder::new()
            .name("eh-acp-stdout".into())
            .spawn(move || {
                let mut reader = BufReader::new(stdout);
                let mut line = String::new();
                while let Ok(n) = reader.read_line(&mut line) {
                    if n == 0 {
                        break;
                    }
                    let trimmed = line.trim().to_string();
                    line.clear();
                    if !trimmed.is_empty() && tx.send(trimmed).is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| Tier3Error::Acp(format!("failed spawning ACP stdout reader: {e}")))?;

        self.child = Some(child);
        self.stdin = Some(stdin);
        self.stdout_rx = Some(rx);

        // 1. ACP `initialize` handshake
        let init_res = self.request_with_pump(
            "initialize",
            json!({
                "protocolVersion": 1,
                "clientCapabilities": {
                    "fs": { "readTextFile": false, "writeTextFile": false },
                    "terminal": false
                },
                "clientInfo": {
                    "name": "event-horizon",
                    "version": env!("CARGO_PKG_VERSION")
                }
            }),
            None,
            cancel,
            &NoopAcpObserver,
        )?;

        let supports_image = init_res
            .pointer("/agentCapabilities/promptCapabilities/image")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        {
            let mut st = self.handle.state.lock().unwrap();
            st.connected = true;
            st.command = bin;
            st.supports_image_input = supports_image;
            st.error = None;
        }
        Ok(())
    }

    fn send_raw(&mut self, value: &Value) -> Result<(), Tier3Error> {
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| Tier3Error::Acp("ACP agent not connected".into()))?;
        let mut s = serde_json::to_string(value)
            .map_err(|e| Tier3Error::Acp(format!("ACP JSON serialize error: {e}")))?;
        s.push('\n');
        stdin
            .write_all(s.as_bytes())
            .and_then(|_| stdin.flush())
            .map_err(|e| Tier3Error::Acp(format!("ACP stdin write failed: {e}")))
    }

    fn build_mcp_servers_param(&self) -> Vec<Value> {
        let mut list = Vec::new();
        if self.cfg.pass_eh_mcp_server {
            if let Some((ref cmd, ref args)) = self.eh_mcp_command {
                list.push(json!({
                    "name": "event-horizon",
                    "command": cmd,
                    "args": args,
                    "env": []
                }));
            }
        }
        list
    }

    /// Live-switch the active ACP session's model and optional thought level (e.g. `gemini-helium`, `low`).
    pub fn set_model(
        &mut self,
        model: &str,
        thought_level: Option<&str>,
        cancel: &CancelHandle,
    ) -> Result<AcpStatusResponse, Tier3Error> {
        self.cfg.model = Some(model.trim().to_string());
        if let Some(tl) = thought_level {
            self.cfg.thought_level = Some(tl.trim().to_string());
        }

        self.ensure_connected(cancel)?;
        let sid = self.ensure_session(None, cancel, &NoopAcpObserver)?;
        self.apply_session_model_and_options(&sid, cancel, &NoopAcpObserver)?;
        Ok(self.status())
    }

    /// Execute one full ACP prompt turn (text only).
    pub fn run_prompt(
        &mut self,
        prompt_text: &str,
        resume_session_id: Option<&str>,
        cancel: &CancelHandle,
        observer: &dyn AcpObserver,
    ) -> Result<(String, String), Tier3Error> {
        self.run_prompt_with_image(prompt_text, None, resume_session_id, cancel, observer)
    }

    /// Execute one full ACP prompt turn with optional redacted base64 PNG desktop screenshot
    /// (for multimodal ACP agents such as Antigravity `agy acp` with Gemini Helium!).
    pub fn run_prompt_with_image(
        &mut self,
        prompt_text: &str,
        image_png_b64: Option<&str>,
        resume_session_id: Option<&str>,
        cancel: &CancelHandle,
        observer: &dyn AcpObserver,
    ) -> Result<(String, String), Tier3Error> {
        self.ensure_connected(cancel)?;

        {
            let mut st = self.handle.state.lock().unwrap();
            st.busy = true;
            st.error = None;
        }

        let res = self.run_prompt_inner(
            prompt_text,
            image_png_b64,
            resume_session_id,
            cancel,
            observer,
        );

        {
            let mut st = self.handle.state.lock().unwrap();
            st.busy = false;
            st.pending_permission = None;
            match &res {
                Ok((_, summary)) => st.last_result = Some(summary.clone()),
                Err(e) => st.error = Some(e.to_string()),
            }
        }
        res
    }

    fn ensure_session(
        &mut self,
        resume_session_id: Option<&str>,
        cancel: &CancelHandle,
        observer: &dyn AcpObserver,
    ) -> Result<String, Tier3Error> {
        let cwd = self.cfg.cwd.clone().map(|c| expand_tilde(&c)).unwrap_or_else(|| {
            std::env::current_dir()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|_| ".".into())
        });
        let mcp_servers = self.build_mcp_servers_param();

        if let Some(sid) = resume_session_id {
            let res = self.request_with_pump(
                "session/resume",
                json!({
                    "sessionId": sid,
                    "cwd": cwd,
                    "mcpServers": mcp_servers
                }),
                Some(sid),
                cancel,
                observer,
            )?;
            self.ingest_session_metadata(&res);
            self.handle.state.lock().unwrap().active_session_id = Some(sid.to_string());
            return Ok(sid.to_string());
        }

        let existing = self.handle.state.lock().unwrap().active_session_id.clone();
        if let Some(sid) = existing {
            return Ok(sid);
        }

        let new_res = match self.request_with_pump(
            "session/new",
            json!({
                "cwd": cwd,
                "mcpServers": mcp_servers
            }),
            None,
            cancel,
            observer,
        ) {
            Ok(v) => {
                self.handle.state.lock().unwrap().auth_required = false;
                v
            }
            Err(Tier3Error::Acp(msg)) if msg.to_ascii_lowercase().contains("authentication") => {
                // Drop the unauthenticated ACP subprocess so the next turn after `eh-cli acp login`
                // spawns fresh and picks up the new OAuth token immediately without restarting `ehd`.
                self.shutdown();
                {
                    let mut st = self.handle.state.lock().unwrap();
                    st.active_session_id = None;
                    st.auth_required = true;
                }
                return Err(Tier3Error::Acp(format!(
                    "{msg}. Run `eh-cli acp login` (or `agy acp --login`) to sign in, or configure `acp.app_data_dir` in event-horizon.toml."
                )));
            }
            Err(e) => return Err(e),
        };

        let sid = new_res
            .get("sessionId")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Tier3Error::InvalidOutput("ACP session/new missing sessionId".into()))?
            .to_string();

        self.ingest_session_metadata(&new_res);
        self.handle.state.lock().unwrap().active_session_id = Some(sid.clone());
        self.apply_session_model_and_options(&sid, cancel, observer)?;
        Ok(sid)
    }

    fn ingest_session_metadata(&self, res: &Value) {
        let mut models: Vec<AcpModelOption> = Vec::new();
        let mut current_model: Option<String> = None;
        let mut current_thought: Option<String> = None;

        if let Some(m) = res.get("models") {
            if let Some(cur) = m.get("currentModelId").and_then(|v| v.as_str()) {
                current_model = Some(cur.to_string());
            }
            if let Some(arr) = m.get("availableModels").and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(id) = item
                        .get("modelId")
                        .or_else(|| item.get("id"))
                        .and_then(|v| v.as_str())
                    {
                        let name = item
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or(id)
                            .to_string();
                        models.push(AcpModelOption {
                            id: id.to_string(),
                            name,
                        });
                    }
                }
            }
        }

        // Also parse ACP `configOptions` (e.g. `model`, `thought_level`)
        if let Some(opts) = res.get("configOptions").and_then(|v| v.as_array()) {
            for opt in opts {
                let id = opt.get("id").and_then(|v| v.as_str()).unwrap_or("");
                let cur = opt.get("currentValue").and_then(|v| v.as_str());
                if id == "model" {
                    if let Some(c) = cur {
                        current_model = Some(c.to_string());
                    }
                    if models.is_empty() {
                        if let Some(choices) = opt.get("options").and_then(|v| v.as_array()) {
                            for ch in choices {
                                if let Some(val) = ch.get("value").and_then(|v| v.as_str()) {
                                    let name = ch
                                        .get("name")
                                        .and_then(|v| v.as_str())
                                        .unwrap_or(val)
                                        .to_string();
                                    models.push(AcpModelOption {
                                        id: val.to_string(),
                                        name,
                                    });
                                }
                            }
                        }
                    }
                } else if id == "thought_level" || id == "reasoning_effort" {
                    if let Some(c) = cur {
                        current_thought = Some(c.to_string());
                    }
                }
            }
        }

        let mut st = self.handle.state.lock().unwrap();
        if !models.is_empty() {
            st.available_models = models;
        }
        if current_model.is_some() {
            st.current_model = current_model;
        }
        if current_thought.is_some() {
            st.thought_level = current_thought;
        }
    }

    fn apply_session_model_and_options(
        &mut self,
        session_id: &str,
        cancel: &CancelHandle,
        observer: &dyn AcpObserver,
    ) -> Result<(), Tier3Error> {
        if let Some(model) = self.cfg.model.clone().filter(|s| !s.trim().is_empty()) {
            let opt_res = self.request_with_pump(
                "session/set_config_option",
                json!({
                    "sessionId": session_id,
                    "configId": "model",
                    "value": model
                }),
                Some(session_id),
                cancel,
                observer,
            );
            let applied = match opt_res {
                Ok(v) => {
                    self.ingest_session_metadata(&v);
                    true
                }
                Err(_) => self
                    .request_with_pump(
                        "session/set_model",
                        json!({
                            "sessionId": session_id,
                            "modelId": model
                        }),
                        Some(session_id),
                        cancel,
                        observer,
                    )
                    .is_ok(),
            };
            if applied {
                self.handle.state.lock().unwrap().current_model = Some(model.clone());
                self.record_update(format!("Model selected: {model}"));
            } else {
                tracing::warn!(model = %model, "ACP agent did not accept model override (continuing with default)");
            }
        }

        if let Some(level) = self
            .cfg
            .thought_level
            .clone()
            .filter(|s| !s.trim().is_empty())
        {
            if let Ok(v) = self.request_with_pump(
                "session/set_config_option",
                json!({
                    "sessionId": session_id,
                    "configId": "thought_level",
                    "value": level
                }),
                Some(session_id),
                cancel,
                observer,
            ) {
                self.ingest_session_metadata(&v);
                self.handle.state.lock().unwrap().thought_level = Some(level);
            }
        }

        let extra_opts: Vec<(String, String)> = self
            .cfg
            .config_options
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        for (k, v) in extra_opts {
            let _ = self.request_with_pump(
                "session/set_config_option",
                json!({
                    "sessionId": session_id,
                    "configId": k,
                    "value": v
                }),
                Some(session_id),
                cancel,
                observer,
            );
        }
        Ok(())
    }

    fn run_prompt_inner(
        &mut self,
        prompt_text: &str,
        image_png_b64: Option<&str>,
        resume_session_id: Option<&str>,
        cancel: &CancelHandle,
        observer: &dyn AcpObserver,
    ) -> Result<(String, String), Tier3Error> {
        let session_id = self.ensure_session(resume_session_id, cancel, observer)?;

        let mut prompt_blocks = vec![json!({ "type": "text", "text": prompt_text })];
        let can_image = self.cfg.allow_screenshots
            && self.handle.state.lock().unwrap().supports_image_input;
        if can_image {
            if let Some(b64) = image_png_b64 {
                if !b64.is_empty() {
                    prompt_blocks.push(json!({
                        "type": "image",
                        "mimeType": "image/png",
                        "data": b64
                    }));
                }
            }
        }

        let prompt_res = self.request_with_pump(
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": prompt_blocks
            }),
            Some(&session_id),
            cancel,
            observer,
        )?;

        let stop_reason = prompt_res
            .get("stopReason")
            .and_then(|v| v.as_str())
            .unwrap_or("end_turn");
        let summary = prompt_res
            .get("summary")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| {
                let updates = self.handle.state.lock().unwrap().recent_updates.clone();
                if let Some(last) = updates.last() {
                    format!("[{stop_reason}] {last}")
                } else {
                    format!("ACP turn finished ({stop_reason})")
                }
            });

        Ok((session_id, summary))
    }

    fn request_with_pump(
        &mut self,
        method: &str,
        params: Value,
        active_session_id: Option<&str>,
        cancel: &CancelHandle,
        observer: &dyn AcpObserver,
    ) -> Result<Value, Tier3Error> {
        let req_id = self.next_id.fetch_add(1, Ordering::SeqCst);
        self.send_raw(&json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params
        }))?;

        let deadline = Instant::now() + Duration::from_millis(self.cfg.timeout_ms.max(10_000));

        loop {
            if cancel.is_cancelled() {
                if let Some(sid) = active_session_id {
                    let _ = self.send_raw(&json!({
                        "jsonrpc": "2.0",
                        "method": "session/cancel",
                        "params": { "sessionId": sid }
                    }));
                }
                return Err(Tier3Error::Cancelled);
            }
            if Instant::now() >= deadline {
                return Err(Tier3Error::Acp(format!(
                    "ACP '{method}' timed out after {} ms",
                    self.cfg.timeout_ms
                )));
            }

            let rx = self
                .stdout_rx
                .as_ref()
                .ok_or_else(|| Tier3Error::Acp("ACP stdout channel missing".into()))?;
            match rx.recv_timeout(Duration::from_millis(40)) {
                Ok(line) => {
                    let Ok(msg) = serde_json::from_str::<Value>(&line) else {
                        continue;
                    };

                    // Case 1: Agent -> Client Request (has BOTH `method` and `id`), e.g. `session/request_permission`
                    if let (Some(in_method), Some(in_id)) =
                        (msg.get("method").and_then(|m| m.as_str()), msg.get("id"))
                    {
                        if in_method == "session/request_permission" {
                            self.handle_permission_request(
                                in_id,
                                msg.get("params").unwrap_or(&Value::Null),
                                active_session_id,
                                cancel,
                                observer,
                            )?;
                        } else {
                            let _ = self.send_raw(&json!({
                                "jsonrpc": "2.0",
                                "id": in_id,
                                "error": {
                                    "code": -32601,
                                    "message": format!("method not supported by event-horizon ACP client: {in_method}")
                                }
                            }));
                        }
                        continue;
                    }

                    // Case 2: Agent -> Client Notification (`method`, no `id`), e.g. `session/update`
                    if let Some(notif_method) = msg.get("method").and_then(|m| m.as_str()) {
                        if notif_method == "session/update" {
                            let text = extract_acp_update_text(msg.get("params").unwrap_or(&Value::Null));
                            if !text.is_empty() {
                                self.record_update(text.clone());
                                observer.on_update(&text);
                            }
                        }
                        continue;
                    }

                    // Case 3: JSON-RPC Response matching our outgoing `req_id`
                    if msg.get("id").and_then(|x| x.as_u64()) == Some(req_id) {
                        if let Some(err) = msg.get("error") {
                            return Err(Tier3Error::Acp(format!(
                                "ACP error in {method}: {}",
                                err.get("message")
                                    .and_then(|m| m.as_str())
                                    .unwrap_or("unknown error")
                            )));
                        }
                        return Ok(msg.get("result").cloned().unwrap_or(Value::Null));
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    self.handle.state.lock().unwrap().connected = false;
                    return Err(Tier3Error::Acp(format!(
                        "ACP agent exited while waiting for '{method}'"
                    )));
                }
            }
        }
    }

    fn handle_permission_request(
        &mut self,
        req_id: &Value,
        params: &Value,
        active_session_id: Option<&str>,
        cancel: &CancelHandle,
        observer: &dyn AcpObserver,
    ) -> Result<(), Tier3Error> {
        let session_id = params
            .get("sessionId")
            .and_then(|v| v.as_str())
            .or(active_session_id)
            .unwrap_or_default()
            .to_string();
        let title = params
            .pointer("/toolCall/title")
            .or_else(|| params.get("title"))
            .and_then(|v| v.as_str())
            .unwrap_or("External ACP tool action")
            .to_string();
        let kind = params
            .pointer("/toolCall/kind")
            .or_else(|| params.get("kind"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        let options: Vec<AcpPermissionOptionInfo> = params
            .get("options")
            .and_then(|o| o.as_array())
            .map(|arr| {
                arr.iter()
                    .map(|item| AcpPermissionOptionInfo {
                        option_id: item
                            .get("optionId")
                            .and_then(|x| x.as_str())
                            .unwrap_or("allow_once")
                            .to_string(),
                        name: item
                            .get("name")
                            .and_then(|x| x.as_str())
                            .unwrap_or("Allow")
                            .to_string(),
                        kind: item
                            .get("kind")
                            .and_then(|x| x.as_str())
                            .unwrap_or("allow_once")
                            .to_string(),
                    })
                    .collect()
            })
            .unwrap_or_default();

        let risk = classify_acp_permission_risk(&title, kind.as_deref());
        let prompt = AcpPermissionPrompt {
            request_id: req_id.to_string(),
            session_id: session_id.clone(),
            title: title.clone(),
            kind,
            risk,
            options: options.clone(),
        };

        self.record_update(format!("PERMISSION [{risk:?}]: {title}"));

        let decision = if let Some(auto_dec) = observer.on_permission_requested(&prompt) {
            auto_dec
        } else {
            let (dec_tx, dec_rx) = mpsc::channel::<AcpPermissionDecision>();
            self.handle.state.lock().unwrap().pending_permission = Some((prompt, dec_tx));

            loop {
                if cancel.is_cancelled() {
                    self.handle.state.lock().unwrap().pending_permission = None;
                    let _ = self.send_raw(&json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": { "outcome": { "outcome": "cancelled" } }
                    }));
                    if let Some(sid) = active_session_id {
                        let _ = self.send_raw(&json!({
                            "jsonrpc": "2.0",
                            "method": "session/cancel",
                            "params": { "sessionId": sid }
                        }));
                    }
                    return Err(Tier3Error::Cancelled);
                }
                match dec_rx.recv_timeout(Duration::from_millis(40)) {
                    Ok(dec) => break dec,
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        break AcpPermissionDecision {
                            approve: false,
                            option_id: None,
                        };
                    }
                }
            }
        };

        let outcome_val = if decision.approve {
            let chosen_id = decision
                .option_id
                .or_else(|| {
                    options
                        .iter()
                        .find(|o| o.kind.starts_with("allow"))
                        .map(|o| o.option_id.clone())
                })
                .unwrap_or_else(|| "allow_once".into());
            json!({ "outcome": "selected", "optionId": chosen_id })
        } else if let Some(rej) = options.iter().find(|o| o.kind.starts_with("reject")) {
            json!({ "outcome": "selected", "optionId": rej.option_id })
        } else {
            json!({ "outcome": "cancelled" })
        };

        self.send_raw(&json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": { "outcome": outcome_val }
        }))
    }

    pub fn shutdown(&mut self) {
        self.stdin = None;
        self.stdout_rx = None;
        if let Some(mut ch) = self.child.take() {
            let _ = ch.kill();
            let _ = ch.wait();
        }
        let mut st = self.handle.state.lock().unwrap();
        st.connected = false;
        st.busy = false;
        st.pending_permission = None;
    }
}

impl Drop for AcpClient {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn classify_acp_permission_risk(title: &str, kind: Option<&str>) -> RiskClass {
    let lc = format!("{} {}", title, kind.unwrap_or("")).to_ascii_lowercase();
    for kw in [
        "delete", "rm ", "remove", "format", "drop", "send", "publish", "pay", "execute", "shell",
        "command", "password", "secret",
    ] {
        if lc.contains(kw) {
            return RiskClass::Irreversible;
        }
    }
    if lc.contains("read") || lc.contains("search") || lc.contains("fetch") {
        return RiskClass::ReadOnly;
    }
    RiskClass::Sensitive
}

fn extract_acp_update_text(params: &Value) -> String {
    if let Some(u) = params.get("update") {
        if let Some(t) = u.pointer("/content/text").and_then(|v| v.as_str()) {
            return t.trim().to_string();
        }
        if let Some(t) = u.get("title").and_then(|v| v.as_str()) {
            let status = u.get("status").and_then(|v| v.as_str()).unwrap_or("");
            return if status.is_empty() {
                t.to_string()
            } else {
                format!("{t} ({status})")
            };
        }
        if let Some(t) = u.get("text").and_then(|v| v.as_str()) {
            return t.trim().to_string();
        }
    }
    params
        .get("message")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string()
}
