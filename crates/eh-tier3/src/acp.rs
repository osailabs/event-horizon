//! Agent Client Protocol (ACP) Client over UTF-8 line-delimited JSON-RPC 2.0 (`stdio`).
//!
//! Implements the full lifecycle from `docs/05-protocols-and-ipc.md`:
//! 1. `initialize` -> negotiate protocol version & capabilities
//! 2. `session/new` (or `session/resume`) -> pass `cwd` + approved MCP servers (including Event Horizon's
//!    own `ehd --mcp-stdio` descriptor so the external agent executes GUI steps under `eh-safety`!)
//! 3. `session/prompt` -> concurrently handles bidirectional `session/update` progress notifications
//!    AND `session/request_permission` requests bridged directly into Event Horizon's `AwaitingConfirm` gate!
//! 4. Cancellation / double-`Esc` -> polls `CancelHandle` every <= 40 ms and sends `session/cancel` immediately!

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use eh_core::{AcpAgentConfig, RiskClass};
use eh_llama::CancelHandle;
use eh_proto::{AcpPermissionOptionInfo, AcpPermissionPrompt, AcpStatusResponse};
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
    command: String,
    pass_eh_mcp_server: bool,
    connected: bool,
    busy: bool,
    active_session_id: Option<String>,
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
            command: st.command.clone(),
            connected: st.connected,
            busy: st.busy,
            pass_eh_mcp_server: st.pass_eh_mcp_server,
            active_session_id: st.active_session_id.clone(),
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
        let handle = AcpControlHandle {
            state: Arc::new(Mutex::new(AcpLiveState {
                enabled: cfg.enabled,
                name: cfg.name.clone(),
                command: cfg.command.clone(),
                pass_eh_mcp_server: cfg.pass_eh_mcp_server,
                connected: false,
                busy: false,
                active_session_id: None,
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
        if self.cfg.command.trim().is_empty() {
            return Err(Tier3Error::Config(
                "ACP agent `command` is empty in configuration".into(),
            ));
        }

        let mut cmd = Command::new(&self.cfg.command);
        cmd.args(&self.cfg.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        if let Some(ref cwd) = self.cfg.cwd {
            cmd.current_dir(cwd);
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| Tier3Error::Acp(format!("failed spawning ACP agent '{}': {e}", self.cfg.command)))?;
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
        let _init_res = self.request_with_pump(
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

        {
            let mut st = self.handle.state.lock().unwrap();
            st.connected = true;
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

    /// Execute one full ACP prompt turn (`session/new` or `session/resume` -> `session/prompt`),
    /// streaming `session/update` progress and bridging `session/request_permission` into `AwaitingConfirm`.
    pub fn run_prompt(
        &mut self,
        prompt_text: &str,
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

        let res = self.run_prompt_inner(prompt_text, resume_session_id, cancel, observer);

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

    fn run_prompt_inner(
        &mut self,
        prompt_text: &str,
        resume_session_id: Option<&str>,
        cancel: &CancelHandle,
        observer: &dyn AcpObserver,
    ) -> Result<(String, String), Tier3Error> {
        let cwd = self.cfg.cwd.clone().unwrap_or_else(|| {
            std::env::current_dir()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|_| ".".into())
        });
        let mcp_servers = self.build_mcp_servers_param();

        // 2. `session/new` or `session/resume`
        let session_id = if let Some(sid) = resume_session_id {
            let _ = self.request_with_pump(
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
            sid.to_string()
        } else {
            let existing = self.handle.state.lock().unwrap().active_session_id.clone();
            if let Some(sid) = existing {
                sid
            } else {
                let new_res = self.request_with_pump(
                    "session/new",
                    json!({
                        "cwd": cwd,
                        "mcpServers": mcp_servers
                    }),
                    None,
                    cancel,
                    observer,
                )?;
                let sid = new_res
                    .get("sessionId")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        Tier3Error::InvalidOutput("ACP session/new missing sessionId".into())
                    })?
                    .to_string();
                self.handle.state.lock().unwrap().active_session_id = Some(sid.clone());
                sid
            }
        };

        // 3. `session/prompt`
        let prompt_res = self.request_with_pump(
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [
                    { "type": "text", "text": prompt_text }
                ]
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
                            // Politely decline unsupported agent->client requests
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

        // Allow observer (e.g. Flow 1 locked TaskSpec) to auto-approve safe preapproved risks,
        // or park on the live AwaitingConfirm channel until user approves/denies!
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
