//! Thin developer & feel-harness CLI client for `ehd`.

use std::collections::BTreeMap;
use std::time::Duration;

use clap::{Parser, Subcommand, ValueEnum};
use eh_core::{
    Action, ControlMode, DirtyTileMask, EscalationPolicy, MouseButton, RiskClass, ScrollUnit,
    UiSnapshot, VisionFallbackMode,
};
use eh_proto::{
    default_ipc_endpoint, methods, AcpPermissionParams, AcpPromptParams, AcpSetModelParams,
    AcpStatusResponse, AutoAnswerParams, AutoApproveParams, AutoStartParams, CaptureFrameParams,
    CaptureFrameResponse,
    DomSnapshotParams, ExecuteActionParams, ExecuteActionResponse, HelloResponse,
    JepaInspectParams, JepaInspectResponse, JepaSetDepthParams, JepaStatusResponse,
    JepaVisualSummary, McpCallParams, McpCallResponse, McpServerStatusItem, McpToolDescriptor,
    OverlayConfigParams, OverlayStatusResponse, PreflightStatusResponse, RpcRequest, RpcResponse,
    SessionAnswerParams, SessionStartParams, SessionStatusResponse, SessionSteerParams,
    SessionSteerResponse, SetDryRunParams, StatusResponse, Tier2PlanParams, Tier2PlanResponse,
    Tier2StatusResponse, Tier3PlanParams, Tier3PlanResponse, Tier3StatusResponse,
    VoiceEnrollParams, VoiceEnrollResponse, VoiceRouteResponse, VoiceRouteTextParams,
    VoiceStartParams, VoiceStatusResponse,
};
use eh_telemetry::TelemetryStats;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

#[derive(Debug, Parser)]
#[command(name = "eh-cli", about = "Event Horizon local control & feel-harness CLI")]
struct Cli {
    /// Override local IPC endpoint (default: user-scoped Named Pipe).
    #[arg(long, global = true)]
    pipe: Option<String>,

    /// Print raw JSON response instead of formatted tables.
    #[arg(long, global = true, default_value_t = false)]
    json: bool,

    #[command(subcommand)]
    cmd: Command,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliButton {
    Left,
    Right,
    Middle,
}

impl From<CliButton> for MouseButton {
    fn from(b: CliButton) -> Self {
        match b {
            CliButton::Left => MouseButton::Left,
            CliButton::Right => MouseButton::Right,
            CliButton::Middle => MouseButton::Middle,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliScrollUnit {
    Line,
    Pixel,
}

impl From<CliScrollUnit> for ScrollUnit {
    fn from(u: CliScrollUnit) -> Self {
        match u {
            CliScrollUnit::Line => ScrollUnit::Line,
            CliScrollUnit::Pixel => ScrollUnit::Pixel,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliVisionMode {
    Auto,
    Clean,
    Som,
    Off,
}

impl From<CliVisionMode> for VisionFallbackMode {
    fn from(v: CliVisionMode) -> Self {
        match v {
            CliVisionMode::Auto => VisionFallbackMode::Auto,
            CliVisionMode::Clean => VisionFallbackMode::Clean,
            CliVisionMode::Som => VisionFallbackMode::Som,
            CliVisionMode::Off => VisionFallbackMode::Off,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliEscalation {
    Local,
    Api,
    Acp,
}

impl From<CliEscalation> for EscalationPolicy {
    fn from(e: CliEscalation) -> Self {
        match e {
            CliEscalation::Local => EscalationPolicy::LocalOnly,
            CliEscalation::Api => EscalationPolicy::AllowTier3Api,
            CliEscalation::Acp => EscalationPolicy::AllowAcp,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliPreapproveRisk {
    Reversible,
    Sensitive,
}

impl From<CliPreapproveRisk> for RiskClass {
    fn from(r: CliPreapproveRisk) -> Self {
        match r {
            CliPreapproveRisk::Reversible => RiskClass::Reversible,
            CliPreapproveRisk::Sensitive => RiskClass::Sensitive,
        }
    }
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Query daemon version, protocol, and platform capabilities.
    Hello,

    /// Show current session phase, active window, dry-run mode, and abort epoch.
    Status,

    /// List visible open top-level desktop windows.
    Windows,

    /// Snapshot the active window's semantic accessibility DOM (#1..#N).
    InspectDom {
        #[arg(long)]
        max: Option<usize>,
        #[arg(long)]
        timeout_ms: Option<u64>,
        /// Optional delay in milliseconds before snapshotting (handy to Alt-Tab to a target app).
        #[arg(long, default_value_t = 0)]
        delay_ms: u64,
    },

    /// Capture a screen/window frame and compute 16x9 perceptual dirty-tile diff.
    Capture {
        /// Capture only the active foreground window instead of the primary monitor.
        #[arg(long, default_value_t = false)]
        window: bool,
        /// Optional prior frame hash (hex with 0x prefix or decimal u64) for changed-only detection.
        #[arg(long)]
        since_hash: Option<String>,
        /// Optional delay in milliseconds before capturing.
        #[arg(long, default_value_t = 0)]
        delay_ms: u64,
    },

    /// Invoke / press a semantic UI element by its #N id from the snapshot.
    Press {
        element_id: u32,
        /// Snapshot ID (0 = use daemon's latest snapshot).
        #[arg(long, default_value_t = 0)]
        snapshot: u64,
        /// Confirm Sensitive / Irreversible actions.
        #[arg(long, default_value_t = false)]
        confirm: bool,
        /// Allow live OS injection for this single call even if daemon dry_run is enabled.
        #[arg(long, default_value_t = false)]
        live: bool,
    },

    /// Set text value on an input element by its #N id.
    SetValue {
        element_id: u32,
        text: String,
        #[arg(long, default_value_t = 0)]
        snapshot: u64,
        #[arg(long, default_value_t = false)]
        submit: bool,
        #[arg(long, default_value_t = false)]
        confirm: bool,
        #[arg(long, default_value_t = false)]
        live: bool,
    },

    /// Click at physical desktop coordinates (x, y).
    Click {
        #[arg(allow_hyphen_values = true)]
        x: i32,
        #[arg(allow_hyphen_values = true)]
        y: i32,
        #[arg(long, value_enum, default_value_t = CliButton::Left)]
        button: CliButton,
        #[arg(long, default_value_t = 1)]
        count: u8,
        #[arg(long, default_value_t = false)]
        confirm: bool,
        #[arg(long, default_value_t = false)]
        live: bool,
    },

    /// Relative pointer nudge by (dx, dy) pixels.
    MoveRel {
        #[arg(allow_hyphen_values = true)]
        dx: i32,
        #[arg(allow_hyphen_values = true)]
        dy: i32,
        #[arg(long, default_value_t = false)]
        live: bool,
    },

    /// Scroll vertically/horizontally (positive dy = down, negative dy = up).
    Scroll {
        #[arg(allow_hyphen_values = true)]
        dy: i32,
        #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
        dx: i32,
        #[arg(long, value_enum, default_value_t = CliScrollUnit::Line)]
        unit: CliScrollUnit,
        #[arg(long, default_value_t = false)]
        live: bool,
    },

    /// Send a keyboard chord (e.g. `eh-cli chord ctrl l`).
    Chord {
        #[arg(required = true)]
        keys: Vec<String>,
        #[arg(long, default_value_t = false)]
        confirm: bool,
        #[arg(long, default_value_t = false)]
        live: bool,
    },

    /// Type Unicode text into the currently focused control.
    Type {
        text: String,
        #[arg(long, default_value_t = false)]
        confirm: bool,
        #[arg(long, default_value_t = false)]
        live: bool,
    },

    /// Toggle daemon-wide dry-run safety mode (`on` or `off`).
    DryRun {
        state: String,
    },

    /// Immediately trigger global kill switch & release all held inputs.
    Abort {
        #[arg(long, default_value = "cli abort")]
        reason: String,
    },

    /// Show feel-calibration telemetry latency percentiles (p50/p95/p99).
    Stats,

    /// Control the click-through `#N` HUD overlay (`on`, `off`, `clear`, `status`, `demo`, `badges`, `tiles`, `scale`).
    Overlay {
        #[command(subcommand)]
        action: OverlayCmd,
    },

    /// Continuously track the active window and update the `#1..#N` HUD overlay live until Ctrl+C.
    WatchHud {
        /// Polling interval in milliseconds.
        #[arg(long, default_value_t = 550)]
        interval_ms: u64,
        /// Maximum `#N` elements per window snapshot.
        #[arg(long, default_value_t = 60)]
        max: usize,
        /// Optional snapshot timeout in milliseconds.
        #[arg(long)]
        timeout_ms: Option<u64>,
    },

    /// Tier 0/1 local voice-to-intent (`Whistle` + `Needle 3` + 16 kHz mic VAD).
    Voice {
        #[command(subcommand)]
        action: VoiceCmd,
    },

    /// Tier 1.5 CPU-only SIAN screen perception (`osailabs/SIAN` / `sian-rt`, 0 MB VRAM).
    Jepa {
        #[command(subcommand)]
        action: JepaCmd,
    },

    /// Tier 2 local intelligence (`Ternary Bonsai 2.5 27B` GPU/vision sidecar).
    Tier2 {
        #[command(subcommand)]
        action: Tier2Cmd,
    },

    /// Flow 2 (`Prompt + Live Guide`): co-pilot session with instant voice/keyboard steering preemption.
    Guide {
        #[command(subcommand)]
        action: GuideCmd,
    },

    /// Flow 1 (`Autonomous E2E`): brisk PreflightQA (<=3 rounds) -> locked TaskSpec -> uninterrupted execution.
    Auto {
        #[command(subcommand)]
        action: AutoCmd,
    },

    /// Tier 3 external OpenAI-compatible HTTP API provider (with strict privacy/screenshot opt-in).
    Tier3 {
        #[command(subcommand)]
        action: Tier3Cmd,
    },

    /// External MCP Client (`[[mcp_servers]]` structured non-GUI tools gated by RiskClass).
    Mcp {
        #[command(subcommand)]
        action: McpCmd,
    },

    /// External ACP Client (Agent Client Protocol stdio agent with AwaitingConfirm permission bridge).
    Acp {
        #[command(subcommand)]
        action: AcpCmd,
    },
}

#[derive(Debug, Subcommand)]
enum AutoCmd {
    /// Launch an autonomous end-to-end task immediately (no Q&A, no permission stops).
    Run {
        prompt: String,
        #[arg(long)]
        max_steps: Option<u32>,
        #[arg(long, value_enum)]
        vision: Option<CliVisionMode>,
        #[arg(long, value_enum)]
        escalation: Option<CliEscalation>,
        #[arg(long, default_value_t = 0)]
        delay_ms: u64,
    },
    /// Start Flow 1 PreflightQA for an autonomous end-to-end task.
    Start {
        prompt: String,
        #[arg(long)]
        max_steps: Option<u32>,
        #[arg(long, value_enum)]
        vision: Option<CliVisionMode>,
        #[arg(long, value_enum)]
        escalation: Option<CliEscalation>,
        #[arg(long, default_value_t = false)]
        skip_qa: bool,
        #[arg(long, default_value_t = false)]
        live: bool,
        #[arg(long, default_value_t = 0)]
        delay_ms: u64,
    },
    /// Answer active PreflightQA questions (`--kv id=answer` or a freeform reply).
    Answer {
        /// Key=value answers matching question IDs (e.g. `--kv scope="Only Code" --kv risk=sensitive`).
        #[arg(long = "kv")]
        kv: Vec<String>,
        /// Optional freeform answer attached to the first unanswered question.
        freeform: Option<String>,
    },
    /// Approve and lock the proposed TaskSpec to begin uninterrupted autonomous execution.
    Approve {
        #[arg(long, value_enum)]
        preapprove: Option<CliPreapproveRisk>,
        #[arg(long)]
        max_steps: Option<u32>,
        #[arg(long = "allowed-app")]
        allowed_apps: Vec<String>,
        #[arg(long, value_enum)]
        escalation: Option<CliEscalation>,
        #[arg(long)]
        live: Option<bool>,
        /// Optional delay (ms) before locking & starting (handy to Alt-Tab into the allowed target app).
        #[arg(long, default_value_t = 0)]
        delay_ms: u64,
    },
    /// Show current PreflightQA round, questions, and proposed/locked TaskSpec.
    Status,
}

#[derive(Debug, Subcommand)]
enum JepaCmd {
    /// Inspect loaded SIAN model, Matryoshka exit depth, CPU thread pool, and GUI head status.
    Status,
    /// Capture screen/window and run SIAN Stage-A dirty-tile cache + H1 state/safety classifier live.
    Inspect {
        /// Inspect only the active foreground window instead of the primary monitor.
        #[arg(long, default_value_t = false)]
        window: bool,
        /// Override Matryoshka exit depth for this pass (`4`, `8`, or `12`).
        #[arg(long)]
        depth: Option<usize>,
        /// Force a full cold 144-tile Stage-A encode (ignores cached clean tiles).
        #[arg(long, default_value_t = false)]
        cold: bool,
        /// Optional delay (ms) before capturing (handy to Alt-Tab to a target app).
        #[arg(long, default_value_t = 0)]
        delay_ms: u64,
    },
    /// Set the active SIAN Matryoshka exit depth (`4`, `8`, or `12` layers).
    Depth {
        layers: usize,
    },
}

#[derive(Debug, Subcommand)]
enum Tier3Cmd {
    /// Inspect Tier 3 OpenAI-compatible provider config, API key presence, and screenshot privacy state.
    Status,
    /// Run a single-shot Tier 3 planning call on the active window.
    Plan {
        prompt: String,
        #[arg(long, value_enum)]
        vision: Option<CliVisionMode>,
        #[arg(long, default_value_t = 0)]
        delay_ms: u64,
        #[arg(long, default_value_t = false)]
        execute: bool,
        #[arg(long, default_value_t = false)]
        confirm: bool,
        #[arg(long, default_value_t = false)]
        live: bool,
    },
}

#[derive(Debug, Subcommand)]
enum McpCmd {
    /// List configured external MCP servers (`[[mcp_servers]]`) and connection state.
    Servers,
    /// Connect enabled external MCP servers and list discovered structured tools with RiskClass.
    Tools,
    /// Invoke a structured MCP tool under Event Horizon's RiskClass & dry-run safety gate.
    Call {
        server: String,
        tool: String,
        /// JSON object arguments (default `{}`).
        #[arg(long, default_value = "{}")]
        args: String,
        #[arg(long, default_value_t = false)]
        confirm: bool,
        #[arg(long, default_value_t = false)]
        live: bool,
    },
}

#[derive(Debug, Subcommand)]
enum AcpCmd {
    /// Show ACP agent connection state, active session, available models, updates, and pending permission prompt.
    Status,
    /// Send a task brief to the configured ACP agent (`initialize` -> `session/new` -> `session/prompt`).
    Prompt {
        prompt: String,
        #[arg(long)]
        resume: Option<String>,
        /// Wait synchronously for ACP completion instead of returning immediately.
        #[arg(long, default_value_t = false)]
        wait: bool,
    },
    /// Switch the active ACP session's model & optional thought level (e.g. `gemini-helium --thought-level low`).
    SetModel {
        model: String,
        #[arg(long)]
        thought_level: Option<String>,
    },
    /// Run interactive Antigravity ACP login (`agy acp --app-data-dir <dir> --login`).
    Login {
        /// Optional custom Antigravity app-data-dir (defaults to `~/.config/event-horizon/antigravity-acp`).
        #[arg(long)]
        app_data_dir: Option<String>,
    },
    /// Approve a pending ACP `session/request_permission` prompt.
    Approve {
        #[arg(long)]
        option: Option<String>,
    },
    /// Deny a pending ACP `session/request_permission` prompt.
    Deny,
}

#[derive(Debug, Subcommand)]
enum Tier2Cmd {
    /// Inspect GPU VRAM budget, active Tier 2 engine/model (Bonsai, Nanbeige, SGLang, vLLM, Ollama, GGUF), and tok/s.
    Status,
    /// Start and warm up the managed Tier 2 local model sidecar (or verify external endpoint health).
    Start,
    /// Stop the managed Tier 2 sidecar and reclaim GPU VRAM.
    Unload,
    /// Run a single-shot Tier 2 gap-fill / opaque-UI vision planning call on the active window.
    Plan {
        /// Task goal or ambiguous utterance to resolve.
        prompt: String,
        /// Vision fallback override (`auto`, `clean`, `som`, `off`).
        #[arg(long, value_enum)]
        vision: Option<CliVisionMode>,
        /// Optional delay (ms) before snapshotting/capturing (handy to Alt-Tab to target app).
        #[arg(long, default_value_t = 0)]
        delay_ms: u64,
        /// Execute the returned micro-plan through safety/dry-run gates (default: plan-only unless set).
        #[arg(long, default_value_t = false)]
        execute: bool,
        /// Confirm Sensitive / Irreversible actions.
        #[arg(long, default_value_t = false)]
        confirm: bool,
        /// Allow live OS injection for this call.
        #[arg(long, default_value_t = false)]
        live: bool,
    },
}

#[derive(Debug, Subcommand)]
enum GuideCmd {
    /// Start a Flow 2 (`Prompt + Live Guide`) co-pilot session.
    Start {
        /// High-level goal to execute step-by-step with live steering.
        prompt: String,
        /// Maximum steps before auto-pausing.
        #[arg(long)]
        max_steps: Option<u32>,
        /// Vision fallback override (`auto`, `clean`, `som`, `off`).
        #[arg(long, value_enum)]
        vision: Option<CliVisionMode>,
        /// Optional delay (ms) before taking initial snapshot.
        #[arg(long, default_value_t = 0)]
        delay_ms: u64,
        /// Allow live OS injection during this guided session.
        #[arg(long, default_value_t = false)]
        live: bool,
    },
    /// Send a live steering nudge mid-flight (bumps `intent_epoch` & cancels stale Bonsai decode immediately!).
    Steer {
        /// Steering instruction, constraint, or direct Tier 0 correction (e.g. "use dark theme", "click 3", "stop").
        text: String,
        /// Allow live OS injection if this triggers a direct Tier 0 correction.
        #[arg(long, default_value_t = false)]
        live: bool,
    },
    /// Inspect active guided session status, constraints, step history, and preemption counters.
    Status,
    /// Pause the guided session and cancel any in-flight Tier 2 decode.
    Pause,
    /// Resume a paused guided session.
    Resume,
    /// Approve a pending `AwaitingConfirm` action inside the guided session.
    Approve {
        #[arg(long, default_value_t = false)]
        live: bool,
    },
    /// Deny a pending `AwaitingConfirm` action (pauses the guided session).
    Deny,
    /// Answer a pending `AskUser` question from Tier 2 and continue execution.
    Answer {
        text: String,
    },
}

#[derive(Debug, Subcommand)]
enum VoiceCmd {
    /// Show Whistle, Needle 3, microphone listening state, and enrolled reflexes.
    Status,
    /// List available local audio input microphones (does not require `ehd`).
    Devices,
    /// Route a text utterance through Tier 0 reflexes + Tier 1 Needle 3 against the active window.
    Say {
        /// Command phrase (e.g. "open settings", "click 3", "scroll down 5").
        text: String,
        /// Optional delay (ms) before snapshotting & routing (handy to Alt-Tab to a target window).
        #[arg(long, default_value_t = 0)]
        delay_ms: u64,
        /// Route only without executing (even dry-run).
        #[arg(long, default_value_t = false)]
        no_exec: bool,
        /// Confirm Sensitive / Irreversible routed action.
        #[arg(long, default_value_t = false)]
        confirm: bool,
        /// Allow live OS injection for this call.
        #[arg(long, default_value_t = false)]
        live: bool,
    },
    /// Start live 16 kHz microphone listening + VAD + Whistle/Needle voice driving.
    Start {
        /// Optional microphone name substring (defaults to OS default input device).
        #[arg(long)]
        device: Option<String>,
        /// Allow live OS injection from voice commands (otherwise respects daemon dry-run default).
        #[arg(long, default_value_t = false)]
        live: bool,
    },
    /// Stop live microphone listening.
    Stop,
    /// Record a spoken command to enroll a Tier 0 `80 ms` Whistle speech-embedding reflex.
    Enroll {
        /// Canonical Tier 0 command name (e.g. "stop", "scroll down", "enter", "undo", "next tab").
        command: String,
        /// Recording window in milliseconds.
        #[arg(long, default_value_t = 1400)]
        ms: u64,
        /// Optional microphone name substring.
        #[arg(long)]
        device: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
enum OverlayCmd {
    /// Enable the HUD overlay.
    On,
    /// Disable and hide the HUD overlay.
    Off,
    /// Clear active `#N` badges, highlights, and dirty-tile overlays.
    Clear,
    /// Show HUD overlay status and capture-exclusion flag.
    Status,
    /// Preview the 60 FPS Skydive/Freefall floating agent cursor swooping across 3 targets with click ripples.
    Demo,
    /// Toggle optional debug `#N` element box overlay (`on` or `off`; off by default).
    Badges { state: String },
    /// Toggle 16x9 SIAN dirty-tile overlay rendering on `capture` (`on` or `off`).
    Tiles { state: String },
    /// Set `#N` badge pixel font scale (`1`, `2`, or `3`).
    Scale { factor: u8 },
}

#[cfg(windows)]
async fn rpc_call(pipe_name: &str, method: &str, params: Value) -> Result<Value, String> {
    use tokio::net::windows::named_pipe::ClientOptions;

    let mut last_err = String::new();
    let mut client = None;
    for _ in 0..12 {
        match ClientOptions::new().open(pipe_name) {
            Ok(c) => {
                client = Some(c);
                break;
            }
            Err(e) => {
                last_err = e.to_string();
                // ERROR_PIPE_BUSY = 231; brief backoff before retry
                if e.raw_os_error() == Some(231) {
                    tokio::time::sleep(Duration::from_millis(25)).await;
                } else {
                    break;
                }
            }
        }
    }

    let stream = client.ok_or_else(|| {
        format!("Failed connecting to ehd at {pipe_name}: {last_err} (is `ehd` running?)")
    })?;

    send_and_recv(stream, method, params).await
}

#[cfg(not(windows))]
async fn rpc_call(socket_path: &str, method: &str, params: Value) -> Result<Value, String> {
    use tokio::net::UnixStream;

    let stream = UnixStream::connect(socket_path)
        .await
        .map_err(|e| format!("Failed connecting to ehd at {socket_path}: {e} (is `ehd` running?)"))?;
    send_and_recv(stream, method, params).await
}

async fn send_and_recv<S>(stream: S, method: &str, params: Value) -> Result<Value, String>
where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
{
    let req = RpcRequest::new(1, method, params);
    let mut payload = serde_json::to_string(&req).map_err(|e| e.to_string())?;
    payload.push('\n');

    let (reader, mut writer) = tokio::io::split(stream);
    writer
        .write_all(payload.as_bytes())
        .await
        .map_err(|e| format!("IPC write failed: {e}"))?;
    writer.flush().await.map_err(|e| format!("IPC flush failed: {e}"))?;

    let mut line = String::new();
    let mut br = BufReader::new(reader);
    br.read_line(&mut line)
        .await
        .map_err(|e| format!("IPC read failed: {e}"))?;

    let resp: RpcResponse = serde_json::from_str(line.trim())
        .map_err(|e| format!("Invalid RPC response JSON: {e} (raw: {line:?})"))?;

    if let Some(err) = resp.error {
        return Err(format!("RPC error {}: {}", err.code, err.message));
    }
    Ok(resp.result.unwrap_or(Value::Null))
}

fn parse_hash(s: &str) -> Result<u64, String> {
    let trimmed = s.trim();
    if let Some(hex) = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|e| format!("invalid hex hash '{s}': {e}"))
    } else {
        trimmed
            .parse::<u64>()
            .or_else(|_| u64::from_str_radix(trimmed, 16))
            .map_err(|e| format!("invalid hash '{s}': {e}"))
    }
}

fn print_dirty_grid(mask: &DirtyTileMask) {
    for r in 0..DirtyTileMask::GRID_H {
        let mut row = String::with_capacity(DirtyTileMask::GRID_W);
        for c in 0..DirtyTileMask::GRID_W {
            let idx = r * DirtyTileMask::GRID_W + c;
            row.push(if mask.is_dirty(idx) { '#' } else { '.' });
        }
        println!("    {row}");
    }
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i >= max_chars {
            out.push_str("...");
            break;
        }
        out.push(ch);
    }
    out
}

fn parse_on_off(state: &str) -> bool {
    match state.trim().to_ascii_lowercase().as_str() {
        "on" | "true" | "1" | "yes" => true,
        "off" | "false" | "0" | "no" => false,
        other => {
            eprintln!("Error: expected 'on' or 'off', got '{other}'");
            std::process::exit(2);
        }
    }
}

async fn run_watch_hud(pipe_name: &str, interval_ms: u64, max: usize, timeout_ms: Option<u64>) {
    let _ = rpc_call(
        pipe_name,
        methods::OVERLAY_CONFIG,
        serde_json::to_value(OverlayConfigParams {
            enabled: Some(true),
            show_badges: Some(true),
            ..Default::default()
        })
        .unwrap(),
    )
    .await;

    println!(
        "Live `#N` HUD tracking active (interval={}ms, max={}). Alt-Tab to any app; press Ctrl+C to stop & clear.",
        interval_ms, max
    );

    let mut last_sig = String::new();
    let mut ticker = tokio::time::interval(Duration::from_millis(interval_ms.max(150)));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                println!("\nStopping live HUD watcher and clearing overlay...");
                let _ = rpc_call(pipe_name, methods::OVERLAY_CLEAR, json!({})).await;
                break;
            }
            _ = ticker.tick() => {
                let params = serde_json::to_value(DomSnapshotParams {
                    max_elements: Some(max),
                    timeout_ms,
                }).unwrap();
                match rpc_call(pipe_name, methods::DOM_SNAPSHOT, params).await {
                    Ok(v) => {
                        if let Ok(snap) = serde_json::from_value::<UiSnapshot>(v) {
                            let sig = format!("{}:{}", snap.window.id, snap.hash);
                            if sig != last_sig {
                                println!(
                                    "  HUD #{} | [{}] '{}' | {} nodes | {:.1} ms | opaque={}",
                                    snap.snapshot_id,
                                    snap.window.app,
                                    truncate_str(&snap.window.title, 44),
                                    snap.elements.len(),
                                    snap.elapsed_ms,
                                    snap.dom_opaque
                                );
                                last_sig = sig;
                            }
                        }
                    }
                    Err(e) => {
                        if last_sig != "ERR" {
                            eprintln!("  [waiting] {e}");
                            last_sig = "ERR".to_string();
                        }
                    }
                }
            }
        }
    }
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let pipe_name = cli.pipe.unwrap_or_else(default_ipc_endpoint);

    if let Command::WatchHud {
        interval_ms,
        max,
        timeout_ms,
    } = &cli.cmd
    {
        run_watch_hud(&pipe_name, *interval_ms, *max, *timeout_ms).await;
        return;
    }

    if let Command::Voice {
        action: VoiceCmd::Devices,
    } = &cli.cmd
    {
        let devs = eh_audio::list_input_devices();
        if cli.json {
            println!("{}", serde_json::to_string_pretty(&devs).unwrap());
        } else if devs.is_empty() {
            println!("No audio input devices detected.");
        } else {
            println!("Available Audio Input Microphones ({}):", devs.len());
            for (i, d) in devs.iter().enumerate() {
                println!("  [{}] {}", i + 1, d);
            }
        }
        return;
    }

    if let Command::Auto {
        action:
            AutoCmd::Run {
                prompt,
                max_steps,
                vision,
                escalation: _,
                delay_ms,
            },
    } = &cli.cmd
    {
        if *delay_ms > 0 {
            tokio::time::sleep(Duration::from_millis(*delay_ms)).await;
        }
        // Single-RPC autonomous start (zero PreflightQA round-trip, zero duplicate DOM snapshot!)
        let start_params = serde_json::to_value(SessionStartParams {
            mode: ControlMode::Autonomous,
            prompt: prompt.clone(),
            max_steps: *max_steps,
            vision_mode: vision.map(Into::into),
            allow_live: true,
        })
        .unwrap();
        match rpc_call(&pipe_name, methods::SESSION_START, start_params).await {
            Ok(result) => {
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&result).unwrap());
                } else if let Ok(st) = serde_json::from_value::<SessionStatusResponse>(result) {
                    print_session_status(&st);
                }
            }
            Err(e) => {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    if let Command::Acp {
        action: AcpCmd::Login { app_data_dir },
    } = &cli.cmd
    {
        let mut cfg = eh_core::AcpAgentConfig {
            preset: "antigravity".into(),
            app_data_dir: app_data_dir.clone(),
            ..Default::default()
        };
        if cfg.app_data_dir.is_none() {
            if let Ok(text) = std::fs::read_to_string("event-horizon.toml") {
                if let Ok(parsed) = toml::from_str::<eh_core::EventHorizonConfig>(&text) {
                    if parsed.acp.app_data_dir.is_some() {
                        cfg.app_data_dir = parsed.acp.app_data_dir;
                    }
                    if !parsed.acp.command.trim().is_empty() {
                        cfg.command = parsed.acp.command;
                    }
                }
            }
        }
        match eh_tier3::acp::resolve_antigravity_login_command(&cfg) {
            Ok((bin, args)) => {
                println!("Running Antigravity ACP login: {bin} {}", args.join(" "));
                let mut cmd = std::process::Command::new(&bin);
                cmd.args(&args);
                eh_tier3::acp::sanitize_antigravity_env(&mut cmd, &cfg.env);
                let status = cmd.status();
                match status {
                    Ok(s) if s.success() => println!("Antigravity ACP login completed."),
                    Ok(s) => {
                        eprintln!("Antigravity login exited with {s}");
                        std::process::exit(s.code().unwrap_or(1));
                    }
                    Err(e) => {
                        eprintln!("Failed launching '{bin}': {e}");
                        std::process::exit(1);
                    }
                }
            }
            Err(e) => {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    let (method, params): (&str, Value) = match &cli.cmd {
        Command::Hello => (methods::HELLO, json!({})),
        Command::Status => (methods::STATUS, json!({})),
        Command::Windows => (methods::LIST_WINDOWS, json!({})),
        Command::InspectDom {
            max,
            timeout_ms,
            delay_ms,
        } => {
            if *delay_ms > 0 {
                tokio::time::sleep(Duration::from_millis(*delay_ms)).await;
            }
            (
                methods::DOM_SNAPSHOT,
                serde_json::to_value(DomSnapshotParams {
                    max_elements: *max,
                    timeout_ms: *timeout_ms,
                })
                .unwrap(),
            )
        }
        Command::Capture {
            window,
            since_hash,
            delay_ms,
        } => {
            if *delay_ms > 0 {
                tokio::time::sleep(Duration::from_millis(*delay_ms)).await;
            }
            let parsed_hash = match since_hash {
                Some(s) => match parse_hash(s) {
                    Ok(h) => Some(h),
                    Err(e) => {
                        eprintln!("Error: {e}");
                        std::process::exit(2);
                    }
                },
                None => None,
            };
            (
                methods::CAPTURE_FRAME,
                serde_json::to_value(CaptureFrameParams {
                    active_window_only: *window,
                    since_hash: parsed_hash,
                    ..Default::default()
                })
                .unwrap(),
            )
        }
        Command::Press {
            element_id,
            snapshot,
            confirm,
            live,
        } => (
            methods::ACTION_EXECUTE,
            serde_json::to_value(ExecuteActionParams {
                action: Action::Press {
                    snapshot_id: *snapshot,
                    element_id: *element_id,
                },
                tier: 0,
                confidence: 1.0,
                confirmed: *confirm,
                allow_live: *live,
                from_agent: false,
            })
            .unwrap(),
        ),
        Command::SetValue {
            element_id,
            text,
            snapshot,
            submit,
            confirm,
            live,
        } => (
            methods::ACTION_EXECUTE,
            serde_json::to_value(ExecuteActionParams {
                action: Action::SetValue {
                    snapshot_id: *snapshot,
                    element_id: *element_id,
                    text: text.clone(),
                    submit: *submit,
                },
                tier: 0,
                confidence: 1.0,
                confirmed: *confirm,
                allow_live: *live,
                from_agent: false,
            })
            .unwrap(),
        ),
        Command::Click {
            x,
            y,
            button,
            count,
            confirm,
            live,
        } => (
            methods::ACTION_EXECUTE,
            serde_json::to_value(ExecuteActionParams {
                action: Action::PointerClick {
                    x: *x,
                    y: *y,
                    button: (*button).into(),
                    count: *count,
                },
                tier: 0,
                confidence: 1.0,
                confirmed: *confirm,
                allow_live: *live,
                from_agent: false,
            })
            .unwrap(),
        ),
        Command::MoveRel { dx, dy, live } => (
            methods::ACTION_EXECUTE,
            serde_json::to_value(ExecuteActionParams {
                action: Action::PointerMoveRel { dx: *dx, dy: *dy },
                tier: 0,
                confidence: 1.0,
                confirmed: false,
                allow_live: *live,
                from_agent: false,
            })
            .unwrap(),
        ),
        Command::Scroll {
            dy,
            dx,
            unit,
            live,
        } => (
            methods::ACTION_EXECUTE,
            serde_json::to_value(ExecuteActionParams {
                action: Action::Scroll {
                    dx: *dx,
                    dy: *dy,
                    unit: (*unit).into(),
                    at: None,
                    modifiers: vec![],
                },
                tier: 0,
                confidence: 1.0,
                confirmed: false,
                allow_live: *live,
                from_agent: false,
            })
            .unwrap(),
        ),
        Command::Chord {
            keys,
            confirm,
            live,
        } => (
            methods::ACTION_EXECUTE,
            serde_json::to_value(ExecuteActionParams {
                action: Action::KeyChord { keys: keys.clone() },
                tier: 0,
                confidence: 1.0,
                confirmed: *confirm,
                allow_live: *live,
                from_agent: false,
            })
            .unwrap(),
        ),
        Command::Type {
            text,
            confirm,
            live,
        } => (
            methods::ACTION_EXECUTE,
            serde_json::to_value(ExecuteActionParams {
                action: Action::TypeText { text: text.clone() },
                tier: 0,
                confidence: 1.0,
                confirmed: *confirm,
                allow_live: *live,
                from_agent: false,
            })
            .unwrap(),
        ),
        Command::DryRun { state } => {
            let dry_run = parse_on_off(state);
            (
                methods::MODE_SET_DRY_RUN,
                serde_json::to_value(SetDryRunParams { dry_run }).unwrap(),
            )
        }
        Command::Abort { reason } => (methods::SESSION_ABORT, json!({ "reason": reason })),
        Command::Stats => (methods::STATS, json!({})),
        Command::Overlay { action } => match action {
            OverlayCmd::On => (
                methods::OVERLAY_CONFIG,
                serde_json::to_value(OverlayConfigParams {
                    enabled: Some(true),
                    ..Default::default()
                })
                .unwrap(),
            ),
            OverlayCmd::Off => (
                methods::OVERLAY_CONFIG,
                serde_json::to_value(OverlayConfigParams {
                    enabled: Some(false),
                    ..Default::default()
                })
                .unwrap(),
            ),
            OverlayCmd::Clear => (methods::OVERLAY_CLEAR, json!({})),
            OverlayCmd::Status => (methods::OVERLAY_STATUS, json!({})),
            OverlayCmd::Demo => (methods::OVERLAY_DEMO, json!({})),
            OverlayCmd::Badges { state } => (
                methods::OVERLAY_CONFIG,
                serde_json::to_value(OverlayConfigParams {
                    show_badges: Some(parse_on_off(state)),
                    ..Default::default()
                })
                .unwrap(),
            ),
            OverlayCmd::Tiles { state } => (
                methods::OVERLAY_CONFIG,
                serde_json::to_value(OverlayConfigParams {
                    show_dirty_tiles: Some(parse_on_off(state)),
                    ..Default::default()
                })
                .unwrap(),
            ),
            OverlayCmd::Scale { factor } => (
                methods::OVERLAY_CONFIG,
                serde_json::to_value(OverlayConfigParams {
                    badge_scale: Some(*factor),
                    ..Default::default()
                })
                .unwrap(),
            ),
        },
        Command::WatchHud { .. } => unreachable!(),
        Command::Voice { action } => match action {
            VoiceCmd::Status => (methods::VOICE_STATUS, json!({})),
            VoiceCmd::Devices => unreachable!(),
            VoiceCmd::Say {
                text,
                delay_ms,
                no_exec,
                confirm,
                live,
            } => {
                if *delay_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(*delay_ms)).await;
                }
                (
                    methods::VOICE_ROUTE_TEXT,
                    serde_json::to_value(VoiceRouteTextParams {
                        text: text.clone(),
                        refresh_dom: true,
                        execute: !*no_exec,
                        confirmed: *confirm,
                        allow_live: *live,
                    })
                    .unwrap(),
                )
            }
            VoiceCmd::Start { device, live } => (
                methods::VOICE_START,
                serde_json::to_value(VoiceStartParams {
                    device: device.clone(),
                    allow_live: *live,
                })
                .unwrap(),
            ),
            VoiceCmd::Stop => (methods::VOICE_STOP, json!({})),
            VoiceCmd::Enroll {
                command,
                ms,
                device,
            } => {
                eprintln!("Recording '{command}' for {ms} ms — speak now...");
                (
                    methods::VOICE_ENROLL,
                    serde_json::to_value(VoiceEnrollParams {
                        command: command.clone(),
                        duration_ms: *ms,
                        device: device.clone(),
                    })
                    .unwrap(),
                )
            }
        },
        Command::Jepa { action } => match action {
            JepaCmd::Status => (methods::JEPA_STATUS, json!({})),
            JepaCmd::Inspect {
                window,
                depth,
                cold,
                delay_ms,
            } => {
                if *delay_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(*delay_ms)).await;
                }
                (
                    methods::JEPA_INSPECT,
                    serde_json::to_value(JepaInspectParams {
                        active_window_only: *window,
                        exit_depth: *depth,
                        cold_reset: *cold,
                    })
                    .unwrap(),
                )
            }
            JepaCmd::Depth { layers } => (
                methods::JEPA_SET_DEPTH,
                serde_json::to_value(JepaSetDepthParams {
                    exit_depth: *layers,
                })
                .unwrap(),
            ),
        },
        Command::Tier2 { action } => match action {
            Tier2Cmd::Status => (methods::TIER2_STATUS, json!({})),
            Tier2Cmd::Start => {
                eprintln!("Starting Tier 2 local LLM sidecar (cold GPU load may take 10-45 s)...");
                (methods::TIER2_START, json!({}))
            }
            Tier2Cmd::Unload => (methods::TIER2_UNLOAD, json!({})),
            Tier2Cmd::Plan {
                prompt,
                vision,
                delay_ms,
                execute,
                confirm,
                live,
            } => {
                if *delay_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(*delay_ms)).await;
                }
                (
                    methods::TIER2_PLAN,
                    serde_json::to_value(Tier2PlanParams {
                        prompt: prompt.clone(),
                        vision_mode: vision.map(Into::into),
                        execute: *execute,
                        confirmed: *confirm,
                        allow_live: *live,
                    })
                    .unwrap(),
                )
            }
        },
        Command::Guide { action } => match action {
            GuideCmd::Start {
                prompt,
                max_steps,
                vision,
                delay_ms,
                live,
            } => {
                if *delay_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(*delay_ms)).await;
                }
                (
                    methods::SESSION_START,
                    serde_json::to_value(SessionStartParams {
                        mode: ControlMode::Guided,
                        prompt: prompt.clone(),
                        max_steps: *max_steps,
                        vision_mode: vision.map(Into::into),
                        allow_live: *live,
                    })
                    .unwrap(),
                )
            }
            GuideCmd::Steer { text, live } => (
                methods::SESSION_STEER,
                serde_json::to_value(SessionSteerParams {
                    text: text.clone(),
                    allow_live: *live,
                })
                .unwrap(),
            ),
            GuideCmd::Status => (methods::SESSION_STATUS, json!({})),
            GuideCmd::Pause => (methods::SESSION_PAUSE, json!({})),
            GuideCmd::Resume => (methods::SESSION_RESUME, json!({})),
            GuideCmd::Approve { live } => (
                methods::SESSION_ANSWER,
                serde_json::to_value(SessionAnswerParams {
                    approve: true,
                    answer: None,
                    allow_live: *live,
                })
                .unwrap(),
            ),
            GuideCmd::Deny => (
                methods::SESSION_ANSWER,
                serde_json::to_value(SessionAnswerParams {
                    approve: false,
                    answer: None,
                    allow_live: false,
                })
                .unwrap(),
            ),
            GuideCmd::Answer { text } => (
                methods::SESSION_ANSWER,
                serde_json::to_value(SessionAnswerParams {
                    approve: true,
                    answer: Some(text.clone()),
                    allow_live: false,
                })
                .unwrap(),
            ),
        },
        Command::Auto { action } => match action {
            AutoCmd::Run { .. } => unreachable!(),
            AutoCmd::Start {
                prompt,
                max_steps,
                vision,
                escalation,
                skip_qa,
                live,
                delay_ms,
            } => {
                if *delay_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(*delay_ms)).await;
                }
                (
                    methods::AUTO_START,
                    serde_json::to_value(AutoStartParams {
                        prompt: prompt.clone(),
                        max_steps: *max_steps,
                        vision_mode: vision.map(Into::into),
                        escalation_policy: escalation.map(Into::into),
                        allow_live: *live,
                        skip_qa: *skip_qa,
                    })
                    .unwrap(),
                )
            }
            AutoCmd::Answer { kv, freeform } => {
                let mut answers = BTreeMap::new();
                for pair in kv {
                    if let Some((k, v)) = pair.split_once('=') {
                        answers.insert(k.trim().to_string(), v.trim().to_string());
                    }
                }
                (
                    methods::AUTO_ANSWER,
                    serde_json::to_value(AutoAnswerParams {
                        answers,
                        freeform: freeform.clone(),
                    })
                    .unwrap(),
                )
            }
            AutoCmd::Approve {
                preapprove,
                max_steps,
                allowed_apps,
                escalation,
                live,
                delay_ms,
            } => {
                if *delay_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(*delay_ms)).await;
                }
                (
                    methods::AUTO_APPROVE,
                    serde_json::to_value(AutoApproveParams {
                        preapproved_risk: preapprove.map(Into::into),
                        max_steps: *max_steps,
                        allowed_apps: if allowed_apps.is_empty() {
                            None
                        } else {
                            Some(allowed_apps.clone())
                        },
                        escalation_policy: escalation.map(Into::into),
                        allow_live: *live,
                    })
                    .unwrap(),
                )
            }
            AutoCmd::Status => (methods::AUTO_STATUS, json!({})),
        },
        Command::Tier3 { action } => match action {
            Tier3Cmd::Status => (methods::TIER3_STATUS, json!({})),
            Tier3Cmd::Plan {
                prompt,
                vision,
                delay_ms,
                execute,
                confirm,
                live,
            } => {
                if *delay_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(*delay_ms)).await;
                }
                (
                    methods::TIER3_PLAN,
                    serde_json::to_value(Tier3PlanParams {
                        prompt: prompt.clone(),
                        vision_mode: vision.map(Into::into),
                        execute: *execute,
                        confirmed: *confirm,
                        allow_live: *live,
                    })
                    .unwrap(),
                )
            }
        },
        Command::Mcp { action } => match action {
            McpCmd::Servers => (methods::MCP_SERVERS, json!({})),
            McpCmd::Tools => (methods::MCP_TOOLS, json!({})),
            McpCmd::Call {
                server,
                tool,
                args,
                confirm,
                live,
            } => {
                let parsed_args: Value = match serde_json::from_str(args) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("Invalid --args JSON: {e}");
                        std::process::exit(2);
                    }
                };
                (
                    methods::MCP_CALL,
                    serde_json::to_value(McpCallParams {
                        server: server.clone(),
                        tool: tool.clone(),
                        arguments: parsed_args,
                        confirmed: *confirm,
                        allow_live: *live,
                    })
                    .unwrap(),
                )
            }
        },
        Command::Acp { action } => match action {
            AcpCmd::Status => (methods::ACP_STATUS, json!({})),
            AcpCmd::Prompt {
                prompt,
                resume,
                wait,
            } => (
                methods::ACP_PROMPT,
                serde_json::to_value(AcpPromptParams {
                    prompt: prompt.clone(),
                    resume_session_id: resume.clone(),
                    wait: *wait,
                })
                .unwrap(),
            ),
            AcpCmd::SetModel {
                model,
                thought_level,
            } => (
                methods::ACP_SET_MODEL,
                serde_json::to_value(AcpSetModelParams {
                    model: model.clone(),
                    thought_level: thought_level.clone(),
                })
                .unwrap(),
            ),
            AcpCmd::Login { .. } => unreachable!(),
            AcpCmd::Approve { option } => (
                methods::ACP_PERMISSION,
                serde_json::to_value(AcpPermissionParams {
                    approve: true,
                    option_id: option.clone(),
                })
                .unwrap(),
            ),
            AcpCmd::Deny => (
                methods::ACP_PERMISSION,
                serde_json::to_value(AcpPermissionParams {
                    approve: false,
                    option_id: None,
                })
                .unwrap(),
            ),
        },
    };

    let result = match rpc_call(&pipe_name, method, params).await {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Error: {e}");
            std::process::exit(1);
        }
    };

    if cli.json {
        println!("{}", serde_json::to_string_pretty(&result).unwrap());
        return;
    }

    match &cli.cmd {
        Command::Hello => {
            if let Ok(h) = serde_json::from_value::<HelloResponse>(result.clone()) {
                println!(
                    "Event Horizon Daemon v{} (proto {})",
                    h.daemon_version, h.protocol_version
                );
                println!("  Pipe:       {}", h.pipe_name);
                println!("  Platform:   {}", h.capabilities.platform);
                println!("  Dry-Run:    {}", h.dry_run);
                println!(
                    "  Caps:       uia_dom={} capture={} inject={} kill_switch={} per_mon_dpi={} elevated={}",
                    h.capabilities.uia_dom,
                    h.capabilities.screen_capture,
                    h.capabilities.input_injection,
                    h.capabilities.global_kill_switch,
                    h.capabilities.per_monitor_dpi,
                    h.capabilities.elevated_process
                );
                for note in h.capabilities.notes {
                    println!("  Note:       {note}");
                }
            } else {
                println!("{}", serde_json::to_string_pretty(&result).unwrap());
            }
        }

        Command::Status => {
            if let Ok(s) = serde_json::from_value::<StatusResponse>(result.clone()) {
                println!("Event Horizon Status");
                println!("  Phase:          {:?}", s.phase);
                println!("  Dry-Run:        {}", s.dry_run);
                println!("  Abort Epoch:    {}", s.abort_epoch);
                println!("  Intent Epoch:   {}", s.intent_epoch);
                println!("  State Seq:      {}", s.state_seq);
                println!("  Last Snapshot:  {:?}", s.last_snapshot_id);
                println!("  Traces Logged:  {}", s.actions_recorded);
                if let Some(w) = s.active_window {
                    println!(
                        "  Active Window:  [{}] '{}' ({}x{} at {},{}) pid={} elevated={}",
                        w.app, w.title, w.bounds.w, w.bounds.h, w.bounds.x, w.bounds.y, w.pid, w.is_elevated
                    );
                } else {
                    println!("  Active Window:  <none>");
                }
            } else {
                println!("{}", serde_json::to_string_pretty(&result).unwrap());
            }
        }

        Command::Windows => {
            if let Ok(wins) = serde_json::from_value::<Vec<eh_core::WindowInfo>>(result.clone()) {
                if wins.is_empty() {
                    println!("No open desktop windows reported.");
                } else {
                    println!("Open Desktop Windows ({}):", wins.len());
                    for w in wins {
                        println!(
                            "  [{}] '{}' ({}x{} at {},{}) pid={} id={}",
                            w.app,
                            truncate_str(&w.title, 48),
                            w.bounds.w,
                            w.bounds.h,
                            w.bounds.x,
                            w.bounds.y,
                            w.pid,
                            w.id
                        );
                    }
                }
            } else {
                println!("{}", serde_json::to_string_pretty(&result).unwrap());
            }
        }

        Command::InspectDom { .. } => {
            if let Ok(snap) = serde_json::from_value::<UiSnapshot>(result.clone()) {
                println!(
                    "Snapshot #{} | [{}] '{}' | {} elements | {:.2} ms | opaque={} truncated={} hash={}",
                    snap.snapshot_id,
                    snap.window.app,
                    truncate_str(&snap.window.title, 48),
                    snap.elements.len(),
                    snap.elapsed_ms,
                    snap.dom_opaque,
                    snap.truncated,
                    snap.hash
                );
                println!("  {:>4}  {:<12}  {:<36}  {:<22}  FLAGS", "ID", "ROLE", "NAME", "BOUNDS");
                for el in &snap.elements {
                    let mut flags = Vec::new();
                    if el.focused {
                        flags.push("FOCUSED");
                    }
                    if !el.enabled {
                        flags.push("DISABLED");
                    }
                    if el.sensitive {
                        flags.push("SENSITIVE");
                    }
                    let bounds = format!("{},{} {}x{}", el.bounds.x, el.bounds.y, el.bounds.w, el.bounds.h);
                    println!(
                        "  #{:<3}  {:<12}  {:<36}  {:<22}  {}",
                        el.id,
                        truncate_str(&el.role, 12),
                        truncate_str(&el.name, 36),
                        bounds,
                        flags.join(",")
                    );
                }
            } else {
                println!("{}", serde_json::to_string_pretty(&result).unwrap());
            }
        }

        Command::Capture { .. } => {
            if let Ok(cap) = serde_json::from_value::<CaptureFrameResponse>(result.clone()) {
                println!(
                    "Capture {}x{} | changed={} | hash=0x{:016x} | dirty={}/{} tiles | {:.2} ms",
                    cap.width,
                    cap.height,
                    cap.changed,
                    cap.frame_hash,
                    cap.dirty_mask.dirty_count,
                    DirtyTileMask::TOTAL_TILES,
                    cap.elapsed_ms
                );
                if cap.changed {
                    if let Some(b) = cap.dirty_mask.dirty_bounds {
                        println!("  Dirty Bounds: ({}, {}) {}x{}", b.x, b.y, b.w, b.h);
                    }
                    println!("  16x9 Dirty Macro-Tiles (SIAN Stage-A aligned):");
                    print_dirty_grid(&cap.dirty_mask);
                }
                if let Some(ref vis) = cap.visual_state {
                    print_jepa_visual("  SIAN T1.5", vis);
                }
            } else {
                println!("{}", serde_json::to_string_pretty(&result).unwrap());
            }
        }

        Command::Press { .. }
        | Command::SetValue { .. }
        | Command::Click { .. }
        | Command::MoveRel { .. }
        | Command::Scroll { .. }
        | Command::Chord { .. }
        | Command::Type { .. } => {
            if let Ok(res) = serde_json::from_value::<ExecuteActionResponse>(result.clone()) {
                println!("{}", res.summary);
                println!(
                    "  executed={} dry_run={} risk={:?} awaiting_confirm={} stale_retried={} elapsed={:.2} ms",
                    res.executed,
                    res.dry_run,
                    res.risk,
                    res.awaiting_confirm,
                    res.stale_retried,
                    res.elapsed_ms
                );
            } else {
                println!("{}", serde_json::to_string_pretty(&result).unwrap());
            }
        }

        Command::DryRun { .. } => {
            println!(
                "Daemon dry-run mode: {}",
                result.get("dryRun").and_then(|v| v.as_bool()).unwrap_or(true)
            );
        }

        Command::Abort { .. } => {
            println!(
                "GLOBAL ABORT triggered (abort_epoch={}) — all inputs released.",
                result.get("abortEpoch").and_then(|v| v.as_u64()).unwrap_or(0)
            );
        }

        Command::Stats => {
            if let Ok(st) = serde_json::from_value::<TelemetryStats>(result.clone()) {
                println!(
                    "Feel Telemetry ({} actions: ok={} dry_run={} confirm={} stale_retry={} aborted={} err={})",
                    st.total_actions,
                    st.ok_count,
                    st.dry_run_count,
                    st.awaiting_confirm_count,
                    st.stale_retry_count,
                    st.aborted_count,
                    st.error_count
                );
                println!(
                    "  Total:  n={:<3} p50={:>6.2}ms  p95={:>6.2}ms  p99={:>6.2}ms  max={:>6.2}ms",
                    st.total_latency.count,
                    st.total_latency.p50_ms,
                    st.total_latency.p95_ms,
                    st.total_latency.p99_ms,
                    st.total_latency.max_ms
                );
                println!(
                    "  Verify: n={:<3} p50={:>6.2}ms  p95={:>6.2}ms  p99={:>6.2}ms  max={:>6.2}ms",
                    st.verify_latency.count,
                    st.verify_latency.p50_ms,
                    st.verify_latency.p95_ms,
                    st.verify_latency.p99_ms,
                    st.verify_latency.max_ms
                );
                println!(
                    "  Inject: n={:<3} p50={:>6.2}ms  p95={:>6.2}ms  p99={:>6.2}ms  max={:>6.2}ms",
                    st.inject_latency.count,
                    st.inject_latency.p50_ms,
                    st.inject_latency.p95_ms,
                    st.inject_latency.p99_ms,
                    st.inject_latency.max_ms
                );
            } else {
                println!("{}", serde_json::to_string_pretty(&result).unwrap());
            }
        }

        Command::Overlay { .. } => {
            if let Ok(ov) = serde_json::from_value::<OverlayStatusResponse>(result.clone()) {
                println!(
                    "HUD Overlay ({}) | enabled={} visible={} capture_excluded={}",
                    ov.backend, ov.enabled, ov.visible, ov.excluded_from_capture
                );
                println!(
                    "  badges={} (show={}) | highlight={} | dirty_tiles={} (show={})",
                    ov.badge_count,
                    ov.show_badges,
                    ov.has_highlight,
                    ov.has_dirty_tiles,
                    ov.show_dirty_tiles
                );
            } else {
                println!("{}", serde_json::to_string_pretty(&result).unwrap());
            }
        }

        Command::WatchHud { .. } => {}

        Command::Voice { action } => match action {
            VoiceCmd::Status | VoiceCmd::Start { .. } | VoiceCmd::Stop => {
                if let Ok(st) = serde_json::from_value::<VoiceStatusResponse>(result.clone()) {
                    println!(
                        "Voice Engine (Cactus) | available={} whistle={} needle={} listening={}",
                        st.cactus_available, st.whistle_loaded, st.needle_loaded, st.listening
                    );
                    if let Some(dev) = st.mic_device {
                        println!("  Mic Device:        {dev}");
                    }
                    println!(
                        "  Bias Terms:        {} | Enrolled T0 Reflexes: {:?}",
                        st.bias_term_count, st.enrolled_reflexes
                    );
                    if let Some(tr) = st.last_transcript {
                        println!(
                            "  Last Utterance:    \"{}\" (Tier {:?}, {:?} ms)",
                            tr, st.last_tier, st.last_route_ms
                        );
                    }
                    if let Some(err) = st.error {
                        println!("  Note:              {err}");
                    }
                } else {
                    println!("{}", serde_json::to_string_pretty(&result).unwrap());
                }
            }
            VoiceCmd::Say { .. } => {
                if let Ok(r) = serde_json::from_value::<VoiceRouteResponse>(result.clone()) {
                    println!(
                        "[Tier {} | {} | conf={:.2} | {:.1} ms | escalated={}] \"{}\"",
                        r.tier, r.engine, r.confidence, r.route_ms, r.escalated, r.transcript
                    );
                    println!("  Rationale: {}", r.rationale);
                    for ex in &r.executions {
                        println!(
                            "  -> {} (executed={} dry_run={} risk={:?} {:.2}ms)",
                            ex.summary, ex.executed, ex.dry_run, ex.risk, ex.elapsed_ms
                        );
                    }
                } else {
                    println!("{}", serde_json::to_string_pretty(&result).unwrap());
                }
            }
            VoiceCmd::Enroll { .. } => {
                if let Ok(e) = serde_json::from_value::<VoiceEnrollResponse>(result.clone()) {
                    println!(
                        "Enrolled Tier 0 speech-embedding reflex '{}' ({} x 80ms frames, total templates={}).",
                        e.command, e.frame_count, e.total_enrolled
                    );
                } else {
                    println!("{}", serde_json::to_string_pretty(&result).unwrap());
                }
            }
            VoiceCmd::Devices => {}
        },

        Command::Jepa { action } => match action {
            JepaCmd::Status | JepaCmd::Depth { .. } => {
                if let Ok(st) = serde_json::from_value::<JepaStatusResponse>(result.clone()) {
                    println!(
                        "Tier 1.5 SIAN Perception ({}) | enabled={} loaded={} quant={} ({:.2} MB, 0 MB VRAM)",
                        st.variant,
                        st.enabled,
                        st.loaded,
                        st.quant,
                        st.file_bytes as f64 / (1024.0 * 1024.0)
                    );
                    println!("  Model:     {}", st.model_path);
                    println!(
                        "  Matryoshka: L{} (available {:?}) | threads={} | cache_populated={} | frames={}",
                        st.exit_depth, st.available_depths, st.threads, st.cache_populated, st.frames_encoded
                    );
                    println!(
                        "  Heads:     H1={} H2(P_dyn)={} H3={} | auto_pause_on_blocker={}",
                        st.heads_h1_loaded, st.heads_h2_loaded, st.heads_h3_loaded, st.auto_pause_on_blocker
                    );
                    if let Some(ref vis) = st.last_visual_state {
                        print_jepa_visual("  Last State", vis);
                    }
                    if let Some(ref err) = st.error {
                        println!("  Error:     {err}");
                    }
                } else {
                    println!("{}", serde_json::to_string_pretty(&result).unwrap());
                }
            }
            JepaCmd::Inspect { .. } => {
                if let Ok(ins) = serde_json::from_value::<JepaInspectResponse>(result.clone()) {
                    println!(
                        "SIAN Inspect {}x{} | capture={:.2} ms | dirty={}/{} tiles | hash=0x{:016x}",
                        ins.width,
                        ins.height,
                        ins.capture_ms,
                        ins.dirty_mask.dirty_count,
                        DirtyTileMask::TOTAL_TILES,
                        ins.frame_hash
                    );
                    print_jepa_visual("  Result", &ins.visual_state);
                    if !ins.visual_state.flag_scores.is_empty() {
                        let top: Vec<String> = ins
                            .visual_state
                            .flag_scores
                            .iter()
                            .take(5)
                            .map(|f| format!("{}={:.2}", f.name, f.prob))
                            .collect();
                        println!("  Top Flags: {}", top.join("  "));
                    }
                } else {
                    println!("{}", serde_json::to_string_pretty(&result).unwrap());
                }
            }
        },

        Command::Tier2 { action } => match action {
            Tier2Cmd::Status | Tier2Cmd::Start | Tier2Cmd::Unload => {
                if let Ok(st) = serde_json::from_value::<Tier2StatusResponse>(result.clone()) {
                    println!(
                        "Tier 2 Local LLM ({}) | enabled={} running={} endpoint={}",
                        st.backend, st.enabled, st.running, st.endpoint
                    );
                    println!(
                        "  Model:     {} [quant={}] | n_ctx={} | kv_q4={}",
                        st.model_name.as_deref().unwrap_or("<not found>"),
                        st.quant_format,
                        st.n_ctx,
                        st.kv_q4
                    );
                    println!(
                        "  Caps:      ptq1={} mtp_supported={} mtp_enabled={} vision={} (on_gpu={})",
                        st.supports_ptq1,
                        st.supports_mtp,
                        st.mtp_enabled,
                        st.vision_enabled,
                        st.vision_on_gpu
                    );
                    if let (Some(gpu), Some(tot), Some(free)) =
                        (st.gpu_name, st.vram_total_mb, st.vram_free_mb)
                    {
                        println!(
                            "  GPU VRAM:  {} | {} MB free / {} MB total ({} MB used)",
                            gpu,
                            free,
                            tot,
                            tot.saturating_sub(free)
                        );
                    }
                    if st.last_decode_tok_s.is_some() || st.last_prefill_tok_s.is_some() {
                        println!(
                            "  Speed:     prefill={:.1} tok/s | decode={:.1} tok/s",
                            st.last_prefill_tok_s.unwrap_or(0.0),
                            st.last_decode_tok_s.unwrap_or(0.0)
                        );
                    }
                    for w in &st.warnings {
                        println!("  Warning:   {w}");
                    }
                    if let Some(err) = st.error {
                        println!("  Error:     {err}");
                    }
                } else {
                    println!("{}", serde_json::to_string_pretty(&result).unwrap());
                }
            }
            Tier2Cmd::Plan { .. } => {
                if let Ok(p) = serde_json::from_value::<Tier2PlanResponse>(result.clone()) {
                    let vtag = if p.used_vision {
                        format!("vision={}", p.vision_style.as_deref().unwrap_or("yes"))
                    } else {
                        "dom-only".into()
                    };
                    println!(
                        "[Tier 2 | {} | conf={:.2} | {:.1} ms | {}]",
                        p.decision, p.confidence, p.elapsed_ms, vtag
                    );
                    if p.decode_tok_s.is_some() || p.prefill_tok_s.is_some() {
                        println!(
                            "  Timings:   prefill={:.1} tok/s ({:?} tok) | decode={:.1} tok/s ({:?} tok)",
                            p.prefill_tok_s.unwrap_or(0.0),
                            p.prompt_tokens,
                            p.decode_tok_s.unwrap_or(0.0),
                            p.completion_tokens
                        );
                    }
                    println!("  Rationale: {}", p.rationale);
                    for (i, a) in p.actions.iter().enumerate() {
                        println!("  Plan[{}]:   {}", i + 1, serde_json::to_string(a).unwrap_or_default());
                    }
                    for ex in &p.executions {
                        println!(
                            "  -> {} (executed={} dry_run={} risk={:?} {:.2}ms)",
                            ex.summary, ex.executed, ex.dry_run, ex.risk, ex.elapsed_ms
                        );
                    }
                } else {
                    println!("{}", serde_json::to_string_pretty(&result).unwrap());
                }
            }
        },

        Command::Guide { action } => match action {
            GuideCmd::Steer { .. } => {
                if let Ok(sr) = serde_json::from_value::<SessionSteerResponse>(result.clone()) {
                    println!(
                        "[Steer {:?} | accepted={} | epoch={} | cancelled_inflight={} | phase={:?}]",
                        sr.kind, sr.accepted, sr.intent_epoch, sr.cancelled_inflight, sr.phase
                    );
                    println!("  {}", sr.message);
                    for ex in &sr.executions {
                        println!(
                            "  -> {} (executed={} dry_run={} risk={:?} {:.2}ms)",
                            ex.summary, ex.executed, ex.dry_run, ex.risk, ex.elapsed_ms
                        );
                    }
                } else {
                    println!("{}", serde_json::to_string_pretty(&result).unwrap());
                }
            }
            GuideCmd::Approve { .. } | GuideCmd::Deny | GuideCmd::Answer { .. } => {
                if let Some(s_val) = result.get("session") {
                    if let Ok(st) = serde_json::from_value::<SessionStatusResponse>(s_val.clone()) {
                        print_session_status(&st);
                    }
                }
                if let Some(ex_val) = result.get("executions") {
                    if let Ok(execs) = serde_json::from_value::<Vec<ExecuteActionResponse>>(ex_val.clone()) {
                        for ex in execs {
                            println!("  -> {}", ex.summary);
                        }
                    }
                }
            }
            GuideCmd::Start { .. } | GuideCmd::Status | GuideCmd::Pause | GuideCmd::Resume => {
                if let Ok(st) = serde_json::from_value::<SessionStatusResponse>(result.clone()) {
                    print_session_status(&st);
                } else {
                    println!("{}", serde_json::to_string_pretty(&result).unwrap());
                }
            }
        },

        Command::Auto { action } => match action {
            AutoCmd::Run { .. } => {}
            AutoCmd::Approve { .. } => {
                if let Some(pf_val) = result.get("preflight") {
                    if let Ok(pf) = serde_json::from_value::<PreflightStatusResponse>(pf_val.clone()) {
                        print_preflight_status(&pf);
                    }
                }
                if let Some(s_val) = result.get("session") {
                    if let Ok(st) = serde_json::from_value::<SessionStatusResponse>(s_val.clone()) {
                        print_session_status(&st);
                    }
                }
            }
            AutoCmd::Start { .. } | AutoCmd::Answer { .. } | AutoCmd::Status => {
                if let Ok(pf) = serde_json::from_value::<PreflightStatusResponse>(result.clone()) {
                    print_preflight_status(&pf);
                } else {
                    println!("{}", serde_json::to_string_pretty(&result).unwrap());
                }
            }
        },

        Command::Tier3 { action } => match action {
            Tier3Cmd::Status => {
                if let Ok(st) = serde_json::from_value::<Tier3StatusResponse>(result.clone()) {
                    println!(
                        "Tier 3 External API ({}) | enabled={} model={} local={}",
                        st.name, st.enabled, st.model, st.is_local_endpoint
                    );
                    println!("  Base URL:    {}", st.base_url);
                    println!(
                        "  Auth:        env={} present={}",
                        st.api_key_env, st.api_key_present
                    );
                    println!(
                        "  Caps:        vision={} json_schema={} | screenshots_permitted={} (cloud_optin={} provider_optin={})",
                        st.supports_vision,
                        st.supports_json_schema,
                        st.screenshots_permitted,
                        st.allow_cloud_screenshots,
                        st.provider_allow_screenshots
                    );
                } else {
                    println!("{}", serde_json::to_string_pretty(&result).unwrap());
                }
            }
            Tier3Cmd::Plan { .. } => {
                if let Ok(p) = serde_json::from_value::<Tier3PlanResponse>(result.clone()) {
                    println!(
                        "[Tier 3 {} ({}) | {} | conf={:.2} | {:.1} ms | vision={} privacy_blocked={}]",
                        p.provider,
                        p.model,
                        p.decision,
                        p.confidence,
                        p.elapsed_ms,
                        p.used_vision,
                        p.vision_blocked_by_privacy
                    );
                    println!("  Rationale: {}", p.rationale);
                    for (i, a) in p.actions.iter().enumerate() {
                        println!("  Plan[{}]:   {}", i + 1, serde_json::to_string(a).unwrap_or_default());
                    }
                    for ex in &p.executions {
                        println!(
                            "  -> {} (executed={} dry_run={} risk={:?} {:.2}ms)",
                            ex.summary, ex.executed, ex.dry_run, ex.risk, ex.elapsed_ms
                        );
                    }
                } else {
                    println!("{}", serde_json::to_string_pretty(&result).unwrap());
                }
            }
        },

        Command::Mcp { action } => match action {
            McpCmd::Servers => {
                if let Ok(list) = serde_json::from_value::<Vec<McpServerStatusItem>>(result.clone()) {
                    if list.is_empty() {
                        println!("No external MCP servers configured (add [[mcp_servers]] in event-horizon.toml).");
                    } else {
                        for s in list {
                            println!(
                                "MCP '{}' [{}] | enabled={} connected={} tools={} default_risk={:?}{}",
                                s.name,
                                s.transport,
                                s.enabled,
                                s.connected,
                                s.tool_count,
                                s.default_risk,
                                s.error.map(|e| format!(" err={e}")).unwrap_or_default()
                            );
                        }
                    }
                } else {
                    println!("{}", serde_json::to_string_pretty(&result).unwrap());
                }
            }
            McpCmd::Tools => {
                if let Ok(tools) = serde_json::from_value::<Vec<McpToolDescriptor>>(result.clone()) {
                    if tools.is_empty() {
                        println!("No external MCP tools discovered.");
                    } else {
                        for t in tools {
                            println!(
                                "  {}.{} [{:?}] — {}",
                                t.server,
                                t.name,
                                t.risk,
                                truncate_str(&t.description, 64)
                            );
                        }
                    }
                } else {
                    println!("{}", serde_json::to_string_pretty(&result).unwrap());
                }
            }
            McpCmd::Call { .. } => {
                if let Ok(r) = serde_json::from_value::<McpCallResponse>(result.clone()) {
                    println!(
                        "MCP {}.{} | risk={:?} executed={} dry_run={} awaiting_confirm={} is_error={} ({:.1} ms)",
                        r.server, r.tool, r.risk, r.executed, r.dry_run, r.awaiting_confirm, r.is_error, r.elapsed_ms
                    );
                    println!("  {}", r.output);
                } else {
                    println!("{}", serde_json::to_string_pretty(&result).unwrap());
                }
            }
        },

        Command::Acp { action } => match action {
            AcpCmd::Status | AcpCmd::SetModel { .. } => {
                if let Ok(st) = serde_json::from_value::<AcpStatusResponse>(result.clone()) {
                    print_acp_status(&st);
                } else {
                    println!("{}", serde_json::to_string_pretty(&result).unwrap());
                }
            }
            AcpCmd::Login { .. } => unreachable!(),
            AcpCmd::Prompt { .. } | AcpCmd::Approve { .. } | AcpCmd::Deny => {
                if let Some(msg) = result.get("message").and_then(|v| v.as_str()) {
                    println!("{msg}");
                }
                if let Some(sum) = result.get("summary").and_then(|v| v.as_str()) {
                    println!("ACP Result: {sum}");
                }
                if let Some(st_val) = result.get("status") {
                    if let Ok(st) = serde_json::from_value::<AcpStatusResponse>(st_val.clone()) {
                        print_acp_status(&st);
                    }
                } else if result.get("summary").is_none() && result.get("message").is_none() {
                    println!("{}", serde_json::to_string_pretty(&result).unwrap());
                }
            }
        },
    }
}

fn print_jepa_visual(prefix: &str, vis: &JepaVisualSummary) {
    let cache_str = if vis.cache_hit { "cache-hit" } else { "cold" };
    println!(
        "{prefix}: {} | L{} ({:.2} ms, {}/144 tiles, {}) | app={} ({:.0}%)",
        vis.needle_tag,
        vis.exit_depth,
        vis.elapsed_ms,
        vis.dirty_tiles_encoded,
        cache_str,
        vis.app_archetype,
        vis.app_confidence * 100.0
    );
    if vis.safety_blocker_detected {
        println!(
            "  SAFETY BLOCKER DETECTED: {:?}",
            vis.blocker_flags
        );
    }
    if let Some(ref v) = vis.last_verify {
        println!(
            "  H2 Verify: {} (conf={:.2})",
            v,
            vis.last_verify_confidence.unwrap_or(0.0)
        );
    }
}

fn print_preflight_status(pf: &PreflightStatusResponse) {
    println!(
        "Flow 1 PreflightQA #{} | active={} phase={:?} round={}/{} ready_to_lock={}",
        pf.session_id, pf.active, pf.phase, pf.round, pf.max_rounds, pf.ready_to_lock
    );
    if !pf.goal.is_empty() {
        println!("  Goal: {}", pf.goal);
    }
    if !pf.questions.is_empty() {
        println!("  Clarifying Questions:");
        for q in &pf.questions {
            println!("    [{}] {}", q.id, q.question);
            for (i, opt) in q.options.iter().enumerate() {
                println!("        {}) {}", i + 1, opt);
            }
        }
    }
    if let Some(ref spec) = pf.locked_spec.as_ref().or(pf.proposed_spec.as_ref()) {
        let tag = if pf.locked_spec.is_some() {
            "LOCKED TaskSpec"
        } else {
            "Proposed TaskSpec (run `eh-cli auto approve` to lock & start)"
        };
        println!("  {tag}:");
        println!(
            "    preapproved_risk={:?} max_steps={} escalation={:?} allow_live={} allowed_apps={:?}",
            spec.preapproved_risk,
            spec.max_steps,
            spec.escalation_policy,
            spec.allow_live,
            spec.allowed_apps
        );
        if !spec.success_criteria.is_empty() {
            println!("    criteria={:?}", spec.success_criteria);
        }
    }
}

fn print_acp_status(st: &AcpStatusResponse) {
    println!(
        "ACP Client ({}, preset={}) | enabled={} connected={} busy={} eh_mcp={} image={}",
        st.name, st.preset, st.enabled, st.connected, st.busy, st.pass_eh_mcp_server, st.supports_image_input
    );
    if !st.command.is_empty() {
        println!("  Command:     {}", st.command);
    }
    if let Some(ref m) = st.current_model {
        let tl = st
            .thought_level
            .as_deref()
            .map(|t| format!(" (thought_level={t})"))
            .unwrap_or_default();
        println!("  Model:       {m}{tl}");
    }
    if st.auth_required {
        println!("  AUTH NEEDED: Run `eh-cli acp login` to sign in.");
    }
    if !st.available_models.is_empty() {
        let names: Vec<String> = st
            .available_models
            .iter()
            .map(|m| format!("{} ({})", m.id, m.name))
            .collect();
        println!("  Models:      {}", names.join(", "));
    }
    if let Some(ref sid) = st.active_session_id {
        println!("  Session:     {sid}");
    }
    if let Some(ref pp) = st.pending_permission {
        println!(
            "  AWAITING CONFIRM [{:?}]: '{}' (run `eh-cli acp approve` or `eh-cli acp deny`)",
            pp.risk, pp.title
        );
    }
    if let Some(ref lr) = st.last_result {
        println!("  Last Result: {lr}");
    }
    if let Some(ref err) = st.error {
        println!("  Error:       {err}");
    }
    if !st.recent_updates.is_empty() {
        println!("  Updates:");
        for u in st.recent_updates.iter().rev().take(6).rev() {
            println!("    - {u}");
        }
    }
}

fn print_session_status(st: &SessionStatusResponse) {
    println!(
        "Guided Session #{} ({:?}) | active={} phase={:?} step={}/{} inflight_t2={}",
        st.session_id, st.mode, st.active, st.phase, st.step_count, st.max_steps, st.inflight_tier2
    );
    if !st.goal.is_empty() {
        println!("  Goal:          {}", st.goal);
    }
    println!(
        "  Epochs:        intent={} state_seq={} | cancelled_decodes={} stale_dropped={}",
        st.intent_epoch, st.state_seq, st.cancelled_decodes, st.stale_dropped
    );
    if !st.constraints.is_empty() {
        println!("  Constraints:   {:?}", st.constraints);
    }
    if let Some(ref lp) = st.last_plan_summary {
        println!("  Last Plan:     {lp}");
    }
    if let Some(ref pq) = st.pending_question {
        println!("  AskUser:       {pq} {:?}", st.pending_options);
    }
    if let Some(ref pc) = st.pending_confirm_summary {
        println!("  Confirm Gate:  {pc}");
    }
    if let Some(ref done) = st.completed_summary {
        println!("  Completed:     {done}");
    }
    if !st.recent_history.is_empty() {
        println!("  History:");
        for h in &st.recent_history {
            println!("    - {h}");
        }
    }
}
