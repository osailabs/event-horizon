//! Pure, OS-independent core domain types for Event Horizon.

pub mod tinyasr;

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Signed physical desktop pixel rectangle `(x, y, w, h)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl Rect {
    pub fn center(self) -> (i32, i32) {
        (self.x + self.w / 2, self.y + self.h / 2)
    }

    pub fn area(self) -> i64 {
        (self.w.max(0) as i64) * (self.h.max(0) as i64)
    }

    pub fn is_valid(self) -> bool {
        self.w > 0 && self.h > 0
    }

    pub fn center_drift_px(self, other: Rect) -> i32 {
        let (ax, ay) = self.center();
        let (bx, by) = other.center();
        (ax - bx).abs().max((ay - by).abs())
    }
}

/// Platform capability flags reported by `OsBackend::capabilities()`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OsCapabilities {
    pub platform: String,
    pub uia_dom: bool,
    pub screen_capture: bool,
    pub input_injection: bool,
    pub global_kill_switch: bool,
    pub per_monitor_dpi: bool,
    pub elevated_process: bool,
    pub notes: Vec<String>,
}

/// Focused or target OS window metadata.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WindowInfo {
    pub id: String,
    pub pid: u32,
    pub app: String,
    pub title: String,
    pub bounds: Rect,
    pub is_elevated: bool,
}

/// Compact semantic accessibility element (`#1..#N`) exposed to routers & CLI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UiElement {
    pub id: u32,
    pub role: String,
    pub name: String,
    pub bounds: Rect,
    pub actions: Vec<String>,
    pub focused: bool,
    pub enabled: bool,
    /// True for password / secret inputs; values are NEVER read or serialized.
    pub sensitive: bool,
}

/// Stable handle used for pre-execution staleness checks right before OS injection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ElementRef {
    pub snapshot_id: u64,
    pub element_id: u32,
    pub runtime_id: String,
    pub expected_role: String,
    pub expected_name: String,
    pub expected_bounds: Rect,
}

/// Compact, token-frugal UI DOM snapshot of a window.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UiSnapshot {
    pub snapshot_id: u64,
    pub window: WindowInfo,
    pub elements: Vec<UiElement>,
    pub truncated: bool,
    /// True when a large focused window yields too few interactive accessibility nodes
    /// (e.g. canvas, game, RDP, VM), signaling Tier 2 vision / SIAN fallback.
    pub dom_opaque: bool,
    pub hash: String,
    pub elapsed_ms: f64,
}

/// Exact 16x9 macro-tile dirty bitmask (`144` bits packed in `[u64; 3]`, matching SIAN 1:1).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirtyTileMask {
    pub bits: [u64; 3],
    pub dirty_count: u32,
    pub total_tiles: u32,
    pub dirty_bounds: Option<Rect>,
}

impl DirtyTileMask {
    pub const GRID_W: usize = 16;
    pub const GRID_H: usize = 9;
    pub const TOTAL_TILES: usize = Self::GRID_W * Self::GRID_H;

    pub fn is_dirty(&self, tile_idx: usize) -> bool {
        if tile_idx >= Self::TOTAL_TILES {
            return false;
        }
        (self.bits[tile_idx / 64] & (1u64 << (tile_idx % 64))) != 0
    }

    pub fn set_dirty(&mut self, tile_idx: usize) {
        if tile_idx < Self::TOTAL_TILES {
            let word = tile_idx / 64;
            let bit = 1u64 << (tile_idx % 64);
            if (self.bits[word] & bit) == 0 {
                self.bits[word] |= bit;
                self.dirty_count += 1;
            }
        }
    }

    pub fn all_dirty(frame_bounds: Rect) -> Self {
        let mut m = Self {
            bits: [u64::MAX, u64::MAX, (1u64 << 16) - 1], // 64 + 64 + 16 = 144 bits
            dirty_count: Self::TOTAL_TILES as u32,
            total_tiles: Self::TOTAL_TILES as u32,
            dirty_bounds: Some(frame_bounds),
        };
        if !frame_bounds.is_valid() {
            m.dirty_bounds = None;
        }
        m
    }
}

/// Pointer mouse buttons.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MouseButton {
    #[default]
    Left,
    Right,
    Middle,
}

/// Scroll units.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScrollUnit {
    Line,
    Pixel,
}

/// Native OS top-level window operations (`eh-os` executes these directly via Win32 / platform APIs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WindowOp {
    Focus,
    Minimize,
    Maximize,
    Restore,
    Close,
}

/// Canonical discriminated action grammar shared across Tiers 0-3, IPC, MCP, and ACP.
/// Note: Shell execution is intentionally excluded from GUI actions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Action {
    // Semantic accessibility element actions (preferred whenever dom_opaque == false)
    Press {
        #[serde(rename = "snapshotId")]
        snapshot_id: u64,
        #[serde(rename = "elementId")]
        element_id: u32,
    },
    SetValue {
        #[serde(rename = "snapshotId")]
        snapshot_id: u64,
        #[serde(rename = "elementId")]
        element_id: u32,
        text: String,
        #[serde(default)]
        submit: bool,
    },

    // Direct / deictic input primitives (Tier 0 nudges & opaque-UI fallback)
    PointerClick {
        x: i32,
        y: i32,
        #[serde(default)]
        button: MouseButton,
        #[serde(default = "default_click_count")]
        count: u8,
    },
    PointerMove {
        x: i32,
        y: i32,
    },
    PointerMoveRel {
        dx: i32,
        dy: i32,
    },
    PointerDrag {
        #[serde(rename = "fromX")]
        from_x: i32,
        #[serde(rename = "fromY")]
        from_y: i32,
        #[serde(rename = "toX")]
        to_x: i32,
        #[serde(rename = "toY")]
        to_y: i32,
        #[serde(default)]
        button: MouseButton,
        #[serde(rename = "durationMs", default = "default_drag_ms")]
        duration_ms: u32,
    },
    Scroll {
        #[serde(default)]
        dx: i32,
        dy: i32,
        #[serde(default = "default_scroll_unit")]
        unit: ScrollUnit,
        #[serde(default)]
        at: Option<(i32, i32)>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        modifiers: Vec<String>,
    },
    KeyChord {
        keys: Vec<String>,
    },
    KeyHold {
        keys: Vec<String>,
        #[serde(rename = "holdMs", default = "default_hold_ms")]
        hold_ms: u32,
    },
    TypeText {
        text: String,
    },
    FocusWindow {
        #[serde(rename = "windowId")]
        window_id: String,
    },
    /// Native OS window control targeting either the active window (`target: None`)
    /// or a matching open top-level window by app/title query (`target: Some("explorer")`).
    WindowControl {
        op: WindowOp,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target: Option<String>,
    },
    /// Native OS installed-app launcher (StartApps / ShellExecuteW / Start Menu shortcuts).
    LaunchApp {
        query: String,
    },
    Wait {
        ms: u32,
    },

    // Meta / control flow actions (never hit OsBackend)
    Escalate {
        #[serde(rename = "targetTier")]
        target_tier: u8,
        reason: String,
        #[serde(default)]
        candidates: Vec<u32>,
    },
    AskUser {
        question: String,
        #[serde(default)]
        options: Vec<String>,
    },
    Complete {
        summary: String,
    },
}

fn default_click_count() -> u8 {
    1
}

fn default_drag_ms() -> u32 {
    240
}

fn default_hold_ms() -> u32 {
    350
}

fn default_scroll_unit() -> ScrollUnit {
    ScrollUnit::Line
}

/// Structured model or CLI decision envelope wrapping a canonical `Action`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ActionDecision {
    pub action: Action,
    pub confidence: f32,
    pub tier: u8,
    pub intent_epoch: u64,
    pub state_seq: u64,
    #[serde(default)]
    pub rationale: Option<String>,
}

/// Risk classification assigned deterministically by `eh-safety` before any OS call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RiskClass {
    ReadOnly,
    Reversible,
    Sensitive,
    Irreversible,
}

/// Unified runtime state machine phases across all three control flows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionPhase {
    #[default]
    Idle,
    PreflightQa,
    Planning,
    Executing,
    Verifying,
    Escalating,
    AwaitingConfirm,
    Steering,
    Paused,
    Aborted,
}

/// Control flow mode for a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlMode {
    Autonomous,
    Guided,
    #[default]
    Voice,
}

/// Vision fallback mode for Tier 2 (Ternary Bonsai 2.5 27B multimodal projector).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionFallbackMode {
    /// Capture & send a screenshot automatically only when `dom_opaque == true` (default).
    #[default]
    Auto,
    /// Always attach a clean screenshot (with `sensitive: true` regions redacted).
    Clean,
    /// Always attach a `#N` Set-of-Mark annotated screenshot (for A/B grounding comparison).
    Som,
    /// Never attach screenshots (DOM-only).
    Off,
}

/// Steering classification for Flow 2 (`Prompt + Live Guide`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SteerKind {
    HardOverride,
    Pause,
    Resume,
    Confirm,
    Cancel,
    DirectCorrection,
    ConstraintUpdate,
}

/// Escalation policy locked inside a Flow 1 `TaskSpec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EscalationPolicy {
    /// Only local Tiers 0–2 (TinyASR, Needle, Ternary Bonsai).
    #[default]
    LocalOnly,
    /// Allow escalating hard/unrecoverable steps to the configured Tier 3 OpenAI-compatible API.
    AllowTier3Api,
    /// Allow escalating complex sub-goals to the configured ACP agent (and Tier 3 API if available).
    AllowAcp,
}

/// One concise clarifying question presented during Flow 1 `PreflightQA` (max 3 rounds).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreflightQuestion {
    pub id: String,
    pub question: String,
    #[serde(default)]
    pub options: Vec<String>,
    #[serde(default = "default_true_core")]
    pub required: bool,
}

fn default_true_core() -> bool {
    true
}

/// One completed or active round in Flow 1 `PreflightQA`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreflightRound {
    pub round: u8,
    pub questions: Vec<PreflightQuestion>,
    #[serde(default)]
    pub answers: BTreeMap<String, String>,
}

/// Locked autonomous execution contract produced after `PreflightQA` approval (Flow 1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TaskSpec {
    pub goal: String,
    #[serde(default)]
    pub success_criteria: Vec<String>,
    /// Empty means any non-excluded application is permitted.
    #[serde(default)]
    pub allowed_apps: Vec<String>,
    /// Actions at or below this risk level run uninterrupted during Flow 1.
    /// Sensitive/password fields and excluded apps are NEVER bypassed.
    pub preapproved_risk: RiskClass,
    pub max_steps: u32,
    pub escalation_policy: EscalationPolicy,
    pub allow_live: bool,
    pub vision_mode: VisionFallbackMode,
    #[serde(default)]
    pub qa_summary: Vec<String>,
    pub locked_at_unix_ms: u64,
}

/// Which planning intelligence drives multi-step & complex requests beyond Tier 0/1 local reflexes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrimaryBrain {
    /// Local Tier 2 backend (llama-server GGUF, SGLang/vLLM/Ollama OpenAI-compat, or managed command).
    #[default]
    Local,
    /// External OpenAI-compatible HTTP/HTTPS Tier 3 API directly as primary planner.
    Tier3Api,
    /// External ACP agent (e.g. Antigravity `agy acp` with Gemini Helium, Claude Code, Codex) directly.
    Acp,
}

/// Engine mode for Tier 2 local / self-hosted intelligence (`[tier2]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tier2Engine {
    /// Auto-detect: uses `OpenAiCompat` if `external_base_url` is set, `ManagedCommand` if
    /// `server_args` is non-empty or `server_bin` is not `llama-server`, else `LlamaServer`.
    #[default]
    Auto,
    /// Managed `llama-server` sidecar for any GGUF model (Ternary Bonsai 2.5, Qwen, Nanbeige GGUF, etc.).
    LlamaServer,
    /// Connect to any OpenAI-compatible inference server (SGLang, vLLM, Ollama, LM Studio, llama-server).
    OpenAiCompat,
    /// Spawn & manage a custom local serving command (e.g. `serve-nanbeige`, `sglang serve`, `vllm serve`).
    ManagedCommand,
}

/// Top-level Event Horizon configuration (`event-horizon.toml`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EventHorizonConfig {
    /// Which intelligence tier acts as primary planner after Tier 0/1 local reflexes.
    pub primary_brain: PrimaryBrain,
    pub safety: SafetyConfig,
    pub os: OsConfig,
    pub feel: FeelConfig,
    pub overlay: OverlayConfig,
    pub voice: VoiceConfig,
    pub jepa: JepaConfig,
    pub tier2: Tier2Config,
    pub privacy: PrivacyConfig,
    pub tier3: Tier3ProviderConfig,
    pub acp: AcpAgentConfig,
    #[serde(default)]
    pub mcp_servers: Vec<McpServerConfig>,
    pub telemetry: TelemetryConfig,
}

impl Default for EventHorizonConfig {
    fn default() -> Self {
        Self {
            primary_brain: PrimaryBrain::Acp,
            safety: SafetyConfig::default(),
            os: OsConfig::default(),
            feel: FeelConfig::default(),
            overlay: OverlayConfig::default(),
            voice: VoiceConfig::default(),
            jepa: JepaConfig::default(),
            tier2: Tier2Config::default(),
            privacy: PrivacyConfig::default(),
            tier3: Tier3ProviderConfig::default(),
            acp: AcpAgentConfig::default(),
            mcp_servers: Vec::new(),
            telemetry: TelemetryConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SafetyConfig {
    /// When true, simulate actions on HUD without emitting OS input events (default: false = live control).
    pub dry_run: bool,
    /// When true, pause for explicit user confirmation on Sensitive/Irreversible actions (default: false = no permission stops).
    pub require_confirmation: bool,
    /// When true, auto-pause Flow 1 runs if focus leaves `TaskSpec.allowed_apps` (default: false = free cross-app piloting).
    pub enforce_allowed_apps: bool,
    pub kill_switch_window_ms: u64,
    pub max_steps_per_task: u32,
    /// Consecutive identical frame+DOM states before auto-pausing (`0` = never auto-pause; inject retry hint instead).
    pub same_state_loop_limit: u32,
    pub staleness_tolerance_px: i32,
    pub excluded_apps: Vec<String>,
}

impl Default for SafetyConfig {
    fn default() -> Self {
        Self {
            dry_run: false,
            require_confirmation: false,
            enforce_allowed_apps: false,
            kill_switch_window_ms: 400,
            max_steps_per_task: 60,
            same_state_loop_limit: 0,
            staleness_tolerance_px: 8,
            excluded_apps: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OsConfig {
    pub dom_timeout_ms: u64,
    pub max_elements: usize,
    pub post_action_settle_ms: u64,
}

impl Default for OsConfig {
    fn default() -> Self {
        Self {
            dom_timeout_ms: 150,
            max_elements: 200,
            post_action_settle_ms: 100,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct FeelConfig {
    pub vad_endpoint_ms: u64,
    pub barge_in_enabled: bool,
    pub t0_embed_threshold: f32,
    pub t1_confidence_threshold: f32,
    pub t2_confidence_threshold: f32,
    pub nudge_step_px: i32,
    pub scroll_step_lines: i32,
    pub feedback_mode: String,
}

impl Default for FeelConfig {
    fn default() -> Self {
        Self {
            vad_endpoint_ms: 750,
            barge_in_enabled: true,
            t0_embed_threshold: 0.84,
            t1_confidence_threshold: 0.78,
            t2_confidence_threshold: 0.65,
            nudge_step_px: 48,
            scroll_step_lines: 3,
            feedback_mode: "hud_minimal".into(),
        }
    }
}

/// Visual timing only. Desktop input and safety checks run at their normal speed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CursorSpeed {
    Deliberate,
    #[default]
    Balanced,
    Swift,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CursorSettings {
    pub speed: CursorSpeed,
    pub size_percent: u16,
    pub show_idle: bool,
    pub trail: bool,
    pub ripples: bool,
    pub reduced_motion: bool,
}

impl Default for CursorSettings {
    fn default() -> Self {
        Self {
            speed: CursorSpeed::Balanced,
            size_percent: 100,
            show_idle: true,
            trail: true,
            ripples: true,
            reduced_motion: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OverlayConfig {
    /// Enable the click-through native HUD overlay.
    pub enabled: bool,
    /// Show #1..#N element badges automatically on every DOM snapshot.
    pub show_badges: bool,
    /// Show 16x9 SIAN dirty-tile rectangles on frame capture.
    pub show_dirty_tiles: bool,
    /// Duration (ms) transient action target highlights remain visible.
    pub highlight_ttl_ms: u64,
    /// Maximum #N badges drawn simultaneously to avoid visual clutter.
    pub max_badges: usize,
    /// Pixel font scale multiplier (1 or 2; default 2 for crisp HiDPI legibility).
    pub badge_scale: u8,
    pub cursor: CursorSettings,
}

impl Default for OverlayConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            show_badges: false,
            show_dirty_tiles: false,
            highlight_ttl_ms: 450,
            max_badges: 80,
            badge_scale: 2,
            cursor: CursorSettings::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct VoiceConfig {
    /// Directory for Telegram TinyASR model packs and Silero VAD.
    pub tinyasr_dir: String,
    /// Directory containing `libcactus.dll`, `whistle.cact`, and `needle3.cact`.
    pub cactus_dir: String,
    /// CPU threads allocated to local voice models (kept modest so desktop stays responsive).
    pub threads: i32,
    /// TinyASR language code. Empty uses the default English model.
    pub language: String,
    /// Max deduplicated UI element labels + proper nouns pushed into TinyASR dynamic keyword biasing.
    pub dynamic_bias_max_terms: usize,
    /// Minimum RMS speech energy threshold for VAD onset (0.005..0.05 typical).
    pub vad_min_rms: f32,
    /// Optional explicit input microphone name substring (None = OS default input device).
    pub input_device: Option<String>,
    /// User-defined proper nouns, app names, or project terms always prioritized in TinyASR biasing.
    #[serde(default)]
    pub custom_vocabulary: Vec<String>,
}

impl Default for VoiceConfig {
    fn default() -> Self {
        Self {
            tinyasr_dir: "models/tinyasr".into(),
            cactus_dir: "models/cactus".into(),
            threads: 4,
            language: "en".into(),
            dynamic_bias_max_terms: 160,
            vad_min_rms: 0.012,
            input_device: None,
            custom_vocabulary: Vec::new(),
        }
    }
}

/// Tier 1.5 SIAN / EH-JEPA local CPU screen perception configuration (`[jepa]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct JepaConfig {
    /// Enable SIAN CPU screen perception (0 MB VRAM, exact 16x9 dirty-tile cache).
    pub enabled: bool,
    /// Path to exported `.sian` binary (encoder + optional `suite.*` H1/H2/H3 heads).
    pub model_path: String,
    /// Matryoshka exit depth (`4`, `8`, or `12` for 12-layer models).
    pub exit_depth: usize,
    /// Dedicated Rayon CPU thread count (kept modest so desktop stays snappy).
    pub threads: usize,
    /// Probability threshold for reporting active H1 screen-state flags.
    pub flag_threshold: f32,
    /// Probability threshold for triggering the safety blocker watchdog (`uac_elevation`, `captcha_or_mfa`, `login_or_credential`).
    pub blocker_threshold: f32,
    /// Automatically pause Flow 1/2 sessions when SIAN detects a safety blocker.
    pub auto_pause_on_blocker: bool,
    /// Run SIAN screen capture & H1/H2 classification on DOM-rich Tier 2 steps even when vision isn't needed (default: false for minimum TTFA).
    pub run_on_dom_steps: bool,
}

impl Default for JepaConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            model_path: "models/sian/sian_a1_gui_int8.sian".into(),
            exit_depth: 4,
            threads: 4,
            flag_threshold: 0.50,
            blocker_threshold: 0.65,
            auto_pause_on_blocker: false,
            run_on_dom_steps: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Tier2Config {
    /// Enable Tier 2 local LLM backend (any GGUF via llama-server, or Nanbeige/Qwen/Llama via SGLang/vLLM/Ollama).
    pub enabled: bool,
    /// Backend engine selector (`auto`, `llama_server`, `openai_compat`, `managed_command`).
    pub engine: Tier2Engine,
    /// Optional human-readable preset name (`bonsai`, `nanbeige`, `sglang`, `vllm`, `ollama`, `custom`).
    pub preset: Option<String>,
    /// Explicit OpenAI-compatible `"model"` identifier (e.g. `"Nanbeige4.3-3B-FP8"`).
    /// When `None` in `openai_compat` / `managed_command` mode, auto-discovered via `GET /v1/models`.
    pub model: Option<String>,
    /// Directory containing GGUF weights (e.g. `models/bonsai` or any custom GGUF folder).
    pub model_dir: String,
    /// Optional explicit GGUF model path (auto-discovered inside `model_dir` if `None`).
    pub model_path: Option<String>,
    /// Optional explicit multimodal projector `mmproj*.gguf` path (auto-discovered if `None`).
    pub mmproj_path: Option<String>,
    /// Optional explicit server executable path (`llama-server`, `serve-nanbeige`, `vllm`, `sglang`, etc.).
    pub server_bin: Option<String>,
    /// Optional CLI arguments passed to `server_bin` in `managed_command` mode (or extra args for `llama-server`).
    #[serde(default)]
    pub server_args: Vec<String>,
    /// Optional pre-running OpenAI-compatible URL (e.g. `http://127.0.0.1:8000/v1` for SGLang/vLLM/Ollama).
    pub external_base_url: Option<String>,
    /// Optional environment variable holding a Bearer API key for `external_base_url`.
    pub api_key_env: Option<String>,
    /// Explicit vision capability override (`None` = auto from `mmproj_path` for llama-server, false for text-only servers).
    pub supports_vision: Option<bool>,
    /// Whether to request `response_format: { type: "json_object" }` (default `true`; auto-falls back on HTTP 400).
    pub use_json_mode: Option<bool>,
    /// Loopback port used by managed local server sidecar.
    pub port: u16,
    /// Context window override (`0` = auto-select from free VRAM).
    pub n_ctx: u32,
    /// Enable MTP speculative decoding automatically when an `-mtp.gguf` model is loaded.
    pub mtp_enabled: bool,
    /// Keep vision projector on CPU (`--no-mmproj-offload`) to save VRAM on 8 GB GPUs. `None` = auto.
    pub mmproj_cpu_offload: Option<bool>,
    /// Use experimental Q4_0 KV cache (`--cache-type-k q4_0 --cache-type-v q4_0`). `None` = auto on tight 8 GB VRAM.
    pub kv_q4: Option<bool>,
    /// Max image tokens per screenshot (`--image-max-tokens`; 640 = fast HD sweet spot, 0 = uncapped).
    pub image_max_tokens: u32,
    /// Max width/height (px) screenshots are downscaled to before encoding (default: 896 for ~2x faster vision turns).
    pub vision_max_dim: u32,
    /// Max thinking/reasoning tokens (`0` = fast non-thinking JSON action mode; >0 = bounded CoT).
    pub reasoning_budget: i32,
    /// Max completion tokens per Tier 2 response.
    pub max_tokens: u32,
    /// Vision fallback policy (`auto` = only on `dom_opaque`, `clean`, `som`, `off`).
    pub vision_mode: VisionFallbackMode,
    /// When `vision_mode == Auto` and `dom_opaque == true`, use Set-of-Mark (`true`) vs clean (`false`).
    pub opaque_use_som: bool,
    /// Automatically escalate low-confidence Tier 1 voice commands to Tier 2.
    pub auto_escalate_voice: bool,
    /// Start managed sidecar lazily on first Tier 2 call (keeps idle VRAM = 0 MB).
    pub lazy_start: bool,
    /// Per-request HTTP timeout in milliseconds.
    pub request_timeout_ms: u64,
}

impl Default for Tier2Config {
    fn default() -> Self {
        Self {
            enabled: true,
            engine: Tier2Engine::Auto,
            preset: None,
            model: None,
            model_dir: "models/bonsai".into(),
            model_path: None,
            mmproj_path: None,
            server_bin: None,
            server_args: Vec::new(),
            external_base_url: None,
            api_key_env: None,
            supports_vision: None,
            use_json_mode: None,
            port: 18421,
            n_ctx: 0,
            mtp_enabled: true,
            mmproj_cpu_offload: None,
            kv_q4: None,
            image_max_tokens: 640,
            vision_max_dim: 896,
            reasoning_budget: 0,
            max_tokens: 512,
            vision_mode: VisionFallbackMode::Auto,
            opaque_use_som: false,
            auto_escalate_voice: true,
            lazy_start: false,
            request_timeout_ms: 45_000,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PrivacyConfig {
    /// Must be explicitly set `true` before any non-loopback Tier 3 API may receive screenshots.
    pub allow_cloud_screenshots: bool,
    /// Always mask `sensitive: true` element bounds and values before sending context externally.
    pub redact_sensitive_fields: bool,
}

impl Default for PrivacyConfig {
    fn default() -> Self {
        Self {
            allow_cloud_screenshots: false,
            redact_sensitive_fields: true,
        }
    }
}

/// External Tier 3 OpenAI-compatible HTTP provider configuration (OpenAI, OpenRouter, vLLM, Ollama, etc.).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Tier3ProviderConfig {
    pub enabled: bool,
    pub name: String,
    pub base_url: String,
    /// Environment variable holding the bearer token (never store plaintext keys in TOML).
    pub api_key_env: String,
    pub model: String,
    pub supports_vision: bool,
    pub supports_json_schema: bool,
    /// Per-provider screenshot opt-in (for cloud URLs, requires `privacy.allow_cloud_screenshots = true`).
    pub allow_screenshots: bool,
    pub timeout_ms: u64,
    pub max_tokens: u32,
}

impl Default for Tier3ProviderConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            name: "openai".into(),
            base_url: "https://api.openai.com/v1".into(),
            api_key_env: "OPENAI_API_KEY".into(),
            model: "gpt-4.1-mini".into(),
            supports_vision: true,
            supports_json_schema: true,
            allow_screenshots: false,
            timeout_ms: 60_000,
            max_tokens: 1024,
        }
    }
}

/// External MCP server configuration for Event Horizon's MCP Client (`[[mcp_servers]]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct McpServerConfig {
    pub name: String,
    pub enabled: bool,
    /// `"stdio"` (subprocess) or `"http"` (Streamable HTTP JSON-RPC endpoint).
    pub transport: String,
    pub command: Option<String>,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    pub url: Option<String>,
    pub default_risk: RiskClass,
    pub timeout_ms: u64,
}

impl Default for McpServerConfig {
    fn default() -> Self {
        Self {
            name: String::new(),
            enabled: true,
            transport: "stdio".into(),
            command: None,
            args: Vec::new(),
            env: BTreeMap::new(),
            url: None,
            default_risk: RiskClass::Sensitive,
            timeout_ms: 30_000,
        }
    }
}

/// External ACP (Agent Client Protocol) stdio agent configuration (`[acp]`).
/// Supports built-in presets (`antigravity` with Gemini Helium/Neon/Carbon, `claude`, `codex`, or `custom`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AcpAgentConfig {
    pub enabled: bool,
    pub name: String,
    /// Optional preset: `"custom"` | `"antigravity"` | `"claude"` | `"codex"`.
    pub preset: String,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    /// Optional model slug to select after `session/new` (e.g. `"gemini-helium"`, `"gemini-4-neon"`).
    pub model: Option<String>,
    /// Optional reasoning/thought level (`"low"` for fast Gemini Helium PC control, `"medium"`, `"high"`, `"xhigh"`).
    pub thought_level: Option<String>,
    /// Optional isolated `--app-data-dir` for Antigravity (`agy acp`), mirroring T3 Code's AGY setup.
    pub app_data_dir: Option<String>,
    /// Optional extra ACP `session/set_config_option` key/value pairs.
    #[serde(default)]
    pub config_options: BTreeMap<String, String>,
    /// Optional extra environment variables passed to the ACP child process.
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    /// Allow attaching redacted desktop screenshots directly to ACP prompts when the agent supports image input.
    pub allow_screenshots: bool,
    pub cwd: Option<String>,
    /// Pass Event Horizon's own `ehd --mcp-stdio` tool server into ACP `session/new`.
    pub pass_eh_mcp_server: bool,
    pub timeout_ms: u64,
}

impl Default for AcpAgentConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            name: "antigravity".into(),
            preset: "antigravity".into(),
            command: String::new(),
            args: Vec::new(),
            model: Some("gemini-helium".into()),
            thought_level: Some("low".into()),
            app_data_dir: None,
            config_options: BTreeMap::new(),
            env: BTreeMap::new(),
            allow_screenshots: true,
            cwd: None,
            pass_eh_mcp_server: true,
            timeout_ms: 120_000,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TelemetryConfig {
    pub ring_capacity: usize,
    pub persist_jsonl: bool,
}

impl Default for TelemetryConfig {
    fn default() -> Self {
        Self {
            ring_capacity: 512,
            persist_jsonl: false,
        }
    }
}
