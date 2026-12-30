//! Local daemon JSON-RPC 2.0 wire schemas and strict action validation.

use std::collections::BTreeMap;

use eh_core::{
    Action, ControlMode, DirtyTileMask, EscalationPolicy, OsCapabilities, PreflightQuestion,
    PreflightRound, RiskClass, SessionPhase, SteerKind, TaskSpec, UiSnapshot, VisionFallbackMode,
    WindowInfo,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

pub const PROTOCOL_VERSION: &str = "0.1.0";

pub mod methods {
    pub const HELLO: &str = "eh/hello";
    pub const STATUS: &str = "eh/status";
    pub const DOM_SNAPSHOT: &str = "eh/dom.snapshot";
    pub const LIST_WINDOWS: &str = "eh/windows.list";
    pub const CAPTURE_FRAME: &str = "eh/capture.frame";
    pub const ACTION_EXECUTE: &str = "eh/action.execute";
    pub const MODE_SET_DRY_RUN: &str = "eh/mode.set_dry_run";
    pub const SESSION_ABORT: &str = "eh/session.abort";
    pub const SESSION_START: &str = "eh/session.start";
    pub const SESSION_STEER: &str = "eh/session.steer";
    pub const SESSION_STATUS: &str = "eh/session.status";
    pub const SESSION_PAUSE: &str = "eh/session.pause";
    pub const SESSION_RESUME: &str = "eh/session.resume";
    pub const SESSION_ANSWER: &str = "eh/session.answer";
    pub const STATS: &str = "eh/stats";
    pub const OVERLAY_CONFIG: &str = "eh/overlay.config";
    pub const OVERLAY_CLEAR: &str = "eh/overlay.clear";
    pub const OVERLAY_STATUS: &str = "eh/overlay.status";
    pub const OVERLAY_DEMO: &str = "eh/overlay.demo";
    pub const VOICE_STATUS: &str = "eh/voice.status";
    pub const VOICE_ROUTE_TEXT: &str = "eh/voice.route_text";
    pub const VOICE_START: &str = "eh/voice.start";
    pub const VOICE_STOP: &str = "eh/voice.stop";
    pub const VOICE_ENROLL: &str = "eh/voice.enroll";
    pub const TIER2_STATUS: &str = "eh/tier2.status";
    pub const TIER2_START: &str = "eh/tier2.start";
    pub const TIER2_UNLOAD: &str = "eh/tier2.unload";
    pub const TIER2_PLAN: &str = "eh/tier2.plan";
    pub const TIER3_STATUS: &str = "eh/tier3.status";
    pub const TIER3_PLAN: &str = "eh/tier3.plan";
    pub const AUTO_START: &str = "eh/auto.start";
    pub const AUTO_ANSWER: &str = "eh/auto.answer";
    pub const AUTO_APPROVE: &str = "eh/auto.approve";
    pub const AUTO_STATUS: &str = "eh/auto.status";
    pub const MCP_SERVERS: &str = "eh/mcp.servers";
    pub const MCP_TOOLS: &str = "eh/mcp.tools";
    pub const MCP_CALL: &str = "eh/mcp.call";
    pub const ACP_STATUS: &str = "eh/acp.status";
    pub const ACP_PROMPT: &str = "eh/acp.prompt";
    pub const ACP_PERMISSION: &str = "eh/acp.permission";
    pub const ACP_SET_MODEL: &str = "eh/acp.set_model";
    pub const JEPA_STATUS: &str = "eh/jepa.status";
    pub const JEPA_INSPECT: &str = "eh/jepa.inspect";
    pub const JEPA_SET_DEPTH: &str = "eh/jepa.set_depth";
    pub const UI_STATE: &str = "eh/ui.state";
    pub const UI_SUBMIT: &str = "eh/ui.submit";
    pub const CONFIG_GET: &str = "eh/config.get";
    pub const CONFIG_SAVE: &str = "eh/config.save";
}

#[derive(Debug, Error)]
pub enum ProtoError {
    #[error("invalid action payload: {0}")]
    InvalidAction(String),
    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),
}

/// Strictly validate an incoming `Action` before passing it to `eh-safety`.
pub fn validate_action(action: &Action) -> Result<(), ProtoError> {
    match action {
        Action::Press { element_id, .. } | Action::SetValue { element_id, .. } => {
            if *element_id == 0 {
                return Err(ProtoError::InvalidAction(
                    "elementId is 1-indexed (#1..#N), cannot be 0".into(),
                ));
            }
        }
        Action::PointerClick { count, .. } => {
            if *count == 0 || *count > 3 {
                return Err(ProtoError::InvalidAction(format!(
                    "click count must be 1..=3, got {count}"
                )));
            }
        }
        Action::KeyChord { keys } => {
            if keys.is_empty() || keys.len() > 6 {
                return Err(ProtoError::InvalidAction(
                    "key_chord must contain 1..=6 keys".into(),
                ));
            }
        }
        Action::KeyHold { keys, hold_ms } => {
            if keys.is_empty() || keys.len() > 6 {
                return Err(ProtoError::InvalidAction(
                    "key_hold must contain 1..=6 keys".into(),
                ));
            }
            if *hold_ms == 0 || *hold_ms > 10_000 {
                return Err(ProtoError::InvalidAction(
                    "key_hold holdMs must be 1..=10000 ms".into(),
                ));
            }
        }
        Action::PointerDrag { duration_ms, .. } => {
            if *duration_ms > 10_000 {
                return Err(ProtoError::InvalidAction(
                    "pointer_drag durationMs cannot exceed 10000 ms".into(),
                ));
            }
        }
        Action::Scroll { modifiers, .. } => {
            if modifiers.len() > 4 {
                return Err(ProtoError::InvalidAction(
                    "scroll modifiers cannot exceed 4 keys".into(),
                ));
            }
        }
        Action::LaunchApp { query } => {
            let q = query.trim();
            if q.is_empty() || q.len() > 128 {
                return Err(ProtoError::InvalidAction(
                    "launch_app query must be 1..=128 chars".into(),
                ));
            }
        }
        Action::Wait { ms } => {
            if *ms > 30_000 {
                return Err(ProtoError::InvalidAction(
                    "wait ms cannot exceed 30000 ms".into(),
                ));
            }
        }
        Action::TypeText { text } => {
            if text.len() > 8192 {
                return Err(ProtoError::InvalidAction(
                    "type_text exceeds 8192-byte single-action cap".into(),
                ));
            }
        }
        _ => {}
    }
    Ok(())
}

/// JSON-RPC 2.0 request (UTF-8 line-delimited over Windows Named Pipe / UDS).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RpcRequest {
    pub jsonrpc: String,
    pub id: u64,
    pub method: String,
    #[serde(default)]
    pub params: Value,
}

impl RpcRequest {
    pub fn new(id: u64, method: impl Into<String>, params: Value) -> Self {
        Self {
            jsonrpc: "2.0".into(),
            id,
            method: method.into(),
            params,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RpcError {
    pub code: i32,
    pub message: String,
}

/// JSON-RPC 2.0 response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RpcResponse {
    pub jsonrpc: String,
    pub id: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<RpcError>,
}

impl RpcResponse {
    pub fn ok(id: u64, result: Value) -> Self {
        Self {
            jsonrpc: "2.0".into(),
            id,
            result: Some(result),
            error: None,
        }
    }

    pub fn err(id: u64, code: i32, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0".into(),
            id,
            result: None,
            error: Some(RpcError {
                code,
                message: message.into(),
            }),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HelloResponse {
    pub protocol_version: String,
    pub daemon_version: String,
    pub capabilities: OsCapabilities,
    pub dry_run: bool,
    pub pipe_name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StatusResponse {
    pub phase: SessionPhase,
    pub dry_run: bool,
    pub abort_epoch: u64,
    pub intent_epoch: u64,
    pub state_seq: u64,
    pub active_window: Option<WindowInfo>,
    pub last_snapshot_id: Option<u64>,
    pub actions_recorded: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DomSnapshotParams {
    #[serde(default)]
    pub max_elements: Option<usize>,
    #[serde(default)]
    pub timeout_ms: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CaptureFrameParams {
    #[serde(default)]
    pub active_window_only: bool,
    #[serde(default)]
    pub since_hash: Option<u64>,
    /// When true, also include a privacy-redacted downscaled PNG (base64) for MCP/ACP multimodal callers.
    #[serde(default)]
    pub include_image: bool,
    #[serde(default)]
    pub max_dim: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CaptureFrameResponse {
    pub changed: bool,
    pub width: u32,
    pub height: u32,
    pub frame_hash: u64,
    pub dirty_mask: DirtyTileMask,
    pub elapsed_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visual_state: Option<JepaVisualSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_png_base64: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoded_width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoded_height: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExecuteActionParams {
    pub action: Action,
    #[serde(default)]
    pub tier: u8,
    #[serde(default = "default_confidence")]
    pub confidence: f32,
    /// Optional explicit user confirmation for Sensitive/Irreversible actions.
    #[serde(default)]
    pub confirmed: bool,
    /// Optional per-call live override; still blocked if daemon dry_run is true unless forced.
    #[serde(default)]
    pub allow_live: bool,
    /// True when invoked by an active ACP/MCP agent turn so the action does NOT bump `intent_epoch`
    /// and cancel its own parent session.
    #[serde(default)]
    pub from_agent: bool,
}

fn default_confidence() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExecuteActionResponse {
    pub executed: bool,
    pub dry_run: bool,
    pub risk: RiskClass,
    pub awaiting_confirm: bool,
    pub stale_retried: bool,
    pub summary: String,
    pub elapsed_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refreshed_snapshot: Option<UiSnapshot>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SetDryRunParams {
    pub dry_run: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OverlayConfigParams {
    #[serde(default)]
    pub enabled: Option<bool>,
    #[serde(default)]
    pub show_badges: Option<bool>,
    #[serde(default)]
    pub show_dirty_tiles: Option<bool>,
    #[serde(default)]
    pub highlight_ttl_ms: Option<u64>,
    #[serde(default)]
    pub max_badges: Option<usize>,
    #[serde(default)]
    pub badge_scale: Option<u8>,
    #[serde(default)]
    pub cursor: Option<eh_core::CursorSettings>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OverlayStatusResponse {
    pub enabled: bool,
    pub visible: bool,
    pub show_badges: bool,
    pub show_dirty_tiles: bool,
    pub badge_count: usize,
    pub has_highlight: bool,
    pub has_dirty_tiles: bool,
    pub backend: String,
    pub excluded_from_capture: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceStatusResponse {
    pub cactus_available: bool,
    #[serde(default)]
    pub tinyasr_loaded: bool,
    pub whistle_loaded: bool,
    pub needle_loaded: bool,
    pub listening: bool,
    pub mic_device: Option<String>,
    pub enrolled_reflexes: Vec<String>,
    pub bias_term_count: usize,
    pub last_transcript: Option<String>,
    pub last_tier: Option<u8>,
    pub last_route_ms: Option<f64>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceRouteTextParams {
    pub text: String,
    /// Snapshot active window first (default true).
    #[serde(default = "default_true")]
    pub refresh_dom: bool,
    /// Execute the routed action through safety/dry-run gates (default true).
    #[serde(default = "default_true")]
    pub execute: bool,
    #[serde(default)]
    pub confirmed: bool,
    #[serde(default)]
    pub allow_live: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceRouteResponse {
    pub transcript: String,
    pub tier: u8,
    pub engine: String,
    pub confidence: f32,
    pub route_ms: f64,
    pub actions: Vec<Action>,
    pub escalated: bool,
    pub rationale: String,
    #[serde(default)]
    pub executions: Vec<ExecuteActionResponse>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceStartParams {
    #[serde(default)]
    pub device: Option<String>,
    #[serde(default)]
    pub allow_live: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceEnrollParams {
    pub command: String,
    #[serde(default = "default_enroll_ms")]
    pub duration_ms: u64,
    #[serde(default)]
    pub device: Option<String>,
}

fn default_enroll_ms() -> u64 {
    1400
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceEnrollResponse {
    pub command: String,
    pub frame_count: usize,
    pub total_enrolled: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Tier2StatusResponse {
    pub enabled: bool,
    pub backend: String,
    pub running: bool,
    pub endpoint: String,
    pub model_name: Option<String>,
    pub quant_format: String,
    pub supports_ptq1: bool,
    pub supports_mtp: bool,
    pub mtp_enabled: bool,
    pub vision_enabled: bool,
    pub vision_on_gpu: bool,
    pub kv_q4: bool,
    pub n_ctx: u32,
    pub gpu_name: Option<String>,
    pub vram_total_mb: Option<u64>,
    pub vram_free_mb: Option<u64>,
    pub last_decode_tok_s: Option<f64>,
    pub last_prefill_tok_s: Option<f64>,
    pub warnings: Vec<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Tier2PlanParams {
    pub prompt: String,
    #[serde(default)]
    pub vision_mode: Option<VisionFallbackMode>,
    #[serde(default)]
    pub execute: bool,
    #[serde(default)]
    pub confirmed: bool,
    #[serde(default)]
    pub allow_live: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Tier2PlanResponse {
    pub decision: String,
    pub confidence: f32,
    pub rationale: String,
    pub actions: Vec<Action>,
    pub used_vision: bool,
    pub vision_style: Option<String>,
    pub elapsed_ms: f64,
    pub prefill_tok_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub prompt_tokens: Option<u32>,
    pub completion_tokens: Option<u32>,
    #[serde(default)]
    pub executions: Vec<ExecuteActionResponse>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionStartParams {
    #[serde(default)]
    pub mode: ControlMode,
    pub prompt: String,
    #[serde(default)]
    pub max_steps: Option<u32>,
    #[serde(default)]
    pub vision_mode: Option<VisionFallbackMode>,
    #[serde(default)]
    pub allow_live: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionSteerParams {
    pub text: String,
    #[serde(default)]
    pub allow_live: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionSteerResponse {
    pub accepted: bool,
    pub kind: SteerKind,
    pub intent_epoch: u64,
    pub cancelled_inflight: bool,
    pub phase: SessionPhase,
    pub message: String,
    #[serde(default)]
    pub executions: Vec<ExecuteActionResponse>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionAnswerParams {
    #[serde(default)]
    pub approve: bool,
    #[serde(default)]
    pub answer: Option<String>,
    #[serde(default)]
    pub allow_live: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionStatusResponse {
    pub active: bool,
    pub session_id: u64,
    pub mode: ControlMode,
    pub phase: SessionPhase,
    pub goal: String,
    pub intent_epoch: u64,
    pub state_seq: u64,
    pub step_count: u32,
    pub max_steps: u32,
    pub inflight_tier2: bool,
    pub cancelled_decodes: u32,
    pub stale_dropped: u32,
    pub constraints: Vec<String>,
    pub recent_history: Vec<String>,
    pub pending_question: Option<String>,
    pub pending_options: Vec<String>,
    pub pending_confirm_summary: Option<String>,
    pub last_plan_summary: Option<String>,
    pub completed_summary: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task_spec: Option<TaskSpec>,
}

// -----------------------------------------------------------------------------
// Phase 3: Tier 3 API, Flow 1 Autonomous PreflightQA, MCP Client, and ACP Client
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Tier3StatusResponse {
    pub enabled: bool,
    pub name: String,
    pub base_url: String,
    pub model: String,
    pub is_local_endpoint: bool,
    pub api_key_env: String,
    pub api_key_present: bool,
    pub supports_vision: bool,
    pub supports_json_schema: bool,
    pub screenshots_permitted: bool,
    pub allow_cloud_screenshots: bool,
    pub provider_allow_screenshots: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Tier3PlanParams {
    pub prompt: String,
    #[serde(default)]
    pub vision_mode: Option<VisionFallbackMode>,
    #[serde(default)]
    pub execute: bool,
    #[serde(default)]
    pub confirmed: bool,
    #[serde(default)]
    pub allow_live: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Tier3PlanResponse {
    pub provider: String,
    pub model: String,
    pub decision: String,
    pub confidence: f32,
    pub rationale: String,
    pub actions: Vec<Action>,
    pub used_vision: bool,
    pub vision_blocked_by_privacy: bool,
    pub elapsed_ms: f64,
    pub prompt_tokens: Option<u32>,
    pub completion_tokens: Option<u32>,
    #[serde(default)]
    pub executions: Vec<ExecuteActionResponse>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutoStartParams {
    pub prompt: String,
    #[serde(default)]
    pub max_steps: Option<u32>,
    #[serde(default)]
    pub vision_mode: Option<VisionFallbackMode>,
    #[serde(default)]
    pub escalation_policy: Option<EscalationPolicy>,
    #[serde(default)]
    pub allow_live: bool,
    /// Skip PreflightQA and immediately produce a ready-to-lock TaskSpec.
    #[serde(default)]
    pub skip_qa: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutoAnswerParams {
    #[serde(default)]
    pub answers: BTreeMap<String, String>,
    /// Optional single free-form answer mapped automatically to the first unanswered question.
    #[serde(default)]
    pub freeform: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutoApproveParams {
    #[serde(default)]
    pub preapproved_risk: Option<RiskClass>,
    #[serde(default)]
    pub max_steps: Option<u32>,
    #[serde(default)]
    pub allowed_apps: Option<Vec<String>>,
    #[serde(default)]
    pub escalation_policy: Option<EscalationPolicy>,
    #[serde(default)]
    pub allow_live: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreflightStatusResponse {
    pub active: bool,
    pub session_id: u64,
    pub phase: SessionPhase,
    pub goal: String,
    pub round: u8,
    pub max_rounds: u8,
    pub ready_to_lock: bool,
    pub questions: Vec<PreflightQuestion>,
    pub rounds: Vec<PreflightRound>,
    pub proposed_spec: Option<TaskSpec>,
    pub locked_spec: Option<TaskSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpServerStatusItem {
    pub name: String,
    pub enabled: bool,
    pub transport: String,
    pub connected: bool,
    pub tool_count: usize,
    pub default_risk: RiskClass,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpToolDescriptor {
    pub server: String,
    pub name: String,
    pub description: String,
    pub risk: RiskClass,
    pub input_schema: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpCallParams {
    pub server: String,
    pub tool: String,
    #[serde(default)]
    pub arguments: Value,
    #[serde(default)]
    pub confirmed: bool,
    #[serde(default)]
    pub allow_live: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpCallResponse {
    pub server: String,
    pub tool: String,
    pub risk: RiskClass,
    pub executed: bool,
    pub dry_run: bool,
    pub awaiting_confirm: bool,
    pub is_error: bool,
    pub output: String,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpPermissionPrompt {
    pub request_id: String,
    pub session_id: String,
    pub title: String,
    pub kind: Option<String>,
    pub risk: RiskClass,
    pub options: Vec<AcpPermissionOptionInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpPermissionOptionInfo {
    pub option_id: String,
    pub name: String,
    pub kind: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpModelOption {
    pub id: String,
    pub name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpStatusResponse {
    pub enabled: bool,
    pub name: String,
    #[serde(default)]
    pub preset: String,
    pub command: String,
    pub connected: bool,
    pub busy: bool,
    pub pass_eh_mcp_server: bool,
    pub active_session_id: Option<String>,
    #[serde(default)]
    pub current_model: Option<String>,
    #[serde(default)]
    pub thought_level: Option<String>,
    #[serde(default)]
    pub available_models: Vec<AcpModelOption>,
    #[serde(default)]
    pub supports_image_input: bool,
    #[serde(default)]
    pub auth_required: bool,
    pub pending_permission: Option<AcpPermissionPrompt>,
    pub recent_updates: Vec<String>,
    pub last_result: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpSetModelParams {
    pub model: String,
    #[serde(default)]
    pub thought_level: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpPromptParams {
    pub prompt: String,
    #[serde(default)]
    pub resume_session_id: Option<String>,
    /// Wait synchronously for prompt completion (returns early if permission is needed).
    #[serde(default)]
    pub wait: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpPermissionParams {
    pub approve: bool,
    #[serde(default)]
    pub option_id: Option<String>,
}

// -----------------------------------------------------------------------------
// Tier 1.5: SIAN CPU Screen Perception (`eh-jepa` / `sian-rt`)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JepaFlagScore {
    pub name: String,
    pub prob: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JepaVisualSummary {
    pub app_archetype: String,
    pub app_confidence: f32,
    pub active_flags: Vec<String>,
    pub blocker_flags: Vec<String>,
    pub safety_blocker_detected: bool,
    pub dom_opaque_visual: bool,
    #[serde(default)]
    pub flag_scores: Vec<JepaFlagScore>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_verify: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_verify_confidence: Option<f32>,
    pub needle_tag: String,
    pub exit_depth: usize,
    pub dirty_tiles_encoded: usize,
    pub cache_hit: bool,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JepaStatusResponse {
    pub enabled: bool,
    pub loaded: bool,
    pub model_path: String,
    pub variant: String,
    pub quant: String,
    pub file_bytes: usize,
    pub exit_depth: usize,
    pub available_depths: Vec<usize>,
    pub threads: usize,
    pub heads_h1_loaded: bool,
    pub heads_h2_loaded: bool,
    pub heads_h3_loaded: bool,
    pub cache_populated: bool,
    pub frames_encoded: u64,
    pub auto_pause_on_blocker: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_visual_state: Option<JepaVisualSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JepaInspectParams {
    #[serde(default)]
    pub active_window_only: bool,
    #[serde(default)]
    pub exit_depth: Option<usize>,
    #[serde(default)]
    pub cold_reset: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JepaInspectResponse {
    pub width: u32,
    pub height: u32,
    pub frame_hash: u64,
    pub dirty_mask: DirtyTileMask,
    pub capture_ms: f64,
    pub visual_state: JepaVisualSummary,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JepaSetDepthParams {
    pub exit_depth: usize,
}

// -----------------------------------------------------------------------------
// Desktop UX (`eh-app` Skydive Floating Command Pill + Setup / Settings Hub)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UiActivityItem {
    pub ts_unix_ms: u64,
    pub source: String,
    pub text: String,
    pub tier: Option<u8>,
    pub route_ms: Option<f64>,
    pub outcome: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UiStateResponse {
    /// High-level visual state: "idle" | "listening" | "speaking" | "thinking" | "acting" | "done" | "aborted"
    pub ui_mood: String,
    pub phase: SessionPhase,
    pub listening: bool,
    pub speaking: bool,
    pub audio_level: f32,
    pub live_transcript: String,
    pub live_pending: String,
    pub last_transcript: String,
    pub last_action_summary: String,
    pub last_tier: Option<u8>,
    pub last_route_ms: Option<f64>,
    pub session_active: bool,
    pub session_goal: String,
    pub session_step: u32,
    pub session_max_steps: u32,
    pub session_inflight_tier2: bool,
    pub session_history: Vec<String>,
    pub active_app: String,
    pub active_window_title: String,
    pub dry_run: bool,
    pub overlay_enabled: bool,
    pub mic_device: Option<String>,
    pub abort_epoch: u64,
    #[serde(default)]
    pub tinyasr_loaded: bool,
    pub whistle_loaded: bool,
    pub needle_loaded: bool,
    pub jepa_loaded: bool,
    pub tier2_enabled: bool,
    pub tier2_running: bool,
    pub tier2_model: Option<String>,
    pub tier2_gpu: Option<String>,
    pub tier2_vram_free_mb: Option<u64>,
    pub tier2_vram_total_mb: Option<u64>,
    pub tier3_enabled: bool,
    #[serde(default)]
    pub acp_enabled: bool,
    #[serde(default)]
    pub acp_model: Option<String>,
    #[serde(default)]
    pub primary_brain: String,
    pub recent_activity: Vec<UiActivityItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UiSubmitParams {
    pub text: String,
    #[serde(default)]
    pub allow_live: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UiSubmitResponse {
    pub mode: String,
    pub summary: String,
    pub tier: u8,
    pub session_started: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SaveConfigParams {
    pub config: eh_core::EventHorizonConfig,
    #[serde(default = "default_true_proto")]
    pub persist: bool,
}

fn default_true_proto() -> bool {
    true
}

/// Default local IPC pipe / socket address for the current OS user.
pub fn default_ipc_endpoint() -> String {
    let raw_user = std::env::var("USERNAME")
        .or_else(|_| std::env::var("USER"))
        .unwrap_or_else(|_| "default".into());
    let clean_user: String = raw_user
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .collect();
    let suffix = if clean_user.is_empty() {
        "default"
    } else {
        clean_user.as_str()
    };

    #[cfg(windows)]
    {
        format!(r"\\.\pipe\event-horizon-{suffix}")
    }
    #[cfg(not(windows))]
    {
        let dir = std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/tmp".into());
        format!("{dir}/event-horizon-{suffix}.sock")
    }
}
