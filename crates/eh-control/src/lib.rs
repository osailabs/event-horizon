//! Unified Event Horizon control state machine & verified action execution pipeline.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use eh_core::{
    Action, ControlMode, EscalationPolicy, EventHorizonConfig, PreflightQuestion, PreflightRound,
    Rect, RiskClass, SessionPhase, SteerKind, TaskSpec, UiSnapshot, VisionFallbackMode, WindowInfo,
};
use eh_jepa::{DisabledPerception, ScreenPerception, ScreenVisualState, VerifyOutcome};
use eh_llama::{LlmActionRequest, LlmActionResponse, LlmError};
use eh_os::{
    CaptureResult, CaptureTarget, CapturedFrame, LowLevelEvent, OsBackend, OsError, SnapshotOpts,
    UiScope,
};
use eh_overlay::{HighlightKind, NoopOverlay, OverlaySink, TargetHighlight};
use eh_proto::{
    validate_action, AutoAnswerParams, AutoApproveParams, AutoStartParams, CaptureFrameParams,
    CaptureFrameResponse, ExecuteActionParams, ExecuteActionResponse, JepaInspectParams,
    JepaInspectResponse, JepaStatusResponse, OverlayConfigParams, OverlayStatusResponse,
    PreflightStatusResponse, SessionAnswerParams, SessionStartParams, SessionStatusResponse,
    SessionSteerParams, SessionSteerResponse, StatusResponse, Tier2PlanResponse,
    Tier2StatusResponse, Tier3PlanResponse, UiActivityItem, UiStateResponse, VoiceEnrollResponse,
    VoiceRouteResponse, VoiceRouteTextParams, VoiceStatusResponse,
};
use eh_router::{RouteDecision, SpecialCommand, VoiceRouter};
use eh_safety::{abort_epoch, classify_risk, trigger_global_abort, LoopDetector};
use eh_telemetry::{ActionTrace, FlightRecorder, TelemetryStats, TraceOutcome};
use eh_tier3::openai::{PreflightSynthesis, Tier3ActionResult};
use eh_tier3::Tier3Error;
use thiserror::Error;

/// Hard cap on concise Flow 1 `PreflightQA` rounds per `docs/02-tiered-control.md`.
pub const MAX_PREFLIGHT_ROUNDS: u8 = 3;

#[derive(Debug, Error)]
pub enum ControlError {
    #[error("protocol validation error: {0}")]
    Proto(#[from] eh_proto::ProtoError),
    #[error("OS backend error: {0}")]
    Os(#[from] OsError),
    #[error("action aborted by global kill switch (epoch {0})")]
    Aborted(u64),
    #[error("session state error: {0}")]
    InvalidState(String),
}

/// Outcome returned after applying an asynchronous Tier 2/3 session plan.
#[derive(Debug, Clone)]
pub enum GuidedStepOutcome {
    /// Schedule the next observation + Tier 2 planning pass after `delay_ms` settle time.
    ScheduleNextStep {
        session_id: u64,
        expected_epoch: u64,
        delay_ms: u64,
    },
    /// Escalate recovery cleanly to Tier 3 (OpenAI-compatible API or ACP agent) under the same epoch.
    EscalateToTier3 {
        session_id: u64,
        expected_epoch: u64,
        req: LlmActionRequest,
        prefer_acp: bool,
        reason: String,
    },
    /// Stop stepping for now (completed, paused, awaiting confirmation/answer, cancelled, or error).
    Idle,
}

#[derive(Debug, Clone)]
struct PreflightSession {
    session_id: u64,
    goal: String,
    max_steps: u32,
    vision_mode: VisionFallbackMode,
    escalation_policy: EscalationPolicy,
    allow_live: bool,
    round: u8,
    rounds: Vec<PreflightRound>,
    proposed_spec: Option<TaskSpec>,
    locked_spec: Option<TaskSpec>,
}

#[derive(Debug, Clone)]
struct GuidedSession {
    session_id: u64,
    mode: ControlMode,
    goal: String,
    allow_live: bool,
    vision_mode: VisionFallbackMode,
    max_steps: u32,
    step_count: u32,
    active: bool,
    inflight_epoch: Option<u64>,
    cancelled_decodes: u32,
    stale_dropped: u32,
    constraints: Vec<String>,
    history: Vec<String>,
    pending_question: Option<(String, Vec<String>)>,
    last_plan_summary: Option<String>,
    completed_summary: Option<String>,
    task_spec: Option<TaskSpec>,
    /// `(dom_hash, frame_hash)` observed when dispatching the previous Tier 2 step.
    last_state_sig: Option<(String, Option<u64>)>,
    /// Canonical fingerprint of the last executed action (checked for zero-change no-op on next observation).
    last_action_fingerprint: Option<String>,
    /// True if the last executed action was a semantic DOM action (`Press` / `SetValue`).
    last_action_was_dom: bool,
    /// Deduped action fingerprints that caused zero DOM & pixel change on the current unchanged screen.
    failed_actions_here: Vec<String>,
    /// Consecutive blocked-duplicate rejections on the current unchanged screen (bumps retry temperature).
    consecutive_blocked_rejects: u8,
    /// Consecutive zero-progress turns (invalid JSON, blocked duplicate, or OS error) before aborting deadlock.
    consecutive_no_progress: u8,
    /// Last active `(app, title)` window signature observed across turns (detects repeats even if `dom_hash` jitters).
    last_window_sig: Option<(String, String)>,
    /// `(action_fingerprint, repeat_count)` on the exact same unchanged `(app, title)` window.
    same_window_action_streak: (Option<String>, u8),
}

impl GuidedSession {
    fn push_history(&mut self, entry: String) {
        self.history.push(entry);
        if self.history.len() > 24 {
            let excess = self.history.len() - 24;
            self.history.drain(0..excess);
        }
    }
}

pub struct Controller {
    os: Box<dyn OsBackend>,
    overlay: Box<dyn OverlaySink>,
    router: VoiceRouter,
    jepa: Box<dyn ScreenPerception>,
    config: EventHorizonConfig,
    recorder: FlightRecorder,
    loop_detector: LoopDetector,
    phase: SessionPhase,
    intent_epoch: Arc<AtomicU64>,
    state_seq: u64,
    last_observed_abort_epoch: u64,
    last_snapshot: Option<UiSnapshot>,
    last_visual_state: Option<ScreenVisualState>,
    last_frame_bounds: Option<Rect>,
    last_action_target_point: Option<(i32, i32)>,
    jepa_pending_verify: bool,
    pending_confirm: Option<(Action, u8, f32, bool, String)>,
    next_session_id: u64,
    guided: Option<GuidedSession>,
    preflight: Option<PreflightSession>,
    live_transcript: String,
    live_pending: String,
    last_action_summary: String,
    last_action_unix_ms: u64,
    recent_activity: Vec<UiActivityItem>,
}

impl Controller {
    pub fn new(os: Box<dyn OsBackend>, config: EventHorizonConfig) -> Self {
        let overlay = Box::new(NoopOverlay::new(config.overlay.clone()));
        Self::with_components(os, overlay, VoiceRouter::new_tier0_only(), config)
    }

    pub fn with_overlay(
        os: Box<dyn OsBackend>,
        overlay: Box<dyn OverlaySink>,
        config: EventHorizonConfig,
    ) -> Self {
        let router = VoiceRouter::new(&config.voice);
        let jepa = eh_jepa::create_perception(&config.jepa);
        Self::with_components(os, overlay, router, config).with_perception(jepa)
    }

    pub fn with_perception(mut self, jepa: Box<dyn ScreenPerception>) -> Self {
        self.jepa = jepa;
        self
    }

    pub fn with_components(
        os: Box<dyn OsBackend>,
        overlay: Box<dyn OverlaySink>,
        mut router: VoiceRouter,
        config: EventHorizonConfig,
    ) -> Self {
        overlay.set_dry_run(config.safety.dry_run);
        let installed_apps = os.installed_app_names();
        router.set_vocabulary_context(
            config.voice.custom_vocabulary.clone(),
            installed_apps,
            config.voice.dynamic_bias_max_terms,
        );
        let jsonl = if config.telemetry.persist_jsonl {
            Some("event-horizon-traces.jsonl".into())
        } else {
            None
        };
        let recorder = FlightRecorder::new(config.telemetry.ring_capacity, jsonl);
        Self {
            os,
            overlay,
            router,
            jepa: Box::new(DisabledPerception::default()),
            config,
            recorder,
            loop_detector: LoopDetector::default(),
            phase: SessionPhase::Idle,
            intent_epoch: Arc::new(AtomicU64::new(0)),
            state_seq: 0,
            last_observed_abort_epoch: abort_epoch(),
            last_snapshot: None,
            last_visual_state: None,
            last_frame_bounds: None,
            last_action_target_point: None,
            jepa_pending_verify: false,
            pending_confirm: None,
            next_session_id: 1,
            guided: None,
            preflight: None,
            live_transcript: String::new(),
            live_pending: String::new(),
            last_action_summary: String::new(),
            last_action_unix_ms: 0,
            recent_activity: Vec::new(),
        }
    }

    pub fn os(&self) -> &dyn OsBackend {
        self.os.as_ref()
    }

    pub fn config(&self) -> &EventHorizonConfig {
        &self.config
    }

    fn open_windows_constraint(&self) -> Option<String> {
        let wins = self.os.list_windows();
        if wins.is_empty() {
            return None;
        }
        let items: Vec<String> = wins
            .into_iter()
            .take(10)
            .map(|w| format!("[{}] '{}'", w.app, short_label(&w.title, 28)))
            .collect();
        Some(format!("OPEN WINDOWS: {}", items.join(", ")))
    }

    pub fn intent_epoch_handle(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.intent_epoch)
    }

    pub fn current_intent_epoch(&self) -> u64 {
        self.intent_epoch.load(Ordering::Acquire)
    }

    pub fn bump_intent_epoch(&self) -> u64 {
        self.intent_epoch.fetch_add(1, Ordering::SeqCst) + 1
    }

    pub fn has_active_guided_session(&self) -> bool {
        self.guided.as_ref().map(|g| g.active).unwrap_or(false)
    }

    pub fn overlay_config(&mut self, patch: OverlayConfigParams) -> OverlayStatusResponse {
        if let Some(settings) = patch.cursor {
            self.config.overlay.cursor = settings;
        }
        let st = self.overlay.apply_config(patch);
        self.config.overlay.enabled = st.enabled;
        self.config.overlay.show_badges = st.show_badges;
        self.config.overlay.show_dirty_tiles = st.show_dirty_tiles;
        st
    }

    pub fn overlay_clear(&mut self) -> OverlayStatusResponse {
        self.overlay.clear()
    }

    pub fn overlay_status(&self) -> OverlayStatusResponse {
        self.overlay.status()
    }

    pub fn overlay_demo(&self) -> OverlayStatusResponse {
        self.overlay.show_demo();
        self.overlay.status()
    }

    pub fn set_voice_hud(&self, banner: Option<String>, ttl_ms: Option<u64>) {
        self.overlay.set_voice_banner(banner, ttl_ms);
    }

    pub fn barge_in(&mut self) {
        self.live_transcript.clear();
        self.live_pending.clear();
        self.router.stream_transcribe_reset();
        // NOTE: Do NOT call `bump_intent_epoch()` on raw VAD energy onset (`SpeechStart`) —
        // ambient breaths, fan pulses, or desk taps would otherwise abort in-flight Gemini Helium
        // / LLM turns mid-execution! Explicit spoken "stop"/"abort"/"cancel" still interrupts
        // immediately in `handle_voice_stream_chunk()`, and full steering utterances preempt
        // cleanly inside `steer_session()`.
        if self.config.feel.barge_in_enabled && !self.has_active_guided_session() {
            self.overlay.cursor_wake_speaking();
            self.overlay
                .set_voice_banner(Some("MIC: SPEAKING...".into()), None);
        }
    }

    /// Feed a live ~240 ms PCM chunk while speaking so the floating pill renders real-time words.
    pub fn handle_voice_stream_chunk(&mut self, pcm_16k: &[f32]) {
        if let Some((confirmed, pending)) = self.router.stream_transcribe_chunk(pcm_16k) {
            self.live_transcript = confirmed;
            self.live_pending = pending;

            // Instant voice abort reflex when the user explicitly says "stop"/"abort"/"cancel"
            // while an autonomous/guided AI Brain turn is running.
            if self.config.feel.barge_in_enabled && self.has_active_guided_session() {
                let live_lc = format!("{} {}", self.live_transcript, self.live_pending)
                    .trim()
                    .trim_matches(|c: char| !c.is_alphanumeric() && !c.is_whitespace())
                    .to_ascii_lowercase();
                if matches!(
                    live_lc.as_str(),
                    "stop" | "abort" | "cancel" | "halt" | "stop now" | "emergency stop"
                ) {
                    let _ = self.abort_now("voice barge-in stop");
                }
            }
        }
    }

    /// Human-readable active brain status message for the Command Bar (never hardcoded to Bonsai).
    fn active_brain_thinking_label(&self) -> String {
        match self.config.primary_brain {
            eh_core::PrimaryBrain::Acp => {
                let raw = self
                    .config
                    .acp
                    .model
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or("gemini-helium");
                let nice = match raw {
                    "gemini-helium" => "Gemini Helium",
                    "gemini-4-neon" => "Gemini Neon",
                    "gemini-4-carbon" => "Gemini Carbon",
                    "gemini-4-hydrogen" => "Gemini Hydrogen",
                    other => other,
                };
                format!("Asking {nice}...")
            }
            eh_core::PrimaryBrain::Tier3Api => {
                let model = self.config.tier3.model.trim();
                if model.is_empty() {
                    "Asking Cloud AI...".into()
                } else {
                    format!("Asking {model}...")
                }
            }
            eh_core::PrimaryBrain::Local => {
                let model = self
                    .config
                    .tier2
                    .model
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or("Local AI");
                format!("Thinking with {model}...")
            }
        }
    }

    pub fn reset_voice_stream(&mut self) {
        self.router.stream_transcribe_reset();
        self.live_pending.clear();
    }

    pub fn record_ui_activity(
        &mut self,
        source: &str,
        text: String,
        tier: Option<u8>,
        route_ms: Option<f64>,
        outcome: String,
    ) {
        if !outcome.is_empty() {
            self.last_action_summary = outcome.clone();
            self.last_action_unix_ms = ActionTrace::now_ms();
        }
        self.recent_activity.push(UiActivityItem {
            ts_unix_ms: ActionTrace::now_ms(),
            source: source.to_string(),
            text,
            tier,
            route_ms,
            outcome,
        });
        if self.recent_activity.len() > 30 {
            let excess = self.recent_activity.len() - 30;
            self.recent_activity.drain(0..excess);
        }
    }

    /// Hot-apply updated user settings from the Setup/Settings Hub without restarting `ehd`.
    pub fn apply_user_config(&mut self, cfg: EventHorizonConfig) {
        self.overlay.set_dry_run(cfg.safety.dry_run);
        let _ = self.overlay.apply_config(OverlayConfigParams {
            enabled: Some(cfg.overlay.enabled),
            show_badges: Some(cfg.overlay.show_badges),
            show_dirty_tiles: Some(cfg.overlay.show_dirty_tiles),
            highlight_ttl_ms: Some(cfg.overlay.highlight_ttl_ms),
            max_badges: Some(cfg.overlay.max_badges),
            badge_scale: Some(cfg.overlay.badge_scale),
            cursor: Some(cfg.overlay.cursor),
        });
        let installed_apps = self.os.installed_app_names();
        if cfg.voice.language != self.config.voice.language
            || cfg.voice.tinyasr_dir != self.config.voice.tinyasr_dir
            || cfg.voice.threads != self.config.voice.threads
        {
            self.router.load_speech(&cfg.voice);
            self.live_transcript.clear();
            self.live_pending.clear();
        }
        self.router.set_vocabulary_context(
            cfg.voice.custom_vocabulary.clone(),
            installed_apps,
            cfg.voice.dynamic_bias_max_terms,
        );
        self.config = cfg;
    }

    /// Build a fast, single-RPC UI snapshot for the Skydive Floating Command Pill & Settings Hub.
    pub fn build_ui_state(
        &mut self,
        listening: bool,
        speaking: bool,
        audio_level: f32,
        mic_device: Option<String>,
        tier2_st: &Tier2StatusResponse,
    ) -> UiStateResponse {
        let _ = self.sync_abort_state();
        let active_win = self.os.active_window().ok();
        let (active_app, active_window_title) = active_win
            .map(|w| (w.app, w.title))
            .or_else(|| {
                self.last_snapshot
                    .as_ref()
                    .map(|s| (s.window.app.clone(), s.window.title.clone()))
            })
            .unwrap_or_default();

        let (session_active, session_goal, session_step, session_max_steps, session_inflight_tier2, session_history, completed_summary) =
            if let Some(ref g) = self.guided {
                (
                    g.active,
                    g.goal.clone(),
                    g.step_count,
                    g.max_steps,
                    g.inflight_epoch.is_some(),
                    g.history.iter().rev().take(8).rev().cloned().collect(),
                    g.completed_summary.clone(),
                )
            } else {
                (false, String::new(), 0, self.config.safety.max_steps_per_task, false, vec![], None)
            };

        let now_ms = ActionTrace::now_ms();
        let recent_action = now_ms.saturating_sub(self.last_action_unix_ms) < 2500;
        let ui_mood = if self.phase == SessionPhase::Aborted {
            "aborted"
        } else if speaking {
            "speaking"
        } else if self.phase == SessionPhase::Paused {
            "paused"
        } else if session_inflight_tier2 || matches!(self.phase, SessionPhase::Planning | SessionPhase::Escalating) {
            "thinking"
        } else if session_active || matches!(self.phase, SessionPhase::Executing | SessionPhase::Verifying) {
            "acting"
        } else if recent_action && completed_summary.is_some() {
            "done"
        } else if listening {
            "listening"
        } else {
            "idle"
        };

        let last_summary = if !self.last_action_summary.is_empty() {
            self.last_action_summary.clone()
        } else if let Some(ref g) = self.guided {
            g.last_plan_summary.clone().unwrap_or_default()
        } else {
            String::new()
        };

        let primary_brain = match self.config.primary_brain {
            eh_core::PrimaryBrain::Local => "local",
            eh_core::PrimaryBrain::Tier3Api => "tier3_api",
            eh_core::PrimaryBrain::Acp => "acp",
        };

        UiStateResponse {
            ui_mood: ui_mood.into(),
            phase: self.phase,
            listening,
            speaking,
            audio_level,
            live_transcript: self.live_transcript.clone(),
            live_pending: self.live_pending.clone(),
            last_transcript: self.router.last_transcript.clone().unwrap_or_default(),
            last_action_summary: last_summary,
            last_tier: self.router.last_tier,
            last_route_ms: self.router.last_route_ms,
            session_active,
            session_goal,
            session_step,
            session_max_steps,
            session_inflight_tier2,
            session_history,
            active_app,
            active_window_title,
            dry_run: self.config.safety.dry_run,
            overlay_enabled: self.config.overlay.enabled,
            mic_device,
            abort_epoch: abort_epoch(),
            tinyasr_loaded: self.router.tinyasr_loaded(),
            whistle_loaded: self.router.whistle_loaded(),
            needle_loaded: self.router.needle_loaded(),
            jepa_loaded: self.jepa.is_loaded(),
            tier2_enabled: self.config.tier2.enabled,
            tier2_running: tier2_st.running,
            tier2_model: tier2_st.model_name.clone(),
            tier2_gpu: tier2_st.gpu_name.clone(),
            tier2_vram_free_mb: tier2_st.vram_free_mb,
            tier2_vram_total_mb: tier2_st.vram_total_mb,
            tier3_enabled: self.config.tier3.enabled,
            acp_enabled: self.config.acp.enabled,
            acp_model: self.config.acp.model.clone(),
            primary_brain: primary_brain.into(),
            recent_activity: self.recent_activity.iter().rev().take(15).cloned().collect(),
        }
    }

    pub fn voice_status(&self, listening: bool, mic_device: Option<String>) -> VoiceStatusResponse {
        VoiceStatusResponse {
            cactus_available: self.router.cactus_available(),
            tinyasr_loaded: self.router.tinyasr_loaded(),
            whistle_loaded: self.router.whistle_loaded(),
            needle_loaded: self.router.needle_loaded(),
            listening,
            mic_device,
            enrolled_reflexes: self.router.enrolled_reflexes(),
            bias_term_count: self.router.bias_term_count(),
            last_transcript: self.router.last_transcript.clone(),
            last_tier: self.router.last_tier,
            last_route_ms: self.router.last_route_ms,
            error: self.router.init_error(),
        }
    }

    pub fn enroll_voice_reflex(
        &mut self,
        command: String,
        pcm_16k: &[f32],
    ) -> Result<VoiceEnrollResponse, String> {
        let (frame_count, total_enrolled) = self
            .router
            .enroll_speech_reflex(command.clone(), pcm_16k)
            .map_err(|e| e.to_string())?;
        self.overlay.set_voice_banner(
            Some(format!("ENROLLED T0: '{command}' ({frame_count} frames)")),
            Some(2500),
        );
        Ok(VoiceEnrollResponse {
            command,
            frame_count,
            total_enrolled,
        })
    }

    /// Route a text utterance through zero-DOM fast reflexes + active-app profiles first,
    /// falling back to UIA DOM walk + Tier 0 UI-label match + Tier 1 Needle 3.
    pub fn route_text_utterance(&mut self, params: VoiceRouteTextParams) -> VoiceRouteResponse {
        let _ = self.sync_abort_state();
        let feel = self.config.feel.clone();
        let active_win = self.os.active_window().ok();

        // Zero-DOM-walk fast path: instant safety/confirm reflexes, active-app voice profiles
        // (DaVinci Resolve, Premiere Pro, League of Legends, Paint, custom TOML), drags, holds,
        // chords, window controls, and native OS app launches (`open microsoft paint`).
        if let Some(fast_dec) = self
            .router
            .try_fast_no_dom(&params.text, active_win.as_ref(), &feel)
        {
            return self.apply_route_decision(
                fast_dec,
                params.execute,
                params.confirmed,
                params.allow_live,
            );
        }

        if params.refresh_dom {
            let _ = self.snapshot_dom(None, None);
        }
        let snap = self.last_snapshot.clone();
        let decision = self.router.route_text(&params.text, snap.as_ref(), &feel);
        self.apply_route_decision(decision, params.execute, params.confirmed, params.allow_live)
    }

    /// Transcribe 16 kHz spoken audio using TinyASR with dynamic `#N` UI biasing
    /// (used when steering an active Flow 2 Guided Session by voice).
    pub fn transcribe_voice_audio(&mut self, pcm_16k: &[f32]) -> Result<String, String> {
        let snap = self.last_snapshot.clone();
        let max_terms = self.config.voice.dynamic_bias_max_terms;
        self.router
            .transcribe_audio(pcm_16k, snap.as_ref(), max_terms)
    }

    /// Route a finalized 16 kHz mono spoken utterance (Whistle 80 ms embed -> TinyASR ->
    /// zero-DOM active-app profile / Tier 0 -> lazy UIA DOM walk -> Tier 1) and execute it.
    pub fn process_voice_audio(
        &mut self,
        pcm_16k: &[f32],
        allow_live: bool,
        listening_after: bool,
    ) -> Result<VoiceRouteResponse, String> {
        let _ = self.sync_abort_state();
        let t_voice = Instant::now();
        let feel = self.config.feel.clone();
        let max_terms = self.config.voice.dynamic_bias_max_terms;
        let active_win = self.os.active_window().ok();

        let decision = if let Some(dec) =
            self.router
                .match_speech_embedding(pcm_16k, active_win.as_ref(), &feel)
        {
            // Fast Path A: Direct 80ms Whistle speech-embedding reflex (ZERO DOM walk, ZERO ASR)
            dec
        } else {
            // Fast Path B: Transcribe first, then try zero-DOM active-app profile + Tier 0 reflexes!
            // Avoids 50-150ms of UIA tree walking during games, NLE editing, painting, and chords.
            let text = self.router.transcribe_audio(pcm_16k, None, max_terms)?;
            if text.is_empty() {
                RouteDecision {
                    transcript: String::new(),
                    tier: 0,
                    engine: "tinyasr_empty".into(),
                    confidence: 0.0,
                    route_ms: round2(t_voice.elapsed().as_secs_f64() * 1000.0),
                    actions: vec![],
                    special: None,
                    escalated: false,
                    rationale: "TinyASR decoded empty/silence".into(),
                }
            } else if let Some(mut fast_dec) =
                self.router
                    .try_fast_no_dom(&text, active_win.as_ref(), &feel)
            {
                fast_dec.route_ms = round2(t_voice.elapsed().as_secs_f64() * 1000.0);
                fast_dec
            } else {
                if self.pending_confirm.is_none() {
                    let _ = self.snapshot_dom(None, None);
                }
                let snap = self.last_snapshot.clone();
                let mut dec = self.router.route_text(&text, snap.as_ref(), &feel);
                dec.route_ms = round2(t_voice.elapsed().as_secs_f64() * 1000.0);
                dec
            }
        };

        if decision.transcript.is_empty() && decision.special.is_none() && decision.actions.is_empty() {
            if listening_after {
                self.overlay
                    .set_voice_banner(Some("MIC: LISTENING".into()), None);
            }
            return Ok(VoiceRouteResponse {
                transcript: String::new(),
                tier: 0,
                engine: decision.engine,
                confidence: 0.0,
                route_ms: decision.route_ms,
                actions: vec![],
                escalated: false,
                rationale: decision.rationale,
                executions: vec![],
            });
        }

        let resp = self.apply_route_decision(decision, true, false, allow_live);
        if !resp.transcript.is_empty() {
            self.live_transcript = resp.transcript.clone();
            self.live_pending.clear();
            let outcome = resp
                .executions
                .first()
                .map(|e| e.summary.clone())
                .unwrap_or_else(|| {
                    if resp.escalated {
                        self.active_brain_thinking_label()
                    } else {
                        resp.rationale.clone()
                    }
                });
            self.record_ui_activity(
                "voice",
                resp.transcript.clone(),
                Some(resp.tier),
                Some(resp.route_ms),
                outcome,
            );
        }
        let _ = listening_after;
        Ok(resp)
    }

    fn apply_route_decision(
        &mut self,
        decision: RouteDecision,
        execute: bool,
        confirmed: bool,
        allow_live: bool,
    ) -> VoiceRouteResponse {
        let mut executions = Vec::new();
        if execute {
            match decision.special {
                Some(SpecialCommand::Abort) => {
                    self.pending_confirm = None;
                    let ep = self.abort_now("voice abort reflex");
                    executions.push(ExecuteActionResponse {
                        executed: true,
                        dry_run: false,
                        risk: RiskClass::ReadOnly,
                        awaiting_confirm: false,
                        stale_retried: false,
                        summary: format!("[ABORT] voice kill switch triggered (epoch {ep})"),
                        elapsed_ms: 0.0,
                        refreshed_snapshot: None,
                    });
                }
                Some(SpecialCommand::ConfirmPending) => {
                    if let Some((act, tier, conf, orig_live, _summary)) = self.pending_confirm.take() {
                        match self.execute_action(ExecuteActionParams {
                            action: act,
                            tier,
                            confidence: conf,
                            confirmed: true,
                            allow_live: allow_live || orig_live,
                            from_agent: false,
                        }) {
                            Ok(r) => executions.push(r),
                            Err(e) => executions.push(ExecuteActionResponse {
                                executed: false,
                                dry_run: self.config.safety.dry_run && !(allow_live || orig_live),
                                risk: RiskClass::Irreversible,
                                awaiting_confirm: false,
                                stale_retried: false,
                                summary: format!("[CONFIRM ERROR] {e}"),
                                elapsed_ms: 0.0,
                                refreshed_snapshot: None,
                            }),
                        }
                    } else {
                        executions.push(ExecuteActionResponse {
                            executed: false,
                            dry_run: self.config.safety.dry_run,
                            risk: RiskClass::ReadOnly,
                            awaiting_confirm: false,
                            stale_retried: false,
                            summary: "[NO PENDING ACTION TO CONFIRM]".into(),
                            elapsed_ms: 0.0,
                            refreshed_snapshot: None,
                        });
                    }
                }
                Some(SpecialCommand::CancelPending) => {
                    self.pending_confirm = None;
                    self.phase = SessionPhase::Idle;
                    self.overlay
                        .set_voice_banner(Some("CANCELLED".into()), Some(480));
                }
                Some(SpecialCommand::ClickHere { button, count }) => {
                    let pt = self
                        .os
                        .cursor_position()
                        .or_else(|| {
                            self.os
                                .active_window()
                                .ok()
                                .filter(|w| w.bounds.is_valid())
                                .map(|w| w.bounds.center())
                        })
                        .unwrap_or((640, 360));
                    let act = Action::PointerClick {
                        x: pt.0,
                        y: pt.1,
                        button,
                        count,
                    };
                    match self.execute_action(ExecuteActionParams {
                        action: act,
                        tier: decision.tier,
                        confidence: decision.confidence,
                        confirmed,
                        allow_live,
                        from_agent: false,
                    }) {
                        Ok(res) => executions.push(res),
                        Err(e) => executions.push(ExecuteActionResponse {
                            executed: false,
                            dry_run: self.config.safety.dry_run && !allow_live,
                            risk: RiskClass::Reversible,
                            awaiting_confirm: false,
                            stale_retried: false,
                            summary: format!("[ERROR] {e}"),
                            elapsed_ms: 0.0,
                            refreshed_snapshot: None,
                        }),
                    }
                }
                Some(SpecialCommand::DragRel {
                    dx,
                    dy,
                    button,
                    duration_ms,
                }) => {
                    let pt = self
                        .os
                        .cursor_position()
                        .or_else(|| {
                            self.os
                                .active_window()
                                .ok()
                                .filter(|w| w.bounds.is_valid())
                                .map(|w| w.bounds.center())
                        })
                        .unwrap_or((640, 360));
                    let act = Action::PointerDrag {
                        from_x: pt.0,
                        from_y: pt.1,
                        to_x: pt.0.saturating_add(dx),
                        to_y: pt.1.saturating_add(dy),
                        button,
                        duration_ms,
                    };
                    match self.execute_action(ExecuteActionParams {
                        action: act,
                        tier: decision.tier,
                        confidence: decision.confidence,
                        confirmed,
                        allow_live,
                        from_agent: false,
                    }) {
                        Ok(res) => executions.push(res),
                        Err(e) => executions.push(ExecuteActionResponse {
                            executed: false,
                            dry_run: self.config.safety.dry_run && !allow_live,
                            risk: RiskClass::Reversible,
                            awaiting_confirm: false,
                            stale_retried: false,
                            summary: format!("[ERROR] {e}"),
                            elapsed_ms: 0.0,
                            refreshed_snapshot: None,
                        }),
                    }
                }
                None => {
                    for act in &decision.actions {
                        if let Action::AskUser { question, .. } = act {
                            self.overlay.set_voice_banner(Some(question.clone()), None);
                            break;
                        }
                        if matches!(act, Action::Escalate { .. }) {
                            continue;
                        }
                        match self.execute_action(ExecuteActionParams {
                            action: act.clone(),
                            tier: decision.tier,
                            confidence: decision.confidence,
                            confirmed,
                            allow_live,
                            from_agent: false,
                        }) {
                            Ok(res) => {
                                if res.awaiting_confirm {
                                    self.pending_confirm = Some((
                                        act.clone(),
                                        decision.tier,
                                        decision.confidence,
                                        allow_live,
                                        res.summary.clone(),
                                    ));
                                }
                                executions.push(res);
                            }
                            Err(e) => {
                                executions.push(ExecuteActionResponse {
                                    executed: false,
                                    dry_run: self.config.safety.dry_run && !allow_live,
                                    risk: RiskClass::Reversible,
                                    awaiting_confirm: false,
                                    stale_retried: false,
                                    summary: format!("[ERROR] {e}"),
                                    elapsed_ms: 0.0,
                                    refreshed_snapshot: None,
                                });
                            }
                        }
                    }
                }
            }
        }

        VoiceRouteResponse {
            transcript: decision.transcript,
            tier: decision.tier,
            engine: decision.engine,
            confidence: decision.confidence,
            route_ms: decision.route_ms,
            actions: decision.actions,
            escalated: decision.escalated,
            rationale: decision.rationale,
            executions,
        }
    }

    pub fn set_dry_run(&mut self, dry_run: bool) {
        self.config.safety.dry_run = dry_run;
        self.overlay.set_dry_run(dry_run);
        tracing::info!(dry_run, "Updated daemon dry-run safety mode");
    }

    pub fn abort_now(&mut self, reason: &str) -> u64 {
        let ep = trigger_global_abort(reason);
        self.bump_intent_epoch();
        let _ = self.os.release_all_inputs();
        self.overlay.flash_abort(reason);
        self.pending_confirm = None;
        self.preflight = None;
        if let Some(ref mut g) = self.guided {
            if g.inflight_epoch.is_some() {
                g.cancelled_decodes += 1;
            }
            g.inflight_epoch = None;
            g.active = false;
            g.push_history(format!("ABORTED: {reason}"));
        }
        self.phase = SessionPhase::Aborted;
        self.last_observed_abort_epoch = ep;
        self.loop_detector.reset();
        self.phase = SessionPhase::Idle;
        ep
    }

    pub fn sync_abort_state(&mut self) -> Result<u64, ControlError> {
        let current = abort_epoch();
        if current != self.last_observed_abort_epoch {
            self.last_observed_abort_epoch = current;
            self.bump_intent_epoch();
            let _ = self.os.release_all_inputs();
            self.overlay.flash_abort("double-Esc kill switch");
            self.pending_confirm = None;
            self.preflight = None;
            if let Some(ref mut g) = self.guided {
                if g.inflight_epoch.is_some() {
                    g.cancelled_decodes += 1;
                }
                g.inflight_epoch = None;
                g.active = false;
                g.push_history("ABORTED: double-Esc kill switch".into());
            }
            self.phase = SessionPhase::Idle;
            self.loop_detector.reset();
        }
        Ok(current)
    }

    pub fn status(&mut self) -> StatusResponse {
        let _ = self.sync_abort_state();
        let active_window: Option<WindowInfo> = self.os.active_window().ok();
        StatusResponse {
            phase: self.phase,
            dry_run: self.config.safety.dry_run,
            abort_epoch: abort_epoch(),
            intent_epoch: self.current_intent_epoch(),
            state_seq: self.state_seq,
            active_window,
            last_snapshot_id: self.last_snapshot.as_ref().map(|s| s.snapshot_id),
            actions_recorded: self.recorder.len(),
        }
    }

    pub fn stats(&self) -> TelemetryStats {
        self.recorder.stats()
    }

    pub fn snapshot_dom(
        &mut self,
        max_elements: Option<usize>,
        timeout_ms: Option<u64>,
    ) -> Result<UiSnapshot, ControlError> {
        let _ = self.sync_abort_state();
        let opts = SnapshotOpts {
            max_elements: max_elements.unwrap_or(self.config.os.max_elements),
            timeout: Duration::from_millis(timeout_ms.unwrap_or(self.config.os.dom_timeout_ms)),
            excluded_apps: self.config.safety.excluded_apps.clone(),
        };
        let snap = self.os.snapshot_ui(UiScope::ActiveWindow, &opts)?;
        self.state_seq += 1;
        self.router
            .observe_snapshot(&snap, self.config.voice.dynamic_bias_max_terms);
        self.last_snapshot = Some(snap.clone());
        self.overlay.update_snapshot(&snap);
        Ok(snap)
    }

    pub fn list_windows(&self) -> Vec<WindowInfo> {
        self.os.list_windows()
    }

    pub fn capture_frame(
        &mut self,
        params: CaptureFrameParams,
    ) -> Result<CaptureFrameResponse, ControlError> {
        let _ = self.sync_abort_state();
        let target = if params.active_window_only {
            CaptureTarget::ActiveWindow
        } else {
            CaptureTarget::PrimaryScreen
        };
        let since = if params.include_image {
            None
        } else {
            params.since_hash
        };
        match self.os.capture_frame(target, since)? {
            CaptureResult::Unchanged {
                width,
                height,
                frame_hash,
                elapsed_ms,
            } => Ok(CaptureFrameResponse {
                changed: false,
                width,
                height,
                frame_hash,
                dirty_mask: Default::default(),
                elapsed_ms,
                visual_state: self
                    .last_visual_state
                    .as_ref()
                    .map(ScreenVisualState::to_summary),
                image_png_base64: None,
                encoded_width: None,
                encoded_height: None,
            }),
            CaptureResult::Changed(frame) => {
                self.state_seq += 1;
                self.last_frame_bounds = Some(frame.bounds);
                self.overlay.show_dirty_tiles(frame.bounds, frame.dirty_mask);
                let visual_state = if self.jepa.is_loaded() {
                    let vis = self.jepa.classify_frame(
                        &frame.bgra,
                        frame.width,
                        frame.height,
                        frame.dirty_mask,
                    );
                    let sum = vis.to_summary();
                    self.last_visual_state = Some(vis);
                    Some(sum)
                } else {
                    None
                };
                let (image_png_base64, encoded_width, encoded_height) = if params.include_image {
                    let max_dim = params
                        .max_dim
                        .unwrap_or(self.config.tier2.vision_max_dim)
                        .clamp(384, 1920);
                    match eh_llama::som::prepare_vision_image(
                        &frame,
                        self.last_snapshot.as_ref(),
                        eh_llama::som::VisionImageStyle::Clean,
                        max_dim,
                    ) {
                        Ok(img) => {
                            let b64 = img
                                .data_uri
                                .strip_prefix("data:image/png;base64,")
                                .unwrap_or(&img.data_uri)
                                .to_string();
                            (Some(b64), Some(img.encoded_w), Some(img.encoded_h))
                        }
                        Err(e) => {
                            tracing::warn!(error = %e, "Failed encoding redacted PNG for capture_frame");
                            (None, None, None)
                        }
                    }
                } else {
                    (None, None, None)
                };
                Ok(CaptureFrameResponse {
                    changed: true,
                    width: frame.width,
                    height: frame.height,
                    frame_hash: frame.frame_hash,
                    dirty_mask: frame.dirty_mask,
                    elapsed_ms: frame.elapsed_ms,
                    visual_state,
                    image_png_base64,
                    encoded_width,
                    encoded_height,
                })
            }
        }
    }

    pub fn jepa_status(&self) -> JepaStatusResponse {
        self.jepa.status()
    }

    pub fn jepa_set_depth(&mut self, exit_depth: usize) -> Result<JepaStatusResponse, ControlError> {
        let depth = self
            .jepa
            .set_exit_depth(exit_depth)
            .map_err(ControlError::InvalidState)?;
        self.config.jepa.exit_depth = depth;
        Ok(self.jepa.status())
    }

    pub fn jepa_inspect(
        &mut self,
        params: JepaInspectParams,
    ) -> Result<JepaInspectResponse, ControlError> {
        let _ = self.sync_abort_state();
        let target = if params.active_window_only {
            CaptureTarget::ActiveWindow
        } else {
            CaptureTarget::PrimaryScreen
        };
        let frame = match self.os.capture_frame(target, None)? {
            CaptureResult::Changed(f) => f,
            CaptureResult::Unchanged { .. } => {
                return Err(ControlError::InvalidState(
                    "capture returned unchanged when full frame was requested".into(),
                ));
            }
        };
        self.state_seq += 1;
        self.last_frame_bounds = Some(frame.bounds);
        self.overlay.show_dirty_tiles(frame.bounds, frame.dirty_mask);

        let vis = self.jepa.classify_frame_with_opts(
            &frame.bgra,
            frame.width,
            frame.height,
            frame.dirty_mask,
            params.exit_depth,
            params.cold_reset,
        );
        if vis.safety_blocker_detected {
            self.overlay.set_voice_banner(
                Some(format!("SIAN BLOCKER: {}", vis.blocker_flags.join(","))),
                Some(3200),
            );
        }
        let summary = vis.to_summary();
        self.last_visual_state = Some(vis);

        Ok(JepaInspectResponse {
            width: frame.width,
            height: frame.height,
            frame_hash: frame.frame_hash,
            dirty_mask: frame.dirty_mask,
            capture_ms: frame.elapsed_ms,
            visual_state: summary,
        })
    }

    /// Execute one validated canonical `Action` through staleness verification, risk gating,
    /// dry-run enforcement, kill-switch epoch checks, and feel-calibration telemetry.
    pub fn execute_action(
        &mut self,
        params: ExecuteActionParams,
    ) -> Result<ExecuteActionResponse, ControlError> {
        let bump_epoch = !params.from_agent;
        self.execute_action_internal(params, bump_epoch)
    }

    fn execute_action_internal(
        &mut self,
        params: ExecuteActionParams,
        bump_epoch: bool,
    ) -> Result<ExecuteActionResponse, ControlError> {
        let t_total = Instant::now();
        validate_action(&params.action)?;
        let start_abort_ep = self.sync_abort_state()?;

        if bump_epoch {
            self.bump_intent_epoch();
        }
        self.phase = SessionPhase::Executing;

        let effective_dry_run = self.config.safety.dry_run && !params.allow_live;
        let tol_px = self.config.safety.staleness_tolerance_px;

        let mut verify_ms = 0.0;
        let mut stale_retried = false;
        let mut refreshed_snapshot: Option<UiSnapshot> = None;
        let mut target_label: Option<String> = None;
        let mut target_sensitive = false;
        let mut target_bounds: Option<Rect> = None;
        let mut target_point: Option<(i32, i32)> = None;
        let mut low_level_event: Option<LowLevelEvent> = None;
        let action_summary: String;

        match &params.action {
            Action::Press {
                snapshot_id,
                element_id,
            } => {
                let t_v = Instant::now();
                let (resolved_snap, resolved_id, vr) =
                    self.resolve_and_verify(*snapshot_id, *element_id, tol_px, &mut stale_retried, &mut refreshed_snapshot)?;
                verify_ms = t_v.elapsed().as_secs_f64() * 1000.0;
                target_label = Some(vr.live_name.clone());
                target_sensitive = vr.sensitive;
                let center = vr.live_bounds.center();
                target_bounds = Some(vr.live_bounds);
                target_point = Some(center);
                action_summary = format!(
                    "press #{resolved_id} ({} '{}') at ({}, {}) [drift {}px]",
                    vr.live_role, vr.live_name, center.0, center.1, vr.drift_px
                );
                low_level_event = Some(LowLevelEvent::SemanticPress {
                    snapshot_id: resolved_snap,
                    element_id: resolved_id,
                    fallback_center: center,
                });
            }
            Action::SetValue {
                snapshot_id,
                element_id,
                text,
                submit,
            } => {
                let t_v = Instant::now();
                let (resolved_snap, resolved_id, vr) =
                    self.resolve_and_verify(*snapshot_id, *element_id, tol_px, &mut stale_retried, &mut refreshed_snapshot)?;
                verify_ms = t_v.elapsed().as_secs_f64() * 1000.0;
                target_label = Some(vr.live_name.clone());
                target_sensitive = vr.sensitive;
                let center = vr.live_bounds.center();
                target_bounds = Some(vr.live_bounds);
                target_point = Some(center);
                let redacted = if vr.sensitive {
                    "<REDACTED>".to_string()
                } else {
                    format!("'{}'", text)
                };
                action_summary = format!(
                    "set_value #{resolved_id} ({} '{}') = {redacted} (submit={submit})",
                    vr.live_role, vr.live_name
                );
                low_level_event = Some(LowLevelEvent::SemanticSetValue {
                    snapshot_id: resolved_snap,
                    element_id: resolved_id,
                    fallback_center: center,
                    text: text.clone(),
                    submit: *submit,
                });
            }
            Action::PointerClick {
                x,
                y,
                button,
                count,
            } => {
                target_point = Some((*x, *y));
                action_summary = format!("pointer_click {button:?} x{count} at ({x}, {y})");
                low_level_event = Some(LowLevelEvent::PointerClick {
                    x: *x,
                    y: *y,
                    button: *button,
                    count: *count,
                });
            }
            Action::PointerMove { x, y } => {
                target_point = Some((*x, *y));
                action_summary = format!("pointer_move to ({x}, {y})");
                low_level_event = Some(LowLevelEvent::PointerMove { x: *x, y: *y });
            }
            Action::PointerMoveRel { dx, dy } => {
                action_summary = format!("pointer_move_rel ({dx}, {dy})");
                low_level_event = Some(LowLevelEvent::PointerMoveRel { dx: *dx, dy: *dy });
            }
            Action::PointerDrag {
                from_x,
                from_y,
                to_x,
                to_y,
                button,
                duration_ms,
            } => {
                target_point = Some((*to_x, *to_y));
                action_summary = format!(
                    "pointer_drag {button:?} ({from_x},{from_y})->({to_x},{to_y}) ({duration_ms}ms)"
                );
                low_level_event = Some(LowLevelEvent::PointerDrag {
                    from_x: *from_x,
                    from_y: *from_y,
                    to_x: *to_x,
                    to_y: *to_y,
                    button: *button,
                    duration_ms: *duration_ms,
                });
            }
            Action::Scroll {
                dx,
                dy,
                unit,
                at,
                modifiers,
            } => {
                target_point = *at;
                action_summary = if modifiers.is_empty() {
                    format!("scroll dx={dx} dy={dy} ({unit:?})")
                } else {
                    format!("scroll [{}] dx={dx} dy={dy} ({unit:?})", modifiers.join("+"))
                };
                low_level_event = Some(LowLevelEvent::Scroll {
                    dx: *dx,
                    dy: *dy,
                    unit: *unit,
                    at: *at,
                    modifiers: modifiers.clone(),
                });
            }
            Action::KeyChord { keys } => {
                target_point = self.focused_or_window_point();
                action_summary = format!("key_chord [{}]", keys.join("+"));
                low_level_event = Some(LowLevelEvent::KeyChord { keys: keys.clone() });
            }
            Action::KeyHold { keys, hold_ms } => {
                target_point = self.focused_or_window_point();
                action_summary = format!("key_hold [{}] ({hold_ms}ms)", keys.join("+"));
                low_level_event = Some(LowLevelEvent::KeyHold {
                    keys: keys.clone(),
                    hold_ms: *hold_ms,
                });
            }
            Action::TypeText { text } => {
                target_point = self.focused_or_window_point();
                action_summary = format!("type_text ({} chars)", text.chars().count());
                low_level_event = Some(LowLevelEvent::TypeText { text: text.clone() });
            }
            Action::FocusWindow { window_id } => {
                action_summary = format!("focus_window {window_id}");
                low_level_event = Some(LowLevelEvent::FocusWindow {
                    window_id: window_id.clone(),
                });
            }
            Action::WindowControl { op, target } => {
                if *op == eh_core::WindowOp::Focus {
                    if let Some(ref t) = target {
                        target_point = self.os.resolve_focus_target(t);
                    }
                }
                action_summary = match target {
                    Some(t) => format!("{op:?} window '{t}'").to_ascii_lowercase(),
                    None => format!("{op:?} active window").to_ascii_lowercase(),
                };
                low_level_event = Some(LowLevelEvent::WindowControl {
                    op: *op,
                    target: target.clone(),
                });
            }
            Action::LaunchApp { query } => {
                target_point = self.os.resolve_focus_target(query);
                action_summary = format!("launch_app '{query}'");
                low_level_event = Some(LowLevelEvent::LaunchApp {
                    query: query.clone(),
                });
            }
            Action::Wait { ms } => {
                action_summary = format!("wait {ms}ms");
                if !effective_dry_run {
                    std::thread::sleep(Duration::from_millis(*ms as u64));
                }
            }
            Action::Escalate {
                target_tier,
                reason,
                ..
            } => {
                self.phase = SessionPhase::Escalating;
                action_summary = format!("escalate -> Tier {target_tier}: {reason}");
            }
            Action::AskUser { question, .. } => {
                self.phase = SessionPhase::AwaitingConfirm;
                action_summary = format!("ask_user: {question}");
            }
            Action::Complete { summary } => {
                self.phase = SessionPhase::Idle;
                action_summary = format!("complete: {summary}");
            }
        }

        let risk = classify_risk(&params.action, target_label.as_deref(), target_sensitive);
        let action_kind = action_kind_name(&params.action).to_string();
        self.last_action_target_point = target_point;

        // Flow 1 locked TaskSpec pre-approval: only applies to non-sensitive actions whose risk
        // is <= task_spec.preapproved_risk. Password / sensitive:true fields ALWAYS require confirmation!
        let preapproved_by_spec = !target_sensitive
            && !bump_epoch
            && self
                .guided
                .as_ref()
                .filter(|g| g.active && g.mode == ControlMode::Autonomous)
                .and_then(|g| g.task_spec.as_ref())
                .map(|spec| risk <= spec.preapproved_risk)
                .unwrap_or(false);

        // Confirmation gate for Sensitive / Irreversible actions (opt-in via `safety.require_confirmation = true`)
        if self.config.safety.require_confirmation
            && matches!(risk, RiskClass::Sensitive | RiskClass::Irreversible)
            && !params.confirmed
            && !preapproved_by_spec
        {
            self.phase = SessionPhase::AwaitingConfirm;
            self.overlay.show_highlight(
                TargetHighlight {
                    kind: HighlightKind::AwaitingConfirm,
                    bounds: target_bounds,
                    point: target_point,
                    label: action_summary.clone(),
                },
                true,
            );
            let elapsed_ms = round2(t_total.elapsed().as_secs_f64() * 1000.0);
            self.recorder.record(ActionTrace {
                ts_unix_ms: ActionTrace::now_ms(),
                action_kind,
                tier: params.tier,
                confidence: params.confidence,
                risk,
                dry_run: effective_dry_run,
                stale_retried,
                outcome: TraceOutcome::AwaitingConfirm,
                dom_ms: 0.0,
                verify_ms: round2(verify_ms),
                inject_ms: 0.0,
                total_ms: elapsed_ms,
            });
            return Ok(ExecuteActionResponse {
                executed: false,
                dry_run: effective_dry_run,
                risk,
                awaiting_confirm: true,
                stale_retried,
                summary: format!("[CONFIRM REQUIRED: {risk:?}] {action_summary}"),
                elapsed_ms,
                refreshed_snapshot,
            });
        }

        // Dry-run gate: run full pipeline without emitting OS events
        if effective_dry_run {
            self.phase = SessionPhase::Idle;
            self.overlay.show_highlight(
                TargetHighlight {
                    kind: HighlightKind::DryRun,
                    bounds: target_bounds,
                    point: target_point,
                    label: action_summary.clone(),
                },
                false,
            );
            let elapsed_ms = round2(t_total.elapsed().as_secs_f64() * 1000.0);
            self.recorder.record(ActionTrace {
                ts_unix_ms: ActionTrace::now_ms(),
                action_kind,
                tier: params.tier,
                confidence: params.confidence,
                risk,
                dry_run: true,
                stale_retried,
                outcome: TraceOutcome::DryRun,
                dom_ms: 0.0,
                verify_ms: round2(verify_ms),
                inject_ms: 0.0,
                total_ms: elapsed_ms,
            });
            return Ok(ExecuteActionResponse {
                executed: false,
                dry_run: true,
                risk,
                awaiting_confirm: false,
                stale_retried,
                summary: format!("[DRY-RUN] would {action_summary}"),
                elapsed_ms,
                refreshed_snapshot,
            });
        }

        // Re-check global abort epoch immediately before OS injection!
        let cur_abort = abort_epoch();
        if cur_abort != start_abort_ep {
            self.phase = SessionPhase::Idle;
            let _ = self.os.release_all_inputs();
            self.overlay.flash_abort("kill switch race");
            return Err(ControlError::Aborted(cur_abort));
        }

        // Pre-action kinetic choreography: launch the Black-Hole cursor swoop right BEFORE
        // injecting so the user sees the comet arc glide cleanly into the target as it acts!
        let mut animated_cursor_pre = false;
        if let Action::Scroll { dx, dy, at, .. } = &params.action {
            self.overlay.cursor_scroll_flick(*dx, *dy, *at);
            animated_cursor_pre = true;
        } else if let Some(pt) = target_point {
            let ripple = matches!(
                params.action,
                Action::Press { .. }
                    | Action::SetValue { .. }
                    | Action::PointerClick { .. }
                    | Action::PointerDrag { .. }
                    | Action::WindowControl { .. }
                    | Action::LaunchApp { .. }
            );
            self.overlay.cursor_fly_to(
                pt,
                eh_overlay::AgentCursorMood::Acting,
                Some(short_label(&action_summary, 28)),
                ripple,
                false,
            );
            animated_cursor_pre = true;
            if self.overlay.status().enabled && self.os.capabilities().platform != "mock" {
                std::thread::sleep(Duration::from_millis(85));
            }
        }

        let mut inject_ms = 0.0;
        if let Some(ev) = low_level_event {
            let t_inj = Instant::now();
            self.os.inject(ev)?;
            inject_ms = t_inj.elapsed().as_secs_f64() * 1000.0;
        }

        if !animated_cursor_pre {
            self.overlay.show_highlight(
                TargetHighlight {
                    kind: HighlightKind::Live,
                    bounds: target_bounds,
                    point: target_point,
                    label: action_summary.clone(),
                },
                false,
            );
        }

        self.state_seq += 1;
        // Preserve active guided/ACP session state when an agent MCP tool runs mid-turn!
        if params.from_agent && self.has_active_guided_session() {
            self.phase = SessionPhase::Executing;
        } else {
            self.phase = SessionPhase::Idle;
        }
        let elapsed_ms = round2(t_total.elapsed().as_secs_f64() * 1000.0);

        self.recorder.record(ActionTrace {
            ts_unix_ms: ActionTrace::now_ms(),
            action_kind,
            tier: params.tier,
            confidence: params.confidence,
            risk,
            dry_run: false,
            stale_retried,
            outcome: TraceOutcome::Ok,
            dom_ms: 0.0,
            verify_ms: round2(verify_ms),
            inject_ms: round2(inject_ms),
            total_ms: elapsed_ms,
        });

        let resp_summary = format!("[LIVE] {action_summary}");
        self.last_action_summary = action_summary.clone();
        self.last_action_unix_ms = ActionTrace::now_ms();
        Ok(ExecuteActionResponse {
            executed: true,
            dry_run: false,
            risk,
            awaiting_confirm: false,
            stale_retried,
            summary: resp_summary,
            elapsed_ms,
            refreshed_snapshot,
        })
    }

    fn focused_or_window_point(&self) -> Option<(i32, i32)> {
        if let Some(ref snap) = self.last_snapshot {
            if let Some(el) = snap.elements.iter().find(|e| e.focused && e.bounds.is_valid()) {
                return Some(el.bounds.center());
            }
            if snap.window.bounds.is_valid() {
                return Some(snap.window.bounds.center());
            }
        }
        self.os
            .active_window()
            .ok()
            .filter(|w| w.bounds.is_valid())
            .map(|w| w.bounds.center())
    }

    fn resolve_and_verify(
        &mut self,
        snapshot_id: u64,
        element_id: u32,
        tolerance_px: i32,
        stale_retried: &mut bool,
        refreshed_snapshot: &mut Option<UiSnapshot>,
    ) -> Result<(u64, u32, eh_os::VerifyResult), ControlError> {
        let effective_snap = if snapshot_id == 0 {
            self.last_snapshot
                .as_ref()
                .map(|s| s.snapshot_id)
                .unwrap_or(0)
        } else {
            snapshot_id
        };

        let eref_res = self.os.lookup_element_ref(effective_snap, element_id);
        match eref_res {
            Ok(eref) => match self.os.verify_element(&eref, tolerance_px) {
                Ok(vr) => Ok((effective_snap, element_id, vr)),
                Err(OsError::StaleElement { .. }) => {
                    // Single bounded staleness retry: re-snapshot and re-match ONLY if unique (role, name) exists!
                    *stale_retried = true;
                    let fresh = self.snapshot_dom(None, None)?;
                    let matches: Vec<u32> = fresh
                        .elements
                        .iter()
                        .filter(|e| e.role == eref.expected_role && e.name == eref.expected_name)
                        .map(|e| e.id)
                        .collect();
                    *refreshed_snapshot = Some(fresh.clone());
                    if matches.len() == 1 {
                        let new_id = matches[0];
                        let new_ref = self.os.lookup_element_ref(fresh.snapshot_id, new_id)?;
                        let vr = self.os.verify_element(&new_ref, tolerance_px)?;
                        Ok((fresh.snapshot_id, new_id, vr))
                    } else {
                        Err(ControlError::Os(OsError::StaleElement {
                            element_id,
                            reason: format!(
                                "element shifted and fresh snapshot had {} matching '{}' nodes",
                                matches.len(),
                                eref.expected_name
                            ),
                        }))
                    }
                }
                Err(e) => Err(ControlError::Os(e)),
            },
            Err(e) => Err(ControlError::Os(e)),
        }
    }

    // -------------------------------------------------------------------------
    // Phase 2: Tier 2 Vision Fallback & Flow 2 (`Prompt + Live Guide`) Steering
    // -------------------------------------------------------------------------

    /// Observe the current desktop frame for SIAN Tier 1.5 (when loaded) and/or Tier 2 vision
    /// fallback (`Clean`, `Som`, or `Auto && (snap.dom_opaque || vis.dom_opaque_visual)`).
    fn observe_visual_state(
        &mut self,
        snap: Option<&UiSnapshot>,
        mode: VisionFallbackMode,
        run_verify: bool,
    ) -> (Option<CapturedFrame>, Option<ScreenVisualState>) {
        let need_vision_for_t2 = match mode {
            VisionFallbackMode::Off => false,
            VisionFallbackMode::Clean | VisionFallbackMode::Som => true,
            VisionFallbackMode::Auto => snap
                .map(|s| {
                    s.dom_opaque
                        || is_visual_creative_or_game_app(&s.window.app, &s.window.title)
                })
                .unwrap_or(true),
        };
        let jepa_on_this_step = self.jepa.is_loaded()
            && (need_vision_for_t2
                || self.config.jepa.run_on_dom_steps
                || self.config.jepa.auto_pause_on_blocker);
        if !need_vision_for_t2 && !jepa_on_this_step {
            return (None, None);
        }

        let captured = match self.os.capture_frame(CaptureTarget::ActiveWindow, None) {
            Ok(CaptureResult::Changed(frame)) => Some(frame),
            _ => match self.os.capture_frame(CaptureTarget::PrimaryScreen, None) {
                Ok(CaptureResult::Changed(frame)) => Some(frame),
                _ => None,
            },
        };

        let Some(frame) = captured else {
            return (None, None);
        };
        self.last_frame_bounds = Some(frame.bounds);
        self.overlay.show_dirty_tiles(frame.bounds, frame.dirty_mask);

        let vis = if jepa_on_this_step {
            let v = if run_verify && self.jepa_pending_verify {
                self.jepa_pending_verify = false;
                let (vis, _) = self.jepa.verify_post_action(
                    &frame.bgra,
                    frame.width,
                    frame.height,
                    frame.dirty_mask,
                );
                vis
            } else {
                self.jepa
                    .classify_frame(&frame.bgra, frame.width, frame.height, frame.dirty_mask)
            };
            self.last_visual_state = Some(v.clone());
            Some(v)
        } else {
            None
        };

        let dom_is_sparse = snap.map(|s| s.elements.len() < 4).unwrap_or(true);
        let keep_frame_for_t2 = need_vision_for_t2
            || (mode == VisionFallbackMode::Auto
                && dom_is_sparse
                && vis.as_ref().map(|v| v.dom_opaque_visual).unwrap_or(false));

        if keep_frame_for_t2 {
            (Some(frame), vis)
        } else {
            (None, vis)
        }
    }

    /// Prepare a single-shot Tier 2 request (for `eh/tier2.plan` or Tier 1 -> Tier 2 voice escalation).
    pub fn prepare_single_tier2_request(
        &mut self,
        prompt: &str,
        vision_override: Option<VisionFallbackMode>,
    ) -> Result<LlmActionRequest, ControlError> {
        let abort_ep = self.sync_abort_state()?;
        let snap = self.snapshot_dom(None, None).ok();
        let mode = vision_override.unwrap_or(self.config.tier2.vision_mode);
        let (frame, vis) = self.observe_visual_state(snap.as_ref(), mode, false);
        let ep = self.bump_intent_epoch();
        self.phase = SessionPhase::Escalating;

        let tag = if frame.is_some() {
            "T2 VISION THINKING..."
        } else {
            "T2 THINKING..."
        };
        self.overlay.set_voice_banner(Some(tag.into()), None);

        let mut constraints = Vec::new();
        if let Some(win_list) = self.open_windows_constraint() {
            constraints.push(win_list);
        }
        if let Some(ref v) = vis {
            constraints.push(v.needle_tag.clone());
        }

        Ok(LlmActionRequest {
            session_id: 0,
            intent_epoch: ep,
            state_seq: self.state_seq,
            abort_epoch: abort_ep,
            goal: prompt.trim().to_string(),
            utterance: Some(prompt.trim().to_string()),
            constraints,
            history: vec![],
            snapshot: snap,
            frame,
            vision_mode: mode,
            opaque_use_som: self.config.tier2.opaque_use_som,
            failed_actions: vec![],
            retry_temp_bump: 0,
        })
    }

    /// Apply a completed single-shot Tier 2 response with strict `intent_epoch` + `abort_epoch`
    /// verification to guarantee zero silent double-execution.
    pub fn apply_single_tier2_result(
        &mut self,
        req_intent_epoch: u64,
        req_abort_epoch: u64,
        res: LlmActionResponse,
        execute: bool,
        confirmed: bool,
        allow_live: bool,
    ) -> Tier2PlanResponse {
        let _ = self.sync_abort_state();
        let stale = req_intent_epoch != self.current_intent_epoch()
            || req_abort_epoch != abort_epoch();

        let mut executions = Vec::new();
        if execute && !stale {
            for act in &res.actions {
                if matches!(act, Action::Escalate { .. } | Action::AskUser { .. } | Action::Complete { .. }) {
                    continue;
                }
                if req_intent_epoch != self.current_intent_epoch() || req_abort_epoch != abort_epoch() {
                    break;
                }
                match self.execute_action_internal(
                    ExecuteActionParams {
                        action: act.clone(),
                        tier: 2,
                        confidence: res.confidence,
                        confirmed,
                        allow_live,
                        from_agent: false,
                    },
                    false,
                ) {
                    Ok(er) => {
                        let stop = er.awaiting_confirm;
                        if er.awaiting_confirm {
                            self.pending_confirm = Some((
                                act.clone(),
                                2,
                                res.confidence,
                                allow_live,
                                er.summary.clone(),
                            ));
                        }
                        executions.push(er);
                        if stop {
                            break;
                        }
                    }
                    Err(e) => {
                        executions.push(ExecuteActionResponse {
                            executed: false,
                            dry_run: self.config.safety.dry_run && !allow_live,
                            risk: RiskClass::Reversible,
                            awaiting_confirm: false,
                            stale_retried: false,
                            summary: format!("[ERROR] {e}"),
                            elapsed_ms: 0.0,
                            refreshed_snapshot: None,
                        });
                        break;
                    }
                }
            }
        }

        if self.phase == SessionPhase::Escalating {
            self.phase = SessionPhase::Idle;
        }
        if executions.is_empty() {
            let speed_str = res
                .decode_tok_s
                .map(|t| format!(", {:.0}t/s", t))
                .unwrap_or_default();
            self.overlay.set_voice_banner(
                Some(format!(
                    "T2 ({:.0}ms{speed_str}): {}",
                    res.elapsed_ms,
                    res.decision.to_ascii_uppercase()
                )),
                Some(480),
            );
        }

        Tier2PlanResponse {
            decision: if stale { "cancelled_stale".into() } else { res.decision },
            confidence: res.confidence,
            rationale: res.rationale,
            actions: res.actions,
            used_vision: res.used_vision,
            vision_style: res.vision_style,
            elapsed_ms: res.elapsed_ms,
            prefill_tok_s: res.prefill_tok_s,
            decode_tok_s: res.decode_tok_s,
            prompt_tokens: res.prompt_tokens,
            completion_tokens: res.completion_tokens,
            executions,
        }
    }

    /// Start a Flow 2 (`Prompt + Live Guide`) session and return the initial Tier 2 planning request.
    pub fn start_guided_session(
        &mut self,
        params: SessionStartParams,
    ) -> (SessionStatusResponse, Option<LlmActionRequest>) {
        self.start_guided_session_opts(params, false)
    }

    /// Start a Flow 2 (`Prompt + Live Guide`) session, optionally reusing the just-captured
    /// DOM snapshot (saves 40–100 ms when escalating directly from live voice routing).
    pub fn start_guided_session_opts(
        &mut self,
        params: SessionStartParams,
        reuse_last_snapshot: bool,
    ) -> (SessionStatusResponse, Option<LlmActionRequest>) {
        let abort_ep = self.sync_abort_state().unwrap_or_else(|_| abort_epoch());
        self.loop_detector.reset();
        self.pending_confirm = None;

        let sid = self.next_session_id;
        self.next_session_id += 1;
        let ep = self.bump_intent_epoch();
        let max_steps = params
            .max_steps
            .unwrap_or(self.config.safety.max_steps_per_task)
            .clamp(1, 200);
        let vision_mode = params.vision_mode.unwrap_or(self.config.tier2.vision_mode);

        let snap = if reuse_last_snapshot && self.last_snapshot.is_some() {
            self.last_snapshot.clone()
        } else {
            self.snapshot_dom(None, None).ok()
        };
        let effective_vision_mode = if self.config.primary_brain == eh_core::PrimaryBrain::Acp
            && self.config.acp.allow_screenshots
            && vision_mode != VisionFallbackMode::Off
        {
            VisionFallbackMode::Clean
        } else {
            vision_mode
        };
        let (frame, vis) = self.observe_visual_state(snap.as_ref(), effective_vision_mode, false);
        let used_vision = frame.is_some();

        let goal = params.prompt.trim().to_string();
        let initial_state_sig = (
            snap.as_ref().map(|s| s.hash.clone()).unwrap_or_else(|| "none".into()),
            frame.as_ref().map(|f| f.frame_hash),
        );
        let mut session = GuidedSession {
            session_id: sid,
            mode: params.mode,
            goal: goal.clone(),
            allow_live: params.allow_live || !self.config.safety.dry_run,
            vision_mode,
            max_steps,
            step_count: 0,
            active: true,
            inflight_epoch: Some(ep),
            cancelled_decodes: 0,
            stale_dropped: 0,
            constraints: vec![],
            history: vec![format!("START GOAL: {goal}")],
            pending_question: None,
            last_plan_summary: None,
            completed_summary: None,
            task_spec: None,
            last_state_sig: Some(initial_state_sig),
            last_action_fingerprint: None,
            last_action_was_dom: false,
            failed_actions_here: Vec::new(),
            consecutive_blocked_rejects: 0,
            consecutive_no_progress: 0,
            last_window_sig: None,
            same_window_action_streak: (None, 0),
        };

        // SIAN Tier 1.5 real-time safety-blocker watchdog (UAC / login / CAPTCHA)
        if let Some(ref v) = vis {
            if v.safety_blocker_detected && self.config.jepa.auto_pause_on_blocker {
                let blockers = v.blocker_flags.join(", ");
                session.inflight_epoch = None;
                session.push_history(format!(
                    "SIAN SAFETY BLOCKER ({blockers}): paused before planning"
                ));
                session.last_plan_summary = Some(format!(
                    "Paused: SIAN safety blocker detected [{blockers}]"
                ));
                self.guided = Some(session);
                self.phase = SessionPhase::Paused;
                self.overlay.set_voice_banner(
                    Some(format!("SIAN BLOCKER ({blockers}) — PAUSED")),
                    None,
                );
                return (self.session_status(), None);
            }
        }

        self.guided = Some(session);
        self.phase = SessionPhase::Planning;

        self.overlay
            .cursor_start_thinking(Some(self.active_brain_thinking_label()));
        self.overlay.set_voice_banner(
            Some(format!(
                "GUIDED [0/{max_steps}]{}: \"{}\"",
                if used_vision { " VISION" } else { "" },
                short_label(&goal, 34)
            )),
            None,
        );

        let mut req_constraints = Vec::new();
        if let Some(win_list) = self.open_windows_constraint() {
            req_constraints.push(win_list);
        }
        if let Some(ref v) = vis {
            req_constraints.push(v.needle_tag.clone());
        }

        let req = LlmActionRequest {
            session_id: sid,
            intent_epoch: ep,
            state_seq: self.state_seq,
            abort_epoch: abort_ep,
            goal,
            utterance: None,
            constraints: req_constraints,
            history: vec![],
            snapshot: snap,
            frame,
            vision_mode,
            opaque_use_som: self.config.tier2.opaque_use_som,
            failed_actions: vec![],
            retry_temp_bump: 0,
        };

        (self.session_status(), Some(req))
    }

    /// Inject a live voice or keyboard steering nudge into Flow 2 (`Prompt + Live Guide`).
    /// Immediately bumps `intent_epoch` to cancel any stale in-flight Tier 2 decode.
    pub fn steer_session(
        &mut self,
        params: SessionSteerParams,
    ) -> (SessionSteerResponse, Option<LlmActionRequest>) {
        let abort_ep = self.sync_abort_state().unwrap_or_else(|_| abort_epoch());
        let text = params.text.trim().to_string();
        let lower = text.to_ascii_lowercase();
        let feel = self.config.feel.clone();

        // 1. Hard Override ("stop", "abort", "halt") -> instant global abort + cancel session
        if matches!(
            lower.as_str(),
            "stop" | "abort" | "halt" | "emergency stop" | "kill switch" | "stop everything"
        ) {
            let had_inflight = self
                .guided
                .as_ref()
                .and_then(|g| g.inflight_epoch)
                .is_some();
            self.abort_now("steering hard override");
            return (
                SessionSteerResponse {
                    accepted: true,
                    kind: SteerKind::HardOverride,
                    intent_epoch: self.current_intent_epoch(),
                    cancelled_inflight: had_inflight,
                    phase: self.phase,
                    message: "Hard override: aborted active session and released inputs".into(),
                    executions: vec![],
                },
                None,
            );
        }

        // 2. Pause / Resume controls
        if matches!(lower.as_str(), "pause" | "wait" | "hold on" | "freeze") {
            let had_inflight = self
                .guided
                .as_ref()
                .and_then(|g| g.inflight_epoch)
                .is_some();
            let _ = self.pause_session();
            return (
                SessionSteerResponse {
                    accepted: true,
                    kind: SteerKind::Pause,
                    intent_epoch: self.current_intent_epoch(),
                    cancelled_inflight: had_inflight,
                    phase: self.phase,
                    message: "Paused guided session and cancelled in-flight planning".into(),
                    executions: vec![],
                },
                None,
            );
        }

        if matches!(lower.as_str(), "resume" | "continue" | "go ahead") {
            let (_st, req) = self.resume_session();
            return (
                SessionSteerResponse {
                    accepted: req.is_some(),
                    kind: SteerKind::Resume,
                    intent_epoch: self.current_intent_epoch(),
                    cancelled_inflight: false,
                    phase: self.phase,
                    message: if req.is_some() {
                        "Resumed guided session".into()
                    } else {
                        "No paused session to resume".into()
                    },
                    executions: vec![],
                },
                req,
            );
        }

        // 3. Confirm / Cancel pending risk gate or AskUser question
        if matches!(
            lower.as_str(),
            "confirm" | "approve" | "yes" | "yes confirm" | "proceed"
        ) && (self.pending_confirm.is_some()
            || self
                .guided
                .as_ref()
                .and_then(|g| g.pending_question.as_ref())
                .is_some())
        {
            let (_st, execs, req) = self.answer_session(SessionAnswerParams {
                approve: true,
                answer: Some(text),
                allow_live: params.allow_live,
            });
            return (
                SessionSteerResponse {
                    accepted: true,
                    kind: SteerKind::Confirm,
                    intent_epoch: self.current_intent_epoch(),
                    cancelled_inflight: false,
                    phase: self.phase,
                    message: "Confirmed pending action/question".into(),
                    executions: execs,
                },
                req,
            );
        }

        if matches!(lower.as_str(), "cancel" | "deny" | "never mind" | "nevermind")
            && self.pending_confirm.is_some()
        {
            let (_st, execs, req) = self.answer_session(SessionAnswerParams {
                approve: false,
                answer: None,
                allow_live: params.allow_live,
            });
            return (
                SessionSteerResponse {
                    accepted: true,
                    kind: SteerKind::Cancel,
                    intent_epoch: self.current_intent_epoch(),
                    cancelled_inflight: false,
                    phase: self.phase,
                    message: "Cancelled pending action; session paused".into(),
                    executions: execs,
                },
                req,
            );
        }

        if self.guided.as_ref().map(|g| !g.active).unwrap_or(true) {
            return (
                SessionSteerResponse {
                    accepted: false,
                    kind: SteerKind::ConstraintUpdate,
                    intent_epoch: self.current_intent_epoch(),
                    cancelled_inflight: false,
                    phase: self.phase,
                    message: "No active guided session to steer (start one with `eh-cli guide start`)".into(),
                    executions: vec![],
                },
                None,
            );
        }

        // Non-destructive preemption: bump intent_epoch immediately to cancel any stale Bonsai decode!
        let new_ep = self.bump_intent_epoch();
        self.phase = SessionPhase::Steering;
        let mut cancelled_inflight = false;
        let session_allow_live = self
            .guided
            .as_ref()
            .map(|g| g.allow_live)
            .unwrap_or(false);
        let eff_live = params.allow_live || session_allow_live;

        if let Some(ref mut g) = self.guided {
            if g.inflight_epoch.take().is_some() {
                g.cancelled_decodes += 1;
                cancelled_inflight = true;
            }
            g.pending_question = None;
        }

        // 4. Direct Correction: if the nudge matches a fast Tier 0 reflex or active-app voice profile
        // ("click #4", "click", "scroll down", "drag right 200", "split clip", "undo"),
        // execute it immediately (< 5 ms), log it into history so Tier 2 doesn't fight the user, and re-plan!
        let snap_for_t0 = self.last_snapshot.clone();
        let active_win_for_t0 = self
            .os
            .active_window()
            .ok()
            .or_else(|| snap_for_t0.as_ref().map(|s| s.window.clone()));
        if let Some(t0_dec) = eh_router::parse_tier0_with_context(
            &text,
            snap_for_t0.as_ref(),
            active_win_for_t0.as_ref(),
            Some(self.router.profiles()),
            &feel,
        ) {
            if let [Action::AskUser { question, options }] = t0_dec.actions.as_slice() {
                self.ask_guided_question(question, options);
                return (
                    SessionSteerResponse {
                        accepted: true,
                        kind: SteerKind::DirectCorrection,
                        intent_epoch: new_ep,
                        cancelled_inflight,
                        phase: self.phase,
                        message: question.clone(),
                        executions: vec![],
                    },
                    None,
                );
            }
            let direct_actions: Vec<Action> = match t0_dec.special {
                Some(SpecialCommand::ClickHere { button, count }) => {
                    let pt = self
                        .os
                        .cursor_position()
                        .or_else(|| {
                            self.os
                                .active_window()
                                .ok()
                                .filter(|w| w.bounds.is_valid())
                                .map(|w| w.bounds.center())
                        })
                        .unwrap_or((640, 360));
                    vec![Action::PointerClick {
                        x: pt.0,
                        y: pt.1,
                        button,
                        count,
                    }]
                }
                Some(SpecialCommand::DragRel {
                    dx,
                    dy,
                    button,
                    duration_ms,
                }) => {
                    let pt = self
                        .os
                        .cursor_position()
                        .or_else(|| {
                            self.os
                                .active_window()
                                .ok()
                                .filter(|w| w.bounds.is_valid())
                                .map(|w| w.bounds.center())
                        })
                        .unwrap_or((640, 360));
                    vec![Action::PointerDrag {
                        from_x: pt.0,
                        from_y: pt.1,
                        to_x: pt.0.saturating_add(dx),
                        to_y: pt.1.saturating_add(dy),
                        button,
                        duration_ms,
                    }]
                }
                None => t0_dec.actions.clone(),
                _ => vec![],
            };
            if !direct_actions.is_empty() {
                let mut execs = Vec::new();
                let mut summaries = Vec::new();
                let mut awaiting = false;
                for act in &direct_actions {
                    match self.execute_action_internal(
                        ExecuteActionParams {
                            action: act.clone(),
                            tier: 0,
                            confidence: t0_dec.confidence,
                            confirmed: false,
                            allow_live: eff_live,
                            from_agent: false,
                        },
                        false,
                    ) {
                        Ok(er) => {
                            summaries.push(er.summary.clone());
                            if er.awaiting_confirm {
                                awaiting = true;
                                self.pending_confirm = Some((
                                    act.clone(),
                                    0,
                                    t0_dec.confidence,
                                    eff_live,
                                    er.summary.clone(),
                                ));
                            }
                            execs.push(er);
                            if awaiting {
                                break;
                            }
                        }
                        Err(e) => {
                            summaries.push(format!("err: {e}"));
                            execs.push(ExecuteActionResponse {
                                executed: false,
                                dry_run: self.config.safety.dry_run && !eff_live,
                                risk: RiskClass::Reversible,
                                awaiting_confirm: false,
                                stale_retried: false,
                                summary: format!("[STEER ERROR] {e}"),
                                elapsed_ms: 0.0,
                                refreshed_snapshot: None,
                            });
                        }
                    }
                }

                if let Some(ref mut g) = self.guided {
                    g.push_history(format!(
                        "USER DIRECT CORRECTION: '{}' -> {}",
                        text,
                        summaries.join("; ")
                    ));
                }
                self.overlay.set_voice_banner(
                    Some(format!("STEER T0: \"{}\"", short_label(&text, 34))),
                    Some(2600),
                );

                let next_req = if awaiting {
                    None
                } else {
                    self.build_guided_request_for_epoch(new_ep, abort_ep, Some(text.clone()))
                };

                return (
                    SessionSteerResponse {
                        accepted: true,
                        kind: SteerKind::DirectCorrection,
                        intent_epoch: new_ep,
                        cancelled_inflight,
                        phase: self.phase,
                        message: format!(
                            "Applied direct correction '{}' and scheduled re-plan (epoch {new_ep})",
                            text
                        ),
                        executions: execs,
                    },
                    next_req,
                );
            }
        }

        // 5. Constraint / Guidance Update: append to live session constraints and immediately re-plan!
        if let Some(ref mut g) = self.guided {
            g.constraints.push(text.clone());
            g.push_history(format!("USER CONSTRAINT: {text}"));
        }
        self.overlay.set_voice_banner(
            Some(format!("STEER: \"{}\"", short_label(&text, 36))),
            None,
        );

        let next_req = self.build_guided_request_for_epoch(new_ep, abort_ep, Some(text.clone()));
        (
            SessionSteerResponse {
                accepted: true,
                kind: SteerKind::ConstraintUpdate,
                intent_epoch: new_ep,
                cancelled_inflight,
                phase: self.phase,
                message: format!(
                    "Merged live constraint '{}' (cancelled_inflight={cancelled_inflight}, epoch={new_ep})",
                    text
                ),
                executions: vec![],
            },
            next_req,
        )
    }

    pub fn pause_session(&mut self) -> SessionStatusResponse {
        self.bump_intent_epoch();
        if let Some(ref mut g) = self.guided {
            if g.inflight_epoch.take().is_some() {
                g.cancelled_decodes += 1;
            }
            if g.active {
                self.phase = SessionPhase::Paused;
                g.push_history("SESSION PAUSED".into());
                self.overlay
                    .set_voice_banner(Some("GUIDED: PAUSED".into()), None);
            }
        }
        self.session_status()
    }

    pub fn resume_session(&mut self) -> (SessionStatusResponse, Option<LlmActionRequest>) {
        let abort_ep = self.sync_abort_state().unwrap_or_else(|_| abort_epoch());
        let can_resume = self.guided.as_ref().map(|g| g.active).unwrap_or(false)
            && matches!(self.phase, SessionPhase::Paused | SessionPhase::Steering);
        if !can_resume {
            return (self.session_status(), None);
        }
        let ep = self.bump_intent_epoch();
        let req = self.build_guided_request_for_epoch(ep, abort_ep, None);
        (self.session_status(), req)
    }

    pub fn answer_session(
        &mut self,
        params: SessionAnswerParams,
    ) -> (SessionStatusResponse, Vec<ExecuteActionResponse>, Option<LlmActionRequest>) {
        let abort_ep = self.sync_abort_state().unwrap_or_else(|_| abort_epoch());
        let mut executions = Vec::new();

        if let Some((act, tier, conf, orig_live, summary)) = self.pending_confirm.take() {
            if params.approve {
                let eff_live = params.allow_live || orig_live;
                match self.execute_action_internal(
                    ExecuteActionParams {
                        action: act,
                        tier,
                        confidence: conf,
                        confirmed: true,
                        allow_live: eff_live,
                        from_agent: false,
                    },
                    false,
                ) {
                    Ok(er) => {
                        if let Some(ref mut g) = self.guided {
                            g.step_count += 1;
                            g.push_history(format!("CONFIRMED & EXECUTED: {}", er.summary));
                        }
                        executions.push(er);
                    }
                    Err(e) => {
                        executions.push(ExecuteActionResponse {
                            executed: false,
                            dry_run: self.config.safety.dry_run && !eff_live,
                            risk: RiskClass::Irreversible,
                            awaiting_confirm: false,
                            stale_retried: false,
                            summary: format!("[CONFIRM ERROR] {e}"),
                            elapsed_ms: 0.0,
                            refreshed_snapshot: None,
                        });
                    }
                }
                let next_req = if self.has_active_guided_session() {
                    let ep = self.bump_intent_epoch();
                    self.build_guided_request_for_epoch(ep, abort_ep, None)
                } else {
                    None
                };
                return (self.session_status(), executions, next_req);
            } else {
                if let Some(ref mut g) = self.guided {
                    g.push_history(format!("USER DENIED CONFIRMATION: {summary}"));
                }
                self.phase = if self.has_active_guided_session() {
                    SessionPhase::Paused
                } else {
                    SessionPhase::Idle
                };
                return (self.session_status(), executions, None);
            }
        }

        if let Some(ans) = params.answer {
            if let Some(ref mut g) = self.guided {
                if g.active {
                    g.pending_question = None;
                    g.constraints.push(format!("Answer: {ans}"));
                    g.push_history(format!("USER ANSWER: {ans}"));
                    let ep = self.bump_intent_epoch();
                    let req = self.build_guided_request_for_epoch(ep, abort_ep, Some(ans));
                    return (self.session_status(), executions, req);
                }
            }
        }

        (self.session_status(), executions, None)
    }

    fn ask_guided_question(&mut self, question: &str, options: &[String]) {
        if let Some(ref mut g) = self.guided {
            g.pending_question = Some((question.to_string(), options.to_vec()));
            g.last_plan_summary = Some(format!("AskUser: {question}"));
            g.push_history(format!("ASK USER: {question}"));
        }
        self.phase = SessionPhase::AwaitingConfirm;
        self.overlay
            .set_voice_banner(Some(format!("ASK: {}", short_label(question, 38))), None);
    }

    pub fn session_status(&mut self) -> SessionStatusResponse {
        let _ = self.sync_abort_state();
        let pending_confirm_summary = self
            .pending_confirm
            .as_ref()
            .map(|(_, _, _, _, s)| s.clone());

        if let Some(ref g) = self.guided {
            SessionStatusResponse {
                active: g.active,
                session_id: g.session_id,
                mode: g.mode,
                phase: self.phase,
                goal: g.goal.clone(),
                intent_epoch: self.current_intent_epoch(),
                state_seq: self.state_seq,
                step_count: g.step_count,
                max_steps: g.max_steps,
                inflight_tier2: g.inflight_epoch.is_some(),
                cancelled_decodes: g.cancelled_decodes,
                stale_dropped: g.stale_dropped,
                constraints: g.constraints.clone(),
                recent_history: g.history.iter().rev().take(8).rev().cloned().collect(),
                pending_question: g.pending_question.as_ref().map(|(q, _)| q.clone()),
                pending_options: g
                    .pending_question
                    .as_ref()
                    .map(|(_, o)| o.clone())
                    .unwrap_or_default(),
                pending_confirm_summary,
                last_plan_summary: g.last_plan_summary.clone(),
                completed_summary: g.completed_summary.clone(),
                task_spec: g.task_spec.clone(),
            }
        } else {
            SessionStatusResponse {
                active: false,
                session_id: 0,
                mode: ControlMode::Voice,
                phase: self.phase,
                goal: String::new(),
                intent_epoch: self.current_intent_epoch(),
                state_seq: self.state_seq,
                step_count: 0,
                max_steps: self.config.safety.max_steps_per_task,
                inflight_tier2: false,
                cancelled_decodes: 0,
                stale_dropped: 0,
                constraints: vec![],
                recent_history: vec![],
                pending_question: None,
                pending_options: vec![],
                pending_confirm_summary,
                last_plan_summary: None,
                completed_summary: None,
                task_spec: None,
            }
        }
    }

    /// Apply an async Tier 2 plan result to the active Guided Session.
    /// Guarantees **zero silent double-execution** if `intent_epoch` or `abort_epoch` advanced.
    pub fn apply_guided_tier2_result(
        &mut self,
        session_id: u64,
        req_intent_epoch: u64,
        req_abort_epoch: u64,
        result: Result<LlmActionResponse, LlmError>,
    ) -> GuidedStepOutcome {
        let _ = self.sync_abort_state();

        let matches_active = self
            .guided
            .as_ref()
            .map(|g| g.active && g.session_id == session_id)
            .unwrap_or(false);
        if !matches_active {
            return GuidedStepOutcome::Idle;
        }

        // Strict epoch guard: discard stale inference results completely!
        if req_intent_epoch != self.current_intent_epoch() || req_abort_epoch != abort_epoch() {
            if let Some(ref mut g) = self.guided {
                if !matches!(result, Err(LlmError::Cancelled)) {
                    g.stale_dropped += 1;
                }
            }
            tracing::info!(
                session_id,
                req_intent_epoch,
                current_epoch = self.current_intent_epoch(),
                "Dropped stale Tier 2 decode cleanly (preempted)"
            );
            return GuidedStepOutcome::Idle;
        }

        if let Some(ref mut g) = self.guided {
            g.inflight_epoch = None;
        }

        let plan = match result {
            Ok(p) => p,
            Err(LlmError::Cancelled) => {
                return GuidedStepOutcome::Idle;
            }
            Err(LlmError::InvalidOutput(msg)) => {
                let (capped, deadlock) = if let Some(ref mut g) = self.guided {
                    g.step_count += 1;
                    g.consecutive_no_progress = g.consecutive_no_progress.saturating_add(1);
                    g.push_history(format!(
                        "INVALID JSON OUTPUT (reply with ONE valid JSON object only): {}",
                        short_label(&msg, 90)
                    ));
                    g.last_plan_summary = Some("Retrying after invalid model JSON".into());
                    (g.step_count >= g.max_steps, g.consecutive_no_progress >= 5)
                } else {
                    (true, true)
                };
                if capped || deadlock {
                    if let Some(ref mut g) = self.guided {
                        g.active = false;
                        g.completed_summary = Some(if deadlock {
                            "Stopped: could not complete after repeated invalid plans".into()
                        } else {
                            "Stopped after reaching step cap".into()
                        });
                    }
                    self.phase = SessionPhase::Idle;
                    self.overlay.set_voice_banner(Some("ERR: STOPPED".into()), Some(480));
                    return GuidedStepOutcome::Idle;
                }
                self.phase = SessionPhase::Planning;
                return GuidedStepOutcome::ScheduleNextStep {
                    session_id,
                    expected_epoch: req_intent_epoch,
                    delay_ms: 100,
                };
            }
            Err(e) => {
                let raw_err = e.to_string();
                let lc_err = raw_err.to_ascii_lowercase();
                let friendly = if lc_err.contains("authentication required") || lc_err.contains("acp login") {
                    "Antigravity login needed — run `eh-cli acp login`".to_string()
                } else if matches!(e, LlmError::NotFound(_) | LlmError::Disabled) {
                    "No AI model configured — click ⚙ Settings (AGY Gemini Helium, Nanbeige, or Bonsai)".to_string()
                } else {
                    format!("AI error: {}", short_label(&raw_err, 88))
                };
                tracing::warn!(session_id, error = %raw_err, "Guided session failed; returning cleanly to Idle");
                if let Some(ref mut g) = self.guided {
                    g.active = false;
                    g.inflight_epoch = None;
                    g.last_plan_summary = Some(friendly.clone());
                    g.completed_summary = Some(friendly.clone());
                    g.push_history(format!("PLANNER ERROR: {raw_err}"));
                }
                self.last_action_summary = friendly.clone();
                self.last_action_unix_ms = ActionTrace::now_ms();
                self.phase = SessionPhase::Idle;
                self.overlay.cursor_hide();
                self.overlay.set_voice_banner(
                    Some(short_label(&friendly, 48)),
                    Some(4000),
                );
                return GuidedStepOutcome::Idle;
            }
        };

        // Model requested pixels ("need_vision"): immediately upgrade session to Clean screenshots & re-plan!
        if plan.decision == "need_vision" {
            if let Some(ref mut g) = self.guided {
                g.vision_mode = VisionFallbackMode::Clean;
                g.failed_actions_here.clear();
                g.consecutive_blocked_rejects = 0;
                g.last_action_fingerprint = None;
                g.last_state_sig = None;
                g.last_plan_summary = Some("Switching to Clean vision screenshots".into());
                g.push_history(format!(
                    "VISION ENABLED (model requested screenshot: {})",
                    plan.rationale
                ));
            }
            self.phase = SessionPhase::Planning;
            return GuidedStepOutcome::ScheduleNextStep {
                session_id,
                expected_epoch: req_intent_epoch,
                delay_ms: 10,
            };
        }

        // Hard runtime anti-loop guardrail: if the first action in the plan is ALREADY known to
        // cause 0% change on this exact unchanged screen, reject it in 0 ms (no OS inject, no
        // settle wait) and immediately re-plan with bumped sampling temperature!
        if plan.decision == "actions" {
            let blocked_dup = plan
                .actions
                .first()
                .and_then(action_fingerprint)
                .filter(|fp| {
                    self.guided
                        .as_ref()
                        .map(|g| g.failed_actions_here.contains(fp))
                        .unwrap_or(false)
                });
            if let Some(dup_fp) = blocked_dup {
                let (capped, deadlock) = if let Some(ref mut g) = self.guided {
                    g.consecutive_blocked_rejects = g.consecutive_blocked_rejects.saturating_add(1);
                    g.consecutive_no_progress = g.consecutive_no_progress.saturating_add(1);
                    g.step_count += 1;
                    g.last_action_fingerprint = None;
                    g.last_plan_summary = Some(format!("Skipped blocked repeat: {dup_fp}"));
                    g.push_history(format!(
                        "REJECTED DUPLICATE: '{dup_fp}' ALREADY failed with 0% change on this screen — pick a DIFFERENT action!"
                    ));
                    (g.step_count >= g.max_steps, g.consecutive_no_progress >= 5)
                } else {
                    (true, true)
                };
                if capped || deadlock {
                    if let Some(ref mut g) = self.guided {
                        g.active = false;
                        g.completed_summary = Some(if deadlock {
                            "Stopped: no further progress on this screen".into()
                        } else {
                            "Finished after reaching step cap".into()
                        });
                    }
                    self.phase = SessionPhase::Idle;
                    self.overlay.set_voice_banner(Some("DONE: NO PROGRESS".into()), Some(480));
                    return GuidedStepOutcome::Idle;
                }
                self.phase = SessionPhase::Planning;
                return GuidedStepOutcome::ScheduleNextStep {
                    session_id,
                    expected_epoch: req_intent_epoch,
                    delay_ms: 10,
                };
            }
        }

        let allow_live = self
            .guided
            .as_ref()
            .map(|g| g.allow_live || !self.config.safety.dry_run)
            .unwrap_or(!self.config.safety.dry_run);
        let t2_thresh = self.config.feel.t2_confidence_threshold;

        // Low-confidence check -> escalate to Tier 3 if configured; never auto-pause in default pilot mode!
        if plan.decision == "actions" && plan.confidence < t2_thresh {
            let reason = format!(
                "Tier 2 low confidence ({:.2} < {:.2}): {}",
                plan.confidence, t2_thresh, plan.rationale
            );
            if let Some(esc) = self.try_build_tier3_escalation(session_id, req_intent_epoch, req_abort_epoch, reason.clone()) {
                return esc;
            }
            if let Some(ref mut g) = self.guided {
                g.push_history(format!("LOW CONFIDENCE (continuing): {reason}"));
            }
        }

        let mut step_summaries = Vec::new();
        let mut last_executed_action: Option<Action> = None;
        for act in &plan.actions {
            if req_intent_epoch != self.current_intent_epoch() || req_abort_epoch != abort_epoch() {
                if let Some(ref mut g) = self.guided {
                    g.stale_dropped += 1;
                }
                return GuidedStepOutcome::Idle;
            }

            match act {
                Action::Complete { summary } => {
                    if let Some(ref mut g) = self.guided {
                        g.active = false;
                        g.completed_summary = Some(summary.clone());
                        g.last_plan_summary = Some(format!("Complete: {summary}"));
                        g.push_history(format!("COMPLETE: {summary}"));
                    }
                    self.last_action_summary = summary.clone();
                    self.last_action_unix_ms = ActionTrace::now_ms();
                    self.phase = SessionPhase::Idle;
                    self.overlay.set_voice_banner(
                        Some(format!("GUIDED DONE: {}", short_label(summary, 36))),
                        Some(480),
                    );
                    return GuidedStepOutcome::Idle;
                }
                Action::AskUser { question, options } => {
                    self.ask_guided_question(question, options);
                    return GuidedStepOutcome::Idle;
                }
                Action::Escalate {
                    target_tier,
                    reason,
                    ..
                } => {
                    if *target_tier >= 3 {
                        if let Some(esc) = self.try_build_tier3_escalation(
                            session_id,
                            req_intent_epoch,
                            req_abort_epoch,
                            reason.clone(),
                        ) {
                            return esc;
                        }
                    }
                    if let Some(ref mut g) = self.guided {
                        g.last_plan_summary =
                            Some(format!("Escalated -> Tier {target_tier}: {reason}"));
                        g.push_history(format!("ESCALATE T{target_tier}: {reason}"));
                    }
                    self.phase = SessionPhase::Paused;
                    self.overlay.set_voice_banner(
                        Some(format!("NEEDS T{target_tier}: {}", short_label(reason, 32))),
                        None,
                    );
                    return GuidedStepOutcome::Idle;
                }
                _ => match self.execute_action_internal(
                    ExecuteActionParams {
                        action: act.clone(),
                        tier: 2,
                        confidence: plan.confidence,
                        confirmed: false,
                        allow_live,
                        from_agent: false,
                    },
                    false,
                ) {
                    Ok(er) => {
                        step_summaries.push(er.summary.clone());
                        if er.awaiting_confirm {
                            self.pending_confirm = Some((
                                act.clone(),
                                2,
                                plan.confidence,
                                allow_live,
                                er.summary.clone(),
                            ));
                            if let Some(ref mut g) = self.guided {
                                g.last_plan_summary = Some(er.summary.clone());
                                g.push_history(format!("AWAITING CONFIRM: {}", er.summary));
                            }
                            return GuidedStepOutcome::Idle;
                        }
                        if let Some(ref mut g) = self.guided {
                            g.step_count += 1;
                            g.push_history(format!("STEP {}: {}", g.step_count, er.summary));
                        }
                        last_executed_action = Some(act.clone());
                    }
                    Err(ControlError::Aborted(_)) => {
                        return GuidedStepOutcome::Idle;
                    }
                    Err(e) => {
                        let deadlock = if let Some(ref mut g) = self.guided {
                            g.step_count += 1;
                            g.consecutive_no_progress = g.consecutive_no_progress.saturating_add(1);
                            g.push_history(format!("ACTION ERROR (retrying with fresh snapshot): {e}"));
                            g.last_plan_summary = Some(format!("Retrying after error: {e}"));
                            g.consecutive_no_progress >= 5
                        } else {
                            true
                        };
                        if deadlock {
                            if let Some(ref mut g) = self.guided {
                                g.active = false;
                                g.completed_summary = Some(format!("Stopped after repeated errors: {e}"));
                            }
                            self.phase = SessionPhase::Idle;
                            self.overlay.set_voice_banner(Some("ERR: COULD NOT COMPLETE".into()), Some(480));
                            return GuidedStepOutcome::Idle;
                        }
                        step_summaries.push(format!("retry after error: {e}"));
                        break;
                    }
                },
            }
        }

        // Verify step budget before scheduling next step
        let (step_count, max_steps) = match self.guided.as_mut() {
            Some(g) => {
                g.last_action_fingerprint = last_executed_action.as_ref().and_then(action_fingerprint);
                g.last_action_was_dom = matches!(
                    last_executed_action,
                    Some(Action::Press { .. } | Action::SetValue { .. })
                );
                g.last_plan_summary = Some(format!(
                    "{} ({:.0}ms{})",
                    step_summaries.join("; "),
                    plan.elapsed_ms,
                    plan.decode_tok_s
                        .map(|t| format!(", {:.0}t/s", t))
                        .unwrap_or_default()
                ));
                (g.step_count, g.max_steps)
            }
            None => return GuidedStepOutcome::Idle,
        };

        if step_count >= max_steps {
            if let Some(ref mut g) = self.guided {
                g.active = false;
                g.completed_summary = Some(format!("Finished after reaching step cap ({max_steps})"));
                g.push_history(format!("STEP CAP REACHED ({max_steps}); FINISHED"));
            }
            self.phase = SessionPhase::Idle;
            self.overlay.set_voice_banner(
                Some(format!("DONE (reached {max_steps} steps)")),
                Some(480),
            );
            return GuidedStepOutcome::Idle;
        }

        // Latency-hidden SIAN P_dyn(Z_t, a_t) -> Z_hat_{t+1} prediction queued before settle wait
        if self.jepa.is_loaded() {
            if let Some(ref act) = last_executed_action {
                let bounds = self
                    .last_frame_bounds
                    .or_else(|| self.last_snapshot.as_ref().map(|s| s.window.bounds))
                    .unwrap_or(Rect {
                        x: 0,
                        y: 0,
                        w: 1920,
                        h: 1080,
                    });
                self.jepa_pending_verify = self.jepa.predict_action(
                    act,
                    self.last_action_target_point,
                    bounds,
                    self.config.os.post_action_settle_ms,
                );
            }
        }

        self.phase = SessionPhase::Verifying;
        GuidedStepOutcome::ScheduleNextStep {
            session_id,
            expected_epoch: req_intent_epoch,
            delay_ms: self.config.os.post_action_settle_ms,
        }
    }

    /// Called after `post_action_settle_ms` to capture the next observation and dispatch Tier 2.
    pub fn prepare_guided_next_step(
        &mut self,
        session_id: u64,
        expected_epoch: u64,
    ) -> Option<LlmActionRequest> {
        let abort_ep = self.sync_abort_state().ok()?;
        let valid = self
            .guided
            .as_ref()
            .map(|g| g.active && g.session_id == session_id && g.inflight_epoch.is_none())
            .unwrap_or(false);
        if !valid || self.current_intent_epoch() != expected_epoch {
            return None;
        }
        if matches!(
            self.phase,
            SessionPhase::Paused | SessionPhase::AwaitingConfirm | SessionPhase::Aborted
        ) {
            return None;
        }

        self.build_guided_request_for_epoch(expected_epoch, abort_ep, None)
    }

    fn build_guided_request_for_epoch(
        &mut self,
        epoch: u64,
        abort_ep: u64,
        utterance: Option<String>,
    ) -> Option<LlmActionRequest> {
        let (
            sid,
            goal,
            mut vision_mode,
            constraints,
            history,
            step_count,
            max_steps,
            last_action_was_dom,
            prev_state_sig,
            prev_action_fp,
        ) = {
            let g = self.guided.as_ref()?;
            if !g.active {
                return None;
            }
            (
                g.session_id,
                g.goal.clone(),
                g.vision_mode,
                g.constraints.clone(),
                g.history.clone(),
                g.step_count,
                g.max_steps,
                g.last_action_was_dom,
                g.last_state_sig.clone(),
                g.last_action_fingerprint.clone(),
            )
        };

        // Fast-path: in Clean vision mode on the exact same foreground window after a non-DOM
        // action (e.g. keyboard/arrow keys in a browser game or canvas), reuse the cached DOM
        // snapshot (< 0.1 ms) instead of paying 60-120 ms per move to re-walk Chrome/Edge UIA!
        let can_reuse_dom = vision_mode == VisionFallbackMode::Clean
            && utterance.is_none()
            && !last_action_was_dom
            && self.last_snapshot.as_ref().map(|last| {
                self.os
                    .active_window()
                    .map(|w| w.id == last.window.id && w.title == last.window.title)
                    .unwrap_or(false)
            }).unwrap_or(false);

        let snap = if can_reuse_dom {
            self.last_snapshot.clone()
        } else {
            self.snapshot_dom(None, None).ok()
        };

        // Optional Flow 1 TaskSpec allowed-apps boundary check (opt-in via `safety.enforce_allowed_apps = true`)
        if self.config.safety.enforce_allowed_apps {
            if let Some(ref s) = snap {
                let blocked_app = self
                    .guided
                    .as_ref()
                    .and_then(|g| g.task_spec.as_ref())
                    .filter(|spec| !spec.allowed_apps.is_empty())
                    .map(|spec| {
                        let cur = s.window.app.to_ascii_lowercase();
                        !spec.allowed_apps.iter().any(|allowed| {
                            let a = allowed.to_ascii_lowercase();
                            cur == a || cur.contains(&a) || a.contains(&cur)
                        })
                    })
                    .unwrap_or(false);
                if blocked_app {
                    if let Some(ref mut g) = self.guided {
                        g.push_history(format!(
                            "ALLOWED-APP GUARD: active window '{}' outside TaskSpec allowed_apps; paused",
                            s.window.app
                        ));
                        g.last_plan_summary = Some(format!(
                            "Paused: active app '{}' outside locked TaskSpec allowed_apps",
                            s.window.app
                        ));
                    }
                    self.phase = SessionPhase::Paused;
                    self.overlay.set_voice_banner(
                        Some(format!("PAUSED: APP '{}' NOT ALLOWED", short_label(&s.window.app, 20))),
                        None,
                    );
                    return None;
                }
            }
        }

        let effective_vision_mode = if self.config.primary_brain == eh_core::PrimaryBrain::Acp
            && self.config.acp.allow_screenshots
            && vision_mode != VisionFallbackMode::Off
        {
            VisionFallbackMode::Clean
        } else {
            vision_mode
        };
        let (mut frame, mut vis) =
            self.observe_visual_state(snap.as_ref(), effective_vision_mode, true);

        // SIAN Tier 1.5 real-time safety-blocker watchdog (UAC / login / CAPTCHA)
        if let Some(ref v) = vis {
            if let Some(outcome) = v.last_verify {
                if !matches!(outcome, VerifyOutcome::OkExpected | VerifyOutcome::Unavailable) {
                    if let Some(ref mut g) = self.guided {
                        g.push_history(format!(
                            "SIAN H2 VERIFY: {:?} (conf={:.2})",
                            outcome,
                            v.last_verify_confidence.unwrap_or(0.0)
                        ));
                    }
                }
            }
            if v.safety_blocker_detected && self.config.jepa.auto_pause_on_blocker {
                let blockers = v.blocker_flags.join(", ");
                if let Some(ref mut g) = self.guided {
                    g.push_history(format!(
                        "SIAN SAFETY BLOCKER ({blockers}): paused before planning"
                    ));
                    g.last_plan_summary = Some(format!(
                        "Paused: SIAN safety blocker detected [{blockers}]"
                    ));
                }
                self.phase = SessionPhase::Paused;
                self.overlay.set_voice_banner(
                    Some(format!("SIAN BLOCKER ({blockers}) — PAUSED")),
                    None,
                );
                return None;
            }
        }

        // Instant Step-1 no-op detection + same-state loop handling:
        // Compare `(dom_hash, frame_hash)` + `dirty_mask.dirty_count == 0` against the previous step.
        // If an action left the screen 100% unchanged, immediately record it in `failed_actions_here`
        // so the model (and our hard guardrail) NEVER repeats dead moves!
        let mut req_history = history;
        let cur_dom_hash = snap
            .as_ref()
            .map(|s| s.hash.clone())
            .unwrap_or_else(|| "none".into());
        let cur_frame_hash = frame.as_ref().map(|f| f.frame_hash);
        let dirty_zero = frame
            .as_ref()
            .map(|f| f.dirty_mask.dirty_count == 0)
            .unwrap_or(true);

        if utterance.is_none() {
            let same_as_prev = prev_state_sig
                .as_ref()
                .map(|(prev_dom, prev_frame)| {
                    *prev_dom == cur_dom_hash
                        && (*prev_frame == cur_frame_hash || (frame.is_some() && dirty_zero))
                })
                .unwrap_or(false);

            let cur_win_sig = snap
                .as_ref()
                .map(|s| (s.window.app.clone(), s.window.title.clone()));
            let same_window = cur_win_sig.is_some()
                && self
                    .guided
                    .as_ref()
                    .and_then(|g| g.last_window_sig.as_ref())
                    == cur_win_sig.as_ref();

            // Detect repeating the EXACT same non-movement action (e.g. `window_control Focus 'explorer'`
            // or `press #12`) on the exact same unchanged `(app, title)` window EVEN IF `dom_hash` jitters!
            let jitter_repeat_fp = if !same_as_prev && same_window {
                if let Some(ref fp) = prev_action_fp {
                    let is_repeatable_nav =
                        fp.starts_with("key_chord") || fp.starts_with("scroll");
                    if !is_repeatable_nav {
                        if let Some(ref mut g) = self.guided {
                            if g.same_window_action_streak.0.as_deref() == Some(fp.as_str()) {
                                g.same_window_action_streak.1 =
                                    g.same_window_action_streak.1.saturating_add(1);
                            } else {
                                g.same_window_action_streak = (Some(fp.clone()), 1);
                            }
                            if g.same_window_action_streak.1 >= 2 {
                                Some(fp.clone())
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                if !same_window {
                    if let Some(ref mut g) = self.guided {
                        g.same_window_action_streak = (None, 0);
                    }
                }
                None
            };
            if let Some(ref mut g) = self.guided {
                g.last_window_sig = cur_win_sig;
            }

            if same_as_prev || jitter_repeat_fp.is_some() {
                if let Some(fp) = jitter_repeat_fp.or(prev_action_fp) {
                    let deadlock = if let Some(ref mut g) = self.guided {
                        if !g.failed_actions_here.contains(&fp) {
                            g.failed_actions_here.push(fp.clone());
                        }
                        g.consecutive_no_progress = g.consecutive_no_progress.saturating_add(1);
                        let msg = format!(
                            "NO-OP: '{fp}' had no effect on this window — DO NOT repeat it"
                        );
                        g.push_history(msg.clone());
                        req_history.push(msg);
                        g.consecutive_no_progress >= 5
                    } else {
                        false
                    };
                    if deadlock {
                        if let Some(ref mut g) = self.guided {
                            g.active = false;
                            g.completed_summary =
                                Some("Stopped: repeated actions caused no change".into());
                            g.last_plan_summary = g.completed_summary.clone();
                        }
                        self.phase = SessionPhase::Idle;
                        self.overlay
                            .set_voice_banner(Some("DONE: NO CHANGE".into()), Some(480));
                        return None;
                    }
                }
            } else if let Some(ref mut g) = self.guided {
                g.failed_actions_here.clear();
                g.consecutive_blocked_rejects = 0;
                // Only clear no-progress streak when a real previous action actually changed the screen!
                if prev_action_fp.is_some() {
                    g.consecutive_no_progress = 0;
                }
            }

            let sig = format!("{}:{}", cur_dom_hash, cur_frame_hash.unwrap_or(0));
            let limit = self.config.safety.same_state_loop_limit;
            if limit > 0 {
                if self.loop_detector.observe(sig, limit) {
                    if let Some(ref mut g) = self.guided {
                        g.push_history("LOOP DETECTED: identical UI state repeated; paused".into());
                        g.last_plan_summary = Some("Loop detected; paused for user guidance".into());
                    }
                    self.phase = SessionPhase::Paused;
                    self.overlay.set_voice_banner(
                        Some("GUIDED PAUSED: LOOP DETECTED".into()),
                        None,
                    );
                    return None;
                }
            } else if self.loop_detector.observe(sig, 2) {
                let mut switched_vision = false;
                if vision_mode == VisionFallbackMode::Auto && frame.is_none() {
                    if let Some(ref mut g) = self.guided {
                        g.vision_mode = VisionFallbackMode::Clean;
                        g.push_history("AUTO-VISION: screen unchanged in DOM mode; switching to live screenshots".into());
                    }
                    vision_mode = VisionFallbackMode::Clean;
                    let (new_frame, new_vis) =
                        self.observe_visual_state(snap.as_ref(), VisionFallbackMode::Clean, false);
                    frame = new_frame;
                    if new_vis.is_some() {
                        vis = new_vis;
                    }
                    switched_vision = true;
                }
                if switched_vision {
                    let hint = "NOTE: switched to live screenshot vision because previous DOM step left screen unchanged".to_string();
                    if let Some(ref mut g) = self.guided {
                        g.push_history(hint.clone());
                    }
                    req_history.push(hint);
                }
                self.loop_detector.reset();
            }
        } else if let Some(ref mut g) = self.guided {
            g.failed_actions_here.clear();
            g.consecutive_blocked_rejects = 0;
        }

        let mut req_constraints = constraints;
        if let Some(win_list) = self.open_windows_constraint() {
            req_constraints.push(win_list);
        }
        if let Some(ref v) = vis {
            req_constraints.push(v.needle_tag.clone());
        }

        let updated_frame_hash = frame.as_ref().map(|f| f.frame_hash);
        let (failed_actions, retry_temp_bump) = if let Some(ref mut g) = self.guided {
            g.inflight_epoch = Some(epoch);
            g.last_state_sig = Some((cur_dom_hash, updated_frame_hash));
            g.last_action_fingerprint = None;
            (g.failed_actions_here.clone(), g.consecutive_blocked_rejects)
        } else {
            (vec![], 0)
        };
        self.phase = SessionPhase::Planning;
        self.overlay.set_voice_banner(
            Some(format!(
                "GUIDED [{step_count}/{max_steps}]{}: planning...",
                if frame.is_some() { " VISION" } else { "" }
            )),
            None,
        );

        Some(LlmActionRequest {
            session_id: sid,
            intent_epoch: epoch,
            state_seq: self.state_seq,
            abort_epoch: abort_ep,
            goal,
            utterance,
            constraints: req_constraints,
            history: req_history,
            snapshot: snap,
            frame,
            vision_mode,
            opaque_use_som: self.config.tier2.opaque_use_som,
            failed_actions,
            retry_temp_bump,
        })
    }

    // -------------------------------------------------------------------------
    // Phase 3: Tier 3 Escalation Recovery & Flow 1 (`Autonomous E2E` PreflightQA)
    // -------------------------------------------------------------------------

    fn try_build_tier3_escalation(
        &mut self,
        session_id: u64,
        expected_epoch: u64,
        abort_ep: u64,
        reason: String,
    ) -> Option<GuidedStepOutcome> {
        let policy = self
            .guided
            .as_ref()
            .and_then(|g| g.task_spec.as_ref())
            .map(|s| s.escalation_policy)
            .unwrap_or_else(|| {
                if self.config.tier3.enabled {
                    EscalationPolicy::AllowTier3Api
                } else if self.config.acp.enabled {
                    EscalationPolicy::AllowAcp
                } else {
                    EscalationPolicy::LocalOnly
                }
            });

        let prefer_acp = match policy {
            EscalationPolicy::LocalOnly => return None,
            EscalationPolicy::AllowTier3Api => {
                if !self.config.tier3.enabled {
                    return None;
                }
                false
            }
            EscalationPolicy::AllowAcp => {
                if self.config.acp.enabled {
                    true
                } else if self.config.tier3.enabled {
                    false
                } else {
                    return None;
                }
            }
        };

        let (goal, vision_mode, constraints, history) = {
            let g = self.guided.as_mut()?;
            g.inflight_epoch = Some(expected_epoch);
            g.push_history(format!("ESCALATED TO TIER 3: {reason}"));
            (
                g.goal.clone(),
                g.vision_mode,
                g.constraints.clone(),
                g.history.clone(),
            )
        };

        let snap = self.last_snapshot.clone();
        let (frame, vis) = self.observe_visual_state(snap.as_ref(), vision_mode, false);
        let mut req_constraints = constraints;
        if let Some(win_list) = self.open_windows_constraint() {
            req_constraints.push(win_list);
        }
        if let Some(ref v) = vis {
            req_constraints.push(v.needle_tag.clone());
        }
        self.phase = SessionPhase::Escalating;
        self.overlay.set_voice_banner(
            Some(if prefer_acp {
                "TIER 3 (ACP): RECOVERING...".into()
            } else {
                "TIER 3 (API): RECOVERING...".into()
            }),
            None,
        );

        let req = LlmActionRequest {
            session_id,
            intent_epoch: expected_epoch,
            state_seq: self.state_seq,
            abort_epoch: abort_ep,
            goal,
            utterance: Some(format!("Tier 2 escalated because: {reason}")),
            constraints: req_constraints,
            history,
            snapshot: snap,
            frame,
            vision_mode,
            opaque_use_som: self.config.tier2.opaque_use_som,
            failed_actions: self
                .guided
                .as_ref()
                .map(|g| g.failed_actions_here.clone())
                .unwrap_or_default(),
            retry_temp_bump: self
                .guided
                .as_ref()
                .map(|g| g.consecutive_blocked_rejects)
                .unwrap_or(0),
        };

        Some(GuidedStepOutcome::EscalateToTier3 {
            session_id,
            expected_epoch,
            req,
            prefer_acp,
            reason,
        })
    }

    /// Apply a completed single-shot Tier 3 API result through `eh-safety` & epoch checks.
    pub fn apply_single_tier3_result(
        &mut self,
        req_intent_epoch: u64,
        req_abort_epoch: u64,
        res: Tier3ActionResult,
        execute: bool,
        confirmed: bool,
        allow_live: bool,
    ) -> Tier3PlanResponse {
        let _ = self.sync_abort_state();
        let stale = req_intent_epoch != self.current_intent_epoch()
            || req_abort_epoch != abort_epoch();

        let mut executions = Vec::new();
        if execute && !stale {
            for act in &res.actions {
                if matches!(
                    act,
                    Action::Escalate { .. } | Action::AskUser { .. } | Action::Complete { .. }
                ) {
                    continue;
                }
                if req_intent_epoch != self.current_intent_epoch()
                    || req_abort_epoch != abort_epoch()
                {
                    break;
                }
                match self.execute_action_internal(
                    ExecuteActionParams {
                        action: act.clone(),
                        tier: 3,
                        confidence: res.confidence,
                        confirmed,
                        allow_live,
                        from_agent: false,
                    },
                    false,
                ) {
                    Ok(er) => {
                        let stop = er.awaiting_confirm;
                        if er.awaiting_confirm {
                            self.pending_confirm = Some((
                                act.clone(),
                                3,
                                res.confidence,
                                allow_live,
                                er.summary.clone(),
                            ));
                        }
                        executions.push(er);
                        if stop {
                            break;
                        }
                    }
                    Err(e) => {
                        executions.push(ExecuteActionResponse {
                            executed: false,
                            dry_run: self.config.safety.dry_run && !allow_live,
                            risk: RiskClass::Reversible,
                            awaiting_confirm: false,
                            stale_retried: false,
                            summary: format!("[ERROR] {e}"),
                            elapsed_ms: 0.0,
                            refreshed_snapshot: None,
                        });
                        break;
                    }
                }
            }
        }

        if self.phase == SessionPhase::Escalating {
            self.phase = SessionPhase::Idle;
        }
        self.overlay.set_voice_banner(
            Some(format!(
                "T3 {} ({:.0}ms): {}",
                res.provider,
                res.elapsed_ms,
                res.decision.to_ascii_uppercase()
            )),
            Some(3000),
        );

        Tier3PlanResponse {
            provider: res.provider,
            model: res.model,
            decision: if stale {
                "cancelled_stale".into()
            } else {
                res.decision
            },
            confidence: res.confidence,
            rationale: res.rationale,
            actions: res.actions,
            used_vision: res.used_vision,
            vision_blocked_by_privacy: res.vision_blocked_by_privacy,
            elapsed_ms: res.elapsed_ms,
            prompt_tokens: res.prompt_tokens,
            completion_tokens: res.completion_tokens,
            executions,
        }
    }

    /// Apply a Tier 3 escalation recovery plan back into the active Flow 1 / Flow 2 session,
    /// then return control to local Tiers 0–2 as soon as the sub-plan executes!
    pub fn apply_guided_tier3_result(
        &mut self,
        session_id: u64,
        req_intent_epoch: u64,
        req_abort_epoch: u64,
        result: Result<Tier3ActionResult, Tier3Error>,
    ) -> GuidedStepOutcome {
        let converted = match result {
            Ok(t3) => Ok(LlmActionResponse {
                decision: t3.decision,
                confidence: t3.confidence.max(self.config.feel.t2_confidence_threshold),
                rationale: format!("[Tier 3 {}] {}", t3.provider, t3.rationale),
                actions: t3.actions,
                used_vision: t3.used_vision,
                vision_style: if t3.used_vision {
                    Some("tier3".into())
                } else {
                    None
                },
                elapsed_ms: t3.elapsed_ms,
                prefill_tok_s: None,
                decode_tok_s: None,
                prompt_tokens: t3.prompt_tokens,
                completion_tokens: t3.completion_tokens,
            }),
            Err(Tier3Error::Cancelled) => Err(LlmError::Cancelled),
            Err(e) => Err(LlmError::Http(e.to_string())),
        };
        // Temporarily mark escalation so Tier 3 never infinite-loops back to Tier 3 on Action::Escalate
        let is_escalate = converted
            .as_ref()
            .map(|r| r.actions.iter().any(|a| matches!(a, Action::Escalate { .. })))
            .unwrap_or(false);
        if is_escalate {
            if let Some(ref mut g) = self.guided {
                g.inflight_epoch = None;
                g.push_history("TIER 3 DECLINED / ESCALATED: paused for user".into());
            }
            self.phase = SessionPhase::Paused;
            self.overlay
                .set_voice_banner(Some("T3 PAUSED: NEEDS HUMAN".into()), None);
            return GuidedStepOutcome::Idle;
        }
        self.apply_guided_tier2_result(session_id, req_intent_epoch, req_abort_epoch, converted)
    }

    /// Start Flow 1 (`Autonomous E2E`) in `SessionPhase::PreflightQa` (max 3 concise rounds).
    pub fn start_autonomous_preflight(
        &mut self,
        params: AutoStartParams,
        synthesis: Option<PreflightSynthesis>,
    ) -> PreflightStatusResponse {
        let _ = self.sync_abort_state();
        self.bump_intent_epoch();
        self.loop_detector.reset();
        self.pending_confirm = None;

        let sid = self.next_session_id;
        self.next_session_id += 1;
        let goal = params.prompt.trim().to_string();
        let max_steps = params
            .max_steps
            .unwrap_or(self.config.safety.max_steps_per_task)
            .clamp(1, 200);
        let vision_mode = params.vision_mode.unwrap_or(self.config.tier2.vision_mode);
        let escalation_policy = params.escalation_policy.unwrap_or_else(|| {
            if self.config.acp.enabled {
                EscalationPolicy::AllowAcp
            } else if self.config.tier3.enabled {
                EscalationPolicy::AllowTier3Api
            } else {
                EscalationPolicy::LocalOnly
            }
        });

        let snap = self.snapshot_dom(None, None).ok();
        let active_app_hint = snap
            .as_ref()
            .map(|s| s.window.app.clone())
            .filter(|a| !a.is_empty());

        let mut pf = PreflightSession {
            session_id: sid,
            goal: goal.clone(),
            max_steps,
            vision_mode,
            escalation_policy,
            allow_live: params.allow_live || !self.config.safety.dry_run,
            round: 1,
            rounds: Vec::new(),
            proposed_spec: None,
            locked_spec: None,
        };

        let require_conf = self.config.safety.require_confirmation;
        let enforce_apps = self.config.safety.enforce_allowed_apps;

        if params.skip_qa {
            pf.proposed_spec = Some(synthesize_task_spec(&pf, vec![], vec![], require_conf));
        } else if let Some(syn) = synthesis {
            if syn.needs_clarification && !syn.questions.is_empty() {
                pf.rounds.push(PreflightRound {
                    round: 1,
                    questions: syn.questions,
                    answers: BTreeMap::new(),
                });
            } else {
                pf.proposed_spec = Some(synthesize_task_spec(
                    &pf,
                    syn.success_criteria,
                    syn.suggested_allowed_apps,
                    require_conf,
                ));
            }
        } else if require_conf || enforce_apps {
            let qs = build_heuristic_preflight_questions(&goal, active_app_hint.as_deref());
            if qs.is_empty() {
                pf.proposed_spec = Some(synthesize_task_spec(&pf, vec![], vec![], require_conf));
            } else {
                pf.rounds.push(PreflightRound {
                    round: 1,
                    questions: qs,
                    answers: BTreeMap::new(),
                });
            }
        } else {
            pf.proposed_spec = Some(synthesize_task_spec(&pf, vec![], vec![], false));
        }

        self.phase = SessionPhase::PreflightQa;
        self.preflight = Some(pf);
        self.overlay.set_voice_banner(
            Some(format!(
                "PREFLIGHT Q&A: \"{}\"",
                short_label(&goal, 34)
            )),
            None,
        );
        self.preflight_status()
    }

    /// Record user answers for the active Flow 1 `PreflightQA` round (hard capped at 3 rounds).
    pub fn answer_autonomous_preflight(
        &mut self,
        params: AutoAnswerParams,
    ) -> Result<PreflightStatusResponse, ControlError> {
        let _ = self.sync_abort_state();
        let pf = self
            .preflight
            .as_mut()
            .ok_or_else(|| ControlError::InvalidState("no active Flow 1 PreflightQA session".into()))?;

        if let Some(cur_round) = pf.rounds.last_mut() {
            for (k, v) in params.answers {
                if !v.trim().is_empty() {
                    cur_round.answers.insert(k, v.trim().to_string());
                }
            }
            if let Some(ff) = params.freeform {
                let clean = ff.trim();
                if !clean.is_empty() {
                    // Attach freeform answer to the first unanswered question (or "notes")
                    let target_id = cur_round
                        .questions
                        .iter()
                        .find(|q| !cur_round.answers.contains_key(&q.id))
                        .map(|q| q.id.clone())
                        .unwrap_or_else(|| "notes".into());
                    cur_round.answers.insert(target_id, clean.to_string());
                }
            }

            let missing: Vec<PreflightQuestion> = cur_round
                .questions
                .iter()
                .filter(|q| q.required && !cur_round.answers.contains_key(&q.id))
                .cloned()
                .collect();

            let require_conf = self.config.safety.require_confirmation;
            if !missing.is_empty() && pf.round < MAX_PREFLIGHT_ROUNDS {
                pf.round += 1;
                pf.rounds.push(PreflightRound {
                    round: pf.round,
                    questions: missing,
                    answers: BTreeMap::new(),
                });
            } else {
                pf.proposed_spec = Some(synthesize_task_spec(pf, vec![], vec![], require_conf));
            }
        } else {
            let require_conf = self.config.safety.require_confirmation;
            pf.proposed_spec = Some(synthesize_task_spec(pf, vec![], vec![], require_conf));
        }

        self.overlay.set_voice_banner(
            Some(if self.preflight.as_ref().and_then(|p| p.proposed_spec.as_ref()).is_some() {
                "PREFLIGHT READY — APPROVE TASK SPEC".into()
            } else {
                format!("PREFLIGHT ROUND {}/{}", self.preflight.as_ref().map(|p| p.round).unwrap_or(1), MAX_PREFLIGHT_ROUNDS)
            }),
            None,
        );
        Ok(self.preflight_status())
    }

    /// Lock the Flow 1 `TaskSpec` and launch uninterrupted autonomous execution!
    pub fn approve_autonomous_task(
        &mut self,
        params: AutoApproveParams,
    ) -> Result<(PreflightStatusResponse, SessionStatusResponse, LlmActionRequest), ControlError> {
        let abort_ep = self.sync_abort_state()?;
        let mut pf = self
            .preflight
            .take()
            .ok_or_else(|| ControlError::InvalidState("no active Flow 1 PreflightQA session to approve".into()))?;

        let require_conf = self.config.safety.require_confirmation;
        let mut spec = pf
            .proposed_spec
            .clone()
            .unwrap_or_else(|| synthesize_task_spec(&pf, vec![], vec![], require_conf));
        if let Some(r) = params.preapproved_risk {
            spec.preapproved_risk = r;
        }
        if let Some(ms) = params.max_steps {
            spec.max_steps = ms.clamp(1, 200);
        }
        if let Some(apps) = params.allowed_apps {
            spec.allowed_apps = apps;
        }
        if let Some(esc) = params.escalation_policy {
            spec.escalation_policy = esc;
        }
        if let Some(live) = params.allow_live {
            spec.allow_live = live;
        }
        spec.locked_at_unix_ms = ActionTrace::now_ms();
        pf.locked_spec = Some(spec.clone());
        pf.proposed_spec = Some(spec.clone());

        let sid = pf.session_id;
        let ep = self.bump_intent_epoch();
        self.loop_detector.reset();
        self.pending_confirm = None;

        let mut constraints = Vec::new();
        if !spec.success_criteria.is_empty() {
            constraints.push(format!("SUCCESS CRITERIA: {}", spec.success_criteria.join("; ")));
        }
        if !spec.allowed_apps.is_empty() {
            constraints.push(format!("ALLOWED APPS ONLY: {}", spec.allowed_apps.join(", ")));
        }
        for qa in &spec.qa_summary {
            constraints.push(format!("PREFLIGHT: {qa}"));
        }

        let session = GuidedSession {
            session_id: sid,
            mode: ControlMode::Autonomous,
            goal: spec.goal.clone(),
            allow_live: spec.allow_live,
            vision_mode: spec.vision_mode,
            max_steps: spec.max_steps,
            step_count: 0,
            active: true,
            inflight_epoch: None,
            cancelled_decodes: 0,
            stale_dropped: 0,
            constraints,
            history: vec![format!(
                "LOCKED TASK SPEC: goal='{}' preapproved={:?} escalation={:?} max_steps={}",
                spec.goal, spec.preapproved_risk, spec.escalation_policy, spec.max_steps
            )],
            pending_question: None,
            last_plan_summary: Some("TaskSpec locked; starting autonomous E2E run".into()),
            completed_summary: None,
            task_spec: Some(spec.clone()),
            last_state_sig: None,
            last_action_fingerprint: None,
            last_action_was_dom: false,
            failed_actions_here: Vec::new(),
            consecutive_blocked_rejects: 0,
            consecutive_no_progress: 0,
            last_window_sig: None,
            same_window_action_streak: (None, 0),
        };

        self.preflight = Some(pf);
        self.guided = Some(session);

        let req = self
            .build_guided_request_for_epoch(ep, abort_ep, None)
            .ok_or_else(|| {
                let reason = self
                    .guided
                    .as_ref()
                    .and_then(|g| g.last_plan_summary.clone())
                    .unwrap_or_else(|| {
                        "autonomous session blocked immediately (active app outside allowed_apps, SIAN safety blocker, or loop guard)".into()
                    });
                ControlError::InvalidState(reason)
            })?;

        self.overlay.set_voice_banner(
            Some(format!(
                "AUTO E2E [0/{}]: \"{}\"",
                spec.max_steps,
                short_label(&spec.goal, 32)
            )),
            None,
        );

        Ok((self.preflight_status(), self.session_status(), req))
    }

    pub fn preflight_status(&mut self) -> PreflightStatusResponse {
        let _ = self.sync_abort_state();
        if let Some(ref pf) = self.preflight {
            let questions = if pf.proposed_spec.is_some() {
                vec![]
            } else {
                pf.rounds
                    .last()
                    .map(|r| r.questions.clone())
                    .unwrap_or_default()
            };
            PreflightStatusResponse {
                active: pf.locked_spec.is_none(),
                session_id: pf.session_id,
                phase: self.phase,
                goal: pf.goal.clone(),
                round: pf.round,
                max_rounds: MAX_PREFLIGHT_ROUNDS,
                ready_to_lock: pf.proposed_spec.is_some() && pf.locked_spec.is_none(),
                questions,
                rounds: pf.rounds.clone(),
                proposed_spec: pf.proposed_spec.clone(),
                locked_spec: pf.locked_spec.clone(),
            }
        } else {
            PreflightStatusResponse {
                active: false,
                session_id: 0,
                phase: self.phase,
                goal: String::new(),
                round: 0,
                max_rounds: MAX_PREFLIGHT_ROUNDS,
                ready_to_lock: false,
                questions: vec![],
                rounds: vec![],
                proposed_spec: None,
                locked_spec: None,
            }
        }
    }
}

fn build_heuristic_preflight_questions(
    goal: &str,
    active_app: Option<&str>,
) -> Vec<PreflightQuestion> {
    let mut qs = Vec::new();
    let lc = goal.to_ascii_lowercase();

    let app_label = active_app.unwrap_or("Active window");
    qs.push(PreflightQuestion {
        id: "scope".into(),
        question: format!("Which application scope should this autonomous run be restricted to?"),
        options: vec![
            format!("Only {app_label}"),
            "Any open app (except excluded password managers)".into(),
        ],
        required: true,
    });

    let touches_sensitive = [
        "settings", "close", "delete", "email", "send", "submit", "install", "update", "report",
        "publish", "file",
    ]
    .iter()
    .any(|kw| lc.contains(kw));
    if touches_sensitive {
        qs.push(PreflightQuestion {
            id: "risk".into(),
            question: "Which risk level should be pre-authorized so execution runs without pausing?".into(),
            options: vec![
                "Reversible only (pause on Sensitive/Irreversible)".into(),
                "Reversible + Sensitive (pause on Irreversible/passwords only)".into(),
            ],
            required: true,
        });
    }

    qs.push(PreflightQuestion {
        id: "done".into(),
        question: "What confirms the task is complete?".into(),
        options: vec![
            "Target state visible on screen".into(),
            "Stop right before any final Send/Delete confirmation".into(),
        ],
        required: false,
    });

    qs
}

fn synthesize_task_spec(
    pf: &PreflightSession,
    llm_criteria: Vec<String>,
    llm_allowed_apps: Vec<String>,
    require_confirmation: bool,
) -> TaskSpec {
    let mut qa_summary = Vec::new();
    let mut allowed_apps = llm_allowed_apps;
    let mut preapproved_risk = if require_confirmation {
        RiskClass::Reversible
    } else {
        RiskClass::Irreversible
    };
    let mut success_criteria = llm_criteria;

    for r in &pf.rounds {
        for (k, v) in &r.answers {
            qa_summary.push(format!("{k} = {v}"));
            let v_lc = v.to_ascii_lowercase();
            if k == "scope" {
                if v_lc.starts_with("only ") {
                    let app = v[5..].trim().to_string();
                    if !app.is_empty() && !app.eq_ignore_ascii_case("active window") {
                        allowed_apps = vec![app];
                    }
                } else if v_lc.contains("any open app") {
                    allowed_apps.clear();
                } else if !v.trim().is_empty() && allowed_apps.is_empty() {
                    allowed_apps = vec![v.trim().to_string()];
                }
            } else if k == "risk" {
                if v_lc.contains("reversible + sensitive") || v_lc == "sensitive" {
                    preapproved_risk = RiskClass::Sensitive;
                }
            } else if k == "done" && !v.trim().is_empty() {
                success_criteria.push(v.trim().to_string());
            }
        }
    }

    if success_criteria.is_empty() {
        success_criteria.push(format!("Goal satisfied: {}", pf.goal));
    }

    TaskSpec {
        goal: pf.goal.clone(),
        success_criteria,
        allowed_apps,
        preapproved_risk,
        max_steps: pf.max_steps,
        escalation_policy: pf.escalation_policy,
        allow_live: pf.allow_live,
        vision_mode: pf.vision_mode,
        qa_summary,
        locked_at_unix_ms: 0,
    }
}

fn short_label(s: &str, max_chars: usize) -> String {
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

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn is_visual_creative_or_game_app(app: &str, title: &str) -> bool {
    let app_lc = app.trim().to_ascii_lowercase();
    let title_lc = title.trim().to_ascii_lowercase();
    const VISUAL_APPS: &[&str] = &[
        "mspaint",
        "paint",
        "paintdotnet",
        "resolve",
        "davinci",
        "adobe premiere pro",
        "premiere",
        "afterfx",
        "photoshop",
        "illustrator",
        "lightroom",
        "blender",
        "figma",
        "gimp",
        "krita",
        "aseprite",
        "obs64",
        "obs studio",
        "league of legends",
        "valorant",
        "dota2",
        "cs2",
        "overwatch",
        "rocketleague",
        "minecraft",
        "fortnite",
        "eldenring",
        "cyberpunk2077",
        "unity",
        "unrealeditor",
        "godot",
    ];
    if VISUAL_APPS
        .iter()
        .any(|p| app_lc == *p || app_lc.contains(p))
    {
        return true;
    }
    const VISUAL_TITLES: &[&str] = &[
        "davinci resolve",
        "adobe premiere pro",
        "league of legends",
        "figma",
        "photopea",
        "excalidraw",
        "canva",
    ];
    VISUAL_TITLES.iter().any(|t| title_lc.contains(t))
}

fn action_kind_name(action: &Action) -> &'static str {
    match action {
        Action::Press { .. } => "press",
        Action::SetValue { .. } => "set_value",
        Action::PointerClick { .. } => "pointer_click",
        Action::PointerMove { .. } => "pointer_move",
        Action::PointerMoveRel { .. } => "pointer_move_rel",
        Action::PointerDrag { .. } => "pointer_drag",
        Action::Scroll { .. } => "scroll",
        Action::KeyChord { .. } => "key_chord",
        Action::KeyHold { .. } => "key_hold",
        Action::TypeText { .. } => "type_text",
        Action::FocusWindow { .. } => "focus_window",
        Action::WindowControl { .. } => "window_control",
        Action::LaunchApp { .. } => "launch_app",
        Action::Wait { .. } => "wait",
        Action::Escalate { .. } => "escalate",
        Action::AskUser { .. } => "ask_user",
        Action::Complete { .. } => "complete",
    }
}

fn normalize_key_alias(key: &str) -> String {
    match key.trim().to_ascii_lowercase().as_str() {
        "arrowleft" | "arrow_left" | "left_arrow" => "left".into(),
        "arrowright" | "arrow_right" | "right_arrow" => "right".into(),
        "arrowup" | "arrow_up" | "up_arrow" => "up".into(),
        "arrowdown" | "arrow_down" | "down_arrow" => "down".into(),
        "return" => "enter".into(),
        "spacebar" | " " => "space".into(),
        "escape" => "esc".into(),
        "control" | "lctrl" => "ctrl".into(),
        "lshift" => "shift".into(),
        "lalt" => "alt".into(),
        other => other.to_string(),
    }
}

/// Canonical action fingerprint used for Step-1 zero-change no-op detection and duplicate-repeat blocking.
fn action_fingerprint(action: &Action) -> Option<String> {
    match action {
        Action::KeyChord { keys } if !keys.is_empty() => {
            let norm: Vec<String> = keys.iter().map(|k| normalize_key_alias(k)).collect();
            Some(format!("key_chord [{}]", norm.join("+")))
        }
        Action::KeyHold { keys, hold_ms } if !keys.is_empty() => {
            let norm: Vec<String> = keys.iter().map(|k| normalize_key_alias(k)).collect();
            Some(format!("key_hold [{}] {}ms", norm.join("+"), hold_ms))
        }
        Action::Press { element_id, .. } => Some(format!("press #{element_id}")),
        Action::SetValue {
            element_id, text, ..
        } => Some(format!("set_value #{element_id}='{}'", short_label(text, 24))),
        Action::PointerClick {
            x, y, button, ..
        } => Some(format!(
            "pointer_click {button:?} ~({},{})",
            (x / 16) * 16,
            (y / 16) * 16
        )),
        Action::PointerMove { x, y } => {
            Some(format!("pointer_move ~({},{})", (x / 16) * 16, (y / 16) * 16))
        }
        Action::PointerDrag {
            from_x,
            from_y,
            to_x,
            to_y,
            button,
            ..
        } => Some(format!(
            "pointer_drag {button:?} ~({},{})->({},{})",
            (from_x / 16) * 16,
            (from_y / 16) * 16,
            (to_x / 16) * 16,
            (to_y / 16) * 16
        )),
        Action::WindowControl { op, target } => Some(format!(
            "window_control {op:?} '{}'",
            target.as_deref().unwrap_or("active")
        )),
        Action::LaunchApp { query } => {
            Some(format!("launch_app '{}'", query.to_ascii_lowercase()))
        }
        Action::Scroll {
            dx, dy, modifiers, ..
        } => Some(format!(
            "scroll [{}] dx={} dy={}",
            modifiers.join("+"),
            dx.signum(),
            dy.signum()
        )),
        Action::TypeText { text } => Some(format!("type_text '{}'", short_label(text, 24))),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eh_os::mock::MockOsBackend;

    #[test]
    fn default_pilot_mode_runs_live_without_permission_stops_or_auto_pauses() {
        let mut mock = MockOsBackend::new();
        mock.elements.push(eh_core::UiElement {
            id: 5,
            role: "button".into(),
            name: "Settings".into(),
            bounds: Rect { x: 10, y: 200, w: 80, h: 32 },
            actions: vec!["press".into()],
            focused: false,
            enabled: true,
            sensitive: false,
        });

        let mut cfg = EventHorizonConfig::default();
        assert!(!cfg.safety.dry_run);
        assert!(!cfg.safety.require_confirmation);
        assert!(!cfg.safety.enforce_allowed_apps);
        assert_eq!(cfg.safety.same_state_loop_limit, 0);
        assert!(!cfg.jepa.auto_pause_on_blocker);
        assert_eq!(cfg.primary_brain, eh_core::PrimaryBrain::Acp);
        assert!(cfg.acp.enabled);
        assert_eq!(cfg.acp.preset, "antigravity");
        assert_eq!(cfg.acp.model.as_deref(), Some("gemini-helium"));
        // Disable ACP inside this local-only Tier 2 continuation unit test so low-confidence Tier 2
        // continues locally instead of escalating to ACP.
        cfg.acp.enabled = false;

        let mut ctrl = Controller::new(Box::new(mock), cfg).with_perception(Box::new(
            MockJepaPerception {
                blocker: true, // even with SIAN blocker flag, default mode does NOT auto-pause!
                predict_calls: 0,
                verify_calls: 0,
            },
        ));
        let snap = ctrl.snapshot_dom(None, None).unwrap();

        // 1. Clicking Sensitive ("Settings") and Irreversible ("Delete Repository Permanently") executes live directly
        let r_set = ctrl
            .execute_action(ExecuteActionParams {
                action: Action::Press {
                    snapshot_id: snap.snapshot_id,
                    element_id: 5,
                },
                tier: 1,
                confidence: 0.9,
                confirmed: false,
                allow_live: false,
                from_agent: false,
            })
            .unwrap();
        assert!(r_set.executed);
        assert!(!r_set.dry_run);
        assert!(!r_set.awaiting_confirm);

        let r_del = ctrl
            .execute_action(ExecuteActionParams {
                action: Action::Press {
                    snapshot_id: snap.snapshot_id,
                    element_id: 3,
                },
                tier: 1,
                confidence: 0.9,
                confirmed: false,
                allow_live: false,
                from_agent: false,
            })
            .unwrap();
        assert!(r_del.executed);
        assert!(!r_del.awaiting_confirm);

        // 2. Guided session starts cleanly without SIAN auto-pause, continues even on low Tier 2 confidence!
        let (st, req0) = ctrl.start_guided_session(SessionStartParams {
            mode: ControlMode::Guided,
            prompt: "open settings and switch theme".into(),
            max_steps: Some(5),
            vision_mode: Some(VisionFallbackMode::Off),
            allow_live: false,
        });
        assert!(st.active);
        assert_eq!(st.phase, SessionPhase::Planning);
        let req0 = req0.expect("never auto-paused by SIAN blocker in default pilot mode");

        let out = ctrl.apply_guided_tier2_result(
            req0.session_id,
            req0.intent_epoch,
            req0.abort_epoch,
            Ok(LlmActionResponse {
                decision: "actions".into(),
                confidence: 0.40, // below t2_confidence_threshold -> continues instead of pausing!
                rationale: "try settings".into(),
                actions: vec![Action::Press {
                    snapshot_id: req0.snapshot.as_ref().unwrap().snapshot_id,
                    element_id: 5,
                }],
                used_vision: false,
                vision_style: None,
                elapsed_ms: 40.0,
                prefill_tok_s: None,
                decode_tok_s: None,
                prompt_tokens: None,
                completion_tokens: None,
            }),
        );
        assert!(matches!(out, GuidedStepOutcome::ScheduleNextStep { .. }));
        assert_eq!(ctrl.session_status().step_count, 1);

        // 3. Flow 1 auto start is immediately ready without nagging permission Q&A
        let pf = ctrl.start_autonomous_preflight(
            AutoStartParams {
                prompt: "open settings".into(),
                max_steps: Some(10),
                vision_mode: Some(VisionFallbackMode::Off),
                escalation_policy: None,
                allow_live: false,
                skip_qa: false,
            },
            None,
        );
        assert!(pf.ready_to_lock);
        assert!(pf.questions.is_empty());
    }

    #[test]
    fn destructive_chinese_label_waits_for_confirmation_without_preapproval() {
        let mut mock = MockOsBackend::new();
        mock.elements.truncate(1);
        mock.elements[0].name = "永久删除".into();
        let mut cfg = EventHorizonConfig::default();
        cfg.safety.dry_run = false;
        cfg.safety.require_confirmation = true;
        let mut ctrl = Controller::new(Box::new(mock), cfg);

        let response = ctrl.route_text_utterance(VoiceRouteTextParams {
            text: "永久删除".into(),
            refresh_dom: true,
            execute: true,
            confirmed: false,
            allow_live: true,
        });
        assert_eq!(response.tier, 0);
        assert_eq!(response.executions.len(), 1);
        let result = &response.executions[0];
        assert_eq!(result.risk, RiskClass::Irreversible);
        assert!(result.awaiting_confirm);
        assert!(!result.executed);
    }

    #[test]
    fn ambiguous_label_waits_for_clarification_without_execution_or_replanning() {
        let mut mock = MockOsBackend::new();
        mock.elements[0].name = "Settings".into();
        let mut other = mock.elements[0].clone();
        other.id = 5;
        mock.elements.push(other);
        let mut ctrl = Controller::new(Box::new(mock), EventHorizonConfig::default());
        let response = ctrl.route_text_utterance(VoiceRouteTextParams {
            text: "open settings".into(),
            refresh_dom: true,
            execute: true,
            confirmed: false,
            allow_live: true,
        });
        assert!(matches!(response.actions.as_slice(), [Action::AskUser { .. }]));
        assert!(response.executions.is_empty());

        let (_, initial) = ctrl.start_guided_session(SessionStartParams {
            mode: ControlMode::Guided,
            prompt: "change theme".into(),
            max_steps: Some(5),
            vision_mode: Some(VisionFallbackMode::Off),
            allow_live: false,
        });
        assert!(initial.is_some());
        let (steer, next) = ctrl.steer_session(SessionSteerParams {
            text: "open settings".into(),
            allow_live: false,
        });
        assert!(steer.executions.is_empty());
        assert!(next.is_none());
        assert_eq!(steer.phase, SessionPhase::AwaitingConfirm);
        assert!(ctrl.session_status().pending_question.is_some());
    }

    #[test]
    fn opt_in_dry_run_and_confirmation_gate_enforced() {
        let mock = MockOsBackend::new();
        let mut cfg = EventHorizonConfig::default();
        cfg.safety.dry_run = true;
        cfg.safety.require_confirmation = true;
        let mut ctrl = Controller::new(Box::new(mock), cfg);
        let snap = ctrl.snapshot_dom(None, None).unwrap();
        assert_eq!(snap.elements.len(), 4);

        // 1. Default dry-run blocks live OS injection on Reversible element #1
        let res = ctrl
            .execute_action(ExecuteActionParams {
                action: Action::Press {
                    snapshot_id: snap.snapshot_id,
                    element_id: 1,
                },
                tier: 0,
                confidence: 1.0,
                confirmed: false,
                allow_live: false,
                from_agent: false,
            })
            .unwrap();
        assert!(res.dry_run);
        assert!(!res.executed);
        assert_eq!(res.risk, RiskClass::Reversible);

        // 2. Irreversible element #3 ("Delete Repository Permanently") requires confirmation even in live mode
        ctrl.set_dry_run(false);
        let res_del = ctrl
            .execute_action(ExecuteActionParams {
                action: Action::Press {
                    snapshot_id: snap.snapshot_id,
                    element_id: 3,
                },
                tier: 1,
                confidence: 0.99,
                confirmed: false,
                allow_live: true,
                from_agent: false,
            })
            .unwrap();
        assert!(!res_del.executed);
        assert!(res_del.awaiting_confirm);
        assert_eq!(res_del.risk, RiskClass::Irreversible);

        // 3. Password field #4 (sensitive: true) is ALWAYS Irreversible & requires confirmation
        let res_pw = ctrl
            .execute_action(ExecuteActionParams {
                action: Action::SetValue {
                    snapshot_id: snap.snapshot_id,
                    element_id: 4,
                    text: "secret".into(),
                    submit: false,
                },
                tier: 1,
                confidence: 1.0,
                confirmed: false,
                allow_live: true,
                from_agent: false,
            })
            .unwrap();
        assert!(!res_pw.executed);
        assert!(res_pw.awaiting_confirm);
        assert!(res_pw.summary.contains("<REDACTED>"));
    }

    #[test]
    fn stale_element_label_swap_aborts_safely() {
        let mut mock = MockOsBackend::new();
        mock.simulate_renamed_to = Some("Delete Everything".into());
        let mut ctrl = Controller::new(Box::new(mock), EventHorizonConfig::default());
        let snap = ctrl.snapshot_dom(None, None).unwrap();

        let err = ctrl
            .execute_action(ExecuteActionParams {
                action: Action::Press {
                    snapshot_id: snap.snapshot_id,
                    element_id: 1,
                },
                tier: 1,
                confidence: 1.0,
                confirmed: false,
                allow_live: true,
                from_agent: false,
            })
            .unwrap_err();
        assert!(err.to_string().contains("stale element"));
    }

    #[test]
    fn flow2_steering_preempts_and_drops_stale_tier2_decode() {
        let mock = MockOsBackend::new();
        let mut ctrl = Controller::new(Box::new(mock), EventHorizonConfig::default());

        let (st0, req0) = ctrl.start_guided_session(SessionStartParams {
            mode: ControlMode::Guided,
            prompt: "open settings and switch theme".into(),
            max_steps: Some(10),
            vision_mode: Some(VisionFallbackMode::Off),
            allow_live: false,
        });
        assert!(st0.active);
        assert!(st0.inflight_tier2);
        let req0 = req0.unwrap();
        let old_epoch = req0.intent_epoch;

        // Live steering nudge while Tier 2 decode is in flight -> bumps epoch & cancels stale decode
        let (steer_resp, req1) = ctrl.steer_session(SessionSteerParams {
            text: "use dark theme only".into(),
            allow_live: false,
        });
        assert!(steer_resp.accepted);
        assert_eq!(steer_resp.kind, SteerKind::ConstraintUpdate);
        assert!(steer_resp.cancelled_inflight);
        assert!(steer_resp.intent_epoch > old_epoch);
        let req1 = req1.unwrap();
        assert!(req1.constraints.iter().any(|c| c == "use dark theme only"));
        assert!(req1.constraints.iter().any(|c| c.starts_with("OPEN WINDOWS:")));

        // Stale old-epoch result arrives late -> MUST be dropped without executing anything!
        let stale_outcome = ctrl.apply_guided_tier2_result(
            req0.session_id,
            old_epoch,
            req0.abort_epoch,
            Ok(LlmActionResponse {
                decision: "actions".into(),
                confidence: 0.95,
                rationale: "stale plan".into(),
                actions: vec![Action::Press {
                    snapshot_id: 1,
                    element_id: 1,
                }],
                used_vision: false,
                vision_style: None,
                elapsed_ms: 120.0,
                prefill_tok_s: None,
                decode_tok_s: None,
                prompt_tokens: None,
                completion_tokens: None,
            }),
        );
        assert!(matches!(stale_outcome, GuidedStepOutcome::Idle));
        let st1 = ctrl.session_status();
        assert_eq!(st1.step_count, 0);
        assert_eq!(st1.stale_dropped, 1);
        assert_eq!(st1.cancelled_decodes, 1);

        // Direct Tier 0 steering correction executes immediately & records into session history
        let (corr_resp, req2) = ctrl.steer_session(SessionSteerParams {
            text: "click explorer".into(),
            allow_live: false,
        });
        assert_eq!(corr_resp.kind, SteerKind::DirectCorrection);
        assert_eq!(corr_resp.executions.len(), 1);
        assert!(req2.is_some());
        let st2 = ctrl.session_status();
        assert!(st2
            .recent_history
            .iter()
            .any(|h| h.contains("USER DIRECT CORRECTION")));
    }

    #[test]
    fn opaque_dom_automatically_captures_vision_frame_for_tier2() {
        // Normal DOM -> VisionFallbackMode::Auto skips screenshot capture
        let mut ctrl_dom = Controller::new(Box::new(MockOsBackend::new()), EventHorizonConfig::default());
        let req_dom = ctrl_dom
            .prepare_single_tier2_request("open explorer", None)
            .unwrap();
        assert!(req_dom.frame.is_none());

        // Opaque canvas DOM (< 3 elements on large window) -> Auto captures screenshot automatically!
        let mut opaque_mock = MockOsBackend::new();
        opaque_mock.elements.clear();
        let mut ctrl_opaque = Controller::new(Box::new(opaque_mock), EventHorizonConfig::default());
        let req_opaque = ctrl_opaque
            .prepare_single_tier2_request("click play on canvas", None)
            .unwrap();
        assert!(req_opaque.snapshot.as_ref().unwrap().dom_opaque);
        assert!(req_opaque.frame.is_some());

        // Known visual/creative/game apps (e.g. mspaint, DaVinci Resolve, Premiere, LoL) also
        // capture Clean Vision automatically in Auto mode EVEN when ribbon DOM elements exist!
        let mut paint_mock = MockOsBackend::new();
        paint_mock.window.app = "mspaint".into();
        paint_mock.window.title = "Untitled - Paint".into();
        let mut ctrl_paint = Controller::new(Box::new(paint_mock), EventHorizonConfig::default());
        let req_paint = ctrl_paint
            .prepare_single_tier2_request("draw a red circle on the canvas", None)
            .unwrap();
        assert!(!req_paint.snapshot.as_ref().unwrap().dom_opaque);
        assert!(req_paint.frame.is_some());
    }

    #[test]
    fn zero_dom_fast_path_executes_app_profiles_launch_and_drag_without_uia_walk() {
        // Active DaVinci Resolve window -> "split clip" executes Ctrl+B with ZERO UIA snapshot!
        let mut mock = MockOsBackend::new();
        mock.window.app = "Resolve".into();
        mock.window.title = "DaVinci Resolve Studio - Main Cut".into();
        let mut ctrl = Controller::new(Box::new(mock), EventHorizonConfig::default());

        let r1 = ctrl.route_text_utterance(VoiceRouteTextParams {
            text: "split clip".into(),
            refresh_dom: true,
            execute: true,
            confirmed: false,
            allow_live: true,
        });
        assert_eq!(r1.tier, 0);
        assert_eq!(r1.engine, "profile_t0:DaVinci Resolve");
        assert_eq!(r1.executions.len(), 1);
        assert!(r1.executions[0].executed);
        assert_eq!(ctrl.status().last_snapshot_id, None); // Proves ZERO UIA DOM walk occurred!

        // Native OS app launcher ("open microsoft paint") also skips DOM walk and launches cleanly
        let r2 = ctrl.route_text_utterance(VoiceRouteTextParams {
            text: "open microsoft paint".into(),
            refresh_dom: true,
            execute: true,
            confirmed: false,
            allow_live: true,
        });
        assert_eq!(r2.tier, 0);
        assert_eq!(r2.actions[0], Action::LaunchApp { query: "Paint".into() });
        assert!(r2.executions[0].executed);
        assert_eq!(ctrl.status().last_snapshot_id, None);

        // Relative cursor drag ("drag right 200") resolves current cursor and emits PointerDrag
        let r3 = ctrl.route_text_utterance(VoiceRouteTextParams {
            text: "drag right 200".into(),
            refresh_dom: true,
            execute: true,
            confirmed: false,
            allow_live: true,
        });
        assert_eq!(r3.tier, 0);
        assert!(r3.executions[0].executed);
        assert!(r3.executions[0].summary.contains("pointer_drag"));
        assert_eq!(ctrl.status().last_snapshot_id, None);
    }

    #[test]
    fn flow1_preflight_qa_locks_task_spec_and_enforces_preapproved_risk_and_app_guard() {
        let mut mock = MockOsBackend::new();
        // Add a Sensitive element ("Settings") so we can prove preapproved_risk = Sensitive runs uninterrupted,
        // while Irreversible ("Delete Repository Permanently") and Password (#4) STILL block!
        mock.elements.push(eh_core::UiElement {
            id: 5,
            role: "button".into(),
            name: "Settings".into(),
            bounds: Rect { x: 10, y: 200, w: 80, h: 32 },
            actions: vec!["press".into()],
            focused: false,
            enabled: true,
            sensitive: false,
        });

        let mut cfg = EventHorizonConfig::default();
        cfg.safety.dry_run = true;
        cfg.safety.require_confirmation = true;
        cfg.safety.enforce_allowed_apps = true;
        cfg.tier3.enabled = true;
        let mut ctrl = Controller::new(Box::new(mock), cfg);

        // 1. Start Flow 1 PreflightQA
        let pf1 = ctrl.start_autonomous_preflight(
            AutoStartParams {
                prompt: "open settings and update theme".into(),
                max_steps: Some(12),
                vision_mode: Some(VisionFallbackMode::Off),
                escalation_policy: Some(EscalationPolicy::AllowTier3Api),
                allow_live: false,
                skip_qa: false,
            },
            None,
        );
        assert_eq!(pf1.phase, SessionPhase::PreflightQa);
        assert_eq!(pf1.round, 1);
        assert!(!pf1.ready_to_lock);
        assert!(!pf1.questions.is_empty());

        // 2. Answer PreflightQA -> produces ready-to-lock TaskSpec
        let mut answers = BTreeMap::new();
        answers.insert("scope".into(), "Only Code".into());
        answers.insert(
            "risk".into(),
            "Reversible + Sensitive (pause on Irreversible/passwords only)".into(),
        );
        let pf2 = ctrl
            .answer_autonomous_preflight(AutoAnswerParams {
                answers,
                freeform: None,
            })
            .unwrap();
        assert!(pf2.ready_to_lock);
        let prop = pf2.proposed_spec.unwrap();
        assert_eq!(prop.allowed_apps, vec!["Code".to_string()]);
        assert_eq!(prop.preapproved_risk, RiskClass::Sensitive);

        // 3. Approve & lock TaskSpec -> starts Autonomous session
        let (_pf_locked, sess, req0) = ctrl
            .approve_autonomous_task(AutoApproveParams::default())
            .unwrap();
        assert!(sess.active);
        assert_eq!(sess.mode, ControlMode::Autonomous);
        assert!(sess.task_spec.is_some());

        // 4. Sensitive #5 ("Settings") runs UNINTERRUPTED under locked preapproved_risk = Sensitive!
        let outcome = ctrl.apply_guided_tier2_result(
            req0.session_id,
            req0.intent_epoch,
            req0.abort_epoch,
            Ok(LlmActionResponse {
                decision: "actions".into(),
                confidence: 0.92,
                rationale: "open settings".into(),
                actions: vec![Action::Press {
                    snapshot_id: req0.snapshot.as_ref().unwrap().snapshot_id,
                    element_id: 5,
                }],
                used_vision: false,
                vision_style: None,
                elapsed_ms: 50.0,
                prefill_tok_s: None,
                decode_tok_s: None,
                prompt_tokens: None,
                completion_tokens: None,
            }),
        );
        assert!(matches!(outcome, GuidedStepOutcome::ScheduleNextStep { .. }));
        assert_eq!(ctrl.session_status().step_count, 1);

        // 5. Tier 2 Escalate -> automatically yields EscalateToTier3 under AllowTier3Api policy!
        let req1 = ctrl
            .prepare_guided_next_step(req0.session_id, req0.intent_epoch)
            .unwrap();
        let esc_outcome = ctrl.apply_guided_tier2_result(
            req1.session_id,
            req1.intent_epoch,
            req1.abort_epoch,
            Ok(LlmActionResponse {
                decision: "escalate".into(),
                confidence: 0.4,
                rationale: "complex recovery".into(),
                actions: vec![Action::Escalate {
                    target_tier: 3,
                    reason: "needs frontier planning".into(),
                    candidates: vec![],
                }],
                used_vision: false,
                vision_style: None,
                elapsed_ms: 20.0,
                prefill_tok_s: None,
                decode_tok_s: None,
                prompt_tokens: None,
                completion_tokens: None,
            }),
        );
        assert!(matches!(esc_outcome, GuidedStepOutcome::EscalateToTier3 { prefer_acp: false, .. }));

        // 6. Even under preapproved_risk = Sensitive, Irreversible #3 ("Delete Repository Permanently") STILL pauses for AwaitingConfirm!
        let t3_outcome = ctrl.apply_guided_tier3_result(
            req1.session_id,
            req1.intent_epoch,
            req1.abort_epoch,
            Ok(Tier3ActionResult {
                provider: "mock-t3".into(),
                model: "gpt-4.1-mini".into(),
                decision: "actions".into(),
                confidence: 0.99,
                rationale: "attempt delete".into(),
                actions: vec![Action::Press {
                    snapshot_id: req1.snapshot.as_ref().unwrap().snapshot_id,
                    element_id: 3,
                }],
                used_vision: false,
                vision_blocked_by_privacy: false,
                elapsed_ms: 80.0,
                prompt_tokens: None,
                completion_tokens: None,
            }),
        );
        assert!(matches!(t3_outcome, GuidedStepOutcome::Idle));
        let st_final = ctrl.session_status();
        assert_eq!(st_final.phase, SessionPhase::AwaitingConfirm);
        assert!(st_final.pending_confirm_summary.is_some());
    }

    struct MockJepaPerception {
        blocker: bool,
        predict_calls: usize,
        verify_calls: usize,
    }

    impl ScreenPerception for MockJepaPerception {
        fn is_loaded(&self) -> bool {
            true
        }

        fn status(&self) -> JepaStatusResponse {
            JepaStatusResponse {
                enabled: true,
                loaded: true,
                model_path: "mock.sian".into(),
                variant: "a1_gated_san".into(),
                quant: "i8_pc0".into(),
                file_bytes: 1024,
                exit_depth: 4,
                available_depths: vec![4, 8, 12],
                threads: 4,
                heads_h1_loaded: true,
                heads_h2_loaded: true,
                heads_h3_loaded: true,
                cache_populated: true,
                frames_encoded: 1,
                auto_pause_on_blocker: true,
                last_visual_state: None,
                error: None,
            }
        }

        fn classify_frame_with_opts(
            &mut self,
            _bgra: &[u8],
            _width: u32,
            _height: u32,
            _dirty_mask: eh_core::DirtyTileMask,
            _exit_depth_override: Option<usize>,
            _cold_reset: bool,
        ) -> ScreenVisualState {
            if self.blocker {
                ScreenVisualState {
                    app_archetype: "os_settings".into(),
                    app_confidence: 0.91,
                    active_flags: vec!["uac_elevation".into()],
                    blocker_flags: vec!["uac_elevation".into()],
                    safety_blocker_detected: true,
                    dom_opaque_visual: false,
                    needle_tag: "[VIS app=os_settings flags=uac_elevation]".into(),
                    exit_depth: 4,
                    ..Default::default()
                }
            } else {
                ScreenVisualState {
                    app_archetype: "code_editor".into(),
                    app_confidence: 0.88,
                    active_flags: vec!["text_input_focused".into()],
                    blocker_flags: vec![],
                    safety_blocker_detected: false,
                    dom_opaque_visual: false,
                    needle_tag: "[VIS app=code_editor flags=text_input_focused]".into(),
                    exit_depth: 4,
                    ..Default::default()
                }
            }
        }

        fn predict_action(
            &mut self,
            _action: &Action,
            _target_point: Option<(i32, i32)>,
            _frame_bounds: Rect,
            _settle_ms: u64,
        ) -> bool {
            self.predict_calls += 1;
            true
        }

        fn verify_post_action(
            &mut self,
            _bgra: &[u8],
            _width: u32,
            _height: u32,
            _dirty_mask: eh_core::DirtyTileMask,
        ) -> (ScreenVisualState, Option<(VerifyOutcome, f32)>) {
            self.verify_calls += 1;
            let vis = ScreenVisualState {
                app_archetype: "code_editor".into(),
                app_confidence: 0.88,
                active_flags: vec![],
                blocker_flags: vec![],
                safety_blocker_detected: false,
                dom_opaque_visual: false,
                last_verify: Some(VerifyOutcome::NoOp),
                last_verify_confidence: Some(0.74),
                needle_tag: "[VIS app=code_editor flags=none last_verify=no_op]".into(),
                exit_depth: 4,
                ..Default::default()
            };
            (vis, Some((VerifyOutcome::NoOp, 0.74)))
        }
    }

    #[test]
    fn sian_safety_blocker_pauses_session_when_opted_in_and_wires_h4_pdyn_h2() {
        // 1. When auto_pause_on_blocker is opted in, UAC blocker immediately pauses session before dispatching Tier 2!
        let mut cfg_pause = EventHorizonConfig::default();
        cfg_pause.jepa.auto_pause_on_blocker = true;
        let mut ctrl_blocked = Controller::new(Box::new(MockOsBackend::new()), cfg_pause)
            .with_perception(Box::new(MockJepaPerception {
                blocker: true,
                predict_calls: 0,
                verify_calls: 0,
            }));

        let (st_blocked, req_blocked) = ctrl_blocked.start_guided_session(SessionStartParams {
            mode: ControlMode::Guided,
            prompt: "install tool".into(),
            max_steps: Some(5),
            vision_mode: Some(VisionFallbackMode::Off),
            allow_live: false,
        });
        assert!(req_blocked.is_none());
        assert_eq!(st_blocked.phase, SessionPhase::Paused);
        assert!(st_blocked
            .last_plan_summary
            .unwrap_or_default()
            .contains("uac_elevation"));

        // 2. When run_on_dom_steps is enabled, normal screen injects H4 [VIS ...] tag, queues P_dyn on step, and runs H2 verify on next step!
        let mut cfg_dom_sian = EventHorizonConfig::default();
        cfg_dom_sian.jepa.run_on_dom_steps = true;
        let mut ctrl = Controller::new(Box::new(MockOsBackend::new()), cfg_dom_sian)
            .with_perception(Box::new(MockJepaPerception {
                blocker: false,
                predict_calls: 0,
                verify_calls: 0,
            }));
        let (_st, req0) = ctrl.start_guided_session(SessionStartParams {
            mode: ControlMode::Guided,
            prompt: "click explorer".into(),
            max_steps: Some(5),
            vision_mode: Some(VisionFallbackMode::Off),
            allow_live: false,
        });
        let req0 = req0.expect("initial guided request");
        assert!(req0
            .constraints
            .iter()
            .any(|c| c == "[VIS app=code_editor flags=text_input_focused]"));

        let out = ctrl.apply_guided_tier2_result(
            req0.session_id,
            req0.intent_epoch,
            req0.abort_epoch,
            Ok(LlmActionResponse {
                decision: "actions".into(),
                confidence: 0.95,
                rationale: "press explorer".into(),
                actions: vec![Action::Press {
                    snapshot_id: req0.snapshot.as_ref().unwrap().snapshot_id,
                    element_id: 1,
                }],
                used_vision: false,
                vision_style: None,
                elapsed_ms: 40.0,
                prefill_tok_s: None,
                decode_tok_s: None,
                prompt_tokens: None,
                completion_tokens: None,
            }),
        );
        assert!(matches!(out, GuidedStepOutcome::ScheduleNextStep { .. }));

        let req1 = ctrl
            .prepare_guided_next_step(req0.session_id, req0.intent_epoch)
            .expect("next step request");
        assert!(req1
            .constraints
            .iter()
            .any(|c| c == "[VIS app=code_editor flags=none last_verify=no_op]"));
        assert!(ctrl
            .session_status()
            .recent_history
            .iter()
            .any(|h| h.contains("SIAN H2 VERIFY: NoOp")));
    }

    #[test]
    fn need_vision_upgrades_session_to_clean_and_invalid_json_self_heals() {
        let mut cfg = EventHorizonConfig::default();
        cfg.primary_brain = eh_core::PrimaryBrain::Local;
        let mut ctrl = Controller::new(Box::new(MockOsBackend::new()), cfg);

        // Start in Auto vision mode on a DOM-rich mock window -> starts DOM-only (no frame attached)
        let (_st, req0) = ctrl.start_guided_session(SessionStartParams {
            mode: ControlMode::Guided,
            prompt: "play 2048 using arrow keys".into(),
            max_steps: Some(10),
            vision_mode: Some(VisionFallbackMode::Auto),
            allow_live: true,
        });
        let req0 = req0.expect("initial guided request");
        assert!(req0.frame.is_none());
        assert_eq!(req0.vision_mode, VisionFallbackMode::Auto);

        // 1. Model returns decision="need_vision" -> session upgrades to Clean and schedules immediate re-plan
        let out_nv = ctrl.apply_guided_tier2_result(
            req0.session_id,
            req0.intent_epoch,
            req0.abort_epoch,
            Ok(LlmActionResponse {
                decision: "need_vision".into(),
                confidence: 1.0,
                rationale: "need 2048 board screenshot".into(),
                actions: vec![],
                used_vision: false,
                vision_style: None,
                elapsed_ms: 95.0,
                prefill_tok_s: None,
                decode_tok_s: None,
                prompt_tokens: None,
                completion_tokens: None,
            }),
        );
        assert!(matches!(
            out_nv,
            GuidedStepOutcome::ScheduleNextStep { delay_ms: 10, .. }
        ));

        let req1 = ctrl
            .prepare_guided_next_step(req0.session_id, req0.intent_epoch)
            .expect("vision-upgraded request");
        assert_eq!(req1.vision_mode, VisionFallbackMode::Clean);
        assert!(req1.frame.is_some());

        // 2. Transient InvalidOutput self-heals instead of pausing the session
        let out_retry = ctrl.apply_guided_tier2_result(
            req1.session_id,
            req1.intent_epoch,
            req1.abort_epoch,
            Err(LlmError::InvalidOutput("bad json".into())),
        );
        assert!(matches!(
            out_retry,
            GuidedStepOutcome::ScheduleNextStep { delay_ms: 100, .. }
        ));
        assert_eq!(ctrl.session_status().phase, SessionPhase::Planning);
    }

    #[test]
    fn noop_action_is_immediately_blocked_and_duplicate_alias_rejected() {
        let mut ctrl = Controller::new(Box::new(MockOsBackend::new()), EventHorizonConfig::default());

        let (_st, req0) = ctrl.start_guided_session(SessionStartParams {
            mode: ControlMode::Guided,
            prompt: "play 2048".into(),
            max_steps: Some(10),
            vision_mode: Some(VisionFallbackMode::Clean),
            allow_live: true,
        });
        let req0 = req0.expect("initial clean vision request");
        assert!(req0.failed_actions.is_empty());

        // Step 1: Execute `key_chord ["left"]` on unchanged mock screen
        let out1 = ctrl.apply_guided_tier2_result(
            req0.session_id,
            req0.intent_epoch,
            req0.abort_epoch,
            Ok(LlmActionResponse {
                decision: "actions".into(),
                confidence: 0.95,
                rationale: "slide left".into(),
                actions: vec![Action::KeyChord {
                    keys: vec!["left".into()],
                }],
                used_vision: true,
                vision_style: Some("clean".into()),
                elapsed_ms: 120.0,
                prefill_tok_s: None,
                decode_tok_s: None,
                prompt_tokens: None,
                completion_tokens: None,
            }),
        );
        assert!(matches!(out1, GuidedStepOutcome::ScheduleNextStep { .. }));

        // Next observation sees identical frame & DOM -> IMMEDIATELY flags `key_chord [left]` as blocked on step 1!
        let req1 = ctrl
            .prepare_guided_next_step(req0.session_id, req0.intent_epoch)
            .expect("step 2 request");
        assert_eq!(req1.failed_actions, vec!["key_chord [left]".to_string()]);
        assert_eq!(req1.retry_temp_bump, 0);

        // Step 2: Model stubbornly emits `["ArrowLeft"]` alias -> hard guardrail rejects in 0ms (delay_ms=10) & bumps retry temp!
        let out2 = ctrl.apply_guided_tier2_result(
            req1.session_id,
            req1.intent_epoch,
            req1.abort_epoch,
            Ok(LlmActionResponse {
                decision: "actions".into(),
                confidence: 0.90,
                rationale: "slide left".into(),
                actions: vec![Action::KeyChord {
                    keys: vec!["ArrowLeft".into()],
                }],
                used_vision: true,
                vision_style: Some("clean".into()),
                elapsed_ms: 110.0,
                prefill_tok_s: None,
                decode_tok_s: None,
                prompt_tokens: None,
                completion_tokens: None,
            }),
        );
        assert!(matches!(
            out2,
            GuidedStepOutcome::ScheduleNextStep { delay_ms: 10, .. }
        ));

        let req2 = ctrl
            .prepare_guided_next_step(req1.session_id, req1.intent_epoch)
            .expect("step 3 request after duplicate rejection");
        assert_eq!(req2.failed_actions, vec!["key_chord [left]".to_string()]);
        assert_eq!(req2.retry_temp_bump, 1);
    }

    #[test]
    fn window_control_routes_at_tier0_and_guided_deadlock_stops_at_8_no_progress() {
        let mut ctrl = Controller::new(Box::new(MockOsBackend::new()), EventHorizonConfig::default());

        // "minimize explorer" executes immediately at Tier 0 via native WindowControl (zero Tier 2 steps!)
        let vr = ctrl.route_text_utterance(VoiceRouteTextParams {
            text: "minimize explorer".into(),
            refresh_dom: true,
            execute: true,
            confirmed: false,
            allow_live: true,
        });
        assert_eq!(vr.tier, 0);
        assert!(!vr.escalated);
        assert_eq!(vr.executions.len(), 1);
        assert!(vr.executions[0].executed);
        assert!(vr.executions[0].summary.contains("minimize window 'explorer'"));

        // Guided session stops cleanly after 8 consecutive zero-progress errors instead of spinning 60 steps
        let (_st, req0) = ctrl.start_guided_session(SessionStartParams {
            mode: ControlMode::Guided,
            prompt: "impossible stuck task".into(),
            max_steps: Some(60),
            vision_mode: Some(VisionFallbackMode::Off),
            allow_live: true,
        });
        let mut cur_req = req0.unwrap();
        let mut turns = 0;
        loop {
            turns += 1;
            let outcome = ctrl.apply_guided_tier2_result(
                cur_req.session_id,
                cur_req.intent_epoch,
                cur_req.abort_epoch,
                Err(LlmError::InvalidOutput("garbage".into())),
            );
            match outcome {
                GuidedStepOutcome::ScheduleNextStep {
                    session_id,
                    expected_epoch,
                    ..
                } => {
                    cur_req = ctrl
                        .prepare_guided_next_step(session_id, expected_epoch)
                        .expect("next step");
                }
                GuidedStepOutcome::Idle => break,
                GuidedStepOutcome::EscalateToTier3 { .. } => break,
            }
            assert!(turns <= 12, "deadlock guard should have stopped well before 60 steps");
        }
        assert_eq!(turns, 5);
        assert!(!ctrl.has_active_guided_session());
    }

    #[test]
    fn planner_error_ends_guided_session_cleanly_instead_of_sticking_at_step_zero() {
        let mut ctrl = Controller::new(Box::new(MockOsBackend::new()), EventHorizonConfig::default());
        let (_st, req0) = ctrl.start_guided_session(SessionStartParams {
            mode: ControlMode::Guided,
            prompt: "open dark theme settings".into(),
            max_steps: Some(60),
            vision_mode: Some(VisionFallbackMode::Off),
            allow_live: true,
        });
        let req0 = req0.expect("guided request");
        assert!(ctrl.has_active_guided_session());

        let outcome = ctrl.apply_guided_tier2_result(
            req0.session_id,
            req0.intent_epoch,
            req0.abort_epoch,
            Err(LlmError::Http("ACP error in session/new: Authentication required".into())),
        );
        assert!(matches!(outcome, GuidedStepOutcome::Idle));
        assert!(
            !ctrl.has_active_guided_session(),
            "failed planner must clear active session instead of sticking at Step 0/60"
        );
        assert_eq!(ctrl.status().phase, SessionPhase::Idle);
        let ui = ctrl.build_ui_state(
            true,
            false,
            0.0,
            None,
            &Tier2StatusResponse::default(),
        );
        assert!(!ui.session_active);
        assert_ne!(ui.ui_mood, "acting");
        assert!(
            ui.last_action_summary.contains("eh-cli acp login"),
            "got summary: {}",
            ui.last_action_summary
        );
    }

    #[test]
    fn agent_mcp_execute_action_does_not_cancel_parent_guided_session() {
        let mut ctrl = Controller::new(Box::new(MockOsBackend::new()), EventHorizonConfig::default());
        let (_st, req0) = ctrl.start_guided_session(SessionStartParams {
            mode: ControlMode::Guided,
            prompt: "open firefox and search rust".into(),
            max_steps: Some(20),
            vision_mode: Some(VisionFallbackMode::Off),
            allow_live: true,
        });
        let req0 = req0.expect("guided request");
        let ep_before = ctrl.current_intent_epoch();
        assert_eq!(ep_before, req0.intent_epoch);

        // Agent calls MCP `click` -> `from_agent: true` MUST NOT bump intent_epoch or kill session!
        let res = ctrl
            .execute_action(ExecuteActionParams {
                action: Action::PointerClick {
                    x: 120,
                    y: 220,
                    button: eh_core::MouseButton::Left,
                    count: 1,
                },
                tier: 3,
                confidence: 0.95,
                confirmed: false,
                allow_live: true,
                from_agent: true,
            })
            .unwrap();
        assert!(res.executed);
        assert_eq!(
            ctrl.current_intent_epoch(),
            ep_before,
            "agent MCP action must never bump intent_epoch and self-cancel its own ACP session"
        );
        assert!(ctrl.has_active_guided_session());
    }
}
