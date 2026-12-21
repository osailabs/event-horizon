//! `eh-llama`: Tier 2 local intelligence backend (Ternary Bonsai 2.5 27B via managed `llama-server`
//! or external OpenAI-compatible loopback endpoint, plus deterministic `MockLlmBackend`).
//!
//! Key guarantees:
//! - Unified `LocalLlmBackend` trait (supports managed sidecar, external endpoint, or future FFI).
//! - Automatic 8 GB vs 12 GB VRAM budget sizing (`vram.rs`).
//! - Grammar-constrained JSON action output (`schema.rs`).
//! - Opaque-UI vision fallback with privacy redaction & Clean vs `#N` Set-of-Mark toggle (`som.rs`).
//! - `< 50 ms` cooperative cancellation tied directly to `intent_epoch` and `eh_safety::abort_epoch()`.

pub mod http;
pub mod schema;
pub mod som;
pub mod vram;

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use eh_core::{Action, MouseButton, Tier2Config, Tier2Engine, UiSnapshot, VisionFallbackMode};
use eh_os::CapturedFrame;
use eh_proto::Tier2StatusResponse;
use thiserror::Error;

use crate::http::{
    get_first_model_id, post_chat_completions_stream_auth, ParsedEndpoint,
};
use crate::schema::{
    build_chat_request_body_with_opts, build_warmup_request_body_with_opts, parse_tier2_output,
    ChatPayloadOptions,
};
use crate::som::{prepare_vision_image, PreparedVisionImage, VisionImageStyle};
use crate::vram::{detect_quant_format, plan_vram_budget, probe_nvidia_vram, GpuVramInfo, VramPlan};

#[derive(Debug, Error)]
pub enum LlmError {
    #[error("Tier 2 local LLM is disabled in configuration")]
    Disabled,
    #[error("configuration error: {0}")]
    Config(String),
    #[error("model or runtime binary not found: {0}")]
    NotFound(String),
    #[error("failed starting llama-server sidecar: {0}")]
    Launch(String),
    #[error("HTTP communication error: {0}")]
    Http(String),
    #[error("invalid model JSON output: {0}")]
    InvalidOutput(String),
    #[error("Tier 2 inference timed out after {0} ms")]
    Timeout(u64),
    #[error("Tier 2 inference cancelled (preempted by steering or kill switch)")]
    Cancelled,
}

/// Lock-free preemption handle checked every <= 50 ms during streaming inference.
#[derive(Debug, Clone)]
pub struct CancelHandle {
    intent_epoch: Arc<AtomicU64>,
    expected_intent_epoch: u64,
    expected_abort_epoch: u64,
}

impl CancelHandle {
    pub fn new(
        intent_epoch: Arc<AtomicU64>,
        expected_intent_epoch: u64,
        expected_abort_epoch: u64,
    ) -> Self {
        Self {
            intent_epoch,
            expected_intent_epoch,
            expected_abort_epoch,
        }
    }

    pub fn never() -> Self {
        Self {
            intent_epoch: Arc::new(AtomicU64::new(0)),
            expected_intent_epoch: 0,
            expected_abort_epoch: eh_safety::abort_epoch(),
        }
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.intent_epoch.load(Ordering::Acquire) != self.expected_intent_epoch
            || eh_safety::abort_epoch() != self.expected_abort_epoch
    }
}

/// Input payload to Tier 2 (`LocalLlmBackend::generate_action`).
#[derive(Debug, Clone)]
pub struct LlmActionRequest {
    pub session_id: u64,
    pub intent_epoch: u64,
    pub state_seq: u64,
    pub abort_epoch: u64,
    pub goal: String,
    pub utterance: Option<String>,
    pub constraints: Vec<String>,
    pub history: Vec<String>,
    pub snapshot: Option<UiSnapshot>,
    /// Optional captured screen/window frame (present when vision fallback is active).
    pub frame: Option<CapturedFrame>,
    pub vision_mode: VisionFallbackMode,
    pub opaque_use_som: bool,
    /// Actions already tried on the exact current unchanged screen with zero visual/DOM change.
    pub failed_actions: Vec<String>,
    /// Extra sampling temperature bump count when recovering from repeated blocked actions.
    pub retry_temp_bump: u8,
}

/// Structured result returned by Tier 2.
#[derive(Debug, Clone)]
pub struct LlmActionResponse {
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
}

/// Core local LLM abstraction (`04-models-and-training.md`), supporting managed sidecar,
/// external loopback server, in-process FFI, or mock testing.
pub trait LocalLlmBackend: Send + Sync {
    fn status(&self) -> Tier2StatusResponse;

    fn ensure_started(&self, cancel: &CancelHandle) -> Result<Tier2StatusResponse, LlmError>;

    fn generate_action(
        &self,
        req: &LlmActionRequest,
        cancel: &CancelHandle,
    ) -> Result<LlmActionResponse, LlmError>;

    fn unload(&self) -> Result<(), LlmError>;
}

#[derive(Debug, Clone)]
struct DiscoveredAssets {
    server_bin: Option<PathBuf>,
    model_path: Option<PathBuf>,
    mmproj_path: Option<PathBuf>,
    quant_format: String,
    has_mtp_weights: bool,
    supports_ptq1: bool,
    supports_mtp: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResolvedEngine {
    LlamaServer,
    OpenAiCompat,
    ManagedCommand,
}

struct ManagedServerState {
    child: Option<Child>,
    #[cfg(windows)]
    job_handle: Option<isize>,
    discovered_model: Option<String>,
    last_decode_tok_s: Option<f64>,
    last_prefill_tok_s: Option<f64>,
    last_error: Option<String>,
}

/// Multi-model Tier 2 local LLM backend supporting:
/// - Managed `llama-server` for ANY GGUF model (Ternary Bonsai 2.5 27B, Qwen, Nanbeige GGUF, Gemma, etc.)
/// - External OpenAI-compatible local/LAN servers (SGLang, vLLM, Ollama, LM Studio, llama-server)
/// - Managed custom local serve commands (e.g. `serve-nanbeige`, `sglang serve`, `vllm serve`)
pub struct ManagedLlamaServer {
    cfg: Tier2Config,
    engine: ResolvedEngine,
    endpoint: ParsedEndpoint,
    assets: DiscoveredAssets,
    gpu_at_init: Option<GpuVramInfo>,
    vram_plan: VramPlan,
    state: Mutex<ManagedServerState>,
}

impl ManagedLlamaServer {
    pub fn new(cfg: Tier2Config) -> Self {
        let engine = resolve_tier2_engine(&cfg);
        let endpoint = if let Some(ref ext) = cfg.external_base_url {
            ParsedEndpoint::parse(ext).unwrap_or(ParsedEndpoint {
                host: "127.0.0.1".into(),
                port: cfg.port,
                base_path: String::new(),
            })
        } else {
            ParsedEndpoint {
                host: "127.0.0.1".into(),
                port: cfg.port,
                base_path: String::new(),
            }
        };

        let assets = discover_assets(&cfg, engine);
        let gpu_at_init = probe_nvidia_vram();
        let vram_plan = plan_vram_budget(
            &cfg,
            gpu_at_init.as_ref(),
            assets.has_mtp_weights && assets.supports_mtp,
            assets.mmproj_path.is_some(),
        );

        Self {
            cfg,
            engine,
            endpoint,
            assets,
            gpu_at_init,
            vram_plan,
            state: Mutex::new(ManagedServerState {
                child: None,
                #[cfg(windows)]
                job_handle: None,
                discovered_model: None,
                last_decode_tok_s: None,
                last_prefill_tok_s: None,
                last_error: None,
            }),
        }
    }

    fn resolve_api_key(&self) -> Option<String> {
        let env_name = self.cfg.api_key_env.as_deref()?.trim();
        if env_name.is_empty() {
            return None;
        }
        std::env::var(env_name)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    }

    fn is_process_or_endpoint_healthy(&self) -> bool {
        let api_key = self.resolve_api_key();
        match crate::http::get_health(&self.endpoint, 250) {
            Ok(true) => true,
            Ok(false) => false,
            Err(_) => match get_first_model_id(&self.endpoint, api_key.as_deref(), 250) {
                Ok(maybe_id) => {
                    if let Some(id) = maybe_id {
                        if let Ok(mut st) = self.state.lock() {
                            if st.discovered_model.is_none() {
                                st.discovered_model = Some(id);
                            }
                        }
                    }
                    true
                }
                Err(_) => false,
            },
        }
    }

    fn effective_vision_available(&self) -> bool {
        if self.cfg.vision_mode == VisionFallbackMode::Off {
            return false;
        }
        match self.cfg.supports_vision {
            Some(v) => v,
            None => self.engine == ResolvedEngine::LlamaServer && self.assets.mmproj_path.is_some(),
        }
    }

    fn effective_model_name(&self) -> Option<String> {
        if let Some(ref m) = self.cfg.model {
            if !m.trim().is_empty() {
                return Some(m.trim().to_string());
            }
        }
        if let Ok(st) = self.state.lock() {
            if let Some(ref dm) = st.discovered_model {
                return Some(dm.clone());
            }
        }
        self.assets
            .model_path
            .as_ref()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned())
    }

    fn refresh_discovered_model(&self) {
        if self.cfg.model.as_deref().map(|s| !s.trim().is_empty()).unwrap_or(false) {
            return;
        }
        let api_key = self.resolve_api_key();
        if let Ok(Some(id)) = get_first_model_id(&self.endpoint, api_key.as_deref(), 600) {
            if let Ok(mut st) = self.state.lock() {
                st.discovered_model = Some(id);
            }
        }
    }

    fn build_server_args(&self, model_path: &Path) -> Vec<String> {
        let mut args = vec![
            "-m".into(),
            model_path.to_string_lossy().into_owned(),
            "-ngl".into(),
            self.vram_plan.n_gpu_layers.to_string(),
            "-fa".into(),
            "on".into(),
            "-c".into(),
            self.vram_plan.n_ctx.to_string(),
            "-np".into(),
            "1".into(),
            "-b".into(),
            "1024".into(),
            "-ub".into(),
            "512".into(),
            "--host".into(),
            self.endpoint.host.clone(),
            "--port".into(),
            self.endpoint.port.to_string(),
            "--jinja".into(),
            "--min-p".into(),
            "0".into(),
        ];

        if let Some(ref mmproj) = self.assets.mmproj_path {
            if self.cfg.vision_mode != VisionFallbackMode::Off {
                args.push("--mmproj".into());
                args.push(mmproj.to_string_lossy().into_owned());
                if self.vram_plan.mmproj_cpu_offload {
                    args.push("--no-mmproj-offload".into());
                }
                if self.cfg.image_max_tokens > 0 {
                    args.push("--image-max-tokens".into());
                    args.push(self.cfg.image_max_tokens.to_string());
                }
            }
        }

        if self.vram_plan.kv_q4 {
            args.push("--cache-type-k".into());
            args.push("q4_0".into());
            args.push("--cache-type-v".into());
            args.push("q4_0".into());
        } else {
            args.push("--cache-type-k".into());
            args.push("q8_0".into());
            args.push("--cache-type-v".into());
            args.push("q8_0".into());
        }

        if self.vram_plan.mtp_enabled {
            args.extend([
                "--spec-type".into(),
                "draft-mtp".into(),
                "--spec-draft-n-min".into(),
                "0".into(),
                "--spec-draft-n-max".into(),
                "3".into(),
                "--spec-draft-p-min".into(),
                "0.1".into(),
            ]);
        }

        if self.cfg.reasoning_budget >= 0 {
            args.push("--reasoning-budget".into());
            args.push(self.cfg.reasoning_budget.to_string());
        }
        if self.cfg.reasoning_budget == 0 && self.assets.supports_ptq1 {
            args.push("--no-reasoning-preserve".into());
        }

        // Allow optional extra user CLI args for llama-server
        args.extend(self.cfg.server_args.iter().cloned());

        args
    }

    fn warmup_system_kv_cache(&self, cancel: &CancelHandle) {
        self.refresh_discovered_model();
        let model_opt = self.effective_model_name();
        let is_llama = self.engine == ResolvedEngine::LlamaServer;
        let body = build_warmup_request_body_with_opts(
            model_opt.as_deref(),
            is_llama,
            self.cfg.reasoning_budget,
        );
        let api_key = self.resolve_api_key();
        if let Ok(body_json) = serde_json::to_string(&body) {
            let t0 = Instant::now();
            match post_chat_completions_stream_auth(
                &self.endpoint,
                &body_json,
                api_key.as_deref(),
                cancel,
                Duration::from_secs(15),
            ) {
                Ok(_) => {
                    tracing::info!(
                        warmup_ms = format!("{:.1}", t0.elapsed().as_secs_f64() * 1000.0),
                        model = ?model_opt,
                        "Pre-warmed Tier 2 GPU KV cache (system prompt + CUDA graphs)"
                    );
                }
                Err(e) => {
                    tracing::debug!(error = %e, "Non-fatal Tier 2 KV warmup skip");
                }
            }
        }
    }
}

impl Drop for ManagedLlamaServer {
    fn drop(&mut self) {
        let _ = self.unload();
    }
}

impl LocalLlmBackend for ManagedLlamaServer {
    fn status(&self) -> Tier2StatusResponse {
        let gpu_live = probe_nvidia_vram().or_else(|| self.gpu_at_init.clone());
        let running = self.is_process_or_endpoint_healthy();
        if running {
            self.refresh_discovered_model();
        }
        let st = self.state.lock().unwrap();
        let model_name = self
            .cfg
            .model
            .clone()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| st.discovered_model.clone())
            .or_else(|| {
                self.assets
                    .model_path
                    .as_ref()
                    .and_then(|p| p.file_name())
                    .map(|n| n.to_string_lossy().into_owned())
            });
        let vision_enabled = self.effective_vision_available();
        let backend_label = match self.engine {
            ResolvedEngine::OpenAiCompat => {
                if let Some(ref preset) = self.cfg.preset {
                    format!("openai_compat ({preset})")
                } else {
                    "openai_compat_http".into()
                }
            }
            ResolvedEngine::ManagedCommand => {
                if let Some(ref preset) = self.cfg.preset {
                    format!("managed_command ({preset})")
                } else {
                    "managed_command".into()
                }
            }
            ResolvedEngine::LlamaServer => "managed_llama_server".into(),
        };
        let quant_format = if self.assets.quant_format != "none" {
            self.assets.quant_format.clone()
        } else if let Some(ref m) = model_name {
            detect_quant_format(m)
        } else {
            "none".into()
        };

        Tier2StatusResponse {
            enabled: self.cfg.enabled,
            backend: backend_label,
            running,
            endpoint: self.endpoint.url(),
            model_name,
            quant_format,
            supports_ptq1: self.assets.supports_ptq1,
            supports_mtp: self.assets.supports_mtp,
            mtp_enabled: self.engine == ResolvedEngine::LlamaServer && self.vram_plan.mtp_enabled,
            vision_enabled,
            vision_on_gpu: vision_enabled
                && (self.engine != ResolvedEngine::LlamaServer || !self.vram_plan.mmproj_cpu_offload),
            kv_q4: self.engine == ResolvedEngine::LlamaServer && self.vram_plan.kv_q4,
            n_ctx: self.vram_plan.n_ctx,
            gpu_name: gpu_live.as_ref().map(|g| g.gpu_name.clone()),
            vram_total_mb: gpu_live.as_ref().map(|g| g.total_mb),
            vram_free_mb: gpu_live.as_ref().map(|g| g.free_mb),
            last_decode_tok_s: st.last_decode_tok_s,
            last_prefill_tok_s: st.last_prefill_tok_s,
            warnings: if self.engine == ResolvedEngine::LlamaServer {
                self.vram_plan.warnings.clone()
            } else {
                vec![]
            },
            error: st.last_error.clone(),
        }
    }

    fn ensure_started(&self, cancel: &CancelHandle) -> Result<Tier2StatusResponse, LlmError> {
        if !self.cfg.enabled {
            return Err(LlmError::Disabled);
        }
        if self.is_process_or_endpoint_healthy() {
            self.refresh_discovered_model();
            return Ok(self.status());
        }
        if self.engine == ResolvedEngine::OpenAiCompat {
            return Err(LlmError::Http(format!(
                "Tier 2 OpenAI-compatible endpoint {} is not reachable (/health and /v1/models failed). Start your model server (e.g. `serve-nanbeige`, `vllm serve`, or `ollama serve`) or configure `engine = \"managed_command\"`.",
                self.endpoint.url()
            )));
        }

        let (server_bin, args, log_path, boot_timeout_secs) = match self.engine {
            ResolvedEngine::ManagedCommand => {
                let bin = self.assets.server_bin.as_ref().ok_or_else(|| {
                    LlmError::NotFound(format!(
                        "Tier 2 managed_command server_bin '{}' not found in PATH or filesystem",
                        self.cfg.server_bin.as_deref().unwrap_or("<unset>")
                    ))
                })?;
                let mut cmd_args = self.cfg.server_args.clone();
                let has_port_arg = cmd_args.iter().any(|a| a == "--port" || a.starts_with("--port="));
                if !has_port_arg && self.cfg.port > 0 && self.cfg.external_base_url.is_none() {
                    cmd_args.push("--port".into());
                    cmd_args.push(self.endpoint.port.to_string());
                }
                let log_dir = std::env::temp_dir();
                (bin.clone(), cmd_args, log_dir.join("eh-tier2-server.log"), 120u64)
            }
            ResolvedEngine::LlamaServer => {
                let server_bin = self.assets.server_bin.as_ref().ok_or_else(|| {
                    LlmError::NotFound(format!(
                        "llama-server executable not found in '{}/bin' or PATH",
                        self.cfg.model_dir
                    ))
                })?;
                let model_path = self.assets.model_path.as_ref().ok_or_else(|| {
                    LlmError::NotFound(format!(
                        "no .gguf model found in '{}' (or configure [tier2] external_base_url / managed_command for SGLang/vLLM/Ollama/Nanbeige)",
                        self.cfg.model_dir
                    ))
                })?;
                let args = self.build_server_args(model_path);
                let log_path = to_abs_path(Path::new(&self.cfg.model_dir)).join("llama-server.log");
                (server_bin.clone(), args, log_path, 90u64)
            }
            ResolvedEngine::OpenAiCompat => unreachable!(),
        };

        {
            let mut st = self.state.lock().unwrap();
            if let Some(ref mut ch) = st.child {
                if ch.try_wait().ok().flatten().is_some() {
                    st.child = None;
                }
            }
            if st.child.is_none() {
                tracing::info!(
                    engine = ?self.engine,
                    bin = %server_bin.display(),
                    args = ?args,
                    endpoint = %self.endpoint.url(),
                    log = %log_path.display(),
                    "Spawning managed Tier 2 local LLM sidecar"
                );
                let mut cmd = Command::new(&server_bin);
                if self.engine == ResolvedEngine::LlamaServer {
                    if let Some(parent) = server_bin.parent() {
                        cmd.current_dir(parent);
                    }
                }
                let stderr_cfg = std::fs::File::create(&log_path)
                    .map(Stdio::from)
                    .unwrap_or_else(|_| Stdio::null());
                cmd.args(&args)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(stderr_cfg);
                #[cfg(windows)]
                {
                    use std::os::windows::process::CommandExt;
                    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
                    cmd.creation_flags(CREATE_NO_WINDOW);
                }
                #[cfg(unix)]
                {
                    use std::os::unix::process::CommandExt;
                    // Place managed server + any sub-workers (e.g. SGLang/vLLM Python children)
                    // into their own process group so `unload()` frees all GPU VRAM cleanly!
                    cmd.process_group(0);
                }

                match cmd.spawn() {
                    Ok(child) => {
                        #[cfg(windows)]
                        {
                            st.job_handle = bind_child_to_kill_on_close_job(&child);
                        }
                        st.child = Some(child);
                        st.last_error = None;
                    }
                    Err(e) => {
                        let msg = format!("failed spawning {}: {e}", server_bin.display());
                        st.last_error = Some(msg.clone());
                        return Err(LlmError::Launch(msg));
                    }
                }
            }
        }

        // Poll /health or /v1/models until ready
        let deadline = Instant::now() + Duration::from_secs(boot_timeout_secs);
        while Instant::now() < deadline {
            if cancel.is_cancelled() {
                return Err(LlmError::Cancelled);
            }
            if self.is_process_or_endpoint_healthy() {
                tracing::info!(endpoint = %self.endpoint.url(), "Managed Tier 2 sidecar is healthy and ready");
                self.warmup_system_kv_cache(cancel);
                return Ok(self.status());
            }
            {
                let mut st = self.state.lock().unwrap();
                if let Some(ref mut ch) = st.child {
                    if let Ok(Some(exit)) = ch.try_wait() {
                        st.child = None;
                        let msg = format!(
                            "Tier 2 server exited prematurely during model load (status {exit}); check {} for details",
                            log_path.display()
                        );
                        st.last_error = Some(msg.clone());
                        return Err(LlmError::Launch(msg));
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(120));
        }

        let msg = format!(
            "timed out waiting {}s for Tier 2 server at {} to become ready (check {})",
            boot_timeout_secs,
            self.endpoint.url(),
            log_path.display()
        );
        self.state.lock().unwrap().last_error = Some(msg.clone());
        Err(LlmError::Launch(msg))
    }

    fn generate_action(
        &self,
        req: &LlmActionRequest,
        cancel: &CancelHandle,
    ) -> Result<LlmActionResponse, LlmError> {
        self.ensure_started(cancel)?;

        let vision_style = resolve_vision_style(req, self.effective_vision_available());
        let max_dim = self.cfg.vision_max_dim.clamp(384, 1920);
        let prepared_vision: Option<PreparedVisionImage> = match (vision_style, req.frame.as_ref()) {
            (Some(style), Some(frame)) => {
                match prepare_vision_image(frame, req.snapshot.as_ref(), style, max_dim) {
                    Ok(img) => Some(img),
                    Err(e) => {
                        tracing::warn!(error = %e, "Failed preparing vision screenshot; continuing DOM-only");
                        None
                    }
                }
            }
            _ => None,
        };

        let model_name = self.effective_model_name();
        let is_llama = self.engine == ResolvedEngine::LlamaServer;
        let want_json_mode = self.cfg.use_json_mode.unwrap_or(true);
        let api_key = self.resolve_api_key();

        let body_val = build_chat_request_body_with_opts(
            req,
            prepared_vision.as_ref(),
            &ChatPayloadOptions {
                model: model_name.as_deref(),
                is_llama_cpp: is_llama,
                use_json_mode: want_json_mode,
                reasoning_budget: self.cfg.reasoning_budget,
                max_tokens: self.cfg.max_tokens,
            },
        );
        let body_json = serde_json::to_string(&body_val)
            .map_err(|e| LlmError::Config(format!("serialize request error: {e}")))?;

        let timeout = Duration::from_millis(self.cfg.request_timeout_ms.max(5_000));
        let stream_res = match post_chat_completions_stream_auth(
            &self.endpoint,
            &body_json,
            api_key.as_deref(),
            cancel,
            timeout,
        ) {
            Ok(r) => r,
            Err(LlmError::Http(ref msg)) if want_json_mode && msg.contains("HTTP 400") => {
                // Graceful fallback for local servers that reject `response_format: json_object`
                tracing::debug!("Retrying Tier 2 chat completion without response_format=json_object");
                let retry_val = build_chat_request_body_with_opts(
                    req,
                    prepared_vision.as_ref(),
                    &ChatPayloadOptions {
                        model: model_name.as_deref(),
                        is_llama_cpp: is_llama,
                        use_json_mode: false,
                        reasoning_budget: self.cfg.reasoning_budget,
                        max_tokens: self.cfg.max_tokens,
                    },
                );
                let retry_json = serde_json::to_string(&retry_val)
                    .map_err(|e| LlmError::Config(format!("serialize retry error: {e}")))?;
                post_chat_completions_stream_auth(
                    &self.endpoint,
                    &retry_json,
                    api_key.as_deref(),
                    cancel,
                    timeout,
                )?
            }
            Err(e) => return Err(e),
        };

        {
            let mut st = self.state.lock().unwrap();
            if stream_res.decode_tok_s.is_some() {
                st.last_decode_tok_s = stream_res.decode_tok_s;
            }
            if stream_res.prefill_tok_s.is_some() {
                st.last_prefill_tok_s = stream_res.prefill_tok_s;
            }
            st.last_error = None;
        }

        // If a reasoning model (e.g. Nanbeige / Qwen3) emitted JSON inside `content`, parse it;
        // if `content` is empty and only `reasoning_content` exists, try extracting JSON from it too.
        let parse_src = if !stream_res.content.trim().is_empty() {
            stream_res.content.as_str()
        } else {
            stream_res.reasoning_content.as_str()
        };

        let parsed = parse_tier2_output(
            parse_src,
            req.snapshot.as_ref(),
            prepared_vision.as_ref(),
        )?;

        Ok(LlmActionResponse {
            decision: parsed.decision,
            confidence: parsed.confidence,
            rationale: parsed.rationale,
            actions: parsed.actions,
            used_vision: prepared_vision.is_some(),
            vision_style: prepared_vision.as_ref().map(|v| v.style.as_str().to_string()),
            elapsed_ms: round2(stream_res.elapsed_ms),
            prefill_tok_s: stream_res.prefill_tok_s.map(round2),
            decode_tok_s: stream_res.decode_tok_s.map(round2),
            prompt_tokens: stream_res.prompt_tokens,
            completion_tokens: stream_res.completion_tokens,
        })
    }

    fn unload(&self) -> Result<(), LlmError> {
        let mut st = self.state.lock().unwrap();
        if let Some(mut child) = st.child.take() {
            tracing::info!("Stopping managed Tier 2 server sidecar to release GPU VRAM");
            #[cfg(unix)]
            unsafe {
                // Kill entire process group so wrapper scripts (e.g. serve-nanbeige -> sglang) release VRAM!
                let pgid = child.id() as libc::pid_t;
                if pgid > 0 {
                    libc::kill(-pgid, libc::SIGTERM);
                }
            }
            let _ = child.kill();
            let _ = child.wait();
        }
        #[cfg(windows)]
        if let Some(jh) = st.job_handle.take() {
            unsafe {
                let _ = windows::Win32::Foundation::CloseHandle(
                    windows::Win32::Foundation::HANDLE(jh as *mut _),
                );
            }
        }
        Ok(())
    }
}

#[cfg(windows)]
fn bind_child_to_kill_on_close_job(child: &Child) -> Option<isize> {
    use std::mem::size_of;
    use std::os::windows::io::AsRawHandle;
    use windows::Win32::Foundation::{CloseHandle, HANDLE};
    use windows::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };
    unsafe {
        let job = CreateJobObjectW(None, None).ok()?;
        let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let ok = SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            &info as *const _ as *const _,
            size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        )
        .is_ok();
        if !ok {
            let _ = CloseHandle(job);
            return None;
        }
        let proc_handle = HANDLE(child.as_raw_handle() as *mut _);
        if AssignProcessToJobObject(job, proc_handle).is_err() {
            let _ = CloseHandle(job);
            return None;
        }
        Some(job.0 as isize)
    }
}

/// Decide whether this request should attach a screenshot and in which style (`Clean` vs `SetOfMark`).
pub fn resolve_vision_style(
    req: &LlmActionRequest,
    mmproj_available: bool,
) -> Option<VisionImageStyle> {
    if !mmproj_available || req.frame.is_none() {
        return None;
    }
    match req.vision_mode {
        VisionFallbackMode::Off => None,
        VisionFallbackMode::Clean => Some(VisionImageStyle::Clean),
        VisionFallbackMode::Som => Some(VisionImageStyle::SetOfMark),
        VisionFallbackMode::Auto => {
            let opaque = req
                .snapshot
                .as_ref()
                .map(|s| s.dom_opaque)
                .unwrap_or(true);
            if opaque {
                Some(if req.opaque_use_som {
                    VisionImageStyle::SetOfMark
                } else {
                    VisionImageStyle::Clean
                })
            } else {
                None
            }
        }
    }
}

fn to_abs_path(p: &Path) -> PathBuf {
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(p))
            .unwrap_or_else(|_| p.to_path_buf())
    }
}

fn resolve_tier2_engine(cfg: &Tier2Config) -> ResolvedEngine {
    match cfg.engine {
        Tier2Engine::LlamaServer => ResolvedEngine::LlamaServer,
        Tier2Engine::OpenAiCompat => ResolvedEngine::OpenAiCompat,
        Tier2Engine::ManagedCommand => ResolvedEngine::ManagedCommand,
        Tier2Engine::Auto => {
            if cfg.external_base_url.as_deref().map(|s| !s.trim().is_empty()).unwrap_or(false) {
                if cfg.server_bin.as_deref().map(|s| !s.trim().is_empty()).unwrap_or(false)
                    && !cfg.server_args.is_empty()
                {
                    ResolvedEngine::ManagedCommand
                } else {
                    ResolvedEngine::OpenAiCompat
                }
            } else if let Some(ref bin) = cfg.server_bin {
                let lc = bin.to_ascii_lowercase();
                if !lc.contains("llama-server") && !lc.is_empty() {
                    ResolvedEngine::ManagedCommand
                } else {
                    ResolvedEngine::LlamaServer
                }
            } else {
                ResolvedEngine::LlamaServer
            }
        }
    }
}

fn find_executable(spec: &str) -> Option<PathBuf> {
    let expanded = if let Some(rest) = spec.strip_prefix("~/") {
        std::env::var("HOME")
            .ok()
            .map(|h| PathBuf::from(h).join(rest))
            .unwrap_or_else(|| PathBuf::from(spec))
    } else {
        PathBuf::from(spec)
    };
    if expanded.is_file() {
        return Some(expanded);
    }
    let abs = to_abs_path(&expanded);
    if abs.is_file() {
        return Some(abs);
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let p = dir.join(spec);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

fn discover_assets(cfg: &Tier2Config, engine: ResolvedEngine) -> DiscoveredAssets {
    if engine == ResolvedEngine::OpenAiCompat {
        let quant = cfg
            .model
            .as_deref()
            .map(detect_quant_format)
            .unwrap_or_else(|| "AUTO".into());
        return DiscoveredAssets {
            server_bin: None,
            model_path: None,
            mmproj_path: None,
            quant_format: quant,
            has_mtp_weights: false,
            supports_ptq1: false,
            supports_mtp: false,
        };
    }

    if engine == ResolvedEngine::ManagedCommand {
        let server_bin = cfg.server_bin.as_deref().and_then(find_executable);
        let quant = cfg
            .model
            .as_deref()
            .map(detect_quant_format)
            .unwrap_or_else(|| "AUTO".into());
        return DiscoveredAssets {
            server_bin,
            model_path: None,
            mmproj_path: None,
            quant_format: quant,
            has_mtp_weights: false,
            supports_ptq1: false,
            supports_mtp: false,
        };
    }

    let dir = to_abs_path(Path::new(&cfg.model_dir));

    let server_bin = cfg
        .server_bin
        .as_deref()
        .and_then(find_executable)
        .or_else(|| find_llama_server_in(&dir));

    let model_path = cfg
        .model_path
        .as_ref()
        .map(|s| to_abs_path(Path::new(s)))
        .filter(|p| p.exists())
        .or_else(|| find_best_model_gguf(&dir));

    let mmproj_path = cfg
        .mmproj_path
        .as_ref()
        .map(|s| to_abs_path(Path::new(s)))
        .filter(|p| p.exists())
        .or_else(|| find_mmproj_gguf(&dir));

    let model_name_lower = model_path
        .as_ref()
        .and_then(|p| p.file_name())
        .map(|n| n.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();

    let quant_format = if model_name_lower.is_empty() {
        "none".into()
    } else {
        detect_quant_format(&model_name_lower)
    };
    let has_mtp_weights = model_name_lower.contains("-mtp");

    let (supports_ptq1, supports_mtp) = server_bin
        .as_deref()
        .map(probe_server_capabilities)
        .unwrap_or((false, false));

    DiscoveredAssets {
        server_bin,
        model_path,
        mmproj_path,
        quant_format,
        has_mtp_weights,
        supports_ptq1,
        supports_mtp,
    }
}

fn find_llama_server_in(model_dir: &Path) -> Option<PathBuf> {
    let exe_name = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };

    let candidates = [
        model_dir.join("bin").join(exe_name),
        model_dir.join(exe_name),
    ];
    for c in &candidates {
        if c.exists() {
            return Some(c.clone());
        }
    }
    // Check 1 level deep inside `model_dir/bin/*/` (in case zip extracted into a subfolder)
    if let Ok(entries) = std::fs::read_dir(model_dir.join("bin")) {
        for ent in entries.flatten() {
            let p = ent.path().join(exe_name);
            if p.exists() {
                return Some(p);
            }
        }
    }
    // Fallback to PATH lookup
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let p = dir.join(exe_name);
            if p.exists() {
                return Some(p);
            }
        }
    }
    None
}

fn find_best_model_gguf(model_dir: &Path) -> Option<PathBuf> {
    let entries = std::fs::read_dir(model_dir).ok()?;
    let mut ggufs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            name.ends_with(".gguf") && !name.contains("mmproj") && !name.contains("kv-bias")
        })
        .collect();

    // Rank order matching NVIDIA CUDA performance best-to-fallback:
    // PTQ1_0-mtp > PTQ1_0 > PQ2_0-mtp > PQ2_0 > Q2_0-mtp > Q2_0 > any other .gguf
    ggufs.sort_by_key(|p| {
        let n = p
            .file_name()
            .map(|x| x.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        if n.contains("ptq1_0-mtp") {
            0
        } else if n.contains("ptq1_0") {
            1
        } else if n.contains("pq2_0-mtp") {
            2
        } else if n.contains("pq2_0") {
            3
        } else if n.contains("q2_0-mtp") {
            4
        } else if n.contains("q2_0") {
            5
        } else {
            6
        }
    });

    ggufs.into_iter().next()
}

fn find_mmproj_gguf(model_dir: &Path) -> Option<PathBuf> {
    let entries = std::fs::read_dir(model_dir).ok()?;
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            name.ends_with(".gguf") && name.contains("mmproj")
        })
        .collect();

    // Prefer compact Q8_0 (0.63 GB) over BF16 (0.93 GB) for 8-12 GB VRAM headroom
    files.sort_by_key(|p| {
        let n = p
            .file_name()
            .map(|x| x.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        if n.contains("q8_0") {
            0
        } else {
            1
        }
    });
    files.into_iter().next()
}

fn probe_server_capabilities(bin: &Path) -> (bool, bool) {
    let mut cmd = Command::new(bin);
    cmd.arg("--help");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    match cmd.output() {
        Ok(out) => {
            let text = format!(
                "{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            let supports_mtp = text.contains("draft-mtp") || text.contains("--spec-type");
            let supports_ptq1 =
                text.contains("prism") || text.contains("draft-mtp") || text.contains("kv-mean-center");
            (supports_ptq1, supports_mtp)
        }
        Err(_) => (false, false),
    }
}

/// Deterministic mock Tier 2 backend for `--mock` E2E verification and preemption unit tests.
pub struct MockLlmBackend {
    pub simulated_delay_ms: u64,
    pub calls_completed: AtomicU64,
    pub calls_cancelled: AtomicU64,
}

impl Default for MockLlmBackend {
    fn default() -> Self {
        Self::new(60)
    }
}

impl MockLlmBackend {
    pub fn new(simulated_delay_ms: u64) -> Self {
        Self {
            simulated_delay_ms,
            calls_completed: AtomicU64::new(0),
            calls_cancelled: AtomicU64::new(0),
        }
    }
}

impl LocalLlmBackend for MockLlmBackend {
    fn status(&self) -> Tier2StatusResponse {
        Tier2StatusResponse {
            enabled: true,
            backend: "mock_bonsai_t2".into(),
            running: true,
            endpoint: "mock://local".into(),
            model_name: Some("Ternary-Bonsai-2.5-27B-PTQ1_0-mtp (mock)".into()),
            quant_format: "PTQ1_0".into(),
            supports_ptq1: true,
            supports_mtp: true,
            mtp_enabled: true,
            vision_enabled: true,
            vision_on_gpu: true,
            kv_q4: false,
            n_ctx: 16_384,
            gpu_name: Some("Mock RTX 5070 12GB".into()),
            vram_total_mb: Some(12_227),
            vram_free_mb: Some(11_000),
            last_decode_tok_s: Some(180.0),
            last_prefill_tok_s: Some(2400.0),
            warnings: vec![],
            error: None,
        }
    }

    fn ensure_started(&self, cancel: &CancelHandle) -> Result<Tier2StatusResponse, LlmError> {
        if cancel.is_cancelled() {
            return Err(LlmError::Cancelled);
        }
        Ok(self.status())
    }

    fn generate_action(
        &self,
        req: &LlmActionRequest,
        cancel: &CancelHandle,
    ) -> Result<LlmActionResponse, LlmError> {
        let t0 = Instant::now();
        let steps = (self.simulated_delay_ms / 15).max(1);
        for _ in 0..steps {
            if cancel.is_cancelled() {
                self.calls_cancelled.fetch_add(1, Ordering::Relaxed);
                return Err(LlmError::Cancelled);
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        if cancel.is_cancelled() {
            self.calls_cancelled.fetch_add(1, Ordering::Relaxed);
            return Err(LlmError::Cancelled);
        }

        self.calls_completed.fetch_add(1, Ordering::Relaxed);
        let vision_style = resolve_vision_style(req, true);
        let used_vision = vision_style.is_some();
        let snap_id = req.snapshot.as_ref().map(|s| s.snapshot_id).unwrap_or(0);
        let goal_lower = req.goal.to_ascii_lowercase();
        let constraints_joined = req.constraints.join("; ").to_ascii_lowercase();

        // If the session already executed 2+ steps (or got a "done" constraint), complete cleanly
        if req.history.len() >= 2 || constraints_joined.contains("finish") || goal_lower.contains("finish") {
            return Ok(LlmActionResponse {
                decision: "complete".into(),
                confidence: 0.94,
                rationale: format!(
                    "Mock Bonsai 2.5 completed goal '{}' with constraints [{}]",
                    req.goal,
                    req.constraints.join(", ")
                ),
                actions: vec![Action::Complete {
                    summary: format!(
                        "Completed '{}' ({} steering constraints applied)",
                        req.goal,
                        req.constraints.len()
                    ),
                }],
                used_vision,
                vision_style: vision_style.map(|s| s.as_str().to_string()),
                elapsed_ms: round2(t0.elapsed().as_secs_f64() * 1000.0),
                prefill_tok_s: Some(2400.0),
                decode_tok_s: Some(180.0),
                prompt_tokens: Some(320),
                completion_tokens: Some(42),
            });
        }

        // Opaque canvas / vision fallback path -> emit mapped coordinate click
        if used_vision
            && req
                .snapshot
                .as_ref()
                .map(|s| s.dom_opaque)
                .unwrap_or(false)
        {
            let b = req
                .frame
                .as_ref()
                .map(|f| f.bounds)
                .unwrap_or_default();
            let (cx, cy) = if b.is_valid() { b.center() } else { (640, 360) };
            return Ok(LlmActionResponse {
                decision: "actions".into(),
                confidence: 0.87,
                rationale: format!(
                    "Opaque canvas detected; vision fallback ({}) targets canvas center ({cx}, {cy})",
                    vision_style.unwrap().as_str()
                ),
                actions: vec![Action::PointerClick {
                    x: cx,
                    y: cy,
                    button: MouseButton::Left,
                    count: 1,
                }],
                used_vision: true,
                vision_style: vision_style.map(|s| s.as_str().to_string()),
                elapsed_ms: round2(t0.elapsed().as_secs_f64() * 1000.0),
                prefill_tok_s: Some(1650.0),
                decode_tok_s: Some(172.0),
                prompt_tokens: Some(1180),
                completion_tokens: Some(38),
            });
        }

        // Steering constraint adaptation demo ("use search" / "search" -> set_value #2, else press #1)
        let action = if constraints_joined.contains("search") || goal_lower.contains("search") {
            Action::SetValue {
                snapshot_id: snap_id,
                element_id: 2,
                text: if constraints_joined.contains("dark") {
                    "dark theme".into()
                } else {
                    "event horizon".into()
                },
                submit: true,
            }
        } else {
            Action::Press {
                snapshot_id: snap_id,
                element_id: 1,
            }
        };

        Ok(LlmActionResponse {
            decision: "actions".into(),
            confidence: 0.89,
            rationale: format!(
                "Mock Bonsai 2.5 step for '{}' (constraints={})",
                req.goal,
                req.constraints.len()
            ),
            actions: vec![action],
            used_vision,
            vision_style: vision_style.map(|s| s.as_str().to_string()),
            elapsed_ms: round2(t0.elapsed().as_secs_f64() * 1000.0),
            prefill_tok_s: Some(2400.0),
            decode_tok_s: Some(180.0),
            prompt_tokens: Some(410),
            completion_tokens: Some(36),
        })
    }

    fn unload(&self) -> Result<(), LlmError> {
        Ok(())
    }
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancel_handle_preempts_inflight_mock_decode_immediately() {
        let epoch = Arc::new(AtomicU64::new(1));
        let cancel = CancelHandle::new(Arc::clone(&epoch), 1, eh_safety::abort_epoch());
        let backend = Arc::new(MockLlmBackend::new(600));

        let b2 = Arc::clone(&backend);
        let c2 = cancel.clone();
        let req = LlmActionRequest {
            session_id: 1,
            intent_epoch: 1,
            state_seq: 1,
            abort_epoch: eh_safety::abort_epoch(),
            goal: "open settings".into(),
            utterance: None,
            constraints: vec![],
            history: vec![],
            snapshot: None,
            frame: None,
            vision_mode: VisionFallbackMode::Off,
            opaque_use_som: false,
            failed_actions: vec![],
            retry_temp_bump: 0,
        };

        let h = std::thread::spawn(move || b2.generate_action(&req, &c2));
        std::thread::sleep(Duration::from_millis(45));
        // Simulate Flow 2 steering nudge incrementing intent_epoch mid-decode!
        epoch.fetch_add(1, Ordering::SeqCst);

        let res = h.join().unwrap();
        assert!(matches!(res, Err(LlmError::Cancelled)));
        assert_eq!(backend.calls_cancelled.load(Ordering::Relaxed), 1);
        assert_eq!(backend.calls_completed.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn openai_compat_tier2_discovers_model_and_parses_nanbeige_stream() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let srv = std::thread::spawn(move || {
            for _ in 0..12 {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
                let mut raw = Vec::new();
                let mut tmp = [0u8; 4096];
                loop {
                    let n = stream.read(&mut tmp).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&tmp[..n]);
                    if let Some(hdr_end) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        let hdr_s = String::from_utf8_lossy(&raw[..hdr_end]);
                        let cl = hdr_s
                            .lines()
                            .find_map(|l| {
                                let (k, v) = l.split_once(':')?;
                                if k.eq_ignore_ascii_case("content-length") {
                                    v.trim().parse::<usize>().ok()
                                } else {
                                    None
                                }
                            })
                            .unwrap_or(0);
                        if raw.len() >= hdr_end + 4 + cl {
                            break;
                        }
                    }
                }
                let req = String::from_utf8_lossy(&raw);

                if req.starts_with("GET /health") {
                    let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                } else if req.starts_with("GET /v1/models") {
                    let body = r#"{"object":"list","data":[{"id":"Nanbeige4.3-3B-FP8","object":"model"}]}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = stream.write_all(resp.as_bytes());
                } else if req.starts_with("POST /v1/chat/completions") {
                    assert!(
                        req.contains("\"model\":\"Nanbeige4.3-3B-FP8\""),
                        "expected discovered model name in request, got: {req}"
                    );
                    let sse = concat!(
                        "data: {\"choices\":[{\"delta\":{\"content\":\"{\\\"decision\\\":\\\"actions\\\",\\\"confidence\\\":0.92,\\\"rationale\\\":\\\"open settings\\\",\\\"actions\\\":[{\\\"kind\\\":\\\"launch_app\\\",\\\"query\\\":\\\"Settings\\\"}]}\"}}]}\n\n",
                        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":140,\"completion_tokens\":26}}\n\n",
                        "data: [DONE]\n\n"
                    );
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{}",
                        sse
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    break;
                }
            }
        });

        let cfg = Tier2Config {
            enabled: true,
            engine: Tier2Engine::OpenAiCompat,
            preset: Some("nanbeige".into()),
            external_base_url: Some(format!("http://{addr}/v1")),
            supports_vision: Some(false),
            ..Default::default()
        };
        let backend = ManagedLlamaServer::new(cfg);
        let req = LlmActionRequest {
            session_id: 1,
            intent_epoch: 1,
            state_seq: 1,
            abort_epoch: eh_safety::abort_epoch(),
            goal: "open settings".into(),
            utterance: None,
            constraints: vec![],
            history: vec![],
            snapshot: None,
            frame: None,
            vision_mode: VisionFallbackMode::Off,
            opaque_use_som: false,
            failed_actions: vec![],
            retry_temp_bump: 0,
        };
        let out = backend.generate_action(&req, &CancelHandle::never()).unwrap();
        srv.join().unwrap();

        assert_eq!(out.decision, "actions");
        assert_eq!(out.actions[0], Action::LaunchApp { query: "Settings".into() });
        assert_eq!(out.prompt_tokens, Some(140));
        assert_eq!(out.completion_tokens, Some(26));
        assert_eq!(backend.status().model_name.as_deref(), Some("Nanbeige4.3-3B-FP8"));
    }
}
