//! Event Horizon local background daemon (`ehd`).
//!
//! Architecture invariants:
//! - Dedicated OS thread for the Windows `WH_KEYBOARD_LL` double-Esc kill switch (lock-free).
//! - Dedicated COM MTA OS worker thread (`eh-os-worker`) owning `OsBackend` + `Controller`
//!   so UIA/Win32 calls stay thread-affine and never block Tokio IPC tasks.
//! - Dedicated Tier 2 inference worker thread (`eh-tier2-worker`) owning `LocalLlmBackend`
//!   (Ternary Bonsai 2.5 27B) so long GPU/vision decodes NEVER block `eh-os-worker`.
//! - Dedicated Tier 3 external intelligence worker thread (`eh-tier3-worker`) owning
//!   `OpenAiCompatProvider`, `McpClientPool`, and `AcpClient` (bridging ACP permissions into
//!   `AwaitingConfirm` and propagating `CancelHandle` / `abort_epoch`).
//! - User-scoped local Named Pipe (`\\.\pipe\event-horizon-<user>`) speaking JSON-RPC 2.0,
//!   plus `--mcp-stdio` mode exposing safety-gated MCP tools to external agents.

mod mcp_server;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

use clap::Parser;
use eh_audio::{AudioCapture, VadConfig, VadEvent, VoiceActivityDetector};
use eh_control::{Controller, GuidedStepOutcome};
use eh_core::{EventHorizonConfig, PrimaryBrain};
use eh_llama::{
    CancelHandle, LlmActionRequest, LlmActionResponse, LlmError, LocalLlmBackend,
    ManagedLlamaServer, MockLlmBackend,
};
use eh_os::OsBackend;
use eh_proto::{
    default_ipc_endpoint, methods, AcpPermissionParams, AcpPermissionPrompt, AcpPromptParams,
    AcpSetModelParams, AutoAnswerParams, AutoApproveParams, AutoStartParams, CaptureFrameParams,
    DomSnapshotParams, ExecuteActionParams, HelloResponse, JepaInspectParams, JepaSetDepthParams,
    McpCallParams, OverlayConfigParams, RpcRequest, RpcResponse, SaveConfigParams,
    SessionAnswerParams, SessionStartParams, SessionSteerParams, SetDryRunParams, Tier2PlanParams,
    Tier3PlanParams, UiSubmitParams, UiSubmitResponse, VoiceEnrollParams, VoiceRouteTextParams,
    VoiceStartParams, PROTOCOL_VERSION,
};
use eh_tier3::acp::{AcpClient, AcpControlHandle, AcpObserver, AcpPermissionDecision};
use eh_tier3::mcp_client::McpClientPool;
use eh_tier3::openai::{OpenAiCompatProvider, Tier3ActionResult};
use eh_tier3::Tier3Error;
use serde_json::json;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::oneshot;

#[derive(Debug, Parser)]
#[command(name = "ehd", about = "Event Horizon local computer-use daemon")]
struct Args {
    /// Optional path to event-horizon.toml configuration file.
    #[arg(long)]
    config: Option<PathBuf>,

    /// Override local IPC endpoint (default: user-scoped Windows Named Pipe).
    #[arg(long)]
    pipe: Option<String>,

    /// Explicitly force live input-injection mode (already the default).
    #[arg(long, default_value_t = false)]
    live: bool,

    /// Start in dry-run preview mode (highlights targets on HUD without injecting OS inputs).
    #[arg(long, default_value_t = false)]
    dry_run: bool,

    /// Use deterministic in-memory MockOsBackend + MockLlmBackend instead of real OS/GPU.
    #[arg(long, default_value_t = false)]
    mock: bool,

    /// Simulated Tier 2 latency in ms when running with `--mock` (useful for testing preemption).
    #[arg(long, default_value_t = 60)]
    mock_delay_ms: u64,

    /// Disable the native click-through HUD overlay window.
    #[arg(long, default_value_t = false)]
    no_overlay: bool,

    /// Run as an MCP JSON-RPC 2.0 server over stdin/stdout (bridges to running `ehd` unless `--standalone` or `--mock`).
    #[arg(long, default_value_t = false)]
    mcp_stdio: bool,

    /// With `--mcp-stdio`, run an embedded in-process Controller instead of bridging to a running `ehd` pipe.
    #[arg(long, default_value_t = false)]
    standalone: bool,
}

enum WorkerJob {
    Rpc {
        req: RpcRequest,
        reply: oneshot::Sender<RpcResponse>,
    },
    SyncAbort,
    VoiceSpeechStart,
    VoiceSpeechChunk(Vec<f32>),
    VoiceSpeechCancelled,
    VoiceUtterance {
        pcm: Vec<f32>,
        allow_live: bool,
    },
    HudBanner {
        text: String,
        ttl_ms: Option<u64>,
    },
    SingleTier2Finished {
        rpc_id: u64,
        req_intent_epoch: u64,
        req_abort_epoch: u64,
        execute: bool,
        confirmed: bool,
        allow_live: bool,
        result: Result<LlmActionResponse, LlmError>,
        reply: Option<oneshot::Sender<RpcResponse>>,
    },
    SingleTier3Finished {
        rpc_id: u64,
        req_intent_epoch: u64,
        req_abort_epoch: u64,
        execute: bool,
        confirmed: bool,
        allow_live: bool,
        result: Result<Tier3ActionResult, Tier3Error>,
        reply: oneshot::Sender<RpcResponse>,
    },
    GuidedTier2Finished {
        session_id: u64,
        req_intent_epoch: u64,
        req_abort_epoch: u64,
        result: Result<LlmActionResponse, LlmError>,
    },
    GuidedTier3Finished {
        session_id: u64,
        req_intent_epoch: u64,
        req_abort_epoch: u64,
        result: Result<Tier3ActionResult, Tier3Error>,
    },
    GuidedNextStep {
        session_id: u64,
        expected_epoch: u64,
    },
    Shutdown,
}

enum Tier2Job {
    Start {
        rpc_id: u64,
        reply: oneshot::Sender<RpcResponse>,
    },
    Unload {
        rpc_id: u64,
        reply: oneshot::Sender<RpcResponse>,
    },
    SinglePlan {
        rpc_id: u64,
        req: LlmActionRequest,
        execute: bool,
        confirmed: bool,
        allow_live: bool,
        reply: Option<oneshot::Sender<RpcResponse>>,
    },
    GuidedPlan {
        req: LlmActionRequest,
    },
    Shutdown,
}

enum Tier3Job {
    SinglePlan {
        rpc_id: u64,
        req: LlmActionRequest,
        execute: bool,
        confirmed: bool,
        allow_live: bool,
        reply: oneshot::Sender<RpcResponse>,
    },
    GuidedEscalate {
        req: LlmActionRequest,
        prefer_acp: bool,
        reason: String,
    },
    McpServers {
        rpc_id: u64,
        reply: oneshot::Sender<RpcResponse>,
    },
    McpTools {
        rpc_id: u64,
        reply: oneshot::Sender<RpcResponse>,
    },
    McpCall {
        rpc_id: u64,
        params: McpCallParams,
        daemon_dry_run: bool,
        require_confirmation: bool,
        reply: oneshot::Sender<RpcResponse>,
    },
    AcpPrompt {
        rpc_id: u64,
        params: AcpPromptParams,
        expected_intent_epoch: u64,
        expected_abort_epoch: u64,
        reply: Option<oneshot::Sender<RpcResponse>>,
    },
    AcpSetModel {
        rpc_id: u64,
        params: AcpSetModelParams,
        reply: oneshot::Sender<RpcResponse>,
    },
    Shutdown,
}

struct DaemonAcpObserver {
    os_tx: mpsc::SyncSender<WorkerJob>,
    require_confirmation: bool,
}

impl AcpObserver for DaemonAcpObserver {
    fn on_update(&self, text: &str) {
        let short: String = text.chars().take(44).collect();
        let _ = self.os_tx.try_send(WorkerJob::HudBanner {
            text: format!("ACP: {short}"),
            ttl_ms: Some(3200),
        });
    }

    fn on_permission_requested(&self, prompt: &AcpPermissionPrompt) -> Option<AcpPermissionDecision> {
        let short: String = prompt.title.chars().take(34).collect();
        if !self.require_confirmation {
            let _ = self.os_tx.try_send(WorkerJob::HudBanner {
                text: format!("ACP: {short}"),
                ttl_ms: Some(2200),
            });
            return Some(AcpPermissionDecision {
                approve: true,
                option_id: None,
            });
        }
        let _ = self.os_tx.try_send(WorkerJob::HudBanner {
            text: format!("ACP CONFIRM [{:?}]: {short}", prompt.risk),
            ttl_ms: None,
        });
        None
    }
}

struct VoiceCaptureSession {
    device_name: String,
    stop: Arc<AtomicBool>,
    speaking: Arc<AtomicBool>,
    level_bits: Arc<AtomicU32>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl VoiceCaptureSession {
    fn start(
        device_hint: Option<&str>,
        vad_cfg: VadConfig,
        allow_live: bool,
        worker_tx: mpsc::SyncSender<WorkerJob>,
    ) -> Result<Self, String> {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let speaking = Arc::new(AtomicBool::new(false));
        let speaking_bg = Arc::clone(&speaking);
        let level_bits = Arc::new(AtomicU32::new(0.0f32.to_bits()));
        let level_bg = Arc::clone(&level_bits);
        let hint_owned = device_hint.map(|s| s.to_string());
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<String, String>>(1);

        let thread = std::thread::Builder::new()
            .name("eh-voice-mic".into())
            .spawn(move || {
                let mut capture = match AudioCapture::start(hint_owned.as_deref()) {
                    Ok(c) => c,
                    Err(e) => {
                        let _ = init_tx.send(Err(e.to_string()));
                        return;
                    }
                };
                let dev_name = capture.device_name.clone();
                let _ = init_tx.send(Ok(dev_name));

                let mut vad = VoiceActivityDetector::new(vad_cfg);
                let mut scratch = Vec::with_capacity(4096);

                while !stop_bg.load(Ordering::Relaxed) {
                    scratch.clear();
                    capture.drain_into(&mut scratch);
                    if !scratch.is_empty() {
                        for ev in vad.push_samples(&scratch) {
                            match ev {
                                VadEvent::SpeechStart => {
                                    speaking_bg.store(true, Ordering::Relaxed);
                                    let _ = worker_tx.try_send(WorkerJob::VoiceSpeechStart);
                                }
                                VadEvent::SpeechChunk(chunk) => {
                                    let _ = worker_tx.try_send(WorkerJob::VoiceSpeechChunk(chunk));
                                }
                                VadEvent::SpeechCancelled => {
                                    speaking_bg.store(false, Ordering::Relaxed);
                                    let _ = worker_tx.try_send(WorkerJob::VoiceSpeechCancelled);
                                }
                                VadEvent::UtteranceComplete(pcm) => {
                                    speaking_bg.store(false, Ordering::Relaxed);
                                    let _ = worker_tx.try_send(WorkerJob::VoiceUtterance {
                                        pcm,
                                        allow_live,
                                    });
                                }
                            }
                        }
                        speaking_bg.store(vad.is_speaking(), Ordering::Relaxed);
                        level_bg.store(vad.smoothed_level().to_bits(), Ordering::Relaxed);
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }

                speaking_bg.store(false, Ordering::Relaxed);
                level_bg.store(0.0f32.to_bits(), Ordering::Relaxed);
                if let Some(pcm) = vad.flush() {
                    let _ = worker_tx.try_send(WorkerJob::VoiceUtterance { pcm, allow_live });
                }
                tracing::info!("Voice capture thread stopped cleanly");
            })
            .map_err(|e| format!("failed spawning eh-voice-mic thread: {e}"))?;

        match init_rx.recv() {
            Ok(Ok(device_name)) => Ok(Self {
                device_name,
                stop,
                speaking,
                level_bits,
                thread: Some(thread),
            }),
            Ok(Err(e)) => Err(e),
            Err(_) => Err("eh-voice-mic thread exited during startup".into()),
        }
    }

    fn current_level(&self) -> f32 {
        f32::from_bits(self.level_bits.load(Ordering::Relaxed))
    }

    fn is_speaking(&self) -> bool {
        self.speaking.load(Ordering::Relaxed)
    }

    fn stop_now(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for VoiceCaptureSession {
    fn drop(&mut self) {
        self.stop_now();
    }
}

fn load_config(
    path_override: Option<PathBuf>,
    live_flag: bool,
    dry_run_flag: bool,
) -> EventHorizonConfig {
    let candidate = path_override.or_else(|| {
        let local = PathBuf::from("event-horizon.toml");
        if local.exists() {
            Some(local)
        } else {
            None
        }
    });

    let mut cfg = match candidate {
        Some(p) => match std::fs::read_to_string(&p) {
            Ok(text) => match toml::from_str::<EventHorizonConfig>(&text) {
                Ok(parsed) => {
                    tracing::info!(path = %p.display(), "Loaded Event Horizon config");
                    parsed
                }
                Err(e) => {
                    tracing::warn!(path = %p.display(), error = %e, "Invalid config TOML; falling back to defaults");
                    EventHorizonConfig::default()
                }
            },
            Err(e) => {
                tracing::warn!(path = %p.display(), error = %e, "Could not read config; falling back to defaults");
                EventHorizonConfig::default()
            }
        },
        None => EventHorizonConfig::default(),
    };

    if dry_run_flag {
        cfg.safety.dry_run = true;
    } else if live_flag {
        cfg.safety.dry_run = false;
    }
    cfg
}

fn spawn_tier2_worker(
    backend: Arc<dyn LocalLlmBackend>,
    intent_epoch: Arc<AtomicU64>,
    os_tx: mpsc::SyncSender<WorkerJob>,
) -> Result<(mpsc::Sender<Tier2Job>, std::thread::JoinHandle<()>), String> {
    let (tx, rx) = mpsc::channel::<Tier2Job>();

    let handle = std::thread::Builder::new()
        .name("eh-tier2-worker".into())
        .spawn(move || {
            while let Ok(job) = rx.recv() {
                match job {
                    Tier2Job::Start { rpc_id, reply } => {
                        let cancel = CancelHandle::never();
                        let resp = match backend.ensure_started(&cancel) {
                            Ok(st) => {
                                RpcResponse::ok(rpc_id, serde_json::to_value(st).unwrap_or(json!({})))
                            }
                            Err(e) => RpcResponse::err(rpc_id, -32020, e.to_string()),
                        };
                        let _ = reply.send(resp);
                    }
                    Tier2Job::Unload { rpc_id, reply } => {
                        let resp = match backend.unload() {
                            Ok(()) => RpcResponse::ok(
                                rpc_id,
                                serde_json::to_value(backend.status()).unwrap_or(json!({})),
                            ),
                            Err(e) => RpcResponse::err(rpc_id, -32021, e.to_string()),
                        };
                        let _ = reply.send(resp);
                    }
                    Tier2Job::SinglePlan {
                        rpc_id,
                        req,
                        execute,
                        confirmed,
                        allow_live,
                        reply,
                    } => {
                        let cancel = CancelHandle::new(
                            Arc::clone(&intent_epoch),
                            req.intent_epoch,
                            req.abort_epoch,
                        );
                        let res = if cancel.is_cancelled() {
                            Err(LlmError::Cancelled)
                        } else {
                            backend.generate_action(&req, &cancel)
                        };
                        let _ = os_tx.send(WorkerJob::SingleTier2Finished {
                            rpc_id,
                            req_intent_epoch: req.intent_epoch,
                            req_abort_epoch: req.abort_epoch,
                            execute,
                            confirmed,
                            allow_live,
                            result: res,
                            reply,
                        });
                    }
                    Tier2Job::GuidedPlan { req } => {
                        let cancel = CancelHandle::new(
                            Arc::clone(&intent_epoch),
                            req.intent_epoch,
                            req.abort_epoch,
                        );
                        let res = if cancel.is_cancelled() {
                            Err(LlmError::Cancelled)
                        } else {
                            backend.generate_action(&req, &cancel)
                        };
                        let _ = os_tx.send(WorkerJob::GuidedTier2Finished {
                            session_id: req.session_id,
                            req_intent_epoch: req.intent_epoch,
                            req_abort_epoch: req.abort_epoch,
                            result: res,
                        });
                    }
                    Tier2Job::Shutdown => {
                        let _ = backend.unload();
                        break;
                    }
                }
            }
            tracing::info!("Tier 2 LLM worker thread exited cleanly");
        })
        .map_err(|e| format!("failed spawning eh-tier2-worker: {e}"))?;

    Ok((tx, handle))
}

fn spawn_tier3_worker(
    cfg: EventHorizonConfig,
    pipe_name: String,
    intent_epoch: Arc<AtomicU64>,
    os_tx: mpsc::SyncSender<WorkerJob>,
) -> Result<
    (
        mpsc::Sender<Tier3Job>,
        Arc<OpenAiCompatProvider>,
        AcpControlHandle,
        std::thread::JoinHandle<()>,
    ),
    String,
> {
    let (tx, rx) = mpsc::channel::<Tier3Job>();

    let openai = Arc::new(OpenAiCompatProvider::new(
        cfg.tier3.clone(),
        cfg.privacy.clone(),
        cfg.safety.excluded_apps.clone(),
    ));
    let openai_bg = Arc::clone(&openai);

    let exe_path = std::env::current_exe()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "ehd".into());
    let eh_mcp_desc = Some((
        exe_path,
        vec!["--mcp-stdio".into(), "--pipe".into(), pipe_name],
    ));
    let acp_allow_screenshots = cfg.acp.allow_screenshots;
    let acp_vision_max_dim = cfg.tier2.vision_max_dim;
    let mut acp_client = AcpClient::new(cfg.acp.clone(), eh_mcp_desc);
    let acp_handle = acp_client.control_handle();
    let mcp_configs = cfg.mcp_servers.clone();
    let require_confirmation = cfg.safety.require_confirmation;

    let handle = std::thread::Builder::new()
        .name("eh-tier3-worker".into())
        .spawn(move || {
            let mut mcp_pool = McpClientPool::new(mcp_configs);
            let observer = DaemonAcpObserver {
                os_tx: os_tx.clone(),
                require_confirmation,
            };

            while let Ok(job) = rx.recv() {
                match job {
                    Tier3Job::SinglePlan {
                        rpc_id,
                        req,
                        execute,
                        confirmed,
                        allow_live,
                        reply,
                    } => {
                        let cancel = CancelHandle::new(
                            Arc::clone(&intent_epoch),
                            req.intent_epoch,
                            req.abort_epoch,
                        );
                        let res = openai_bg.plan_action(&req, &cancel);
                        let _ = os_tx.send(WorkerJob::SingleTier3Finished {
                            rpc_id,
                            req_intent_epoch: req.intent_epoch,
                            req_abort_epoch: req.abort_epoch,
                            execute,
                            confirmed,
                            allow_live,
                            result: res,
                            reply,
                        });
                    }
                    Tier3Job::GuidedEscalate {
                        req,
                        prefer_acp,
                        reason,
                    } => {
                        let cancel = CancelHandle::new(
                            Arc::clone(&intent_epoch),
                            req.intent_epoch,
                            req.abort_epoch,
                        );
                        let res = if prefer_acp {
                            // Prefer 1:1 native screen resolution (up to 1920 px) for frontier ACP
                            // models so screenshot pixel coordinates match `click(x, y)` 1-to-1!
                            let (img_b64, screen_dims) = if acp_allow_screenshots {
                                req.frame
                                    .as_ref()
                                    .and_then(|frame| {
                                        let max_dim = acp_vision_max_dim.max(1920).clamp(896, 1920);
                                        eh_llama::som::prepare_vision_image(
                                            frame,
                                            req.snapshot.as_ref(),
                                            eh_llama::som::VisionImageStyle::Clean,
                                            max_dim,
                                        )
                                        .ok()
                                        .map(|img| {
                                            let b64 = img
                                                .data_uri
                                                .strip_prefix("data:image/png;base64,")
                                                .unwrap_or(&img.data_uri)
                                                .to_string();
                                            (
                                                Some(b64),
                                                Some((
                                                    frame.width,
                                                    frame.height,
                                                    img.encoded_w,
                                                    img.encoded_h,
                                                )),
                                            )
                                        })
                                    })
                                    .unwrap_or((None, None))
                            } else {
                                (None, None)
                            };
                            let brief = build_acp_desktop_prompt(&req, &reason, screen_dims);
                            let used_vision = img_b64.is_some();
                            let t0 = std::time::Instant::now();
                            match acp_client.run_prompt_with_image(
                                &brief,
                                img_b64.as_deref(),
                                None,
                                &cancel,
                                &observer,
                            ) {
                                Ok((_sid, summary)) => {
                                    let model_lbl = acp_client
                                        .status()
                                        .current_model
                                        .unwrap_or_else(|| "acp-agent".into());
                                    Ok(Tier3ActionResult {
                                        provider: "acp".into(),
                                        model: model_lbl,
                                        decision: "complete".into(),
                                        confidence: 0.95,
                                        rationale: summary.clone(),
                                        actions: vec![eh_core::Action::Complete { summary }],
                                        used_vision,
                                        vision_blocked_by_privacy: false,
                                        elapsed_ms: (t0.elapsed().as_secs_f64() * 1000.0 * 100.0)
                                            .round()
                                            / 100.0,
                                        prompt_tokens: None,
                                        completion_tokens: None,
                                    })
                                }
                                Err(e) => Err(e),
                            }
                        } else {
                            openai_bg.plan_action(&req, &cancel)
                        };
                        let _ = os_tx.send(WorkerJob::GuidedTier3Finished {
                            session_id: req.session_id,
                            req_intent_epoch: req.intent_epoch,
                            req_abort_epoch: req.abort_epoch,
                            result: res,
                        });
                    }
                    Tier3Job::McpServers { rpc_id, reply } => {
                        let list = mcp_pool.server_statuses();
                        let _ = reply.send(RpcResponse::ok(
                            rpc_id,
                            serde_json::to_value(list).unwrap_or(json!([])),
                        ));
                    }
                    Tier3Job::McpTools { rpc_id, reply } => {
                        let tools = mcp_pool.list_all_tools();
                        let _ = reply.send(RpcResponse::ok(
                            rpc_id,
                            serde_json::to_value(tools).unwrap_or(json!([])),
                        ));
                    }
                    Tier3Job::McpCall {
                        rpc_id,
                        params,
                        daemon_dry_run,
                        require_confirmation,
                        reply,
                    } => {
                        let resp = match mcp_pool.call_tool(
                            &params.server,
                            &params.tool,
                            params.arguments,
                            daemon_dry_run,
                            require_confirmation,
                            params.confirmed,
                            params.allow_live,
                        ) {
                            Ok(r) => {
                                RpcResponse::ok(rpc_id, serde_json::to_value(r).unwrap_or(json!({})))
                            }
                            Err(e) => RpcResponse::err(rpc_id, -32030, e.to_string()),
                        };
                        let _ = reply.send(resp);
                    }
                    Tier3Job::AcpPrompt {
                        rpc_id,
                        params,
                        expected_intent_epoch,
                        expected_abort_epoch,
                        reply,
                    } => {
                        let cancel = CancelHandle::new(
                            Arc::clone(&intent_epoch),
                            expected_intent_epoch,
                            expected_abort_epoch,
                        );
                        let out = acp_client.run_prompt(
                            &params.prompt,
                            params.resume_session_id.as_deref(),
                            &cancel,
                            &observer,
                        );
                        if let Some(tx_reply) = reply {
                            let resp = match out {
                                Ok((sid, summary)) => RpcResponse::ok(
                                    rpc_id,
                                    json!({
                                        "sessionId": sid,
                                        "summary": summary,
                                        "status": acp_client.status()
                                    }),
                                ),
                                Err(e) => RpcResponse::err(rpc_id, -32031, e.to_string()),
                            };
                            let _ = tx_reply.send(resp);
                        }
                    }
                    Tier3Job::AcpSetModel {
                        rpc_id,
                        params,
                        reply,
                    } => {
                        let cancel = CancelHandle::never();
                        let resp = match acp_client.set_model(
                            &params.model,
                            params.thought_level.as_deref(),
                            &cancel,
                        ) {
                            Ok(st) => RpcResponse::ok(
                                rpc_id,
                                serde_json::to_value(st).unwrap_or(json!({})),
                            ),
                            Err(e) => RpcResponse::err(rpc_id, -32037, e.to_string()),
                        };
                        let _ = reply.send(resp);
                    }
                    Tier3Job::Shutdown => {
                        acp_client.shutdown();
                        mcp_pool.shutdown_all();
                        break;
                    }
                }
            }
            tracing::info!("Tier 3 external worker thread exited cleanly");
        })
        .map_err(|e| format!("failed spawning eh-tier3-worker: {e}"))?;

    Ok((tx, openai, acp_handle, handle))
}

#[allow(clippy::too_many_arguments)]
fn dispatch_rpc(
    ctrl: &mut Controller,
    pipe_name: &str,
    voice_session: &mut Option<VoiceCaptureSession>,
    worker_tx: &mpsc::SyncSender<WorkerJob>,
    tier2_backend: &Arc<dyn LocalLlmBackend>,
    tier2_tx: &mpsc::Sender<Tier2Job>,
    tier3_provider: &Arc<OpenAiCompatProvider>,
    acp_handle: &AcpControlHandle,
    tier3_tx: &mpsc::Sender<Tier3Job>,
    req: RpcRequest,
    reply: oneshot::Sender<RpcResponse>,
) {
    let id = req.id;
    let sync_resp = match req.method.as_str() {
        methods::HELLO => {
            let resp = HelloResponse {
                protocol_version: PROTOCOL_VERSION.to_string(),
                daemon_version: env!("CARGO_PKG_VERSION").to_string(),
                capabilities: ctrl.os().capabilities(),
                dry_run: ctrl.config().safety.dry_run,
                pipe_name: pipe_name.to_string(),
            };
            RpcResponse::ok(id, serde_json::to_value(resp).unwrap_or(json!({})))
        }

        methods::STATUS => {
            let st = ctrl.status();
            RpcResponse::ok(id, serde_json::to_value(st).unwrap_or(json!({})))
        }

        methods::DOM_SNAPSHOT => {
            let params: DomSnapshotParams = if req.params.is_null() {
                DomSnapshotParams {
                    max_elements: None,
                    timeout_ms: None,
                }
            } else {
                match serde_json::from_value(req.params) {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = reply.send(RpcResponse::err(id, -32602, format!("invalid params: {e}")));
                        return;
                    }
                }
            };
            match ctrl.snapshot_dom(params.max_elements, params.timeout_ms) {
                Ok(snap) => RpcResponse::ok(id, serde_json::to_value(snap).unwrap_or(json!({}))),
                Err(e) => RpcResponse::err(id, -32000, e.to_string()),
            }
        }

        methods::LIST_WINDOWS => {
            let wins = ctrl.list_windows();
            RpcResponse::ok(id, serde_json::to_value(wins).unwrap_or(json!([])))
        }

        methods::CAPTURE_FRAME => {
            let params: CaptureFrameParams = if req.params.is_null() {
                CaptureFrameParams::default()
            } else {
                match serde_json::from_value(req.params) {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = reply.send(RpcResponse::err(id, -32602, format!("invalid params: {e}")));
                        return;
                    }
                }
            };
            match ctrl.capture_frame(params) {
                Ok(res) => RpcResponse::ok(id, serde_json::to_value(res).unwrap_or(json!({}))),
                Err(e) => RpcResponse::err(id, -32000, e.to_string()),
            }
        }

        methods::ACTION_EXECUTE => {
            let params: ExecuteActionParams = match serde_json::from_value(req.params) {
                Ok(p) => p,
                Err(e) => {
                    let _ = reply.send(RpcResponse::err(id, -32602, format!("invalid action params: {e}")));
                    return;
                }
            };
            match ctrl.execute_action(params) {
                Ok(res) => RpcResponse::ok(id, serde_json::to_value(res).unwrap_or(json!({}))),
                Err(e) => RpcResponse::err(id, -32001, e.to_string()),
            }
        }

        methods::MODE_SET_DRY_RUN => {
            let params: SetDryRunParams = match serde_json::from_value(req.params) {
                Ok(p) => p,
                Err(e) => {
                    let _ = reply.send(RpcResponse::err(id, -32602, format!("invalid params: {e}")));
                    return;
                }
            };
            ctrl.set_dry_run(params.dry_run);
            RpcResponse::ok(id, json!({ "dryRun": ctrl.config().safety.dry_run }))
        }

        methods::SESSION_ABORT => {
            let reason = req
                .params
                .get("reason")
                .and_then(|v| v.as_str())
                .unwrap_or("rpc session.abort");
            let epoch = ctrl.abort_now(reason);
            RpcResponse::ok(id, json!({ "abortEpoch": epoch }))
        }

        methods::SESSION_START => {
            let params: SessionStartParams = match serde_json::from_value(req.params) {
                Ok(p) => p,
                Err(e) => {
                    let _ = reply.send(RpcResponse::err(id, -32602, format!("invalid session.start params: {e}")));
                    return;
                }
            };
            let (st, maybe_req) = ctrl.start_guided_session(params);
            if let Some(llm_req) = maybe_req {
                dispatch_guided_plan(ctrl.config(), tier2_tx, tier3_tx, llm_req);
            }
            RpcResponse::ok(id, serde_json::to_value(st).unwrap_or(json!({})))
        }

        methods::SESSION_STEER => {
            let params: SessionSteerParams = match serde_json::from_value(req.params) {
                Ok(p) => p,
                Err(e) => {
                    let _ = reply.send(RpcResponse::err(id, -32602, format!("invalid session.steer params: {e}")));
                    return;
                }
            };
            let (steer_resp, maybe_req) = ctrl.steer_session(params);
            if let Some(llm_req) = maybe_req {
                dispatch_guided_plan(ctrl.config(), tier2_tx, tier3_tx, llm_req);
            }
            RpcResponse::ok(id, serde_json::to_value(steer_resp).unwrap_or(json!({})))
        }

        methods::SESSION_STATUS => {
            let st = ctrl.session_status();
            RpcResponse::ok(id, serde_json::to_value(st).unwrap_or(json!({})))
        }

        methods::SESSION_PAUSE => {
            let st = ctrl.pause_session();
            RpcResponse::ok(id, serde_json::to_value(st).unwrap_or(json!({})))
        }

        methods::SESSION_RESUME => {
            let (st, maybe_req) = ctrl.resume_session();
            if let Some(llm_req) = maybe_req {
                dispatch_guided_plan(ctrl.config(), tier2_tx, tier3_tx, llm_req);
            }
            RpcResponse::ok(id, serde_json::to_value(st).unwrap_or(json!({})))
        }

        methods::SESSION_ANSWER => {
            let params: SessionAnswerParams = match serde_json::from_value(req.params) {
                Ok(p) => p,
                Err(e) => {
                    let _ = reply.send(RpcResponse::err(id, -32602, format!("invalid session.answer params: {e}")));
                    return;
                }
            };
            let (st, executions, maybe_req) = ctrl.answer_session(params);
            if let Some(llm_req) = maybe_req {
                dispatch_guided_plan(ctrl.config(), tier2_tx, tier3_tx, llm_req);
            }
            RpcResponse::ok(
                id,
                json!({
                    "session": st,
                    "executions": executions
                }),
            )
        }

        // ---- Phase 3: Flow 1 (`Autonomous E2E` PreflightQA -> TaskSpec) ----
        methods::AUTO_START => {
            let params: AutoStartParams = match serde_json::from_value(req.params) {
                Ok(p) => p,
                Err(e) => {
                    let _ = reply.send(RpcResponse::err(id, -32602, format!("invalid auto.start params: {e}")));
                    return;
                }
            };
            let st = ctrl.start_autonomous_preflight(params, None);
            RpcResponse::ok(id, serde_json::to_value(st).unwrap_or(json!({})))
        }

        methods::AUTO_ANSWER => {
            let params: AutoAnswerParams = match serde_json::from_value(req.params) {
                Ok(p) => p,
                Err(e) => {
                    let _ = reply.send(RpcResponse::err(id, -32602, format!("invalid auto.answer params: {e}")));
                    return;
                }
            };
            match ctrl.answer_autonomous_preflight(params) {
                Ok(st) => RpcResponse::ok(id, serde_json::to_value(st).unwrap_or(json!({}))),
                Err(e) => RpcResponse::err(id, -32032, e.to_string()),
            }
        }

        methods::AUTO_APPROVE => {
            let params: AutoApproveParams = if req.params.is_null() {
                AutoApproveParams::default()
            } else {
                match serde_json::from_value(req.params) {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = reply.send(RpcResponse::err(id, -32602, format!("invalid auto.approve params: {e}")));
                        return;
                    }
                }
            };
            match ctrl.approve_autonomous_task(params) {
                Ok((pf_st, sess_st, llm_req)) => {
                    dispatch_guided_plan(ctrl.config(), tier2_tx, tier3_tx, llm_req);
                    RpcResponse::ok(
                        id,
                        json!({
                            "preflight": pf_st,
                            "session": sess_st
                        }),
                    )
                }
                Err(e) => RpcResponse::err(id, -32033, e.to_string()),
            }
        }

        methods::AUTO_STATUS => {
            let st = ctrl.preflight_status();
            RpcResponse::ok(id, serde_json::to_value(st).unwrap_or(json!({})))
        }

        // ---- Tier 1.5 (SIAN CPU Screen Perception / `eh-jepa`) ----
        methods::JEPA_STATUS => {
            let st = ctrl.jepa_status();
            RpcResponse::ok(id, serde_json::to_value(st).unwrap_or(json!({})))
        }

        methods::JEPA_INSPECT => {
            let params: JepaInspectParams = if req.params.is_null() {
                JepaInspectParams::default()
            } else {
                match serde_json::from_value(req.params) {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = reply.send(RpcResponse::err(id, -32602, format!("invalid jepa.inspect params: {e}")));
                        return;
                    }
                }
            };
            match ctrl.jepa_inspect(params) {
                Ok(res) => RpcResponse::ok(id, serde_json::to_value(res).unwrap_or(json!({}))),
                Err(e) => RpcResponse::err(id, -32040, e.to_string()),
            }
        }

        methods::JEPA_SET_DEPTH => {
            let params: JepaSetDepthParams = match serde_json::from_value(req.params) {
                Ok(p) => p,
                Err(e) => {
                    let _ = reply.send(RpcResponse::err(id, -32602, format!("invalid jepa.set_depth params: {e}")));
                    return;
                }
            };
            match ctrl.jepa_set_depth(params.exit_depth) {
                Ok(st) => RpcResponse::ok(id, serde_json::to_value(st).unwrap_or(json!({}))),
                Err(e) => RpcResponse::err(id, -32041, e.to_string()),
            }
        }

        // ---- Tier 2 (Local Ternary Bonsai 2.5 27B) ----
        methods::TIER2_STATUS => {
            let st = tier2_backend.status();
            RpcResponse::ok(id, serde_json::to_value(st).unwrap_or(json!({})))
        }

        methods::TIER2_START => {
            let _ = tier2_tx.send(Tier2Job::Start { rpc_id: id, reply });
            return;
        }

        methods::TIER2_UNLOAD => {
            let _ = tier2_tx.send(Tier2Job::Unload { rpc_id: id, reply });
            return;
        }

        methods::TIER2_PLAN => {
            let params: Tier2PlanParams = match serde_json::from_value(req.params) {
                Ok(p) => p,
                Err(e) => {
                    let _ = reply.send(RpcResponse::err(id, -32602, format!("invalid tier2.plan params: {e}")));
                    return;
                }
            };
            match ctrl.prepare_single_tier2_request(&params.prompt, params.vision_mode) {
                Ok(llm_req) => {
                    let _ = tier2_tx.send(Tier2Job::SinglePlan {
                        rpc_id: id,
                        req: llm_req,
                        execute: params.execute,
                        confirmed: params.confirmed,
                        allow_live: params.allow_live,
                        reply: Some(reply),
                    });
                    return;
                }
                Err(e) => RpcResponse::err(id, -32022, e.to_string()),
            }
        }

        // ---- Phase 3: Tier 3 OpenAI-compatible API, MCP Client, ACP Client ----
        methods::TIER3_STATUS => {
            let st = tier3_provider.status();
            RpcResponse::ok(id, serde_json::to_value(st).unwrap_or(json!({})))
        }

        methods::TIER3_PLAN => {
            let params: Tier3PlanParams = match serde_json::from_value(req.params) {
                Ok(p) => p,
                Err(e) => {
                    let _ = reply.send(RpcResponse::err(id, -32602, format!("invalid tier3.plan params: {e}")));
                    return;
                }
            };
            match ctrl.prepare_single_tier2_request(&params.prompt, params.vision_mode) {
                Ok(llm_req) => {
                    let _ = tier3_tx.send(Tier3Job::SinglePlan {
                        rpc_id: id,
                        req: llm_req,
                        execute: params.execute,
                        confirmed: params.confirmed,
                        allow_live: params.allow_live,
                        reply,
                    });
                    return;
                }
                Err(e) => RpcResponse::err(id, -32034, e.to_string()),
            }
        }

        methods::MCP_SERVERS => {
            let _ = tier3_tx.send(Tier3Job::McpServers { rpc_id: id, reply });
            return;
        }

        methods::MCP_TOOLS => {
            let _ = tier3_tx.send(Tier3Job::McpTools { rpc_id: id, reply });
            return;
        }

        methods::MCP_CALL => {
            let params: McpCallParams = match serde_json::from_value(req.params) {
                Ok(p) => p,
                Err(e) => {
                    let _ = reply.send(RpcResponse::err(id, -32602, format!("invalid mcp.call params: {e}")));
                    return;
                }
            };
            let _ = tier3_tx.send(Tier3Job::McpCall {
                rpc_id: id,
                params,
                daemon_dry_run: ctrl.config().safety.dry_run,
                require_confirmation: ctrl.config().safety.require_confirmation,
                reply,
            });
            return;
        }

        methods::ACP_STATUS => {
            let st = acp_handle.status();
            RpcResponse::ok(id, serde_json::to_value(st).unwrap_or(json!({})))
        }

        methods::ACP_PROMPT => {
            let params: AcpPromptParams = match serde_json::from_value(req.params) {
                Ok(p) => p,
                Err(e) => {
                    let _ = reply.send(RpcResponse::err(id, -32602, format!("invalid acp.prompt params: {e}")));
                    return;
                }
            };
            let ep = ctrl.bump_intent_epoch();
            let ab = eh_safety::abort_epoch();
            if params.wait {
                let _ = tier3_tx.send(Tier3Job::AcpPrompt {
                    rpc_id: id,
                    params,
                    expected_intent_epoch: ep,
                    expected_abort_epoch: ab,
                    reply: Some(reply),
                });
                return;
            } else {
                let _ = tier3_tx.send(Tier3Job::AcpPrompt {
                    rpc_id: id,
                    params,
                    expected_intent_epoch: ep,
                    expected_abort_epoch: ab,
                    reply: None,
                });
                RpcResponse::ok(
                    id,
                    json!({
                        "dispatched": true,
                        "intentEpoch": ep,
                        "status": acp_handle.status()
                    }),
                )
            }
        }

        methods::ACP_SET_MODEL => {
            let params: AcpSetModelParams = match serde_json::from_value(req.params) {
                Ok(p) => p,
                Err(e) => {
                    let _ = reply.send(RpcResponse::err(id, -32602, format!("invalid acp.set_model params: {e}")));
                    return;
                }
            };
            let _ = tier3_tx.send(Tier3Job::AcpSetModel {
                rpc_id: id,
                params,
                reply,
            });
            return;
        }

        methods::ACP_PERMISSION => {
            let params: AcpPermissionParams = match serde_json::from_value(req.params) {
                Ok(p) => p,
                Err(e) => {
                    let _ = reply.send(RpcResponse::err(id, -32602, format!("invalid acp.permission params: {e}")));
                    return;
                }
            };
            match acp_handle.resolve_permission(AcpPermissionDecision {
                approve: params.approve,
                option_id: params.option_id,
            }) {
                Ok(msg) => {
                    ctrl.set_voice_hud(Some(msg.clone()), Some(2400));
                    RpcResponse::ok(
                        id,
                        json!({
                            "message": msg,
                            "status": acp_handle.status()
                        }),
                    )
                }
                Err(e) => RpcResponse::err(id, -32035, e.to_string()),
            }
        }

        methods::STATS => {
            let stats = ctrl.stats();
            RpcResponse::ok(id, serde_json::to_value(stats).unwrap_or(json!({})))
        }

        methods::OVERLAY_CONFIG => {
            let params: OverlayConfigParams = if req.params.is_null() {
                OverlayConfigParams::default()
            } else {
                match serde_json::from_value(req.params) {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = reply.send(RpcResponse::err(id, -32602, format!("invalid overlay config: {e}")));
                        return;
                    }
                }
            };
            let st = ctrl.overlay_config(params);
            RpcResponse::ok(id, serde_json::to_value(st).unwrap_or(json!({})))
        }

        methods::OVERLAY_CLEAR => {
            let st = ctrl.overlay_clear();
            RpcResponse::ok(id, serde_json::to_value(st).unwrap_or(json!({})))
        }

        methods::OVERLAY_STATUS => {
            let st = ctrl.overlay_status();
            RpcResponse::ok(id, serde_json::to_value(st).unwrap_or(json!({})))
        }

        methods::OVERLAY_DEMO => {
            let st = ctrl.overlay_demo();
            RpcResponse::ok(id, serde_json::to_value(st).unwrap_or(json!({})))
        }

        methods::VOICE_STATUS => {
            let listening = voice_session.is_some();
            let dev = voice_session.as_ref().map(|v| v.device_name.clone());
            let st = ctrl.voice_status(listening, dev);
            RpcResponse::ok(id, serde_json::to_value(st).unwrap_or(json!({})))
        }

        methods::VOICE_ROUTE_TEXT => {
            let params: VoiceRouteTextParams = match serde_json::from_value(req.params) {
                Ok(p) => p,
                Err(e) => {
                    let _ = reply.send(RpcResponse::err(id, -32602, format!("invalid voice route params: {e}")));
                    return;
                }
            };
            // Allow voice confirm/cancel to resolve a live ACP permission gate directly!
            let lc = params.text.trim().to_ascii_lowercase();
            if acp_handle.has_pending_permission() {
                if matches!(lc.as_str(), "confirm" | "approve" | "yes" | "proceed") {
                    if let Ok(msg) = acp_handle.resolve_permission(AcpPermissionDecision {
                        approve: true,
                        option_id: None,
                    }) {
                        ctrl.set_voice_hud(Some(msg.clone()), Some(2400));
                        let _ = reply.send(RpcResponse::ok(
                            id,
                            json!({
                                "transcript": params.text,
                                "tier": 0,
                                "engine": "acp_permission_bridge",
                                "confidence": 0.99,
                                "routeMs": 0.1,
                                "actions": [],
                                "escalated": false,
                                "rationale": msg,
                                "executions": []
                            }),
                        ));
                        return;
                    }
                } else if matches!(lc.as_str(), "cancel" | "deny" | "no" | "reject") {
                    if let Ok(msg) = acp_handle.resolve_permission(AcpPermissionDecision {
                        approve: false,
                        option_id: None,
                    }) {
                        ctrl.set_voice_hud(Some(msg.clone()), Some(2400));
                        let _ = reply.send(RpcResponse::ok(
                            id,
                            json!({
                                "transcript": params.text,
                                "tier": 0,
                                "engine": "acp_permission_bridge",
                                "confidence": 0.99,
                                "routeMs": 0.1,
                                "actions": [],
                                "escalated": false,
                                "rationale": msg,
                                "executions": []
                            }),
                        ));
                        return;
                    }
                }
            }

            let res = ctrl.route_text_utterance(params);
            RpcResponse::ok(id, serde_json::to_value(res).unwrap_or(json!({})))
        }

        methods::VOICE_START => {
            let params: VoiceStartParams = if req.params.is_null() {
                VoiceStartParams::default()
            } else {
                match serde_json::from_value(req.params) {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = reply.send(RpcResponse::err(id, -32602, format!("invalid voice start params: {e}")));
                        return;
                    }
                }
            };
            let status = ctrl.voice_status(false, None);
            if !status.tinyasr_loaded {
                let msg = status.error.unwrap_or_else(|| "TinyASR is not installed".into());
                let _ = reply.send(RpcResponse::err(id, -32010, msg));
                return;
            }
            if let Some(mut old) = voice_session.take() {
                old.stop_now();
            }
            let dev_hint = params
                .device
                .as_deref()
                .or(ctrl.config().voice.input_device.as_deref());
            let vad_cfg = VadConfig {
                endpoint_ms: ctrl.config().feel.vad_endpoint_ms,
                min_rms: ctrl.config().voice.vad_min_rms,
                min_speech_ms: 140,
            };
            match VoiceCaptureSession::start(dev_hint, vad_cfg, params.allow_live, worker_tx.clone())
            {
                Ok(session) => {
                    let dev = session.device_name.clone();
                    *voice_session = Some(session);
                    ctrl.set_voice_hud(Some("MIC: LISTENING".into()), None);
                    let st = ctrl.voice_status(true, Some(dev));
                    RpcResponse::ok(id, serde_json::to_value(st).unwrap_or(json!({})))
                }
                Err(e) => RpcResponse::err(id, -32010, format!("voice start failed: {e}")),
            }
        }

        methods::VOICE_STOP => {
            if let Some(mut s) = voice_session.take() {
                s.stop_now();
            }
            ctrl.reset_voice_stream();
            ctrl.set_voice_hud(None, None);
            let st = ctrl.voice_status(false, None);
            RpcResponse::ok(id, serde_json::to_value(st).unwrap_or(json!({})))
        }

        methods::VOICE_ENROLL => {
            let params: VoiceEnrollParams = match serde_json::from_value(req.params) {
                Ok(p) => p,
                Err(e) => {
                    let _ = reply.send(RpcResponse::err(id, -32602, format!("invalid enroll params: {e}")));
                    return;
                }
            };
            if voice_session.is_some() {
                let _ = reply.send(RpcResponse::err(
                    id,
                    -32011,
                    "stop live voice listening (`eh-cli voice stop`) before enrolling a reflex",
                ));
                return;
            }
            let dev_hint = params
                .device
                .as_deref()
                .or(ctrl.config().voice.input_device.as_deref());
            ctrl.set_voice_hud(
                Some(format!("ENROLLING: SAY '{}'...", params.command)),
                None,
            );
            match eh_audio::record_fixed_pcm(params.duration_ms, dev_hint) {
                Ok(pcm) => match ctrl.enroll_voice_reflex(params.command, &pcm) {
                    Ok(resp) => RpcResponse::ok(id, serde_json::to_value(resp).unwrap_or(json!({}))),
                    Err(e) => {
                        ctrl.set_voice_hud(None, None);
                        RpcResponse::err(id, -32012, format!("enroll failed: {e}"))
                    }
                },
                Err(e) => {
                    ctrl.set_voice_hud(None, None);
                    RpcResponse::err(id, -32012, format!("mic recording failed: {e}"))
                }
            }
        }

        // ---- Desktop UX (`eh-app` Skydive Floating Pill & Setup/Settings Hub) ----
        methods::UI_STATE => {
            let listening = voice_session.is_some();
            let speaking = voice_session
                .as_ref()
                .map(|s| s.is_speaking())
                .unwrap_or(false);
            let level = voice_session
                .as_ref()
                .map(|s| s.current_level())
                .unwrap_or(0.0);
            let dev = voice_session.as_ref().map(|s| s.device_name.clone());
            let t2_st = tier2_backend.status();
            let st = ctrl.build_ui_state(listening, speaking, level, dev, &t2_st);
            RpcResponse::ok(id, serde_json::to_value(st).unwrap_or(json!({})))
        }

        methods::UI_SUBMIT => {
            let params: UiSubmitParams = match serde_json::from_value(req.params) {
                Ok(p) => p,
                Err(e) => {
                    let _ = reply.send(RpcResponse::err(id, -32602, format!("invalid ui.submit params: {e}")));
                    return;
                }
            };
            let text = params.text.trim().to_string();
            if text.is_empty() {
                RpcResponse::ok(
                    id,
                    serde_json::to_value(UiSubmitResponse {
                        mode: "noop".into(),
                        summary: String::new(),
                        tier: 0,
                        session_started: false,
                    })
                    .unwrap_or(json!({})),
                )
            } else if ctrl.has_active_guided_session() {
                let (steer_resp, maybe_req) = ctrl.steer_session(SessionSteerParams {
                    text: text.clone(),
                    allow_live: params.allow_live,
                });
                ctrl.record_ui_activity("text", text, Some(2), None, steer_resp.message.clone());
                if let Some(llm_req) = maybe_req {
                    dispatch_guided_plan(ctrl.config(), tier2_tx, tier3_tx, llm_req);
                }
                RpcResponse::ok(
                    id,
                    serde_json::to_value(UiSubmitResponse {
                        mode: "steer".into(),
                        summary: steer_resp.message,
                        tier: 2,
                        session_started: false,
                    })
                    .unwrap_or(json!({})),
                )
            } else {
                // Fast-path: try Tier 0 / Tier 1 first; escalate seamlessly to a live Guided Session!
                let vr = ctrl.route_text_utterance(VoiceRouteTextParams {
                    text: text.clone(),
                    refresh_dom: true,
                    execute: true,
                    confirmed: false,
                    allow_live: params.allow_live,
                });
                if vr.escalated {
                    let (_st, maybe_req) = ctrl.start_guided_session_opts(
                        SessionStartParams {
                            mode: eh_core::ControlMode::Guided,
                            prompt: text.clone(),
                            max_steps: None,
                            vision_mode: None,
                            allow_live: params.allow_live,
                        },
                        true,
                    );
                    let started = maybe_req.is_some();
                    if let Some(llm_req) = maybe_req {
                        dispatch_guided_plan(ctrl.config(), tier2_tx, tier3_tx, llm_req);
                    }
                    let summary = format!("Running: {text}");
                    ctrl.record_ui_activity("text", text, Some(2), Some(vr.route_ms), summary.clone());
                    RpcResponse::ok(
                        id,
                        serde_json::to_value(UiSubmitResponse {
                            mode: "guided".into(),
                            summary,
                            tier: 2,
                            session_started: started,
                        })
                        .unwrap_or(json!({})),
                    )
                } else {
                    let summary = vr
                        .executions
                        .first()
                        .map(|e| e.summary.clone())
                        .unwrap_or_else(|| vr.rationale.clone());
                    ctrl.record_ui_activity("text", text, Some(vr.tier), Some(vr.route_ms), summary.clone());
                    RpcResponse::ok(
                        id,
                        serde_json::to_value(UiSubmitResponse {
                            mode: format!("tier{}", vr.tier),
                            summary,
                            tier: vr.tier,
                            session_started: false,
                        })
                        .unwrap_or(json!({})),
                    )
                }
            }
        }

        methods::CONFIG_GET => {
            RpcResponse::ok(id, serde_json::to_value(ctrl.config()).unwrap_or(json!({})))
        }

        methods::CONFIG_SAVE => {
            let params: SaveConfigParams = match serde_json::from_value(req.params) {
                Ok(p) => p,
                Err(e) => {
                    let _ = reply.send(RpcResponse::err(id, -32602, format!("invalid config.save params: {e}")));
                    return;
                }
            };
            if params.persist {
                match toml::to_string_pretty(&params.config) {
                    Ok(serialized) => {
                        if let Err(e) = std::fs::write("event-horizon.toml", serialized) {
                            let _ = reply.send(RpcResponse::err(
                                id,
                                -32050,
                                format!("failed writing event-horizon.toml: {e}"),
                            ));
                            return;
                        }
                    }
                    Err(e) => {
                        let _ = reply.send(RpcResponse::err(
                            id,
                            -32050,
                            format!("failed serializing config: {e}"),
                        ));
                        return;
                    }
                }
            }
            // Applying cursor preferences should never cut off a live utterance.
            let old = ctrl.config();
            let restart_mic = voice_session.is_some()
                && (old.voice.input_device != params.config.voice.input_device
                    || old.voice.language != params.config.voice.language
                    || old.voice.tinyasr_dir != params.config.voice.tinyasr_dir
                    || old.voice.threads != params.config.voice.threads
                    || old.feel.vad_endpoint_ms != params.config.feel.vad_endpoint_ms
                    || old.voice.vad_min_rms != params.config.voice.vad_min_rms);
            ctrl.apply_user_config(params.config);
            if restart_mic {
                if let Some(mut old) = voice_session.take() {
                    old.stop_now();
                }
                if !ctrl.voice_status(false, None).tinyasr_loaded {
                    ctrl.set_voice_hud(Some("Install TinyASR in Voice control".into()), Some(3500));
                    let _ = reply.send(RpcResponse::ok(id, serde_json::to_value(ctrl.config()).unwrap_or(json!({}))));
                    return;
                }
                let dev_hint = ctrl.config().voice.input_device.as_deref();
                let vad_cfg = VadConfig {
                    endpoint_ms: ctrl.config().feel.vad_endpoint_ms,
                    min_rms: ctrl.config().voice.vad_min_rms,
                    min_speech_ms: 140,
                };
                if let Ok(sess) = VoiceCaptureSession::start(dev_hint, vad_cfg, true, worker_tx.clone()) {
                    *voice_session = Some(sess);
                }
            }
            RpcResponse::ok(id, serde_json::to_value(ctrl.config()).unwrap_or(json!({})))
        }

        other => RpcResponse::err(id, -32601, format!("method not found: {other}")),
    };

    let _ = reply.send(sync_resp);
}

fn dispatch_guided_plan(
    cfg: &EventHorizonConfig,
    tier2_tx: &mpsc::Sender<Tier2Job>,
    tier3_tx: &mpsc::Sender<Tier3Job>,
    req: LlmActionRequest,
) {
    match cfg.primary_brain {
        PrimaryBrain::Acp if cfg.acp.enabled => {
            let _ = tier3_tx.send(Tier3Job::GuidedEscalate {
                req,
                prefer_acp: true,
                reason: "primary_brain=acp".into(),
            });
        }
        PrimaryBrain::Tier3Api if cfg.tier3.enabled => {
            let _ = tier3_tx.send(Tier3Job::GuidedEscalate {
                req,
                prefer_acp: false,
                reason: "primary_brain=tier3_api".into(),
            });
        }
        _ => {
            let _ = tier2_tx.send(Tier2Job::GuidedPlan { req });
        }
    }
}

fn build_acp_desktop_prompt(
    req: &LlmActionRequest,
    reason: &str,
    screen_dims: Option<(u32, u32, u32, u32)>,
) -> String {
    let mut s = String::with_capacity(1280);
    s.push_str("You are controlling the user's live desktop through Event Horizon's `event-horizon` MCP tools.\n");
    s.push_str("Available MCP tools:\n");
    s.push_str("- `click(x, y, button?, count?)`: click exact screen pixels (preferred for dock icons, buttons, tabs, links)\n");
    s.push_str("- `type_text(text, submit?)`: type text into the focused input\n");
    s.push_str("- `press_keys(keys)`: send keyboard shortcut (e.g. `[\"ctrl\", \"l\"]`, `[\"enter\"]`)\n");
    s.push_str("- `scroll(dy, dx?, x?, y?)`: scroll vertically/horizontally\n");
    s.push_str("- `window_control(op, target?)`: focus/minimize/maximize/close a window by app name (e.g. `op: \"focus\", target: \"firefox\"`)\n");
    s.push_str("- `launch_app(query)`: launch an app by name\n");
    s.push_str("- `capture_frame(includeImage: true)` / `ui_snapshot()` / `list_windows()`\n");
    s.push_str("NOTE: GOAL may come from live speech recognition (minor homophones, phonetic splits, or clipped words are possible). Infer the user's true intent from the live screenshot and open windows, perform all needed steps cleanly via MCP tools, and do not guess blindly if the goal is unclear.\n");
    if let Some((sw, sh, ew, eh)) = screen_dims {
        if sw == ew && sh == eh {
            s.push_str(&format!(
                "COORDINATE SPACE: Screen & attached screenshot are BOTH {}x{} pixels (1:1 exact pixel match — pass pixel x,y directly to `click`).\n",
                sw, sh
            ));
        } else {
            s.push_str(&format!(
                "COORDINATE SPACE: Screen is {}x{} pixels; attached screenshot is downscaled to {}x{}. Scale image (ix, iy) to screen pixels x = ix * {} / {}, y = iy * {} / {} when calling `click`.\n",
                sw, sh, ew, eh, sw, ew, sh, eh
            ));
        }
    }
    s.push('\n');
    s.push_str(&format!("GOAL: {}\n", req.goal.trim()));
    if !reason.is_empty() && !reason.starts_with("primary_brain=") {
        s.push_str(&format!("CONTEXT: {reason}\n"));
    }
    if let Some(ref utt) = req.utterance {
        if !utt.trim().is_empty() && utt.trim() != req.goal.trim() {
            s.push_str(&format!("LATEST USER STEERING: {}\n", utt.trim()));
        }
    }
    if !req.constraints.is_empty() {
        s.push_str("ENVIRONMENT & CONSTRAINTS:\n");
        for c in &req.constraints {
            s.push_str(&format!("- {c}\n"));
        }
    }
    if let Some(ref snap) = req.snapshot {
        s.push_str(&format!(
            "ACTIVE WINDOW: app='{}' title='{}' snapshotId={} dom_opaque={}\n",
            snap.window.app, snap.window.title, snap.snapshot_id, snap.dom_opaque
        ));
        if !snap.elements.is_empty() {
            s.push_str("VISIBLE UI ELEMENTS (compact):\n");
            for el in snap.elements.iter().take(60) {
                let lbl = if el.sensitive {
                    "<SENSITIVE>".to_string()
                } else {
                    el.name.chars().take(48).collect()
                };
                s.push_str(&format!(
                    "  #{} {} '{}' ({},{} {}x{})\n",
                    el.id, el.role, lbl, el.bounds.x, el.bounds.y, el.bounds.w, el.bounds.h
                ));
            }
        }
    }
    if !req.history.is_empty() {
        s.push_str("RECENT HISTORY:\n");
        for h in req.history.iter().rev().take(6).rev() {
            s.push_str(&format!("- {h}\n"));
        }
    }
    s.push_str("\nComplete the goal concisely and return a short final summary.");
    s
}

fn handle_guided_outcome(
    outcome: GuidedStepOutcome,
    tx_self: &mpsc::SyncSender<WorkerJob>,
    tier3_tx: &mpsc::Sender<Tier3Job>,
    rt_handle: &tokio::runtime::Handle,
) {
    match outcome {
        GuidedStepOutcome::ScheduleNextStep {
            session_id,
            expected_epoch,
            delay_ms,
        } => {
            let tx_delay = tx_self.clone();
            rt_handle.spawn(async move {
                tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                let _ = tx_delay.try_send(WorkerJob::GuidedNextStep {
                    session_id,
                    expected_epoch,
                });
            });
        }
        GuidedStepOutcome::EscalateToTier3 {
            req,
            prefer_acp,
            reason,
            ..
        } => {
            let _ = tier3_tx.send(Tier3Job::GuidedEscalate {
                req,
                prefer_acp,
                reason,
            });
        }
        GuidedStepOutcome::Idle => {}
    }
}

fn spawn_os_worker(
    cfg: EventHorizonConfig,
    pipe_name: String,
    use_mock: bool,
    mock_delay_ms: u64,
    no_overlay: bool,
    rt_handle: tokio::runtime::Handle,
) -> Result<(mpsc::SyncSender<WorkerJob>, std::thread::JoinHandle<()>), String> {
    let (tx, rx) = mpsc::sync_channel::<WorkerJob>(128);
    let tx_self = tx.clone();
    let (init_tx, init_rx) = mpsc::sync_channel::<Result<(), String>>(1);

    let handle = std::thread::Builder::new()
        .name("eh-os-worker".into())
        .spawn(move || {
            let backend: Box<dyn OsBackend> = if use_mock {
                Box::new(eh_os::mock::MockOsBackend::new())
            } else {
                match eh_os::create_default_backend() {
                    Ok(b) => b,
                    Err(e) => {
                        let _ = init_tx.send(Err(e.to_string()));
                        return;
                    }
                }
            };

            let mut cfg = cfg;
            if no_overlay {
                cfg.overlay.enabled = false;
            }
            let overlay = eh_overlay::create_default_overlay(
                cfg.overlay.clone(),
                use_mock || no_overlay,
            );
            let ov_status = overlay.status();

            let tier2_backend: Arc<dyn LocalLlmBackend> = if use_mock {
                Arc::new(MockLlmBackend::new(mock_delay_ms))
            } else {
                Arc::new(ManagedLlamaServer::new(cfg.tier2.clone()))
            };
            let t2_st = tier2_backend.status();
            let eager_start_t2 = cfg.primary_brain == PrimaryBrain::Local
                && cfg.tier2.enabled
                && !cfg.tier2.lazy_start
                && !use_mock;
            let cfg_for_t3 = cfg.clone();

            let caps = backend.capabilities();
            let mut ctrl = Controller::with_overlay(backend, overlay, cfg);
            let intent_epoch_handle = ctrl.intent_epoch_handle();

            let (tier2_tx, tier2_handle) = match spawn_tier2_worker(
                Arc::clone(&tier2_backend),
                Arc::clone(&intent_epoch_handle),
                tx_self.clone(),
            ) {
                Ok(pair) => pair,
                Err(e) => {
                    let _ = init_tx.send(Err(e));
                    return;
                }
            };

            let (tier3_tx, tier3_provider, acp_handle, tier3_handle) = match spawn_tier3_worker(
                cfg_for_t3,
                pipe_name.clone(),
                intent_epoch_handle,
                tx_self.clone(),
            ) {
                Ok(quad) => quad,
                Err(e) => {
                    let _ = init_tx.send(Err(e));
                    return;
                }
            };

            let voice_st = ctrl.voice_status(false, None);
            let jepa_st = ctrl.jepa_status();
            let t3_st = tier3_provider.status();
            let acp_st = acp_handle.status();
            tracing::info!(
                platform = %caps.platform,
                dry_run = ctrl.config().safety.dry_run,
                overlay_backend = %ov_status.backend,
                tinyasr_loaded = voice_st.tinyasr_loaded,
                whistle_loaded = voice_st.whistle_loaded,
                needle_loaded = voice_st.needle_loaded,
                jepa_loaded = jepa_st.loaded,
                jepa_exit_depth = jepa_st.exit_depth,
                jepa_h1 = jepa_st.heads_h1_loaded,
                jepa_h2 = jepa_st.heads_h2_loaded,
                tier2_backend = %t2_st.backend,
                tier2_quant = %t2_st.quant_format,
                tier3_enabled = t3_st.enabled,
                acp_enabled = acp_st.enabled,
                mcp_servers = ctrl.config().mcp_servers.len(),
                "Event Horizon worker initialized (Tiers 0/1/1.5-SIAN/2/3 active)"
            );

            if eager_start_t2 {
                let (dummy_tx, _dummy_rx) = oneshot::channel();
                let _ = tier2_tx.send(Tier2Job::Start {
                    rpc_id: 0,
                    reply: dummy_tx,
                });
            }

            let _ = init_tx.send(Ok(()));
            let mut voice_session: Option<VoiceCaptureSession> = None;

            while let Ok(job) = rx.recv() {
                match job {
                    WorkerJob::Rpc { req, reply } => {
                        dispatch_rpc(
                            &mut ctrl,
                            &pipe_name,
                            &mut voice_session,
                            &tx_self,
                            &tier2_backend,
                            &tier2_tx,
                            &tier3_provider,
                            &acp_handle,
                            &tier3_tx,
                            req,
                            reply,
                        );
                    }
                    WorkerJob::SyncAbort => {
                        let _ = ctrl.sync_abort_state();
                    }
                    WorkerJob::HudBanner { text, ttl_ms } => {
                        ctrl.set_voice_hud(Some(text), ttl_ms);
                    }
                    WorkerJob::VoiceSpeechStart => {
                        ctrl.barge_in();
                    }
                    WorkerJob::VoiceSpeechChunk(chunk) => {
                        ctrl.handle_voice_stream_chunk(&chunk);
                    }
                    WorkerJob::VoiceSpeechCancelled => {
                        ctrl.reset_voice_stream();
                    }
                    WorkerJob::VoiceUtterance { pcm, allow_live } => {
                        ctrl.reset_voice_stream();
                        let still_listening = voice_session.is_some();

                        // If an ACP permission prompt is awaiting user approval, handle voice confirm/deny first!
                        if acp_handle.has_pending_permission() {
                            if let Ok(text) = ctrl.transcribe_voice_audio(&pcm) {
                                let lc = text.trim().to_ascii_lowercase();
                                if matches!(lc.as_str(), "confirm" | "approve" | "yes" | "proceed") {
                                    if let Ok(msg) = acp_handle.resolve_permission(AcpPermissionDecision {
                                        approve: true,
                                        option_id: None,
                                    }) {
                                        ctrl.set_voice_hud(Some(msg), Some(2400));
                                    }
                                    continue;
                                } else if matches!(lc.as_str(), "cancel" | "deny" | "no" | "reject") {
                                    if let Ok(msg) = acp_handle.resolve_permission(AcpPermissionDecision {
                                        approve: false,
                                        option_id: None,
                                    }) {
                                        ctrl.set_voice_hud(Some(msg), Some(2400));
                                    }
                                    continue;
                                }
                            }
                        }

                        if ctrl.has_active_guided_session() {
                            match ctrl.transcribe_voice_audio(&pcm) {
                                Ok(text)
                                    if text.chars().filter(|c| c.is_alphanumeric()).count() >= 2 =>
                                {
                                    let (steer_resp, maybe_req) = ctrl.steer_session(SessionSteerParams {
                                        text,
                                        allow_live,
                                    });
                                    tracing::info!(
                                        kind = ?steer_resp.kind,
                                        cancelled_inflight = steer_resp.cancelled_inflight,
                                        epoch = steer_resp.intent_epoch,
                                        "Active session steered by voice"
                                    );
                                    if let Some(llm_req) = maybe_req {
                                        dispatch_guided_plan(ctrl.config(), &tier2_tx, &tier3_tx, llm_req);
                                    }
                                }
                                Ok(_) => {
                                    if still_listening {
                                        ctrl.set_voice_hud(Some("MIC: LISTENING".into()), None);
                                    }
                                }
                                Err(e) => {
                                    tracing::warn!(error = %e, "Voice steering transcription failed");
                                }
                            }
                            continue;
                        }

                        match ctrl.process_voice_audio(&pcm, allow_live, still_listening) {
                            Ok(res) if !res.transcript.is_empty() => {
                                let brain_ready = match ctrl.config().primary_brain {
                                    PrimaryBrain::Local => ctrl.config().tier2.enabled,
                                    PrimaryBrain::Tier3Api => ctrl.config().tier3.enabled,
                                    PrimaryBrain::Acp => ctrl.config().acp.enabled,
                                };
                                if res.escalated
                                    && brain_ready
                                    && ctrl.config().tier2.auto_escalate_voice
                                {
                                    // Escalate voice intent into a live Guided Session so both single-step
                                    // vision clicks and multi-step goals complete end-to-end and remain steerable!
                                    let (_st, maybe_req) = ctrl.start_guided_session_opts(
                                        SessionStartParams {
                                            mode: eh_core::ControlMode::Guided,
                                            prompt: res.transcript.clone(),
                                            max_steps: None,
                                            vision_mode: None,
                                            allow_live,
                                        },
                                        true,
                                    );
                                    if let Some(llm_req) = maybe_req {
                                        dispatch_guided_plan(ctrl.config(), &tier2_tx, &tier3_tx, llm_req);
                                    }
                                }
                            }
                            Ok(_) => {}
                            Err(e) => {
                                tracing::warn!(error = %e, "Voice utterance routing failed");
                                if still_listening {
                                    ctrl.set_voice_hud(Some("MIC: LISTENING".into()), None);
                                }
                            }
                        }
                    }
                    WorkerJob::SingleTier2Finished {
                        rpc_id,
                        req_intent_epoch,
                        req_abort_epoch,
                        execute,
                        confirmed,
                        allow_live,
                        result,
                        reply,
                    } => {
                        let resp = match result {
                            Ok(llm_res) => {
                                let out = ctrl.apply_single_tier2_result(
                                    req_intent_epoch,
                                    req_abort_epoch,
                                    llm_res,
                                    execute,
                                    confirmed,
                                    allow_live,
                                );
                                RpcResponse::ok(rpc_id, serde_json::to_value(out).unwrap_or(json!({})))
                            }
                            Err(e) => {
                                ctrl.set_voice_hud(Some(format!("T2 ERR: {e}")), Some(3000));
                                RpcResponse::err(rpc_id, -32023, e.to_string())
                            }
                        };
                        if let Some(tx_reply) = reply {
                            let _ = tx_reply.send(resp);
                        }
                    }
                    WorkerJob::SingleTier3Finished {
                        rpc_id,
                        req_intent_epoch,
                        req_abort_epoch,
                        execute,
                        confirmed,
                        allow_live,
                        result,
                        reply,
                    } => {
                        let resp = match result {
                            Ok(t3_res) => {
                                let out = ctrl.apply_single_tier3_result(
                                    req_intent_epoch,
                                    req_abort_epoch,
                                    t3_res,
                                    execute,
                                    confirmed,
                                    allow_live,
                                );
                                RpcResponse::ok(rpc_id, serde_json::to_value(out).unwrap_or(json!({})))
                            }
                            Err(e) => {
                                ctrl.set_voice_hud(Some(format!("T3 ERR: {e}")), Some(3000));
                                RpcResponse::err(rpc_id, -32036, e.to_string())
                            }
                        };
                        let _ = reply.send(resp);
                    }
                    WorkerJob::GuidedTier2Finished {
                        session_id,
                        req_intent_epoch,
                        req_abort_epoch,
                        result,
                    } => {
                        let outcome = ctrl.apply_guided_tier2_result(
                            session_id,
                            req_intent_epoch,
                            req_abort_epoch,
                            result,
                        );
                        handle_guided_outcome(outcome, &tx_self, &tier3_tx, &rt_handle);
                    }
                    WorkerJob::GuidedTier3Finished {
                        session_id,
                        req_intent_epoch,
                        req_abort_epoch,
                        result,
                    } => {
                        let outcome = ctrl.apply_guided_tier3_result(
                            session_id,
                            req_intent_epoch,
                            req_abort_epoch,
                            result,
                        );
                        handle_guided_outcome(outcome, &tx_self, &tier3_tx, &rt_handle);
                    }
                    WorkerJob::GuidedNextStep {
                        session_id,
                        expected_epoch,
                    } => {
                        if let Some(llm_req) =
                            ctrl.prepare_guided_next_step(session_id, expected_epoch)
                        {
                            dispatch_guided_plan(ctrl.config(), &tier2_tx, &tier3_tx, llm_req);
                        }
                    }
                    WorkerJob::Shutdown => {
                        break;
                    }
                }
            }

            if let Some(mut s) = voice_session.take() {
                s.stop_now();
            }
            let _ = ctrl.abort_now("daemon shutdown");
            let _ = tier2_tx.send(Tier2Job::Shutdown);
            let _ = tier3_tx.send(Tier3Job::Shutdown);
            let _ = tier2_handle.join();
            let _ = tier3_handle.join();
            tracing::info!("OS worker thread exited cleanly");
        })
        .map_err(|e| format!("failed spawning eh-os-worker: {e}"))?;

    match init_rx.recv() {
        Ok(Ok(())) => Ok((tx, handle)),
        Ok(Err(e)) => Err(e),
        Err(_) => Err("eh-os-worker exited prematurely during startup".into()),
    }
}

async fn handle_stream<S>(stream: S, worker_tx: mpsc::SyncSender<WorkerJob>)
where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
{
    let (reader, mut writer) = tokio::io::split(stream);
    let mut lines = BufReader::new(reader).lines();

    while let Ok(Some(line)) = lines.next_line().await {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let resp = match serde_json::from_str::<RpcRequest>(trimmed) {
            Ok(req) => {
                let (reply_tx, reply_rx) = oneshot::channel();
                if worker_tx.send(WorkerJob::Rpc { req, reply: reply_tx }).is_err() {
                    RpcResponse::err(0, -32002, "daemon worker unavailable")
                } else {
                    match reply_rx.await {
                        Ok(r) => r,
                        Err(_) => RpcResponse::err(0, -32002, "daemon worker dropped response"),
                    }
                }
            }
            Err(e) => RpcResponse::err(0, -32700, format!("parse error: {e}")),
        };

        let Ok(mut payload) = serde_json::to_string(&resp) else {
            break;
        };
        payload.push('\n');
        if writer.write_all(payload.as_bytes()).await.is_err() {
            break;
        }
        let _ = writer.flush().await;
    }
}

#[cfg(windows)]
async fn run_ipc_server(pipe_name: String, worker_tx: mpsc::SyncSender<WorkerJob>) -> std::io::Result<()> {
    use tokio::net::windows::named_pipe::ServerOptions;

    let mut server = ServerOptions::new()
        .first_pipe_instance(true)
        .create(&pipe_name)?;

    tracing::info!(pipe = %pipe_name, "ehd JSON-RPC server listening on Windows Named Pipe");

    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                tracing::info!("Received Ctrl+C — shutting down ehd");
                break;
            }
            res = server.connect() => {
                res?;
                let connected = server;
                server = ServerOptions::new().create(&pipe_name)?;
                let tx = worker_tx.clone();
                tokio::spawn(async move {
                    handle_stream(connected, tx).await;
                });
            }
        }
    }

    Ok(())
}

#[cfg(not(windows))]
async fn run_ipc_server(socket_path: String, worker_tx: mpsc::SyncSender<WorkerJob>) -> std::io::Result<()> {
    use tokio::net::UnixListener;

    let _ = std::fs::remove_file(&socket_path);
    let listener = UnixListener::bind(&socket_path)?;
    tracing::info!(socket = %socket_path, "ehd JSON-RPC server listening on Unix domain socket");

    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                tracing::info!("Received Ctrl+C — shutting down ehd");
                break;
            }
            res = listener.accept() => {
                let (stream, _) = res?;
                let tx = worker_tx.clone();
                tokio::spawn(async move {
                    handle_stream(stream, tx).await;
                });
            }
        }
    }

    let _ = std::fs::remove_file(&socket_path);
    Ok(())
}

fn main() {
    let args = Args::parse();

    // Crucial for `--mcp-stdio`: direct ALL logs to stderr so stdout stays 100% pure MCP JSON-RPC,
    // and avoid nesting Tokio runtimes when bridging synchronously to the daemon Named Pipe!
    if args.mcp_stdio {
        tracing_subscriber::fmt()
            .with_writer(std::io::stderr)
            .with_env_filter(
                tracing_subscriber::EnvFilter::try_from_default_env()
                    .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
            )
            .with_target(false)
            .init();

        let cfg = load_config(args.config, args.live, args.dry_run);
        let pipe_name = args.pipe.unwrap_or_else(default_ipc_endpoint);
        if let Err(e) = mcp_server::run_mcp_stdio_server(
            cfg,
            pipe_name,
            args.mock,
            args.standalone,
            args.no_overlay,
        ) {
            eprintln!("ehd --mcp-stdio error: {e}");
            std::process::exit(1);
        }
        return;
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("failed building Tokio runtime");
    rt.block_on(run_daemon(args));
}

async fn run_daemon(args: Args) {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_target(false)
        .init();

    let cfg = load_config(args.config, args.live, args.dry_run);
    let pipe_name = args.pipe.unwrap_or_else(default_ipc_endpoint);

    // 1. Spawn dedicated global double-Esc kill switch thread (outside Tokio!)
    let _kill_switch = if !args.mock {
        match eh_safety::spawn_kill_switch_watchdog(cfg.safety.kill_switch_window_ms) {
            Ok(h) => Some(h),
            Err(e) => {
                tracing::error!(error = %e, "Failed starting kill-switch watchdog");
                None
            }
        }
    } else {
        tracing::info!("Running in --mock mode (WH_KEYBOARD_LL kill-switch hook disabled)");
        None
    };

    // 2. Spawn dedicated OS worker + Tier 2 worker + Tier 3 (API/MCP/ACP) worker
    let rt_handle = tokio::runtime::Handle::current();
    let (worker_tx, worker_handle) = match spawn_os_worker(
        cfg,
        pipe_name.clone(),
        args.mock,
        args.mock_delay_ms,
        args.no_overlay,
        rt_handle,
    ) {
        Ok(pair) => pair,
        Err(e) => {
            tracing::error!(error = %e, "Failed initializing Event Horizon OS worker");
            std::process::exit(1);
        }
    };

    // 2b. Atomic abort-epoch watcher so double-Esc immediately flashes HUD & cancels Tier 2/3/ACP
    let abort_tx = worker_tx.clone();
    let abort_watcher = tokio::spawn(async move {
        let mut seen = eh_safety::abort_epoch();
        let mut interval = tokio::time::interval(Duration::from_millis(80));
        loop {
            interval.tick().await;
            let now = eh_safety::abort_epoch();
            if now != seen {
                seen = now;
                if abort_tx.try_send(WorkerJob::SyncAbort).is_err() {
                    break;
                }
            }
        }
    });

    // 3. Run local IPC JSON-RPC server until Ctrl+C
    let shutdown_tx = worker_tx.clone();
    if let Err(e) = run_ipc_server(pipe_name, worker_tx).await {
        tracing::error!(error = %e, "IPC server error");
        abort_watcher.abort();
        let _ = shutdown_tx.send(WorkerJob::Shutdown);
        std::process::exit(1);
    }

    abort_watcher.abort();
    let _ = shutdown_tx.send(WorkerJob::Shutdown);
    let _ = worker_handle.join();
}
