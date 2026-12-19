//! Event Horizon MCP Server (`ehd --mcp-stdio`) speaking JSON-RPC 2.0 over stdin/stdout.
//!
//! Exposes `ui_snapshot`, `capture_frame`, `execute_action`, `steer_session`, `get_status`,
//! `list_windows`, and `abort_session`—every single call gated by `eh-safety`, live UIA
//! staleness checks, dry-run defaults, and the global double-`Esc` kill switch.
//!
//! Operates in two seamless modes:
//! - **Daemon bridge (default):** forwards calls over the user-scoped Named Pipe / UDS to the
//!   running `ehd` daemon so external MCP hosts share the live HUD overlay & voice session.
//! - **Standalone (`--standalone` or `--mock`):** runs an embedded `Controller` in-process.

use std::io::{BufRead, BufReader, Write};
use std::time::Duration;

use eh_control::Controller;
use eh_core::EventHorizonConfig;
use eh_os::OsBackend;
use eh_proto::{
    methods, CaptureFrameParams, DomSnapshotParams, ExecuteActionParams, RpcRequest, RpcResponse,
    SessionSteerParams,
};
use serde_json::{json, Value};

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

enum McpBackend {
    Embedded(Box<Controller>),
    PipeBridge(String),
}

impl McpBackend {
    fn invoke_eh_rpc(&mut self, method: &str, params: Value) -> Result<Value, String> {
        match self {
            McpBackend::Embedded(ctrl) => dispatch_embedded(ctrl, method, params),
            McpBackend::PipeBridge(pipe) => call_pipe_sync(pipe, method, params),
        }
    }
}

fn dispatch_embedded(ctrl: &mut Controller, method: &str, params: Value) -> Result<Value, String> {
    match method {
        methods::DOM_SNAPSHOT => {
            let p: DomSnapshotParams = if params.is_null() {
                DomSnapshotParams {
                    max_elements: None,
                    timeout_ms: None,
                }
            } else {
                serde_json::from_value(params).map_err(|e| format!("invalid params: {e}"))?
            };
            let snap = ctrl
                .snapshot_dom(p.max_elements, p.timeout_ms)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(snap).map_err(|e| e.to_string())
        }
        methods::CAPTURE_FRAME => {
            let p: CaptureFrameParams = if params.is_null() {
                CaptureFrameParams {
                    active_window_only: false,
                    since_hash: None,
                }
            } else {
                serde_json::from_value(params).map_err(|e| format!("invalid params: {e}"))?
            };
            let res = ctrl.capture_frame(p).map_err(|e| e.to_string())?;
            serde_json::to_value(res).map_err(|e| e.to_string())
        }
        methods::ACTION_EXECUTE => {
            let p: ExecuteActionParams =
                serde_json::from_value(params).map_err(|e| format!("invalid action params: {e}"))?;
            let res = ctrl.execute_action(p).map_err(|e| e.to_string())?;
            serde_json::to_value(res).map_err(|e| e.to_string())
        }
        methods::SESSION_STEER => {
            let p: SessionSteerParams =
                serde_json::from_value(params).map_err(|e| format!("invalid steer params: {e}"))?;
            let (resp, _) = ctrl.steer_session(p);
            serde_json::to_value(resp).map_err(|e| e.to_string())
        }
        methods::STATUS => {
            let st = ctrl.status();
            serde_json::to_value(st).map_err(|e| e.to_string())
        }
        methods::STATS => {
            let st = ctrl.stats();
            serde_json::to_value(st).map_err(|e| e.to_string())
        }
        methods::SESSION_ABORT => {
            let reason = params
                .get("reason")
                .and_then(|v| v.as_str())
                .unwrap_or("mcp abort_session");
            let ep = ctrl.abort_now(reason);
            Ok(json!({ "abortEpoch": ep }))
        }
        other => Err(format!("unsupported embedded method: {other}")),
    }
}

fn call_pipe_sync(pipe_name: &str, method: &str, params: Value) -> Result<Value, String> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("tokio runtime error: {e}"))?;
    rt.block_on(async {
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader as TokioBufReader};

        #[cfg(windows)]
        let stream = {
            use tokio::net::windows::named_pipe::ClientOptions;
            let mut client = None;
            let mut last_err = String::new();
            for _ in 0..10 {
                match ClientOptions::new().open(pipe_name) {
                    Ok(c) => {
                        client = Some(c);
                        break;
                    }
                    Err(e) => {
                        last_err = e.to_string();
                        if e.raw_os_error() == Some(231) {
                            tokio::time::sleep(Duration::from_millis(25)).await;
                        } else {
                            break;
                        }
                    }
                }
            }
            client.ok_or_else(|| {
                format!("failed connecting to ehd at {pipe_name}: {last_err} (start `ehd` or pass `--standalone`)")
            })?
        };

        #[cfg(not(windows))]
        let stream = tokio::net::UnixStream::connect(pipe_name)
            .await
            .map_err(|e| format!("failed connecting to ehd at {pipe_name}: {e}"))?;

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
        let mut br = TokioBufReader::new(reader);
        br.read_line(&mut line)
            .await
            .map_err(|e| format!("IPC read failed: {e}"))?;

        let resp: RpcResponse = serde_json::from_str(line.trim())
            .map_err(|e| format!("invalid daemon response: {e}"))?;
        if let Some(err) = resp.error {
            return Err(format!("RPC error {}: {}", err.code, err.message));
        }
        Ok(resp.result.unwrap_or(Value::Null))
    })
}

fn mcp_tools_list() -> Value {
    json!({
        "tools": [
            {
                "name": "ui_snapshot",
                "description": "Capture the active foreground window's compact #1..#N accessibility DOM snapshot (redacts sensitive password fields and blocks excluded apps).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "maxElements": { "type": "integer", "minimum": 1, "maximum": 300 },
                        "timeoutMs": { "type": "integer", "minimum": 20, "maximum": 5000 }
                    }
                }
            },
            {
                "name": "capture_frame",
                "description": "Capture the active window or primary monitor and return frame metadata plus the SIAN-aligned 16x9 dirty-tile bitmask.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "activeWindowOnly": { "type": "boolean" },
                        "sinceHash": { "type": "integer" }
                    }
                }
            },
            {
                "name": "execute_action",
                "description": "Execute one canonical Event Horizon GUI action (press, set_value, pointer_click, pointer_move_rel, scroll, key_chord, type_text, focus_window, wait) gated by live UIA staleness checks, eh-safety risk classification, dry-run mode, and the double-Esc kill switch.",
                "inputSchema": {
                    "type": "object",
                    "required": ["action"],
                    "properties": {
                        "action": { "type": "object" },
                        "tier": { "type": "integer", "default": 3 },
                        "confidence": { "type": "number", "default": 0.9 },
                        "confirmed": { "type": "boolean", "default": false },
                        "allowLive": { "type": "boolean", "default": false }
                    }
                }
            },
            {
                "name": "steer_session",
                "description": "Inject a live steering nudge into an active Event Horizon guided/autonomous session, bumping intent_epoch to cancel stale decodes.",
                "inputSchema": {
                    "type": "object",
                    "required": ["text"],
                    "properties": {
                        "text": { "type": "string" },
                        "allowLive": { "type": "boolean", "default": false }
                    }
                }
            },
            {
                "name": "get_status",
                "description": "Return Event Horizon daemon status (phase, dryRun, abortEpoch, intentEpoch, activeWindow, actionsRecorded) and latency stats.",
                "inputSchema": { "type": "object", "properties": {} }
            },
            {
                "name": "list_windows",
                "description": "Return the active foreground window metadata and platform capabilities.",
                "inputSchema": { "type": "object", "properties": {} }
            },
            {
                "name": "abort_session",
                "description": "Immediately trigger Event Horizon's global kill switch, release all held inputs, and abort active sessions.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "reason": { "type": "string" }
                    }
                }
            }
        ]
    })
}

fn handle_tool_call(backend: &mut McpBackend, params: &Value) -> Value {
    let tool_name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));

    let res: Result<Value, String> = match tool_name {
        "ui_snapshot" => backend.invoke_eh_rpc(methods::DOM_SNAPSHOT, args),
        "capture_frame" => backend.invoke_eh_rpc(methods::CAPTURE_FRAME, args),
        "execute_action" => {
            let mut p = args;
            if let Some(obj) = p.as_object_mut() {
                obj.entry("tier").or_insert_with(|| json!(3));
                obj.entry("confidence").or_insert_with(|| json!(0.9));
            }
            backend.invoke_eh_rpc(methods::ACTION_EXECUTE, p)
        }
        "steer_session" => backend.invoke_eh_rpc(methods::SESSION_STEER, args),
        "get_status" => {
            let st = backend.invoke_eh_rpc(methods::STATUS, json!({}));
            let stats = backend.invoke_eh_rpc(methods::STATS, json!({})).ok();
            st.map(|s| json!({ "status": s, "stats": stats }))
        }
        "list_windows" => backend.invoke_eh_rpc(methods::STATUS, json!({})).map(|s| {
            let active = s.get("activeWindow").cloned().unwrap_or(Value::Null);
            let windows = if active.is_null() {
                vec![]
            } else {
                vec![active]
            };
            json!({ "windows": windows })
        }),
        "abort_session" => backend.invoke_eh_rpc(methods::SESSION_ABORT, args),
        other => Err(format!("unknown Event Horizon MCP tool: '{other}'")),
    };

    match res {
        Ok(val) => json!({
            "content": [{
                "type": "text",
                "text": serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string())
            }],
            "isError": false
        }),
        Err(msg) => json!({
            "content": [{
                "type": "text",
                "text": msg
            }],
            "isError": true
        }),
    }
}

/// Entry point for `ehd --mcp-stdio [--standalone] [--mock] [--pipe ...]`.
pub fn run_mcp_stdio_server(
    cfg: EventHorizonConfig,
    pipe_name: String,
    use_mock: bool,
    standalone: bool,
    no_overlay: bool,
) -> Result<(), String> {
    let _kill_switch = if (standalone || use_mock) && !use_mock {
        eh_safety::spawn_kill_switch_watchdog(cfg.safety.kill_switch_window_ms).ok()
    } else {
        None
    };

    let mut backend = if standalone || use_mock {
        let os: Box<dyn OsBackend> = if use_mock {
            Box::new(eh_os::mock::MockOsBackend::new())
        } else {
            eh_os::create_default_backend().map_err(|e| e.to_string())?
        };
        let mut cfg = cfg;
        if no_overlay {
            cfg.overlay.enabled = false;
        }
        let overlay = eh_overlay::create_default_overlay(cfg.overlay.clone(), use_mock || no_overlay);
        McpBackend::Embedded(Box::new(Controller::with_overlay(os, overlay, cfg)))
    } else {
        McpBackend::PipeBridge(pipe_name)
    };

    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();
    let mut line = String::new();

    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("MCP stdin read error: {e}"))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let msg: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("parse error: {e}") }
                });
                let _ = writeln!(writer, "{err}");
                let _ = writer.flush();
                continue;
            }
        };

        let Some(id) = msg.get("id").cloned() else {
            // Notification (e.g. `notifications/initialized`) — no reply per JSON-RPC 2.0
            continue;
        };
        let method = msg.get("method").and_then(|v| v.as_str()).unwrap_or("");
        let params = msg.get("params").cloned().unwrap_or(Value::Null);

        let response = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": { "listChanged": false }
                    },
                    "serverInfo": {
                        "name": "event-horizon",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }
            }),
            "ping" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {}
            }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": mcp_tools_list()
            }),
            "tools/call" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": handle_tool_call(&mut backend, &params)
            }),
            other => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("MCP method not found: {other}") }
            }),
        };

        let out = serde_json::to_string(&response).map_err(|e| e.to_string())?;
        writeln!(writer, "{out}").map_err(|e| format!("MCP stdout write error: {e}"))?;
        writer
            .flush()
            .map_err(|e| format!("MCP stdout flush error: {e}"))?;
    }

    Ok(())
}
